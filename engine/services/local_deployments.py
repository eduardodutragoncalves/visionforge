import asyncio
import importlib.util
import logging
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from engine.io import paths

logger = logging.getLogger(__name__)
LOCAL_TARGET = {"linux": "desktop_linux", "darwin": "desktop_macos", "win32": "desktop_windows"}.get(sys.platform)
REQUIRED_SCRIPTS = ("inference_server.py", "runtime_backend.py")
WORKER = Path(__file__).resolve().parents[1] / "runners" / "local_deployment.py"
SessionKey = tuple[str, str, str]


@dataclass
class LocalDeployment:
    status: str = "starting"
    message: str = "Starting inference API and demo…"
    api_url: str | None = None
    demo_url: str | None = None
    task: asyncio.Task[None] | None = None

    def snapshot(self):
        return {
            "status": self.status,
            "message": self.message,
            "api_url": self.api_url,
            "demo_url": self.demo_url,
        }


class LocalDeployments:
    def __init__(self):
        self.sessions: dict[SessionKey, LocalDeployment] = {}
        self.dependency_lock = asyncio.Lock()

    def list(self, project_id: str):
        return [
            {"variant_id": variant, "deployment_id": deployment, **session.snapshot()}
            for (project, variant, deployment), session in self.sessions.items()
            if project == project_id
        ]

    def start(self, key: SessionKey, package_dir: Path):
        session = self.sessions.get(key)
        if session is None or session.status == "failed":
            session = self.sessions[key] = LocalDeployment()
            session.task = asyncio.create_task(self._run(session, package_dir))
        return session.snapshot()

    async def stop(self, key: SessionKey):
        session = self.sessions.get(key)
        if session is None:
            return
        if session.status != "stopping" and session.task and not session.task.done():
            session.status = "stopping"
            session.task.cancel()
        if session.task:
            await asyncio.gather(session.task, return_exceptions=True)
        if self.sessions.get(key) is session:
            self.sessions.pop(key)

    async def shutdown(self):
        await asyncio.gather(*(self.stop(key) for key in tuple(self.sessions)))

    async def stop_project(self, project_id: str):
        await asyncio.gather(*(self.stop(key) for key in tuple(self.sessions) if key[0] == project_id))

    async def _dependencies(self, session: LocalDeployment):
        if importlib.util.find_spec("flask") is not None:
            return ""
        cache_dir = paths.get_workspace_root() / ".local-deployment-runtime" / sys.implementation.cache_tag
        session.message = "Preparing runtime dependencies…"
        async with self.dependency_lock:
            if not (cache_dir / "flask" / "__init__.py").is_file():
                cache_dir.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(dir=cache_dir.parent) as staging:
                    await self._install_dependencies(Path(staging))
                    if not cache_dir.exists():
                        Path(staging).rename(cache_dir)
        return str(cache_dir)

    async def _install_dependencies(self, target: Path):
        process = await self._spawn(
            "-m", "pip", "install", "--disable-pip-version-check", "--no-input", "--quiet",
            "--target", str(target), "flask>=3.0,<4",
        )
        try:
            output, _ = await asyncio.wait_for(process.communicate(), timeout=300)
            if process.returncode:
                detail = output.decode(errors="replace").strip().splitlines()
                raise RuntimeError(detail[-1] if detail else "Unable to install Flask.")
        finally:
            await self._terminate(process)

    async def _run(self, session: LocalDeployment, package_dir: Path):
        process = None
        try:
            dependencies = await self._dependencies(session)
            session.message = "Starting inference API and demo…"
            process = await self._spawn("-I", "-u", str(WORKER), str(package_dir), dependencies, cwd=package_dir)
            await asyncio.wait_for(self._read_ready(process, session), timeout=120)
            assert process.stdout is not None
            while line := await process.stdout.readline():
                logger.debug("Local deployment %s: %s", package_dir.name, line.decode(errors="replace").rstrip())
            raise RuntimeError(f"The local deployment exited (code {await process.wait()}).")
        except Exception as exc:
            if process:
                await self._terminate(process)
                process = None
            session.status = "failed"
            session.message = str(exc) or "Timed out while preparing the local deployment."
            session.api_url = session.demo_url = None
            logger.warning("Local deployment %s failed: %s", package_dir, session.message)
        finally:
            if process:
                await self._terminate(process)

    @staticmethod
    async def _read_ready(process: asyncio.subprocess.Process, session: LocalDeployment):
        assert process.stdout is not None
        output: deque[str] = deque(maxlen=12)
        while line := await process.stdout.readline():
            text = line.decode(errors="replace").strip()
            if text.startswith("VF_LOCAL_READY "):
                _, api_port, demo_port = text.split()
                session.api_url = f"http://127.0.0.1:{int(api_port)}"
                session.demo_url = f"http://127.0.0.1:{int(demo_port)}"
                session.status = "running"
                session.message = "Local deployment is ready."
                return
            if text:
                output.append(text)
        code = await process.wait()
        raise RuntimeError(output[-1] if output else f"The local deployment exited (code {code}).")

    async def _spawn(self, *args: str, cwd: Path | None = None):
        spawn = asyncio.create_task(asyncio.create_subprocess_exec(
            sys.executable, *args, cwd=cwd, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        ))
        try:
            return await asyncio.shield(spawn)
        except asyncio.CancelledError:
            process = await spawn
            await self._terminate(process)
            raise

    @staticmethod
    async def _terminate(process: asyncio.subprocess.Process):
        if process.stdin:
            process.stdin.close()
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
        if process.stdout:
            await process.stdout.read()
        await process.wait()


local_deployments = LocalDeployments()
