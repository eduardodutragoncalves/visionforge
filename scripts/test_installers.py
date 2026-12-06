"""Local tests: python3 -m unittest discover -s scripts -p test_installers.py."""
import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import bootstrap_visionforge as bootstrap
import install_visionforge as install


class PlatformTests(unittest.TestCase):
    def test_supported_archive_pairs(self):
        for system, machine, tag in (
            ("Linux", "x86_64", "linux-x64"), ("Linux", "aarch64", "linux-arm64"),
            ("Darwin", "x86_64", "darwin-x64"), ("Darwin", "arm64", "darwin-arm64"),
            ("Windows", "AMD64", "win-x64"), ("Windows", "ARM64", "win-arm64"),
        ):
            with self.subTest(system=system, machine=machine):
                name, archive, digest = install.node_asset(system, machine)
                self.assertTrue(name.endswith(tag))
                self.assertTrue(archive.startswith(name))
                self.assertEqual(len(digest), 64)

    def test_reject_unsupported_32bit_platform(self):
        with self.assertRaises(RuntimeError):
            install.node_asset("Linux", "i386")

    def test_check_does_not_download_or_install(self):
        with patch.object(install, "ensure_node") as ensure_node, patch.object(install, "ensure_python") as ensure_python:
            self.assertEqual(install.main(["--check"]), 0)
            ensure_node.assert_not_called()
            ensure_python.assert_not_called()

    def test_scopes_trust_and_electron_to_the_project(self):
        inherited = {
            "NODE_OPTIONS": "--require /unrelated/hook.js",
            "NODE_TLS_REJECT_UNAUTHORIZED": "0",
            "NPM_CONFIG_STRICT_SSL": "false",
            "ELECTRON_OVERRIDE_DIST_PATH": "/unrelated/app",
            "ELECTRON_SKIP_BINARY_DOWNLOAD": "1",
            "ELECTRON_RUN_AS_NODE": "1",
            "VITE_DEV_SERVER_URL": "http://localhost:8888",
            "NODE_EXTRA_CA_CERTS": "/approved/company.pem",
        }
        env = install.installer_env(inherited)
        for key in set(inherited) - {"NODE_EXTRA_CA_CERTS"}:
            self.assertNotIn(key, env)
        self.assertEqual(env["NODE_USE_SYSTEM_CA"], "1")
        self.assertEqual(env["npm_config_strict_ssl"], "true")
        self.assertEqual(env["NODE_EXTRA_CA_CERTS"], inherited["NODE_EXTRA_CA_CERTS"])
        self.assertEqual(inherited["NODE_TLS_REJECT_UNAUTHORIZED"], "0")

    def test_node_archive_path(self):
        root = Path("/staging")
        self.assertEqual(install.safe_member("node-v24/bin/node", root, "node-v24"), root / "node-v24/bin/node")
        for name in ("/etc/passwd", "node-v24/../escape", "node-v24/a\\b", "node-v24/a:b"):
            with self.subTest(name=name), self.assertRaises(RuntimeError):
                install.safe_member(name, root, "node-v24")


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def archive(self, extra=None, shared_installer=True):
        archive = self.root / "sample.zip"
        prefix = "visionforge-example/"
        with zipfile.ZipFile(archive, "w") as zipped:
            for item in ("package-lock.json", "engine/requirements.txt"):
                zipped.writestr(prefix + item, "test")
            if shared_installer:
                zipped.writestr(prefix + "scripts/install_visionforge.py", "print('test')")
            if extra:
                zipped.writestr(extra, "unexpected")
        return archive

    def test_extract(self):
        target = self.root / "target with spaces"
        bootstrap.extract_project(self.archive(), target)
        self.assertTrue((target / "scripts/install_visionforge.py").is_file())

    def test_reject_traversal(self):
        with self.assertRaises(RuntimeError):
            bootstrap.extract_project(self.archive("visionforge-example/../escape"), self.root / "target")
        self.assertFalse((self.root / "escape").exists())

    def test_reject_old_installer(self):
        with self.assertRaisesRegex(RuntimeError, "does not contain"):
            bootstrap.extract_project(self.archive(shared_installer=False), self.root / "target")

    def test_refuses_to_replace_existing_destination(self):
        stamp = self.root / "release.txt"
        stamp.write_text("0" * 40 + "\n" + "0" * 64)
        target = self.root / "existing"
        target.mkdir()
        data = target / "keep.txt"
        data.write_text("user data")
        with patch.object(bootstrap, "RELEASE", stamp), patch.object(bootstrap.urllib.request, "urlopen") as fetch:
            with self.assertRaisesRegex(RuntimeError, "already exists"):
                bootstrap.main(["--dest", str(target)])
            fetch.assert_not_called()
        self.assertEqual(data.read_text(), "user data")

    def test_download_launch_and_resume(self):
        payload = self.archive().read_bytes()
        import hashlib
        stamp = self.root / "release.txt"
        stamp.write_text("0" * 40 + "\n" + hashlib.sha256(payload).hexdigest())
        target = self.root / "folder with spaces"
        with patch.object(bootstrap, "RELEASE", stamp), patch.object(bootstrap.urllib.request, "urlopen", return_value=io.BytesIO(payload)) as fetch, patch.object(bootstrap.subprocess, "call", return_value=0) as launch:
            self.assertEqual(bootstrap.main(["--dest", str(target), "--setup-only"]), 0)
            self.assertEqual(bootstrap.main(["--dest", str(target), "--setup-only"]), 0)
            self.assertEqual(fetch.call_count, 1)
            self.assertEqual(launch.call_count, 2)
            self.assertEqual(launch.call_args.args[0][-1], "--setup-only")


if __name__ == "__main__":
    unittest.main()
