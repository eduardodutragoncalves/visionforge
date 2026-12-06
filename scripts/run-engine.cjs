const path = require('node:path');
const { spawn } = require('node:child_process');
const root = path.resolve(__dirname, '..');
const executable = process.env.VISIONFORGE_PYTHON || path.join(
  root, 'engine', 'venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python',
);
const child = spawn(executable, [
  '-m', 'uvicorn', 'engine.main:app', '--host', '127.0.0.1', '--port',
  process.env.VISIONFORGE_ENGINE_PORT || '8000',
], { cwd: root, stdio: 'inherit' });
for (const signal of ['SIGINT', 'SIGTERM']) {
  process.on(signal, () => child.kill(signal));
}
child.on('error', (error) => {
  console.error('Could not start the engine. Run the installer to set up Python:', error.message);
  process.exitCode = 1;
});
child.on('exit', (code, signal) => {
  process.exitCode = code ?? (signal === 'SIGINT' ? 130 : 1);
});
