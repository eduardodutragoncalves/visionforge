const { version } = require('../package.json');
const desktop = require('../apps/desktop/package.json');
const lock = require('../package-lock.json');

const versions = {
    'apps/desktop/package.json': desktop.version,
    'package-lock.json': lock.version,
    'package-lock.json (workspace root)': lock.packages[''].version,
    'package-lock.json (desktop workspace)': lock.packages['apps/desktop'].version,
};

for (const [file, actual] of Object.entries(versions)) {
    if (actual !== version) {
        console.error(`${file} reports ${actual}. The repository version is ${version}.`);
        process.exitCode = 1;
    }
}
if (!process.exitCode) console.log(`VisionForge v${version} matches the Desktop and lockfile.`);
