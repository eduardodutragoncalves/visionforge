/* Local Playwright smoke and screenshots. No test writes production workspace data. */
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');

const { chromium } = require(process.env.VISIONFORGE_PLAYWRIGHT_MODULE || 'playwright');
const desktop = process.env.VISIONFORGE_DASHBOARD_URL || 'http://127.0.0.1:5173';
const engine = process.env.VISIONFORGE_DASHBOARD_LEGACY_ENGINE || 'http://127.0.0.1:8000';
const hardwareEngine = process.env.VISIONFORGE_DASHBOARD_HARDWARE_ENGINE;
const output = process.env.VISIONFORGE_DASHBOARD_EVIDENCE || '/tmp/visionforge-dashboard-evidence';
const jobFile = process.env.VISIONFORGE_DASHBOARD_JOB_METRICS;
const gib = 1024 ** 3;

function metric(value, unit) {
    return { value, unit, source: 'profile fixture', scope: 'system', status: value === null ? 'unavailable' : 'available' };
}
function gpu(vendor, model, topology, utilization) {
    return {
        id: vendor.toLowerCase(), index: 0, runtime_index: null, vendor, model, memory_topology: topology,
        metrics: { utilization: metric(utilization, 'percent'),
            memory_total: metric(topology === 'dedicated' ? 8 * gib : null, 'bytes'),
            memory_used: metric(topology === 'dedicated' ? gib : null, 'bytes'),
            temperature: metric(null, 'celsius'), power: metric(null, 'watts') },
    };
}

const profiles = {
    'windows-dedicated': { os: 'windows', architecture: 'x86_64', devices: [gpu('NVIDIA', 'NVIDIA test GPU', 'dedicated', 0)] },
    'windows-shared': { os: 'windows', architecture: 'x86_64', devices: [gpu('Intel', 'Intel UHD Graphics', 'shared', null)] },
    'mac-apple': { os: 'darwin', architecture: 'arm64', devices: [gpu('Apple', 'Apple GPU', 'unified', null)], apple: true },
    'mac-intel': { os: 'darwin', architecture: 'x86_64', devices: [gpu('AMD', 'Radeon test GPU', 'dedicated', null)] },
    'cpu-only': { os: 'linux', architecture: 'x86_64', devices: [] },
};

function snapshot(profile) {
    const memory = { total: metric(32 * gib, 'bytes'), used: metric(9 * gib, 'bytes'),
        available: metric(23 * gib, 'bytes'), swap_used: metric(0, 'bytes') };
    const { os, architecture, devices, apple = false } = profile;
    return {
        schema_version: 1, host: 'Simulated Engine', collected_at: Date.now() / 1000,
        platform: { os, version: 'fixture', architecture, process_architecture: architecture, apple_silicon: apple, translated: false },
        cpu: { model: apple ? 'Apple test chip' : 'Fixture processor', physical_cores: 8, logical_cores: 16,
            performance_cores: apple ? 4 : null, efficiency_cores: apple ? 4 : null, utilization: metric(12, 'percent') },
        memory, storage: { total: metric(512 * gib, 'bytes'), free: metric(64 * gib, 'bytes') },
        accelerators: devices, backends: [{ id: 'cpu', framework: 'Ultralytics', availability: 'available', operations: ['training', 'inference'] },
            ...(apple ? [{ id: 'mps', framework: 'PyTorch', availability: 'available', operations: ['training', 'inference'] }] : [])],
        battery: apple ? { level: metric(68, 'percent'), plugged_in: true } : null,
        conditions: apple ? { memory_pressure: 'warning', thermal: 'nominal' } : {},
        frameworks: { Ultralytics: 'fixture' }, provider_errors: [],
    };
}

const projects = [
    { id: 'fixture1', name: 'Partially labeled', created_at: '2025-01-01', updated_at: '2025-04-01',
        images_total: 100, labeled_images: 42, labels_total: 85, analysis_type: 'detection', runs_total: 1, classes_total: 3 },
    { id: 'fixture2', name: 'Complete dataset', created_at: '2025-01-01', updated_at: '2025-03-01',
        images_total: 20, labeled_images: 20, labels_total: 21, analysis_type: 'classification', runs_total: 0, classes_total: 2 },
    { id: 'fixture3', name: 'Empty dataset case', created_at: '2025-01-01', updated_at: '2025-02-01',
        images_total: 0, labeled_images: 0, labels_total: 0, analysis_type: 'detection', runs_total: 0, classes_total: 0 },
];

async function noOverflow(page) {
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), true,
        'Unexpected page horizontal overflow');
}

async function markSimulation(page, name) {
    await page.evaluate(label => {
        const marker = document.createElement('div');
        marker.textContent = 'SIMULATED PROFILE · ' + label;
        marker.style.cssText = 'position:fixed;bottom:10px;right:10px;z-index:10000;background:#152b3d;border:1px solid #6288a3;padding:6px 10px;border-radius:6px;color:white;font:12px sans-serif';
        document.body.appendChild(marker);
    }, name);
}

async function fixturePage(browser, name, profile) {
    const page = await browser.newPage({ viewport: { width: 1440, height: 1050 },
        deviceScaleFactor: name === 'mac-apple' ? 2 : name === 'windows-shared' ? 1.25 : 1 });
    page.setDefaultTimeout(15000);
    let offline = false;
    await page.route(engine + '/**', async route => {
        const pathname = new URL(route.request().url()).pathname;
        if (offline) return route.abort();
        if (pathname === '/hardware/snapshot') return route.fulfill({ json: snapshot(profile) });
        if (pathname === '/projects') return route.fulfill({ json: projects });
        if (pathname === '/capabilities') return route.fulfill({ json: { version: 'fixture', frameworks: ['ultralytics'] } });
        if (pathname === '/health') return route.fulfill({ json: { status: 'ok' } });
        if (pathname === '/training/activity') return route.fulfill({ json: { active: [], pending: [], processing: 0 } });
        return route.fulfill({ json: {} });
    });
    await page.goto(desktop);
    await page.getByText('Simulated Engine', { exact: false }).last().waitFor();
    await page.getByRole('heading', { name: 'Hardware Inventory' }).waitFor();
    await page.getByRole('heading', { name: 'Partially labeled' }).waitFor();
    assert.equal(await page.getByText('No active training sessions', { exact: true }).count(), 1);
    await noOverflow(page);
    if (profile.apple) {
        await page.getByRole('heading', { name: 'Unified memory', exact: true }).waitFor();
        assert.equal(await page.getByText('VRAM', { exact: true }).count(), 0);
        await page.getByText('Pressure warning', { exact: true }).waitFor();
        await page.getByRole('heading', { name: 'System Recommendations' }).waitFor();
    }
    if (name === 'windows-dedicated') {
        await page.getByText('VRAM', { exact: true }).waitFor();
        await page.locator('[title="GPU utilization"]').getByText('0%', {exact: true}).waitFor();
    }
    if (name === 'windows-shared') await page.getByText('Shared system memory', {exact: true}).waitFor();
    await markSimulation(page, name);
    await page.screenshot({ path: path.join(output, name + '.png'), fullPage: true });
    if (name === 'cpu-only') {
        await page.getByRole('button', { name: 'Collapse sidebar' }).click();
        await page.reload();
        await page.getByRole('button', { name: 'Expand sidebar' }).waitFor();
        await page.getByRole('button', { name: 'Expand sidebar' }).click();
        offline = true;
        await page.getByRole('button', { name: 'Refresh Data' }).click();
        await page.getByText('The Engine is disconnected.', { exact: false }).waitFor();
        await page.getByText('Last known', { exact: true }).waitFor();
        await markSimulation(page, 'disconnected');
        await page.screenshot({ path: path.join(output, 'disconnected.png'), fullPage: true });
        offline = false;
        await page.getByRole('button', { name: 'Refresh Data' }).click();
        await page.getByText('The Engine is disconnected.', { exact: false }).waitFor({ state: 'hidden' });
        await page.getByRole('link', { name: 'New Project' }).first().click();
        await page.getByText('New Project', { exact: true }).last().waitFor();
        assert.match(page.url(), /projects\?new=1/);
    }
    await page.close();
    console.log('Verified fixture:', name);
}

async function physicalPage(browser) {
    if (!hardwareEngine) return;
    const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
    page.setDefaultTimeout(20000);
    await page.route(engine + '/hardware/snapshot', async route => {
        await route.fulfill({ response: await route.fetch({ url: hardwareEngine + '/hardware/snapshot' }) });
    });
    if (jobFile) {
        await page.route(engine + '/training/activity', async route => {
            const queue = await fetch(engine + '/training/queue').then(response => response.json());
            const lines = (await fs.readFile(jobFile, 'utf8')).trim().split('\n');
            const latest = JSON.parse(lines[lines.length - 1]);
            await route.fulfill({ json: { active: queue.active ? [{ ...queue.active, latest }] : [], pending: queue.pending } });
        });
    }
    await page.goto(desktop);
    await page.getByRole('heading', { name: 'Hardware Inventory' }).waitFor();
    await page.locator('.dash-device').first().waitFor();
    if (jobFile) await page.locator('.dash-job').first().waitFor();
    const observed = await fetch(hardwareEngine + '/hardware/snapshot').then(response => response.json());
    assert.equal(await page.locator('.dash-device').count(), observed.accelerators.length);
    await page.getByRole('img', { name: 'Host utilization over time in percent' }).waitFor();
    for (const [width, height] of [[1280, 720], [1366, 768], [1440, 1000], [1920, 1080], [2560, 1440], [3840, 2160]]) {
        await page.setViewportSize({ width, height });
        await noOverflow(page);
        if ([1440, 1920].includes(width)) await page.screenshot({ path: path.join(output, 'physical-linux-' + width + '.png'), fullPage: true });
    }
    await page.setViewportSize({ width: 1440, height: 1000 });
    await page.getByRole('button', { name: 'Import Dataset', exact: true }).click();
    await page.getByRole('tab', { name: 'Ingest', exact: true }).waitFor();
    assert.equal(await page.getByRole('tab', { name: 'Ingest', exact: true }).getAttribute('aria-selected'), 'true');
    await page.getByRole('link', { name: 'Dashboard', exact: true }).click();
    await page.getByRole('button', { name: 'Manage Labels', exact: true }).click();
    await page.getByRole('tab', { name: 'Labeling', exact: true }).waitFor();
    assert.equal(await page.getByRole('tab', { name: 'Labeling', exact: true }).getAttribute('aria-selected'), 'true');
    await page.getByRole('link', { name: 'Dashboard', exact: true }).click();
    await page.getByRole('button', { name: 'Start Training', exact: true }).click();
    assert.match(page.url(), /\/train\/setup$/);
    console.log('Verified physical Linux readings, existing project data, live history and six viewport sizes.');
    await page.close();
}

(async () => {
    await fs.mkdir(output, { recursive: true });
    const browser = await chromium.launch({
        executablePath: process.env.VISIONFORGE_CHROMIUM,
        args: process.getuid?.() === 0 ? ['--no-sandbox'] : [],
    });
    try {
        for (const [name, profile] of Object.entries(profiles)) await fixturePage(browser, name, profile);
        await physicalPage(browser);
    } finally {
        await browser.close();
    }
})().catch(error => { console.error(error); process.exitCode = 1; });
