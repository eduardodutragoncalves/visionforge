// Local UI checks. Mutating requests are routed exclusively to a disposable Engine.
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');

const { chromium } = require(process.env.VISIONFORGE_PLAYWRIGHT_MODULE || 'playwright');
const renderer = process.env.VISIONFORGE_PROJECTS_URL || 'http://127.0.0.1:5173';
const engine = process.env.VISIONFORGE_PROJECTS_ENGINE || 'http://127.0.0.1:8000';
const disposable = process.env.VISIONFORGE_PROJECTS_TEST_ENGINE;
const fixtureImage = process.env.VISIONFORGE_PROJECTS_TEST_IMAGE;
const output = process.env.VISIONFORGE_PROJECTS_EVIDENCE || '/tmp/visionforge-projects-evidence';
const pagePath = renderer + '/#/projects';
const mutation = request => !['GET', 'HEAD', 'OPTIONS'].includes(request.method());
const button = (page, name) => page.getByRole('button', { name, exact: true });
const select = (page, name) => page.getByRole('combobox', { name, exact: true });
const tiles = page => page.locator('.project-tile');
const waitForProjects = page => page.getByRole('heading', { name: 'Projects', exact: true }).waitFor();

async function responseJson(url, method = 'GET', body) {
    const response = await fetch(url, { method, ...(body === undefined ? {} : {
        headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    }) });
    assert.ok(response.ok, method + ' ' + new URL(url).pathname + ' ' + response.status + ' ' +
        (response.ok ? '' : await response.text()));
    return response.json();
}

async function marker(page, label) {
    await page.evaluate(text => {
        document.getElementById('projects-test-marker')?.remove();
        const element = document.createElement('div');
        element.id = 'projects-test-marker';
        element.textContent = text;
        element.style.cssText = 'position:fixed;bottom:10px;right:10px;z-index:10000;background:#172c3c;color:white;padding:7px 10px;border-radius:6px;font:12px sans-serif';
        document.body.append(element);
    }, 'TEST FIXTURE · ' + label);
}

async function layoutFits(page) {
    assert.ok(await page.evaluate(() => {
        const content = document.querySelector('.page-content');
        return document.documentElement.scrollWidth <= innerWidth + 1 &&
            (!content || content.scrollWidth <= content.clientWidth + 1);
    }), 'Horizontal overflow outside the list at ' + JSON.stringify(page.viewportSize()));
}

async function liveView(browser) {
    const page = await browser.newPage({ viewport: { width: 1680, height: 1000 }, reducedMotion: 'reduce' });
    await page.route(engine + '/**', route => mutation(route.request()) ? route.abort() : route.continue());
    await page.goto(pagePath);
    await waitForProjects(page);
    await page.getByRole('status').filter({ hasText: /Showing.+projects/ }).waitFor();
    if (await tiles(page).count()) {
        await page.waitForFunction(() => [...document.querySelectorAll('.project-cover img')].some(img => img.complete && img.naturalWidth > 0));
    }
    await page.screenshot({ path: path.join(output, 'grid.png') });
    await button(page, 'List view').click();
    if (await page.getByRole('table').count()) {
        await page.getByRole('table').waitFor();
        await page.waitForFunction(() => [...document.querySelectorAll('.project-cover img')].some(img => img.complete && img.naturalWidth > 0));
        await page.screenshot({ path: path.join(output, 'list.png') });
    }
    await button(page, 'Grid view').click();
    await page.keyboard.press('Control+k');
    const search = page.getByRole('searchbox');
    assert.ok(await search.evaluate(element => document.activeElement === element));
    await select(page, 'Project type').selectOption('detection');
    await page.screenshot({ path: path.join(output, 'filter.png') });
    await button(page, 'Clear filters').first().click();
    for (const [width, height] of [[720, 600], [1280, 720], [1366, 768], [1920, 1080], [2560, 1440], [3840, 2160]]) {
        await page.setViewportSize({ width, height });
        await layoutFits(page);
        if (width === 1280) await page.screenshot({ path: path.join(output, '1280x720.png') });
        await button(page, 'List view').click();
        await layoutFits(page);
        await button(page, 'Grid view').click();
    }
    await page.getByRole('link', { name: 'Dashboard', exact: true }).click();
    await page.getByRole('heading', { name: 'Main Dashboard', exact: true }).waitFor();
    await page.getByRole('link', { name: 'Projects', exact: true }).click();
    await waitForProjects(page);
    await page.close();
    console.log('Live projects, covers, navigation and six responsive viewports passed.');
}

const fixtureRows = [
    { id: 'sao', name: 'São Paulo', description: 'Câmera principal', analysis_type: 'detection', images_total: 10000,
        labeled_images: 9999, classes_total: 3, runs_total: 0, cover_image_id: 'broken' },
    { id: 'violet', name: 'Classificação de itens', analysis_type: 'classification', images_total: 34, labeled_images: 34 },
    { id: 'unexpected', name: 'Imported project type', analysis_type: 'legacy', images_total: 4, labeled_images: 5 },
    ...Array.from({ length: 103 }, (_, index) => ({
        id: 'fixture-' + index, name: 'Fixture ' + index, analysis_type: 'detection', images_total: index, labeled_images: 0,
    })),
];

async function simulatedView(browser) {
    const page = await browser.newPage({ viewport: { width: 1500, height: 900 }, deviceScaleFactor: 1.25, reducedMotion: 'reduce' });
    let state = 'loading';
    let allowResponse;
    const held = new Promise(resolve => { allowResponse = resolve; });
    await page.route(engine + '/**', async route => {
        if (mutation(route.request())) return route.abort();
        const { pathname } = new URL(route.request().url());
        if (pathname.endsWith('/thumbnail')) return route.abort();
        if (pathname === '/training/queue') return route.fulfill({ json: { active: { status: 'running', project_id: 'sao' } } });
        if (pathname !== '/projects') return route.continue();
        if (state === 'loading') await held;
        if (state === 'offline') return route.abort();
        if (state === 'forbidden') return route.fulfill({ status: 403, json: { detail: 'Permission fixture' } });
        return route.fulfill({ json: state === 'empty' ? [] : fixtureRows });
    });
    await page.goto(pagePath, { waitUntil: 'domcontentloaded' });
    await page.getByRole('status', { name: 'Loading projects' }).waitFor();
    state = 'data';
    allowResponse();
    await page.getByRole('status').filter({ hasText: /of 106 matches/ }).waitFor();
    assert.equal(await tiles(page).count(), 24);
    await button(page, 'Next').click();
    await page.getByText('Page 2 of 5', { exact: true }).waitFor();
    await page.evaluate(() => window.dispatchEvent(new KeyboardEvent('keydown', { key: 'k', metaKey: true, bubbles: true })));
    const search = page.getByRole('searchbox');
    assert.ok(await search.evaluate(element => document.activeElement === element));
    await search.fill('camera principal');
    await select(page, 'Project type').selectOption('detection');
    await select(page, 'Label status').selectOption('in-progress');
    await page.getByText('Showing 1 of 106 projects', { exact: true }).waitFor();
    await page.getByRole('progressbar', { name: 'Label coverage' }).waitFor();
    const progress = page.getByRole('progressbar', { name: 'Label coverage' });
    assert.equal(await progress.getAttribute('aria-valuenow'), '99.9');
    await page.locator('.project-cover svg').first().waitFor();
    await button(page, 'More actions for São Paulo').focus();
    await page.keyboard.press('Enter');
    await page.getByRole('menuitem', { name: 'Copy project ID' }).waitFor();
    await page.keyboard.press('ArrowDown');
    const remove = page.getByRole('menuitem', { name: 'Delete project' });
    assert.ok(await remove.evaluate(element => document.activeElement === element));
    assert.equal(await remove.getAttribute('aria-disabled'), 'true');
    await page.getByText('Training is running for this project.', { exact: true }).waitFor();
    await page.keyboard.press('Escape');
    assert.ok(await button(page, 'More actions for São Paulo').evaluate(element => document.activeElement === element));
    await button(page, 'List view').click();
    assert.equal(await search.inputValue(), 'camera principal');
    await page.getByRole('table').waitFor();
    await select(page, 'Sort by').selectOption('images');
    await button(page, 'Sort ascending').click();
    await page.reload();
    assert.equal(await select(page, 'Sort by').inputValue(), 'images');
    assert.equal(await button(page, 'Sort descending').count(), 1);
    await page.getByRole('table').waitFor();
    assert.match(await page.locator('tbody tr').first().innerText(), /Fixture 0/);
    await button(page, 'Grid view').click();
    await search.fill('nonexistent-project-match');
    await page.getByRole('heading', { name: 'No matching projects' }).waitFor();
    await button(page, 'Clear filters').first().click();

    state = 'offline';
    await button(page, 'Refresh').click();
    await page.getByRole('alert').filter({ hasText: 'Showing the last loaded projects.' }).waitFor();
    assert.equal(await tiles(page).count(), 24);
    await layoutFits(page);
    await marker(page, 'Engine disconnected, previously loaded data');
    await page.screenshot({ path: path.join(output, 'offline-fixture.png') });
    state = 'forbidden';
    await button(page, 'Retry').click();
    await page.getByRole('alert').filter({ hasText: 'Permission fixture' }).waitFor();
    state = 'empty';
    await button(page, 'Retry').click();
    await page.getByRole('heading', { name: 'No projects yet' }).waitFor();
    assert.equal(await page.getByRole('alert').count(), 0);
    await marker(page, 'Empty workspace');
    await page.screenshot({ path: path.join(output, 'empty-fixture.png') });
    assert.equal(await page.getByRole('region', { name: 'Recent Activity' }).count(), 0);
    await page.close();

    for (const [width, height, scale] of [[1536, 864, 1.25], [1280, 720, 1.5], [960, 540, 2]]) {
        const scaled = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: scale });
        await scaled.route(engine + '/**', route => new URL(route.request().url()).pathname === '/projects'
            ? route.fulfill({ json: fixtureRows }) : route.abort());
        await scaled.goto(pagePath);
        await tiles(scaled).first().waitFor();
        await layoutFits(scaled);
        await scaled.close();
    }
    console.log('Fixtures passed for loading, stale/retry, permissions, empty, pagination, sorting, near-complete coverage, keyboard and scale.');
}

async function isolatedFlow(browser) {
    assert.ok(fixtureImage && disposable !== engine && new URL(disposable).hostname === '127.0.0.1',
        'Set a disposable loopback Engine and its fixture image for integration tests.');
    assert.deepEqual(await responseJson(disposable + '/projects'), [], 'Integration Engine must start with an empty workspace.');
    const page = await browser.newPage({ viewport: { width: 1680, height: 1000 }, permissions: ['clipboard-read', 'clipboard-write'] });
    let unexpectedStart = false;
    let holdNextRead = false;
    let releaseStaleRead;
    let confirmStaleRead;
    const staleReadCaptured = new Promise(resolve => { confirmStaleRead = resolve; });
    const release = new Promise(resolve => { releaseStaleRead = resolve; });
    await page.routeWebSocket(engine.replace(/^http/, 'ws') + '/ws', socket => {
        // Workspace writes and deletion confirmation are tested with the isolated HTTP Engine.
        socket.close();
    });
    await page.route(engine + '/**', async route => {
        const original = new URL(route.request().url());
        if (mutation(route.request()) && original.pathname.endsWith('/runs')) {
            unexpectedStart = true;
            return route.abort();
        }
        if (holdNextRead && route.request().method() === 'GET' && original.pathname === '/projects') {
            holdNextRead = false;
            const oldSnapshot = await route.fetch({ url: disposable + original.pathname });
            confirmStaleRead();
            await release;
            await route.fulfill({ response: oldSnapshot }).catch(() => { /* A canceled request can no longer be fulfilled. */ });
            return;
        }
        return route.fulfill({ response: await route.fetch({ url: disposable + original.pathname + original.search }) });
    });

    const name = 'São Paulo – câmera 02';
    await page.goto(pagePath + '?new=1');
    const dialog = page.getByRole('dialog', { name: 'New Project' });
    await dialog.waitFor();
    await button(dialog, 'Cancel').click();
    await page.waitForURL(pagePath);
    await button(page, 'Refresh').waitFor();
    holdNextRead = true;
    await button(page, 'Refresh').click();
    await staleReadCaptured;
    await button(page, 'New Project').first().click();
    await dialog.getByRole('textbox', { name: 'Name' }).fill(name);
    await dialog.getByRole('combobox', { name: 'Analysis type' }).selectOption('detection');
    await dialog.getByRole('textbox', { name: 'Description' }).fill('Integration test workspace');
    await button(dialog, 'Create project').click();
    await page.getByRole('heading', { name, exact: true }).waitFor();
    releaseStaleRead();
    await button(page, 'Refresh').waitFor();
    assert.equal(await tiles(page).count(), 1);
    const [created] = await responseJson(disposable + '/projects');
    assert.equal(created.name, name);
    assert.equal(created.images_total, 0);
    const dataset = '/projects/' + encodeURIComponent(created.id) + '/dataset';
    await responseJson(disposable + dataset + '/classes', 'PUT', { classes: [{ id: 0, name: 'goalkeeper' }] });
    await responseJson(disposable + dataset + '/ingest/files', 'POST', { paths: [fixtureImage] });
    await button(page, 'Refresh').click();
    await page.getByRole('progressbar', { name: 'Label coverage' }).waitFor();
    assert.equal(await page.getByRole('progressbar', { name: 'Label coverage' }).getAttribute('aria-valuenow'), '0');
    const [withImage] = await responseJson(disposable + '/projects');
    assert.ok(withImage.cover_image_id);
    await page.waitForFunction(() => {
        const img = document.querySelector('.project-cover img');
        return img?.complete && img.naturalWidth > 0;
    });

    const onProjects = async () => {
        await page.goto(pagePath);
        await page.getByRole('heading', { name, exact: true }).waitFor();
    };
    await page.getByRole('link', { name: 'Open project ' + name, exact: true }).click();
    await page.waitForURL('**/#' + dataset);
    await onProjects();
    await page.getByRole('link', { name: 'Label ' + name, exact: true }).click();
    await page.getByRole('tab', { name: 'Labeling', exact: true }).waitFor();
    assert.equal(await page.getByRole('tab', { name: 'Labeling', exact: true }).getAttribute('aria-selected'), 'true');

    const boxPath = disposable + dataset + '/images/' + withImage.cover_image_id + '/boxes';
    await responseJson(boxPath, 'PUT', { boxes: [{ class_id: 0, x: 0.5, y: 0.5, w: 0.4, h: 0.5 }] });
    await onProjects();
    await tiles(page).getByText('Labeling complete', { exact: true }).waitFor();
    assert.equal(await page.getByRole('progressbar', { name: 'Label coverage' }).getAttribute('aria-valuenow'), '100');

    await page.getByRole('link', { name: 'Train ' + name, exact: true }).click();
    await page.waitForURL('**/#/projects/' + created.id + '/train/setup');
    await onProjects();
    await page.getByRole('link', { name: 'Results for ' + name, exact: true }).click();
    await page.waitForURL('**/#/projects/' + created.id + '/models');
    await onProjects();
    await select(page, 'Project for quick actions').selectOption(created.id);
    await page.getByRole('link', { name: /Import Dataset/ }).click();
    await page.getByRole('tab', { name: 'Ingest', exact: true }).waitFor();
    assert.equal(await page.getByRole('tab', { name: 'Ingest', exact: true }).getAttribute('aria-selected'), 'true');
    assert.equal(unexpectedStart, false);

    await onProjects();
    const openMenu = () => button(page, 'More actions for ' + name).click();
    await openMenu();
    await page.getByRole('menuitem', { name: 'Copy project ID' }).click();
    assert.equal(await page.evaluate(() => navigator.clipboard.readText()), created.id);
    await openMenu();
    page.once('dialog', native => native.dismiss());
    await page.getByRole('menuitem', { name: 'Delete project' }).click();
    assert.equal((await responseJson(disposable + '/projects')).length, 1);

    await openMenu();
    page.once('dialog', native => native.accept());
    await page.getByRole('menuitem', { name: 'Delete project' }).click();
    await page.getByText('Project deleted.', { exact: true }).waitFor();
    await button(page, 'Done').click();
    await page.getByRole('heading', { name: 'No projects yet' }).waitFor();
    assert.deepEqual(await responseJson(disposable + '/projects'), []);
    await page.close();
    console.log('Isolated Engine passed create, Unicode cover, labeling update, action routes, copy and deletion confirmation.');
}

(async () => {
    await fs.mkdir(output, { recursive: true });
    const browser = await chromium.launch({ executablePath: process.env.VISIONFORGE_CHROMIUM, args: ['--no-sandbox'] });
    try {
        await liveView(browser);
        await simulatedView(browser);
        if (disposable) await isolatedFlow(browser);
    } finally {
        await browser.close();
    }
})().catch(error => { console.error(error); process.exitCode = 1; });
