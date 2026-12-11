// Exercises the renderer against a disposable loopback Engine. Catalog IPC and browser file selection use fixtures.
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const { chromium } = require(process.env.VISIONFORGE_PLAYWRIGHT_MODULE || 'playwright');

const engine = process.env.VISIONFORGE_INGEST_TEST_ENGINE;
const renderer = process.env.VISIONFORGE_INGEST_URL || 'http://127.0.0.1:5173';
const production = 'http://127.0.0.1:8000';
const fixtures = process.env.VISIONFORGE_INGEST_FIXTURES;
const output = process.env.VISIONFORGE_INGEST_EVIDENCE;
const workspace = process.env.VISIONFORGE_INGEST_TEST_WORKSPACE;
const button = (owner, name) => owner.getByRole('button', { name, exact: true });
const summary = page => page.getByRole('definition').allTextContents();
const watch = page => page.getByRole('list', { name: 'Selected media' });
const mediaPath = 'foto São Paulo.JPG';
const videoPath = 'câmera 02.mp4';
const labeledPath = 'rótulos locais.zip';
const onlineName = 'Goalkeeper training archive';

async function api(endpoint, body) {
    const response = await fetch(engine + endpoint, body === undefined ? {} : {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    });
    const payload = await response.json();
    assert.ok(response.ok, endpoint + ': ' + response.status + ' ' + JSON.stringify(payload));
    return payload;
}

(async () => {
    assert.ok(/^http:\/\/127\.0\.0\.1:(?!8000$)\d+$/.test(engine) && fixtures && output && workspace && path.isAbsolute(workspace), 'Set a disposable Engine, its workspace, fixture and output directories.');
    assert.deepEqual(await api('/projects'), [], 'Integration Engine must use an empty workspace.');
    await fs.mkdir(output, { recursive: true });
    const project = await api('/projects', { name: 'Football detection · Ingest QA', analysis_type: 'detection' });
    const projectPath = '/projects/' + project.id;
    const base = projectPath + '/dataset';
    const files = {
        [mediaPath]: path.join(fixtures, mediaPath),
        [videoPath]: path.join(fixtures, videoPath),
        [labeledPath]: path.join(fixtures, labeledPath),
    };
    const cache = path.join(workspace, 'projects', project.id, '.labeled-imports', 'kaggle', 'fixture', 'football');
    await fs.mkdir(cache, { recursive: true });
    const catalogFile = path.join(cache, 'fixture.zip');
    await fs.copyFile(path.join(fixtures, 'catálogo pronto.zip'), catalogFile);
    const browser = await chromium.launch({ executablePath: process.env.VISIONFORGE_CHROMIUM, args: ['--no-sandbox'] });
    try {
        const page = await browser.newPage({ viewport: { width: 1680, height: 1000 }, reducedMotion: 'reduce' });
        const errors = [];
        const mutations = [];
        let rejectVideo = true;
        let releaseVideo;
        const holdVideo = new Promise(resolve => { releaseVideo = resolve; });
        page.on('pageerror', error => errors.push(String(error)));
        await page.addInitScript(({ files, engine, base, catalogFile, onlineName }) => {
            const OriginalSocket = window.WebSocket;
            window.WebSocket = class extends OriginalSocket {
                constructor(url, protocols) {
                    super(String(url).replace('ws://127.0.0.1:8000', engine.replace('http:', 'ws:')), protocols);
                    this.addEventListener('message', event => {
                        const message = JSON.parse(event.data);
                        if (message.event === 'dataset/validate_progress') {
                            window.validationEvents = [...(window.validationEvents ?? []), message.data];
                        }
                    });
                }
            };
            window.ipcRenderer = {
                platform: 'linux',
                onMaximizeChanged: () => () => {},
                isMaximized: async () => false,
                openMedia: async () => [files['foto São Paulo.JPG'], files['câmera 02.mp4']],
                openLabeledDataset: async () => files['rótulos locais.zip'],
                getPathForDroppedFile: file => files[file.name] || '',
                requestDatasetCatalog: async input => {
                    if (input.operation === 'search') return { ok: true, body: { next_page: null, datasets: [{
                        owner: 'fixture', slug: 'football', name: onlineName, url: 'https://www.kaggle.com/datasets/fixture/football',
                        format_hint: 'yolo', classes: ['goalkeeper', 'player'], matched_classes: ['goalkeeper'], size_bytes: 2048,
                    }] } };
                    const response = await fetch(engine + base + '/labeled-import/preview', {
                        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ path: catalogFile }),
                    });
                    return { ok: response.ok, body: await response.json() };
                },
            };
        }, { files, engine, base, catalogFile, onlineName });
        await page.route(production + '/**', async route => {
            const original = new URL(route.request().url());
            const method = route.request().method();
            if (method === 'POST') mutations.push(original.pathname);
            if (original.pathname === base + '/ingest/videos' && rejectVideo) {
                rejectVideo = false;
                await holdVideo;
                return route.fulfill({ status: 400, json: { detail: 'Video fixture unavailable for the first attempt.' } });
            }
            const url = engine + original.pathname + original.search;
            const response = await route.fetch({ url });
            return route.fulfill({ response });
        });
        await page.goto(renderer + '/#/projects');
        await page.getByRole('link', { name: /Open project Football detection/ }).click();
        await page.getByRole('heading', { name: 'Add to project', exact: true }).waitFor();
        const shot = name => page.screenshot({ path: path.join(output, name + '.png') });
        await shot('01-ingest-guia');
        await button(page, 'Choose files').click();
        assert.equal(await watch(page).getByRole('listitem').count(), 2);
        await page.getByLabel('Frame interval').fill('2');
        await shot('02-lote-misto');
        assert.equal(mutations.filter(url => url.includes('/ingest/')).length, 0);
        await button(page, 'Import media').click();
        const localMedia = page.getByRole('region', { name: 'Local media' });
        await localMedia.getByRole('status').filter({ hasText: 'Extracting video frames' }).waitFor();
        await localMedia.getByText(/elapsed$/).waitFor();
        assert.equal(await localMedia.getByRole('progressbar').count(), 0);
        await shot('09-progresso-extracao');
        releaseVideo();
        await page.getByText('Added 1 image.').waitFor();
        await page.getByText(/Video fixture unavailable/).waitFor();
        assert.equal(await watch(page).getByRole('listitem').count(), 1);
        assert.match(await watch(page).innerText(), /câmera 02/);
        assert.deepEqual(await summary(page), ['1', '0', '1']);
        await button(page, 'Import media').click();
        await page.getByText(/Extracted [1-9]/).waitFor();
        const mediaTotal = (await api(base)).images.length;
        assert.ok(mediaTotal > 1);
        assert.equal(mutations.filter(url => url.endsWith('/ingest/files')).length, 1);
        assert.equal(mutations.filter(url => url.endsWith('/ingest/videos')).length, 2);

        await page.getByRole('button', { name: /Labeled archive/ }).click();
        await button(page, 'Choose archive').click();
        await page.getByText(labeledPath, { exact: true }).waitFor();
        assert.ok(!mutations.includes(base + '/labeled-import/preview'));
        await button(page, 'Inspect archive').click();
        await page.getByText('YOLO verified').waitFor();
        await shot('03-arquivo-rotulado');
        await button(page, 'Review classes').click();
        const dialog = page.getByRole('dialog', { name: 'Review dataset classes' });
        await dialog.waitFor();
        await page.keyboard.press('Escape');
        await dialog.waitFor({ state: 'hidden' });
        await button(page, 'Review classes').click();
        await dialog.getByRole('checkbox', { name: /^player/ }).uncheck();
        await shot('04-mapeamento-classes');
        await button(dialog, 'Import dataset').click();
        await page.getByText('Imported 1 image and 1 box.').waitFor();
        const imported = await api(base);
        assert.equal(imported.images.length, mediaTotal + 1);
        assert.equal(imported.images.filter(image => image.boxes.length && image.detection_done).length, 1);

        await page.getByRole('button', { name: /Online catalogs/ }).click();
        await page.getByRole('combobox', { name: 'Dataset catalog' }).selectOption('kaggle');
        await page.getByRole('textbox', { name: 'Dataset topic' }).fill('football');
        await page.getByRole('textbox', { name: 'Wanted classes, separated by commas' }).fill('goalkeeper');
        await button(page, 'Search datasets').click();
        await button(page, 'Download and inspect').click();
        await page.getByText('Downloaded · review required').first().waitFor();
        assert.equal((await api(base)).images.length, mediaTotal + 1);
        await shot('05-catalogo-baixado');
        assert.equal(mutations.filter(url => url === base + '/labeled-import').length, 1);
        await page.getByRole('button', { name: /Images & videos/ }).click();
        await page.getByRole('region', { name: 'Local media' }).waitFor();
        await button(page, 'Review classes').click();
        await dialog.waitFor();
        await button(dialog, 'Import dataset').click();
        await page.getByText('Imported 1 image and 2 boxes.').waitFor();
        const catalogImported = await api(base);
        assert.equal(catalogImported.images.length, mediaTotal + 2);
        assert.equal(catalogImported.sources.at(-1).labeled_dataset.catalog.provider, 'kaggle');

        await page.getByRole('tab', { name: 'Labeling', exact: true }).click();
        assert.equal(await page.getByRole('tab', { name: 'Labeling', exact: true }).getAttribute('aria-selected'), 'true');
        await page.getByRole('tab', { name: 'Ingest', exact: true }).click();
        await page.getByText('Imported 1 image and 2 boxes.').waitFor();
        await button(page, 'Validate dataset').click();
        await page.getByText('Validation report available below.').waitFor();
        await page.getByText('Validation passed', { exact: true }).waitFor();
        await page.waitForFunction(() => (window.validationEvents ?? []).some(event => event.status === 'completed'));
        const validation = await page.evaluate(() => window.validationEvents);
        assert.ok(validation.every(event => event.project_id === project.id && event.request_id === validation[0].request_id));
        assert.ok(validation[0].request_id);
        if (await button(page, 'Ignore').isVisible()) await button(page, 'Ignore').click();
        await page.getByText('Pre-annotation', { exact: true }).click();
        await page.getByRole('combobox', { name: 'Pre-annotation engine' }).waitFor();
        await shot('06-validacao-e-pre-anotacao');
        assert.equal(mutations.filter(url => url.includes('/autolabel/') && url.endsWith('/run')).length, 0);
        for (const width of [1680, 1366, 1280, 1024, 768]) {
            await page.setViewportSize({ width, height: 820 });
            assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), 'Overflow at ' + width);
        }
        assert.deepEqual(errors, []);
        console.log('Ingest browser integration passed: partial mixed batch, archive, selective mapping, catalog review, validation and navigation.');
    } finally {
        await browser.close();
    }
})().catch(error => { console.error(error); process.exitCode = 1; });
