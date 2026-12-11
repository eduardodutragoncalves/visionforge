// Real rendering and writes against a disposable loopback Engine. Never routes a write to the user's workspace.
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const { chromium } = require(process.env.VISIONFORGE_PLAYWRIGHT_MODULE || 'playwright');
const appUrl = process.env.VISIONFORGE_LABELING_URL || 'http://127.0.0.1:5173';
const engine = process.env.VISIONFORGE_LABELING_TEST_ENGINE;
const fixtures = process.env.VISIONFORGE_LABELING_FIXTURES;
const evidence = process.env.VISIONFORGE_LABELING_EVIDENCE;
const local = 'http://127.0.0.1:8000';
const button = (target, name) => target.getByRole('button', { name, exact: true });

async function api(route, method = 'GET', body) {
    const response = await fetch(engine + route, {
        method,
        ...(body !== undefined ? { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : {}),
    });
    const payload = await response.json();
    assert.ok(response.ok, method + ' ' + route + ': ' + JSON.stringify(payload));
    return payload;
}

async function fixtureProject(task) {
    const project = await api('/projects', 'POST', { name: 'Labeling QA ' + task, analysis_type: task });
    const dataset = '/projects/' + project.id + '/dataset';
    await api(dataset + '/classes', 'PUT', { classes: [{ id: 0, name: 'goalkeeper' }, { id: 1, name: 'player' }] });
    await api(dataset + '/ingest/files', 'POST', {
        paths: Array.from({ length: task === 'detection' ? 3 : 8 }, (_, i) => path.join(fixtures, 'imagem revisão ' + (i + 1) + '.jpg')),
    });
    const { images } = await api(dataset);
    return { id: project.id, dataset, images };
}

async function confirmCount(page, count) {
    await page.waitForFunction(value => document.querySelector('.labeling-overview progress')?.value === value, count);
}

async function noOverflow(page) {
    assert.ok(await page.evaluate(() => {
        const content = document.querySelector('.page-content');
        return document.documentElement.scrollWidth <= innerWidth + 1 && content.scrollWidth <= content.clientWidth + 1;
    }), 'Horizontal page overflow at ' + JSON.stringify(page.viewportSize()));
}

(async () => {
    assert.ok(/^http:\/\/127\.0\.0\.1:(?!8000$)\d+$/.test(engine) && fixtures && evidence,
        'Use a disposable loopback Engine and provide fixture and evidence directories.');
    assert.deepEqual(await api('/projects'), [], 'Test Engine must start with an empty workspace.');
    await fs.mkdir(evidence, { recursive: true });
    const detection = await fixtureProject('detection');
    const classification = await fixtureProject('classification');
    const browser = await chromium.launch({ executablePath: process.env.VISIONFORGE_CHROMIUM, args: ['--no-sandbox'] });
    try {
        const page = await browser.newPage({ viewport: { width: 1680, height: 1000 }, reducedMotion: 'reduce' });
        const errors = [];
        const writes = [];
        let holdClass = false;
        let failClass = false;
        let release;
        let networkPaused = false;
        page.on('pageerror', error => errors.push(String(error)));
        await page.route(local + '/**', async route => {
            const request = route.request();
            const url = new URL(request.url());
            if (!['GET', 'HEAD', 'OPTIONS'].includes(request.method())) writes.push(url.pathname);
            if (url.pathname === classification.dataset + '/images/' + classification.images[0].id + '/labels') {
                if (holdClass) {
                    holdClass = false;
                    await new Promise(resolve => { release = resolve; });
                }
                if (failClass) {
                    failClass = false;
                    return route.fulfill({ status: 400, json: { detail: 'Rejected assignment fixture' } });
                }
                if (networkPaused) return route.abort();
            }
            return route.fulfill({ response: await route.fetch({ url: engine + url.pathname + url.search }) });
        });
        const shot = name => page.screenshot({ path: path.join(evidence, name + '.png') });
        await page.goto(appUrl + '/#/projects');
        await page.getByRole('link', { name: 'Label Labeling QA detection', exact: true }).click();
        const editor = page.getByRole('region', { name: 'Detection image editor' });
        await editor.waitFor();
        await confirmCount(page, 0);
        await button(page, 'Skip (S)').click();
        assert.equal(writes.filter(name => name.endsWith('/review')).length, 0);
        await editor.locator('.labeling-editor-file strong').getByText('imagem revisão 2.jpg', { exact: true }).waitFor();

        const pic = editor.locator('.labeling-image-frame img');
        await page.waitForFunction(() => document.querySelector('.labeling-image-frame img')?.naturalWidth > 0);
        const frame = await pic.boundingBox();
        await page.mouse.move(frame.x + frame.width * .18, frame.y + frame.height * .22);
        await page.mouse.down();
        await page.mouse.move(frame.x + frame.width * .48, frame.y + frame.height * .64, { steps: 6 });
        await page.mouse.up();
        const review = page.getByRole('list', { name: 'Review boxes', exact: true });
        await button(review, 'goalkeeper').click();
        await editor.locator('[data-box-highlight=true]').waitFor();
        await confirmCount(page, 0);
        await button(editor, 'Zoom in').click();
        assert.ok((await pic.boundingBox()).width > frame.width);
        await button(editor, 'Fit').click();
        await button(page, 'Image queue').click();
        await editor.locator('.labeling-editor-file strong').getByText('imagem revisão 2.jpg', { exact: true }).waitFor();
        await editor.locator('[data-box-highlight=true]').waitFor();
        await button(page, 'Focused review').click();
        await shot('01-deteccao-editor');
        await button(page, 'Save & next (S)').click();
        await confirmCount(page, 1);
        assert.ok((await api(detection.dataset)).images[1].detection_done);
        await button(page, 'Labeled (1)').click();
        await editor.locator('.labeling-editor-file strong').getByText('imagem revisão 2.jpg', { exact: true }).waitFor();
        await shot('02-deteccao-rotulada');
        await button(page, 'Remove box 1').click();
        await confirmCount(page, 0);
        await button(page, 'Clear filters').click();
        await button(page, 'With suggestions').click();
        await page.getByText('No images match this view').waitFor();
        await button(page, 'Clear filters').click();

        await page.goto(appUrl + '/#/projects');
        await page.getByRole('link', { name: 'Label Labeling QA classification', exact: true }).click();
        const queue = page.getByRole('region', { name: 'Classification image queue' });
        const tools = page.getByRole('region', { name: 'Assign class' });
        const first = button(queue, 'Select imagem revisão 1.jpg');
        await first.click();
        holdClass = true;
        await tools.getByRole('button', { name: /^goalkeeper/ }).click();
        await page.getByText('Saving changes…', { exact: true }).waitFor();
        await confirmCount(page, 0);
        await first.getByText('Saving label', { exact: true }).waitFor();
        assert.equal((await api(classification.dataset)).images[0].labels.length, 0);
        await shot('03-classificacao-gravando');
        assert.ok(release);
        release();
        await confirmCount(page, 1);
        await button(page, 'Labeled (1)').click();
        await first.getByText('Labeled', { exact: true }).waitFor();
        await button(tools, 'Undo last assignment').click();
        await confirmCount(page, 0);
        await button(page, 'Unlabeled (8)').click();

        await first.click();
        failClass = true;
        await tools.getByRole('button', { name: /^player/ }).click();
        await page.getByText(/rejected by the engine/).waitFor();
        assert.equal((await api(classification.dataset)).images[0].labels.length, 0);
        await confirmCount(page, 0);
        await first.getByText('Unlabeled', { exact: true }).waitFor();
        await shot('04-classificacao-gravacao-rejeitada');

        await first.click();
        networkPaused = true;
        await tools.getByRole('button', { name: /^goalkeeper/ }).click();
        await page.getByText('Changes pending', { exact: true }).waitFor();
        await confirmCount(page, 0);
        networkPaused = false;
        await button(page, 'Retry').click();
        await confirmCount(page, 1);
        await button(page, 'Select all results').click();
        await queue.getByText('7 results · 7 selected', { exact: true }).waitFor();
        await shot('05-classificacao-selecao');
        for (const width of [1680, 1366, 1280, 1024, 768]) {
            await page.setViewportSize({ width, height: 820 });
            await noOverflow(page);
        }
        await button(page, 'Shortcuts').click();
        await page.getByRole('dialog', { name: 'Keyboard shortcuts' }).waitFor();
        await page.keyboard.press('Escape');
        assert.ok(await button(page, 'Shortcuts').evaluate(el => document.activeElement === el || !document.querySelector('dialog[open]')));
        assert.deepEqual(errors, []);
        console.log('Labeling integration passed: no-label rule, draw/save, foreground selection, layout, zoom, pending, rejection, retry, and undo.');
    } finally {
        await browser.close();
    }
})().catch(error => { console.error(error); process.exitCode = 1; });
