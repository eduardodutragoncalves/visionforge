const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require(process.env.VISIONFORGE_PLAYWRIGHT_MODULE || 'playwright');

const appUrl = process.env.VISIONFORGE_TRAINING_URL;
const engineUrl = process.env.VISIONFORGE_TRAINING_ENGINE;
const fixturePath = process.env.VISIONFORGE_TRAINING_FIXTURE;
const output = process.env.VISIONFORGE_TRAINING_EVIDENCE;
if (!appUrl || !engineUrl || !fixturePath || !output) {
    throw new Error('Provide a disposable Engine, app, fixture JSON and evidence directory using VISIONFORGE_TRAINING_*.');
}
const { project_id: projectId, version_id: versionId } = JSON.parse(fs.readFileSync(fixturePath, 'utf8'));
const project = `/projects/${projectId}`;
const setup = appUrl + '/#' + project + '/train/setup';

async function api(endpoint, method = 'GET', data) {
    const response = await fetch(engineUrl + endpoint, {
        method,
        headers: { 'Content-Type': 'application/json' },
        body: data && JSON.stringify(data)
    });
    assert(response.ok, `${method} ${endpoint}: ${response.status} ${response.statusText}`);
    return response.json();
}

async function main() {
    fs.mkdirSync(output, { recursive: true });
    const browser = await chromium.launch({
        executablePath: process.env.VISIONFORGE_CHROMIUM_BIN,
        args: ['--no-sandbox']
    });
    try {
        const page = await browser.newPage({ viewport: { width: 1580, height: 1000 }, reducedMotion: 'reduce' });
        const errors = [];
        page.on('pageerror', error => errors.push(error.message));
        const button = name => page.getByRole('button', { name, exact: true });
        const text = name => page.getByText(name, { exact: true });
        const shot = name => page.screenshot({ path: path.join(output, name + '.png') });
        const status = name => page.getByRole('status').getByText(name, { exact: true });

        let loseResponse = true;
        let acceptedId;
        let submission;
        let loseConnection = false;
        await page.route(engineUrl + '/**', async route => {
            const url = new URL(route.request().url());
            if (url.pathname.endsWith('/monitor') && loseConnection) return route.abort();
            if (url.pathname === project + '/runs' && route.request().method() === 'POST' && loseResponse) {
                loseResponse = false;
                submission = route.request().postDataJSON();
                const result = await route.fetch();
                assert.equal(result.status(), 200, await result.text());
                acceptedId = (await result.json()).run_id;
                return route.abort();
            }
            await route.continue();
        });

        await page.goto(setup);
        await page.getByRole('heading', { name: 'Training setup' }).waitFor();
        await text('Compatible').waitFor();
        await page.getByLabel('Training dataset', { exact: true }).selectOption(versionId);
        await text('Compatible').waitFor();
        await shot('01-guided-dataset');

        await page.getByLabel('Train (%)', { exact: true }).fill('0');
        assert(await button('Continue').isDisabled());
        await page.getByLabel('Train (%)', { exact: true }).fill('80');
        await button('Continue').click();
        await page.getByLabel('Base model', { exact: true }).selectOption('yolov8n-cls.pt');
        await page.getByLabel('Epochs', { exact: true }).fill('2');
        await page.getByLabel('Image size (px)', { exact: true }).fill('64');
        await button('Continue').click();
        await page.getByLabel('Training device', { exact: true }).selectOption('cpu');
        await shot('02-guided-compute');
        await button('Workspace').click();
        assert.equal(await page.getByLabel('Epochs', { exact: true }).inputValue(), '2');
        assert.equal(await page.getByLabel('Training dataset', { exact: true }).inputValue(), versionId);
        await shot('03-workspace');
        await button('Review & queue').click();
        await page.getByRole('dialog').waitFor();
        await shot('04-review');
        await button('Queue training').click();
        await button('Check submission').waitFor();
        await button('Check submission').click();
        await page.getByRole('link', { name: 'Follow run' }).click();
        assert.equal(submission.config.device, 'cpu');
        assert.equal(submission.config.dataset_version_id, versionId);
        assert.equal(submission.config.epochs, 2);
        assert.equal(submission.config.img_size, 64);

        await page.waitForURL(url => url.hash.endsWith('/' + acceptedId));
        await status('Completed').waitFor({ timeout: 90000 });
        const result = await api(project + '/runs/' + acceptedId + '/monitor');
        assert.equal(result.run.status, 'completed');
        assert.equal(result.run.config.dataset_version_id, versionId);
        assert(result.metrics.some(metric => metric.epoch === 2));
        assert(result.checkpoints.includes('best.pt'));
        assert.equal((await api(project + '/runs')).filter(run => run.config?.base_model === 'yolov8n-cls.pt').length, 1);
        await page.reload();
        await status('Completed').waitFor();
        await text('Epoch 2 of 2 · 100%').waitFor();
        await page.getByRole('link', { name: 'View models' }).waitFor();
        await shot('05-completed-reopened');
        await page.getByRole('link', { name: 'Training setup' }).click();
        assert.equal(await button('Workspace').getAttribute('aria-pressed'), 'true');
        assert.equal(await page.getByLabel('Epochs', { exact: true }).inputValue(), '2');

        const active = await api(project + '/runs', 'POST', { config: { framework: 'dummy', epochs: 45, device: 'cpu' } });
        const queued = await api(project + '/runs', 'POST', { config: { framework: 'dummy', epochs: 1, device: 'cpu' } });
        await page.goto(appUrl + '/#' + project + '/train/live/' + queued.run_id);
        await status('Queued').waitFor();
        await shot('06-queued');
        await button('Cancel queued run').click();
        await button('Cancel run').click();
        await status('Cancelled').waitFor();
        assert.equal((await api(project + '/runs/' + queued.run_id)).stop_reason, 'cancelled_queued');

        await page.goto(appUrl + '/#' + project + '/train/live/' + active.run_id);
        await status('Training').waitFor();
        await page.getByRole('progressbar', { name: 'Epoch progress' }).waitFor();
        await shot('07-training');
        loseConnection = true;
        await page.getByText(/Connection interrupted. Last confirmed update/).waitFor();
        await page.getByRole('progressbar', { name: 'Epoch progress' }).waitFor();
        assert(await button('Stop training').isDisabled());
        await shot('08-stale');
        loseConnection = false;
        await button('Retry').click();
        await button('Stop training').click();
        await button('Request stop').click();
        await status('Stopped').waitFor();
        assert.equal((await api(project + '/runs/' + active.run_id)).stop_reason, 'requested');
        await shot('09-stopped');

        for (const width of [1366, 1280, 860]) {
            await page.setViewportSize({ width, height: 900 });
            await page.getByRole('heading', { name: 'Training monitor' }).waitFor();
            assert(await page.locator('.training-page').evaluate(node => node.scrollWidth <= node.clientWidth + 1), `Monitor overflow at ${width}px`);
            await page.getByRole('link', { name: 'Training setup' }).click();
            await page.getByRole('heading', { name: 'Training setup' }).waitFor();
            assert(await page.locator('.training-page').evaluate(node => node.scrollWidth <= node.clientWidth + 1), `Setup overflow at ${width}px`);
            await page.goto(appUrl + '/#' + project + '/train/live/' + active.run_id);
        }
        assert.deepEqual(errors, []);
        console.log('Training verified: real versioned CPU run, idempotent retry, saved metrics, queue cancellation, stale view, worker stop and responsive layout.');
    } finally {
        await browser.close();
    }
}

main().catch(error => {
    console.error(error);
    process.exitCode = 1;
});
