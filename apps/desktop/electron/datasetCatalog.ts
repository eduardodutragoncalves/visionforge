import { app, safeStorage } from 'electron';
import { randomUUID } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { isCatalogProvider, type CatalogProvider, type CatalogRequest, type CatalogResponse } from '../src/types/datasetCatalog';

const credentialDirectory = () => path.join(app.getPath('userData'), 'catalog-credentials');
const credentialPath = (provider: CatalogProvider) => path.join(credentialDirectory(), `${provider}.bin`);
const pendingTokenChecks = new Set<CatalogProvider>();

export function catalogTokenStatus() {
    return {
        kaggle: existsSync(credentialPath('kaggle')),
        ultralytics: existsSync(credentialPath('ultralytics')),
        roboflow: existsSync(credentialPath('roboflow')),
    };
}

export function requireEncryption() {
    if (!safeStorage.isEncryptionAvailable() ||
        (process.platform === 'linux' && safeStorage.getSelectedStorageBackend() === 'basic_text')) {
        throw new Error('The system credential store is unavailable. Unlock or enable it to use saved catalog tokens.');
    }
}

async function checkCatalogConnection(port: string, provider: CatalogProvider, token: string) {
    let response: Response;
    try {
        response = await fetch(`http://127.0.0.1:${port}/settings/dataset-catalogs/${provider}/test-connection`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            redirect: 'error',
            body: JSON.stringify({ api_key: token }),
            signal: AbortSignal.timeout(15_000),
        });
    } catch {
        throw new Error('The VisionForge engine did not respond to the connection test. Try again.');
    }
    const result = await response.json().catch(() => null) as { connected?: boolean; detail?: unknown } | null;
    if (!response.ok || result?.connected !== true) {
        throw new Error(typeof result?.detail === 'string' ? result.detail : 'Could not verify the connection. Try again.');
    }
}

export async function saveCatalogToken(port: string, provider: CatalogProvider, value: string | null) {
    if (!isCatalogProvider(provider)) throw new Error('Unsupported dataset catalog.');
    if (pendingTokenChecks.has(provider)) throw new Error('A connection test is already in progress for this catalog.');
    const destination = credentialPath(provider);
    if (value === null) {
        rmSync(destination, { force: true });
        return catalogTokenStatus();
    }
    const token = typeof value === 'string' ? value.trim() : '';
    if (!token || token.length > 4096 || /[^!-~]/.test(token)) {
        throw new Error('Enter a valid API token.');
    }
    requireEncryption();
    pendingTokenChecks.add(provider);
    try {
        await checkCatalogConnection(port, provider, token);
        const encrypted = safeStorage.encryptString(token);
        mkdirSync(credentialDirectory(), { recursive: true, mode: 0o700 });
        const temporary = `${destination}.${randomUUID()}.tmp`;
        try {
            writeFileSync(temporary, encrypted, { mode: 0o600, flag: 'wx' });
            renameSync(temporary, destination);
        } finally {
            rmSync(temporary, { force: true });
        }
        return catalogTokenStatus();
    } finally {
        pendingTokenChecks.delete(provider);
    }
}

function readCatalogToken(provider: CatalogProvider) {
    const source = credentialPath(provider);
    if (!existsSync(source)) return undefined;
    requireEncryption();
    try {
        return safeStorage.decryptString(readFileSync(source));
    } catch {
        throw new Error('Could not read the saved API token. Replace it in Settings → Dataset catalogs.');
    }
}

export async function requestDatasetCatalog(port: string, request: CatalogRequest): Promise<CatalogResponse> {
    if (!request || typeof request.projectId !== 'string' || !/^[a-zA-Z0-9_-]{1,150}$/.test(request.projectId) ||
        !isCatalogProvider(request.provider) || !['search', 'download'].includes(request.operation)) {
        throw new Error('Invalid dataset catalog request.');
    }
    const { projectId, provider, operation } = request;
    const resource = request.resource === 'models' ? 'model-catalog' : 'dataset/labeled-import';
    const input = request.resource === 'models'
        ? (operation === 'search' ? { query: request.query, cursor: request.cursor } : { reference: request.reference })
        : (operation === 'search'
            ? { query: request.query, classes: request.classes, page: request.page }
            : { owner: request.owner, slug: request.slug, version: request.version });
    const url = `http://127.0.0.1:${port}/projects/${projectId}/${resource}/${operation}`;
    const response = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        redirect: 'error',
        body: JSON.stringify({ ...input, provider, api_key: readCatalogToken(provider) }),
    });
    return { ok: response.ok, body: await response.json().catch(() => null) };
}
