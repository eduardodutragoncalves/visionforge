import { safeStorage } from 'electron';
import { requireEncryption } from './datasetCatalog';

export interface RunpodKeyStatus {
    configured: boolean;
    unlocked: boolean;
    hint: string | null;
    updated_at: string | null;
    account?: string;
}

async function engine(port: string, method: string, body?: unknown) {
    let response: Response;
    try {
        response = await fetch(`http://127.0.0.1:${port}/settings/runpod/key${method === 'UNLOCK' ? '/unlock' : ''}`, {
            method: method === 'UNLOCK' ? 'POST' : method,
            headers: body ? { 'Content-Type': 'application/json' } : undefined,
            redirect: 'error',
            body: body ? JSON.stringify(body) : undefined,
            signal: AbortSignal.timeout(45_000),
        });
    } catch {
        throw new Error('The VisionForge engine did not respond. Try again.');
    }
    const result = await response.json().catch(() => null);
    if (!response.ok) {
        throw new Error(typeof result?.detail === 'string' ? result.detail : 'Could not update the Runpod API key.');
    }
    return result;
}

function publicStatus(status: RunpodKeyStatus & { ciphertext?: string | null }): RunpodKeyStatus {
    const { configured, unlocked, hint, updated_at, account } = status;
    return { configured, unlocked, hint, updated_at, account };
}

/** Save a new key (the engine checks it with Runpod first), or remove the saved one with `null`. */
export async function saveRunpodKey(port: string, value: string | null): Promise<RunpodKeyStatus> {
    if (value === null) return publicStatus(await engine(port, 'DELETE'));
    const key = typeof value === 'string' ? value.trim() : '';
    if (!key || key.length > 4096 || /[^!-~]/.test(key)) throw new Error('Enter a valid Runpod API key.');
    requireEncryption();
    // The database keeps only this ciphertext; it can be decrypted on this computer by this app alone.
    const ciphertext = safeStorage.encryptString(key).toString('base64');
    return publicStatus(await engine(port, 'PUT', { api_key: key, ciphertext }));
}

/** Hand the saved key to the engine, which keeps it in memory only. Called whenever the engine (re)starts. */
export async function unlockRunpodKey(port: string): Promise<RunpodKeyStatus> {
    const status = await engine(port, 'GET') as RunpodKeyStatus & { ciphertext: string | null };
    if (!status.configured || status.unlocked || !status.ciphertext) return publicStatus(status);
    requireEncryption();
    let key: string;
    try {
        key = safeStorage.decryptString(Buffer.from(status.ciphertext, 'base64'));
    } catch {
        throw new Error('Could not read the saved Runpod API key on this computer. Save a new key in Settings.');
    }
    return publicStatus(await engine(port, 'UNLOCK', { api_key: key }));
}
