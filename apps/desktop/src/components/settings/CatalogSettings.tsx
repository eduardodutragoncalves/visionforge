import { useEffect, useState } from 'react';
import { KeyRound } from 'lucide-react';
import { DATASET_CATALOGS, type CatalogProvider, type CatalogTokenStatus } from '../../types/datasetCatalog';
import { Button } from '../ui/Button';
import { Card } from '../ui/Card';
import { Input } from '../ui/Input';

const providers = Object.keys(DATASET_CATALOGS) as CatalogProvider[];

export function CatalogSettings() {
    const [status, setStatus] = useState<CatalogTokenStatus | null>(null);
    const [tokens, setTokens] = useState<Record<CatalogProvider, string>>({ kaggle: '', ultralytics: '', roboflow: '' });
    const [pending, setPending] = useState<CatalogProvider | null>(null);
    const [error, setError] = useState('');
    const desktop = window.ipcRenderer;
    const canConfigure = Boolean(desktop?.catalogTokenStatus);

    useEffect(() => {
        if (!desktop?.catalogTokenStatus) return;
        desktop.catalogTokenStatus().then(setStatus).catch(() => setError('Could not load saved catalog tokens.'));
    }, [desktop]);

    const update = async (provider: CatalogProvider, token: string | null) => {
        if (!desktop || pending) return;
        setPending(provider);
        setError('');
        try {
            setStatus(await desktop.saveCatalogToken(provider, token));
            setTokens((current) => ({ ...current, [provider]: '' }));
        } catch (error) {
            const message = error instanceof Error
                ? error.message.replace(/^Error invoking remote method '[^']+': (?:Error: )?/, '')
                : '';
            setError(message || 'Could not update the catalog token.');
        } finally {
            setPending(null);
        }
    };

    return (
        <Card className="space-y-4">
            <div>
                <div className="flex items-center gap-2">
                    <KeyRound size={16} className="text-accent-primary" />
                    <h2 className="text-lg font-semibold">Dataset catalogs</h2>
                </div>
                <p className="mt-1 text-sm text-secondary">
                    Saved tokens are encrypted on this computer and used for every project.
                </p>
            </div>
            {!canConfigure && <p className="text-sm text-secondary">Open the desktop app to manage catalog tokens.</p>}
            {error && <p role="alert" className="text-sm text-error">{error}</p>}
            {status && (
                <div className="grid gap-3 md:grid-cols-2">
                    {providers.map((provider) => {
                        const { label } = DATASET_CATALOGS[provider];
                        const saved = status[provider];
                        return (
                            <form
                                key={provider}
                                className="space-y-3 rounded-xl border border-graphite-700/70 bg-graphite-900 p-3"
                                onSubmit={(event) => {
                                    event.preventDefault();
                                    if (tokens[provider].trim()) void update(provider, tokens[provider]);
                                }}
                            >
                                <div className="flex flex-wrap items-center justify-between gap-2">
                                    <h3 className="text-sm font-semibold">{label}</h3>
                                    <span role="status" className="text-xs text-secondary">
                                        {saved ? 'Token saved' : 'No token saved'}
                                    </span>
                                </div>
                                <Input
                                    aria-label={`${label} API token`}
                                    type="password"
                                    placeholder={saved ? 'Enter a new API token' : 'Enter API token'}
                                    maxLength={4096}
                                    autoComplete="off"
                                    spellCheck={false}
                                    value={tokens[provider]}
                                    disabled={pending !== null}
                                    onChange={(event) => {
                                        const token = event.target.value;
                                        setTokens((current) => ({ ...current, [provider]: token }));
                                    }}
                                />
                                <div className="flex flex-wrap gap-2">
                                    <Button size="sm" type="submit" aria-label={`Save ${label} token`} disabled={pending !== null || !tokens[provider].trim()}>
                                        {saved ? 'Replace token' : 'Save token'}
                                    </Button>
                                    {saved && (
                                        <Button size="sm" variant="secondary" type="button" aria-label={`Remove ${label} token`} disabled={pending !== null} onClick={() => void update(provider, null)}>
                                            Remove token
                                        </Button>
                                    )}
                                </div>
                            </form>
                        );
                    })}
                </div>
            )}
        </Card>
    );
}
