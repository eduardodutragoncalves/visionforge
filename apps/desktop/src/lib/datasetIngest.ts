export function ingestFileName(path: string) {
    const parts = path.split(/[\\/]/).filter(Boolean);
    return parts[parts.length - 1] || path;
}

export const isLabeledArchive = (path: string) => /\.(zip|ndjson)$/i.test(path);
