import { useLayoutEffect, useRef, type KeyboardEvent } from 'react';

type Thumbnail = { id: string };

function nextThumbnailIndex(key: string, index: number, total: number, grid: HTMLElement, columns?: number) {
    if (key === 'ArrowLeft') return Math.max(0, index - 1);
    if (key === 'ArrowRight') return Math.min(total - 1, index + 1);

    const down = key === 'ArrowDown';
    if (columns) {
        const lastRowStart = Math.floor((total - 1) / columns) * columns;
        if (down) return index < lastRowStart ? Math.min(total - 1, index + columns) : index;
        return index >= columns ? index - columns : index;
    }

    const cards = Array.from(grid.querySelectorAll<HTMLElement>('[data-thumbnail-id]'));
    const current = cards[index];
    if (!current) return index;
    const candidates = cards.map((card, position) => ({ card, position }))
        .filter(({ card }) => down ? card.offsetTop > current.offsetTop : card.offsetTop < current.offsetTop);
    if (candidates.length) {
        const row = down ? candidates[0].card.offsetTop : candidates[candidates.length - 1].card.offsetTop;
        const center = current.offsetLeft + current.offsetWidth / 2;
        const nearest = candidates.filter(({ card }) => card.offsetTop === row).sort((a, b) =>
            Math.abs(a.card.offsetLeft + a.card.offsetWidth / 2 - center) -
            Math.abs(b.card.offsetLeft + b.card.offsetWidth / 2 - center)
        )[0];
        return nearest.position;
    }

    if (down && cards.length < total) {
        const visibleColumns = getComputedStyle(grid).gridTemplateColumns.trim().split(/\s+/).length;
        return Math.min(total - 1, index + visibleColumns);
    }
    return index;
}

export function useThumbnailRange({
    scope, images, selected, onSelect, onMove, disabled, columns,
}: {
    scope: string;
    images: Thumbnail[];
    selected: ReadonlySet<string>;
    onSelect: (ids: Set<string>) => void;
    onMove: (id: string, index: number) => void;
    disabled: boolean;
    columns?: number;
}) {
    const range = useRef<{ anchor: string; cursor: string; base: ReadonlySet<string> } | null>(null);
    const focus = useRef<{ grid: HTMLDivElement; id: string } | null>(null);

    const reset = () => { range.current = null; focus.current = null; };
    useLayoutEffect(() => {
        range.current = null;
        focus.current = null;
    }, [scope]);
    useLayoutEffect(() => {
        if (selected.size === 0) range.current = null;
        if (!focus.current) return;
        const { grid, id } = focus.current;
        const card = grid.querySelector<HTMLElement>(`[data-thumbnail-id="${CSS.escape(id)}"]`);
        if (!card) return;
        focus.current = null;
        const button = card.querySelector<HTMLElement>('[data-thumbnail-focus]') ?? card;
        button.focus({ preventScroll: true });
        if (!columns) card.scrollIntoView({ block: 'nearest', inline: 'nearest' });
    });

    const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
        if (disabled || !event.shiftKey || event.altKey || event.ctrlKey || event.metaKey || event.defaultPrevented) return;
        if (!['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(event.key)) return;
        const grid = event.currentTarget;
        const clickedCard = (event.target as HTMLElement).closest<HTMLElement>('[data-thumbnail-id]');
        const firstMounted = grid.querySelector<HTMLElement>('[data-thumbnail-id]')?.dataset.thumbnailId;
        const current = clickedCard?.dataset.thumbnailId ?? range.current?.cursor ??
            images.find((image) => selected.has(image.id))?.id ?? firstMounted;
        const index = images.findIndex((image) => image.id === current);
        if (!current || index < 0) return;
        event.preventDefault();
        const targetIndex = nextThumbnailIndex(event.key, index, images.length, grid, columns);
        if (targetIndex === index) return;
        const target = images[targetIndex].id;

        if (!range.current || range.current.cursor !== current || selected.size === 0) {
            range.current = { anchor: current, cursor: current, base: new Set(selected) };
        }
        const anchor = images.findIndex((image) => image.id === range.current?.anchor);
        const first = anchor < 0 ? index : anchor;
        const firstIndex = Math.min(first, targetIndex);
        const lastIndex = Math.max(first, targetIndex);
        const next = new Set(range.current.base);
        for (const image of images.slice(firstIndex, lastIndex + 1)) next.add(image.id);
        range.current.cursor = target;
        focus.current = { grid, id: target };
        onSelect(next);
        onMove(target, targetIndex);
    };

    return { reset, onKeyDown };
}
