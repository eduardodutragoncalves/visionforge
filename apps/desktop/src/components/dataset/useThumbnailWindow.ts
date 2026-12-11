import { useCallback, useLayoutEffect, useRef, useState, type UIEvent } from 'react';

const GAP = 8;
const OVERSCAN = 2;

export function useThumbnailWindow({ enabled, scope, count, minWidth, cardHeight, horizontal = false }: {
    enabled: boolean;
    scope: string;
    count: number;
    minWidth: number;
    cardHeight: number;
    horizontal?: boolean;
}) {
    const ref = useRef<HTMLDivElement>(null);
    const [size, setSize] = useState({ width: 0, height: 460 });
    const [scrollOffset, setScrollOffset] = useState(0);

    useLayoutEffect(() => {
        const viewport = ref.current;
        if (!enabled || !viewport) return;
        const measure = () => {
            const { clientWidth, clientHeight } = viewport;
            setSize((previous) => previous.width === clientWidth && previous.height === clientHeight
                ? previous : { width: clientWidth, height: clientHeight });
        };
        measure();
        const observer = new ResizeObserver(measure);
        observer.observe(viewport);
        return () => observer.disconnect();
    }, [enabled]);

    useLayoutEffect(() => {
        const viewport = ref.current;
        if (!enabled || !viewport) return;
        viewport.scrollTop = 0;
        viewport.scrollLeft = 0;
        setScrollOffset(0);
    }, [enabled, scope, horizontal]);

    const columns = horizontal ? count || 1 : Math.max(1, Math.floor((size.width + GAP) / (minWidth + GAP)));
    const itemSize = horizontal ? minWidth : cardHeight;
    const stride = itemSize + GAP;
    const lines = horizontal ? count : Math.ceil(count / columns);
    const extent = Math.max(0, lines * stride - GAP);
    const viewportSize = horizontal ? size.width : size.height;
    const position = Math.min(scrollOffset, Math.max(0, extent - viewportSize));
    const firstLine = Math.max(0, Math.floor(position / stride) - OVERSCAN);
    const lastLine = Math.min(lines, Math.ceil((position + viewportSize) / stride) + OVERSCAN);
    const itemsPerLine = horizontal ? 1 : columns;

    const scrollToIndex = useCallback((index: number) => {
        const viewport = ref.current;
        if (!viewport) return;
        const start = Math.floor(index / itemsPerLine) * stride;
        const end = start + itemSize;
        const axis = horizontal ? 'scrollLeft' : 'scrollTop';
        const viewSize = horizontal ? viewport.clientWidth : viewport.clientHeight;
        if (start < viewport[axis]) viewport[axis] = start;
        else if (end > viewport[axis] + viewSize) viewport[axis] = end - viewSize;
        setScrollOffset(viewport[axis]);
    }, [horizontal, itemsPerLine, stride, itemSize]);

    return {
        ref, columns, extent, cardHeight, offset: firstLine * stride,
        start: firstLine * itemsPerLine,
        end: Math.min(count, lastLine * itemsPerLine),
        onScroll: (event: UIEvent<HTMLDivElement>) =>
            setScrollOffset(horizontal ? event.currentTarget.scrollLeft : event.currentTarget.scrollTop),
        scrollToIndex,
    };
}
