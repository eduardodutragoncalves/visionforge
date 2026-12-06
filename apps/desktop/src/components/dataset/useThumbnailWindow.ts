import { useCallback, useLayoutEffect, useRef, useState, type UIEvent } from 'react';

const GAP = 8;
const OVERSCAN = 2;

export function useThumbnailWindow({ enabled, scope, count, minWidth, cardHeight }: {
    enabled: boolean;
    scope: string;
    count: number;
    minWidth: number;
    cardHeight: number;
}) {
    const ref = useRef<HTMLDivElement>(null);
    const [size, setSize] = useState({ width: 0, height: 460 });
    const [scrollTop, setScrollTop] = useState(0);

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
        if (!enabled || !ref.current) return;
        ref.current.scrollTop = 0;
        setScrollTop(0);
    }, [enabled, scope]);

    const columns = Math.max(1, Math.floor((size.width + GAP) / (minWidth + GAP)));
    const stride = cardHeight + GAP;
    const rows = Math.ceil(count / columns);
    const height = Math.max(0, rows * stride - GAP);
    const top = Math.min(scrollTop, Math.max(0, height - size.height));
    const firstRow = Math.max(0, Math.floor(top / stride) - OVERSCAN);
    const lastRow = Math.min(rows, Math.ceil((top + size.height) / stride) + OVERSCAN);

    const scrollToIndex = useCallback((index: number) => {
        const viewport = ref.current;
        if (!viewport) return;
        const rowTop = Math.floor(index / columns) * stride;
        const rowBottom = rowTop + cardHeight;
        if (rowTop < viewport.scrollTop) viewport.scrollTop = rowTop;
        else if (rowBottom > viewport.scrollTop + viewport.clientHeight) viewport.scrollTop = rowBottom - viewport.clientHeight;
        setScrollTop(viewport.scrollTop);
    }, [columns, stride, cardHeight]);

    return {
        ref, columns, height, cardHeight, offset: firstRow * stride,
        start: firstRow * columns,
        end: Math.min(count, lastRow * columns),
        onScroll: (event: UIEvent<HTMLDivElement>) => setScrollTop(event.currentTarget.scrollTop),
        scrollToIndex,
    };
}
