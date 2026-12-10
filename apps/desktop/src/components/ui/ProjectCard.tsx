import React from 'react';
import clsx from 'clsx';
import { motion, useMotionValue, useReducedMotion, useSpring, useTransform } from 'framer-motion';
import { ArrowUpRight, Trash2 } from 'lucide-react';
import classificationCover from '../../assets/project-covers/classification.svg';
import detectionCover from '../../assets/project-covers/detection.svg';

export type ProjectCardType = 'classification' | 'detection';

/** Illustration used until a project has images of its own. */
export const DEFAULT_PROJECT_COVERS: Record<ProjectCardType, string> = {
    classification: classificationCover,
    detection: detectionCover,
};

/** Drifting lines drawn over the cover while the card is hovered. */
const GenerativeArtCanvas = ({ active }: { active: boolean }) => {
    const canvasRef = React.useRef<HTMLCanvasElement>(null);

    React.useEffect(() => {
        const canvas = canvasRef.current;
        const context = canvas?.getContext('2d');
        if (!canvas || !context) return;
        canvas.width = 400;
        canvas.height = 400;
        context.clearRect(0, 0, canvas.width, canvas.height);
        // Nothing is animated (and no frame is requested) unless the card is hovered.
        if (!active) return;

        const lines = Array.from({ length: 30 }, () => ({
            x: Math.random() * canvas.width,
            y: Math.random() * canvas.height,
            speed: Math.random() * 0.5 + 0.1,
            angle: Math.random() * Math.PI * 2,
            length: Math.random() * 20 + 5,
        }));
        let frame = 0;
        const animate = () => {
            context.clearRect(0, 0, canvas.width, canvas.height);
            for (const line of lines) {
                line.x += Math.cos(line.angle) * line.speed;
                line.y += Math.sin(line.angle) * line.speed;
                if (line.x < 0 || line.x > canvas.width || line.y < 0 || line.y > canvas.height) {
                    line.x = Math.random() * canvas.width;
                    line.y = Math.random() * canvas.height;
                }
                context.beginPath();
                context.moveTo(line.x, line.y);
                context.lineTo(line.x - Math.cos(line.angle) * line.length, line.y - Math.sin(line.angle) * line.length);
                context.strokeStyle = `rgba(47, 184, 255, ${Math.random() * 0.3 + 0.15})`;
                context.lineWidth = 1;
                context.stroke();
            }
            frame = requestAnimationFrame(animate);
        };
        animate();
        return () => cancelAnimationFrame(frame);
    }, [active]);

    return (
        <canvas
            ref={canvasRef}
            aria-hidden="true"
            className="pointer-events-none absolute inset-0 h-full w-full opacity-0 transition-opacity duration-500 group-hover:opacity-100"
        />
    );
};

export interface ProjectCardProps {
    title: string;
    subtitle?: string;
    description?: string;
    type: ProjectCardType;
    /** A dataset image of the project; the type's default cover is used when absent or broken. */
    image?: string | null;
    stats?: { label: string; value: React.ReactNode }[];
    footnote?: string;
    /** Position in the grid, used to stagger the entrance. */
    index?: number;
    onOpen: () => void;
    onDelete?: () => void;
    deleteDisabled?: boolean;
}

/** Project card with a cover image, 3D tilt and generative lines on hover. */
export const ProjectCard = ({
    title, subtitle, description, type, image, stats = [], footnote, index = 0, onOpen, onDelete, deleteDisabled,
}: ProjectCardProps) => {
    const reducedMotion = useReducedMotion();
    const [hovered, setHovered] = React.useState(false);
    const [broken, setBroken] = React.useState<string | null>(null);
    const x = useMotionValue(0);
    const y = useMotionValue(0);
    const rotateX = useTransform(useSpring(y), [-0.5, 0.5], ['8deg', '-8deg']);
    const rotateY = useTransform(useSpring(x), [-0.5, 0.5], ['-8deg', '8deg']);

    const isDetection = type === 'detection';
    const fallback = DEFAULT_PROJECT_COVERS[type];
    const usesOwnImage = Boolean(image) && broken !== image;
    const cover = usesOwnImage ? image! : fallback;

    const handleMouseMove = (event: React.MouseEvent<HTMLDivElement>) => {
        // Also covers a pointer that was already over the card when it mounted.
        setHovered(true);
        if (reducedMotion) return;
        const rect = event.currentTarget.getBoundingClientRect();
        x.set((event.clientX - rect.left) / rect.width - 0.5);
        y.set((event.clientY - rect.top) / rect.height - 0.5);
    };
    const resetTilt = () => {
        x.set(0);
        y.set(0);
    };

    return (
        <motion.div
            initial={reducedMotion ? false : { y: 40, opacity: 0 }}
            animate={{ y: 0, opacity: 1 }}
            transition={{ type: 'spring', bounce: 0.3, duration: 0.7, delay: Math.min(index, 8) * 0.06 }}
            onMouseMove={handleMouseMove}
            onMouseLeave={() => { resetTilt(); setHovered(false); }}
            onMouseEnter={() => setHovered(true)}
            onFocusCapture={() => setHovered(true)}
            onBlurCapture={() => setHovered(false)}
            style={reducedMotion ? undefined : { rotateX, rotateY, transformStyle: 'preserve-3d' }}
            className="group relative h-80 w-full rounded-xl border border-graphite-700/70 bg-graphite-900 transition-colors hover:border-accent-primary/60 focus-within:border-accent-primary/60"
        >
            <div
                style={reducedMotion ? undefined : { transform: 'translateZ(40px)', transformStyle: 'preserve-3d' }}
                className="absolute inset-3 flex flex-col justify-end overflow-hidden rounded-lg p-4"
            >
                <img
                    src={cover}
                    alt=""
                    loading="lazy"
                    draggable={false}
                    onError={() => { if (usesOwnImage) setBroken(image!); }}
                    className="absolute inset-0 h-full w-full object-cover object-center transition-transform duration-500 group-hover:scale-110"
                />
                <GenerativeArtCanvas active={hovered && !reducedMotion} />
                <div className="absolute inset-0 bg-gradient-to-t from-graphite-950 via-graphite-950/70 to-graphite-950/10" />

                {/* The whole cover opens the project; the real controls sit above it. */}
                <button
                    type="button"
                    onClick={onOpen}
                    aria-label={`Open project ${title}`}
                    className="plain-button absolute inset-0 z-10 rounded-lg focus:outline-none focus-visible:ring-2 focus-visible:ring-accent-primary"
                />

                <span
                    className={clsx(
                        'absolute left-3 top-3 z-20 rounded-full border px-2.5 py-1 text-[10px] font-semibold uppercase tracking-[0.18em] backdrop-blur-sm',
                        isDetection
                            ? 'border-accent-warning/60 bg-graphite-950/70 text-accent-warning'
                            : 'border-accent-primary/60 bg-graphite-950/70 text-accent-primary'
                    )}
                >
                    {isDetection ? 'Object detection' : 'Classification'}
                </span>

                <div className="absolute right-3 top-3 z-20 flex items-center gap-1.5">
                    {onDelete && (
                        <button
                            type="button"
                            onClick={onDelete}
                            disabled={deleteDisabled}
                            aria-label={`Delete project ${title}`}
                            title="Delete project"
                            className="plain-button rounded-full border border-graphite-700/70 bg-graphite-950/70 p-1.5 text-secondary opacity-0 backdrop-blur-sm transition hover:border-accent-error/70 hover:text-accent-error focus:opacity-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-accent-error group-hover:opacity-100"
                        >
                            <Trash2 size={14} aria-hidden="true" />
                        </button>
                    )}
                    <span aria-hidden="true" className="pointer-events-none text-bone opacity-0 transition-opacity duration-300 group-hover:opacity-100">
                        <ArrowUpRight size={20} />
                    </span>
                </div>

                <div className="pointer-events-none relative z-20">
                    <h3 className="truncate text-xl font-bold text-bone" title={title}>{title}</h3>
                    {subtitle && <div className="truncate font-mono text-[11px] text-haze">{subtitle}</div>}
                    {stats.length > 0 && (
                        <dl className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs">
                            {stats.map((stat) => (
                                <div key={stat.label} className="flex items-baseline gap-1.5">
                                    <dd className="font-semibold tabular-nums text-bone">{stat.value}</dd>
                                    <dt className="uppercase tracking-[0.16em] text-haze">{stat.label}</dt>
                                </div>
                            ))}
                        </dl>
                    )}
                    {/* Revealed on hover/focus, like the caption of the original gallery card. */}
                    <motion.div
                        initial={false}
                        animate={{ height: hovered ? 'auto' : 0, opacity: hovered ? 1 : 0, y: hovered ? 0 : 12 }}
                        transition={reducedMotion ? { duration: 0 } : { type: 'spring', stiffness: 200, damping: 22 }}
                        className="overflow-hidden"
                    >
                        <p className="mt-2 line-clamp-2 text-sm text-secondary">{description || 'No description.'}</p>
                        {footnote && <p className="mt-1 text-[11px] text-haze">{footnote}</p>}
                    </motion.div>
                </div>
            </div>
        </motion.div>
    );
};
