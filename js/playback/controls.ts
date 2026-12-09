const INTERVALS = [0, ...[1, 2, 5, 10, 15, 20, 30, 60].map(fps => 1000 / fps)];

function speedLabel(interval: number) {
    return interval === 0 ? 'Max' : (1000 / interval).toFixed(2).replace(/\.?0+$/, '');
}

const ICONS = {
    back: '<rect x="3" y="3" width="2" height="10"/><path d="M13 3 6 8l7 5z"/>',
    play: '<path d="M4.5 2.5 13.5 8l-9 5.5z"/>',
    pause: '<rect x="3.5" y="3" width="3" height="10"/><rect x="9.5" y="3" width="3" height="10"/>',
    forward: '<path d="M3 3l7 5-7 5z"/><rect x="11" y="3" width="2" height="10"/>',
    loop: '<path d="M2.5 9V7.5a2 2 0 0 1 2-2H11M13.5 7v1.5a2 2 0 0 1-2 2H5" fill="none" stroke="currentColor" stroke-width="1.5"/>'
        + '<path d="M10.5 3l3 2.5-3 2.5zM5.5 8l-3 2.5 3 2.5z"/>',
};

const MARGIN = 8;

function createIcon(doc: Document, icon: keyof typeof ICONS): SVGSVGElement {
    const wrapper = doc.createElement('div');
    wrapper.innerHTML = `<svg viewBox="0 0 16 16" width="14" height="14" fill="currentColor" aria-hidden="true">${ICONS[icon]}</svg>`;
    return wrapper.firstElementChild as SVGSVGElement;
}

export interface ControlActions {
    seek(frame: number): void;
    step(delta: number): void;
    play(): void;
    loop(): void;
    speed(interval: number): void;
}

export interface ControlsState {
    visible: boolean;
    frameCount: number;
    displayedFrame: number;
    requestedFrame: number;
    loop: boolean;
    ready: boolean;
    playing: boolean;
    intervalMs: number;
}

export interface TrajectoryControls {
    update(state: ControlsState): void;
    dispose(): void;
}

export function createTrajectoryControls(host: HTMLElement, actions: ControlActions): TrajectoryControls {
    const doc = host.ownerDocument;
    const container = doc.createElement('div');
    container.className = 'anymol-controls';
    container.hidden = true;
    const listeners: (() => void)[] = [];

    function listen<K extends keyof HTMLElementEventMap>(
        el: HTMLElement,
        event: K,
        action: (event: HTMLElementEventMap[K]) => void,
    ) {
        el.addEventListener(event, action);
        listeners.push(() => el.removeEventListener(event, action));
    }

    function element<K extends keyof HTMLElementTagNameMap>(
        tag: K,
        text?: string | null,
        event?: keyof HTMLElementEventMap,
        action?: () => void,
    ) {
        const el = doc.createElement(tag);
        if (tag === 'button') (el as HTMLButtonElement).type = 'button';
        if (text) el.textContent = text;
        if (event) listen(el, event, action!);
        return el;
    }

    const handle = element('div');
    handle.className = 'anymol-handle';
    handle.title = 'Drag to move';

    let x = 0.5;
    let y = 1;
    function place() {
        container.style.setProperty('--x', String(x));
        container.style.setProperty('--y', String(y));
    }
    place();

    let drag: {
        pointer: number;
        x: number;
        y: number;
        fromX: number;
        fromY: number;
        width: number;
        height: number;
    } | null = null;

    listen(handle, 'pointerdown', event => {
        if (event.button !== 0) return;
        const fixed = getComputedStyle(container).position === 'fixed';
        const bounds = fixed
            ? { width: doc.documentElement.clientWidth, height: doc.documentElement.clientHeight }
            : host.getBoundingClientRect();
        const panel = container.getBoundingClientRect();
        drag = {
            pointer: event.pointerId,
            x: event.clientX,
            y: event.clientY,
            fromX: x,
            fromY: y,
            width: bounds.width - panel.width - 2 * MARGIN,
            height: bounds.height - panel.height - 2 * MARGIN,
        };
        handle.setPointerCapture(event.pointerId);
        container.classList.add('dragging');
    });

    listen(handle, 'pointermove', event => {
        if (event.pointerId !== drag?.pointer) return;
        const along = (from: number, delta: number, space: number) =>
            space > 0 ? Math.max(0, Math.min(1, from + delta / space)) : from;
        x = along(drag.fromX, event.clientX - drag.x, drag.width);
        y = along(drag.fromY, event.clientY - drag.y, drag.height);
        place();
    });

    function endDrag(event: PointerEvent) {
        if (event.pointerId !== drag?.pointer) return;
        drag = null;
        container.classList.remove('dragging');
    }
    listen(handle, 'pointerup', endDrag);
    listen(handle, 'pointercancel', endDrag);
    listen(handle, 'lostpointercapture', endDrag);

    const back = element('button', null, 'click', () => actions.step(-1));
    back.appendChild(createIcon(doc, 'back'));
    back.setAttribute('aria-label', 'Previous frame');
    back.title = 'Previous frame';

    const play = element('button', null, 'click', actions.play);
    const playSvg = createIcon(doc, 'play');
    const pauseSvg = createIcon(doc, 'pause');
    pauseSvg.setAttribute('hidden', '');
    play.append(playSvg, pauseSvg);
    play.setAttribute('aria-label', 'Play');
    play.title = 'Start trajectory playback';

    const forward = element('button', null, 'click', () => actions.step(1));
    forward.appendChild(createIcon(doc, 'forward'));
    forward.setAttribute('aria-label', 'Next frame');
    forward.title = 'Next frame';

    const loop = element('button', null, 'click', actions.loop);
    loop.appendChild(createIcon(doc, 'loop'));
    loop.setAttribute('aria-label', 'Loop');

    let editingFrame = false;
    let frameChanged = false;
    let displayedNumber = 0;
    let totalFrames = 0;

    const counter = element('label');
    const frameInput = element('input');
    frameInput.type = 'number';
    frameInput.min = '0';
    frameInput.step = '1';
    frameInput.setAttribute('aria-label', 'Current frame');
    frameInput.title = 'Enter a frame number to seek';
    const frameTotal = element('span');
    counter.append(frameInput, frameTotal);

    listen(frameInput, 'focus', () => {
        editingFrame = true;
        frameChanged = false;
        frameInput.select();
    });
    listen(frameInput, 'input', () => {
        frameChanged = true;
    });
    listen(frameInput, 'blur', () => {
        editingFrame = false;
        const value = Number(frameInput.value);
        const seek = frameChanged && frameInput.value.trim() !== '' && Number.isInteger(value);
        frameChanged = false;
        frameInput.value = String(displayedNumber);
        if (seek && !frameInput.disabled && totalFrames > 0) {
            actions.seek(Math.max(0, Math.min(totalFrames - 1, value)));
        }
    });
    listen(frameInput, 'keydown', event => {
        event.stopPropagation();
        if (event.key !== 'Enter' && event.key !== 'Escape') return;
        event.preventDefault();
        if (event.key === 'Escape') frameChanged = false;
        frameInput.blur();
    });

    const speedLabelElement = element('label', 'FPS');
    const speed: HTMLSelectElement = element('select', null, 'change', () => {
        actions.speed(Number(speed.value));
    });
    speed.setAttribute('aria-label', 'FPS');
    speed.title = 'FPS';
    speedLabelElement.appendChild(speed);

    const slider: HTMLInputElement = element('input', null, 'input', () => {
        actions.seek(Number(slider.value));
    });
    slider.type = 'range';
    slider.min = '0';
    slider.step = '1';
    slider.setAttribute('aria-label', 'Trajectory frame');

    container.append(handle, back, play, forward, loop, counter, speedLabelElement, slider);
    host.appendChild(container);

    let previousKey = '';
    let previousInterval: number | null = null;
    let previousPlaying: boolean | null = null;

    return {
        update({ visible, frameCount, displayedFrame, requestedFrame, loop: looping, ready, playing, intervalMs }) {
            const rawInterval = Number(intervalMs);
            const interval = Number.isFinite(rawInterval) && rawInterval > 0 ? rawInterval : 0;
            const key = [visible, frameCount, displayedFrame, requestedFrame, looping, ready, playing, interval].join(':');
            if (key === previousKey) return;
            previousKey = key;

            container.hidden = !visible;
            if (playing !== previousPlaying) {
                previousPlaying = playing;
                if (playing) {
                    playSvg.setAttribute('hidden', '');
                    pauseSvg.removeAttribute('hidden');
                } else {
                    pauseSvg.setAttribute('hidden', '');
                    playSvg.removeAttribute('hidden');
                }
                play.setAttribute('aria-label', playing ? 'Pause' : 'Play');
                play.title = playing ? 'Pause trajectory playback' : 'Start trajectory playback';
            }

            loop.title = looping ? 'Disable looping' : 'Enable looping';
            loop.setAttribute('aria-pressed', String(looping));

            totalFrames = frameCount;
            const last = Math.max(0, frameCount - 1);
            displayedNumber = displayedFrame;
            frameTotal.textContent = `/${last}`;
            frameInput.max = slider.max = String(last);
            frameInput.style.width = `${Math.max(2, String(last).length)}ch`;

            const inputDisabled = !ready || frameCount <= 1;
            if (!visible || inputDisabled) {
                editingFrame = false;
                frameChanged = false;
            }
            if (!editingFrame) frameInput.value = String(displayedFrame);

            slider.value = String(requestedFrame);
            slider.setAttribute('aria-valuetext', `Frame ${requestedFrame} (${requestedFrame + 1} of ${frameCount})`);
            slider.title = `Seek to frame ${requestedFrame}`;

            if (interval !== previousInterval) {
                previousInterval = interval;
                const label = speedLabel(interval);
                const matchesPreset = INTERVALS.some(preset => preset === interval || speedLabel(preset) === label);
                const intervals = matchesPreset
                    ? INTERVALS
                    : [0, ...[...INTERVALS.slice(1), interval].sort((a, b) => b - a)];
                speed.replaceChildren(...intervals.map(value => {
                    const option = doc.createElement('option');
                    option.value = String(value);
                    option.textContent = speedLabel(value);
                    option.selected = value === interval || (matchesPreset && speedLabel(value) === label);
                    return option;
                }));
            }

            back.disabled = !ready || (!looping && requestedFrame <= 0);
            play.disabled = !ready;
            forward.disabled = !ready || (!looping && requestedFrame >= frameCount - 1);
            loop.disabled = speed.disabled = !visible;
            frameInput.disabled = slider.disabled = inputDisabled;
        },
        dispose() {
            listeners.forEach(unsubscribe => unsubscribe());
            container.remove();
        },
    };
}
