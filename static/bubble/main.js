// Page glue for the home page: full-screen foam, link bubble and the settings panel.
import { W, H, wrapX, wrapY, modX, modY } from "./foam/domain.js";
import { relax, angleError, cloneFoam, converged, standardize, sideCounts } from "./foam/solver.js";
import { arcsFromFoam, allCellOutlines, cellAt, svgPath } from "./foam/arcs.js";
import { render, drawOverlay, pressureColour, cellTone, LINK_TONE, CREAM } from "./foam/render.js";
import { choosePoppable, collapse, diffuse, POP_STEPS, shrinkStep } from "./foam/dynamics.js";
import { GLRenderer } from "./foam/gl.js";
import { PATTERNS, patternById } from "./foam/patterns.js";
import { buildScene } from "./scene.js";
import { createLinkLayer, updateLinkLayer, setHotLink } from "./links.js";
import { makeWarp, warpArcs, warpOutline } from "./warp.js";
const state = {
    pattern: "random", seed: 7, pseed: 11, n: 80, poly: 0.45, lloyd: 2, model: "random",
    strength: 0.7, relax: true, w: 7, wet: 3, tint: "none", arcs: false, vor: false, ease: 500,
};
const $ = (id) => document.getElementById(id);
const fields = ["n", "poly", "lloyd", "model", "strength", "relax", "w", "wet", "tint", "arcs", "vor", "ease"];
function readInputs() {
    const s = state;
    for (const f of fields) {
        const el = $(f);
        s[f] = el.type === "checkbox" ? el.checked : el.tagName === "SELECT" ? el.value : Number(el.value);
        const out = document.getElementById(f + "-v");
        if (out)
            out.textContent = String(el.value);
    }
}
function writeInputs() {
    const s = state;
    for (const f of fields) {
        const el = $(f);
        if (el.type === "checkbox")
            el.checked = Boolean(s[f]);
        else
            el.value = String(s[f]);
        const out = document.getElementById(f + "-v");
        if (out)
            out.textContent = String(el.value);
    }
    $("pattern").value = state.pattern;
    $("blurb").textContent = patternById(state.pattern).blurb;
}
// ---------------------------------------------------------------- URL hash: pattern and seeds
function readHash() {
    const h = new URLSearchParams(location.hash.slice(1)), out = {};
    const p = h.get("p");
    if (p && PATTERNS.some(x => x.id === p))
        Object.assign(out, { tint: "none" }, patternById(p).defaults, { pattern: p });
    const s = Number(h.get("s")), q = Number(h.get("q"));
    if (h.has("s") && Number.isFinite(s))
        out.seed = s;
    if (h.has("q") && Number.isFinite(q))
        out.pseed = q;
    return out;
}
function writeHash() {
    if (opened)
        return; // the address is the article's
    const h = `#p=${state.pattern}&s=${state.seed}&q=${state.pseed}`;
    if (location.hash !== h)
        history.replaceState(null, "", h);
}
// ---------------------------------------------------------------- scene
let foam0 = null, cur = null, voronoi = null;
let initialLinks = [], linkCells = [], layer = null;
let sceneKey = "", sceneAspect = 1, relaxOn = false;
let anim = 0, timer = 0;
let episodeStart = 0; // F.iter when the current relaxation run began (start, or the last hover change)
// outlines of every cell in the current foam, computed at most once per frame
let outlineCache = null;
const outlines = () => (outlineCache ??= allCellOutlines(cur));
const viewAspect = () => window.innerWidth / Math.max(1, window.innerHeight);
/** Rebuild whatever the changed inputs invalidate. Returns true if the foam was rebuilt. */
function compute(force = false) {
    const key = [state.pattern, state.seed, state.pseed, state.n, state.poly, state.lloyd, state.model, state.strength].join("|");
    if (key === sceneKey && !force)
        return false;
    sceneAspect = viewAspect();
    const scene = buildScene({
        ...state, aspect: sceneAspect,
        pxPerUnit: Math.sqrt(window.innerWidth * window.innerHeight) / 1000,
    });
    foam0 = scene.foam;
    initialLinks = scene.linkCells;
    sceneKey = key;
    // straight edges of the starting network, for the overlay
    const straight = cloneFoam(foam0);
    straight.p.fill(0);
    voronoi = arcsFromFoam(straight);
    writeHash();
    return true;
}
/** Cover transform: world → CSS pixels, x' = s·x + ox. */
function view() {
    const vw = window.innerWidth, vh = window.innerHeight, s = Math.max(vw / W, vh / H);
    return { s, ox: (vw - W * s) / 2, oy: (vh - H * s) / 2 };
}
// GPU renderer if WebGL2 works, otherwise the CPU one (a canvas keeps whichever context it gets first)
let gpu;
const tintCanvas = document.createElement("canvas");
/** Paint every cell in its colour (y down) for the GPU renderer to sample. Boundaries end up under the films. */
function outlinePath(o) {
    const path = new Path2D();
    path.moveTo(o.x[0], o.y[0]);
    for (let i = 0; i < o.x.length; i++) {
        const j = (i + 1) % o.x.length;
        const dx = o.x[j] - o.x[i], dy = o.y[j] - o.y[i], k = o.k[i];
        // Quadratic passing through the arc midpoint (signed sagitta).
        const sin = k * Math.sqrt(dx * dx + dy * dy) / 2;
        const bend = sin / (1 + Math.sqrt(1 - sin * sin));
        path.quadraticCurveTo(o.x[i] + dx / 2 + dy * bend, o.y[i] + dy / 2 - dx * bend, o.x[j], o.y[j]);
    }
    return path;
}
function paintTint(colours, warp) {
    // Only the flat interiors are sampled. Keep the colour map coarse enough
    // to upload cheaply, with its antialiased seams hidden by the films.
    const scale = Math.min(1, Math.max(0.4, 2 / state.w));
    const tw = Math.round(W * scale), th = Math.round(H * scale);
    if (tintCanvas.width !== tw || tintCanvas.height !== th) {
        tintCanvas.width = tw;
        tintCanvas.height = th;
    }
    const ctx = tintCanvas.getContext("2d", { willReadFrequently: !gpu });
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = `rgb(${CREAM.join(",")})`;
    ctx.fillRect(0, 0, tw, th);
    outlines().forEach((o, c) => {
        if (!o)
            return;
        ctx.fillStyle = `rgb(${colours[c].map(Math.round).join(",")})`;
        const path = warp ? null : outlinePath(o);
        for (let i = o.x1 > W ? -1 : 0; i <= (o.x0 < 0 ? 1 : 0); i++) {
            for (let j = o.y1 > H ? -1 : 0; j <= (o.y0 < 0 ? 1 : 0); j++) {
                if (warp) { // each periodic copy warps differently
                    ctx.setTransform(tw / W, 0, 0, th / H, 0, 0);
                    ctx.fill(outlinePath(warpOutline(o, warp, i * W, j * H)));
                }
                else {
                    ctx.setTransform(tw / W, 0, 0, th / H, i * tw, j * th);
                    ctx.fill(path);
                }
            }
        }
    });
    return tintCanvas;
}
function draw(full) {
    if (opened?.phase === "open")
        return; // hidden under the article
    const canvas = $("field"), over = $("over");
    if (gpu === undefined)
        gpu = GLRenderer.create(canvas);
    const { s, ox, oy } = view();
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const cssW = W * s, cssH = H * s;
    // Keep film resolution stable between motion and diffusion on HiDPI screens.
    const native = Math.min(4.5e6, cssW * cssH * dpr * dpr);
    const budget = Math.min(gpu ? 2.25e6 : full ? 1.2e6 : 0.2e6, native);
    const rx = Math.max(64, Math.round(Math.sqrt((budget * W) / H))), ry = Math.max(64, Math.round((rx * H) / W));
    const t0 = performance.now();
    const F = cur, warp = currentWarp(), A = warp ? warpArcs(arcsFromFoam(F), warp) : arcsFromFoam(F);
    for (const c of [canvas, over]) {
        c.style.width = `${cssW}px`;
        c.style.height = `${cssH}px`;
        c.style.left = `${ox}px`;
        c.style.top = `${oy}px`;
    }
    // per-cell colour value: + is warm, − is cool (5-sided cells warm, 7-sided cool)
    const tone = state.tint === "sides" ? Array.from(sideCounts(F), k => 1.6 * (6 - k))
        : state.tint === "pressure" ? standardize(Array.from(F.p)) : null;
    const colours = Array.from({ length: F.N }, (_, c) => tone ? pressureColour(tone[c]) : cellTone(ids[c], state.seed));
    for (const c of linkCells)
        colours[c] = LINK_TONE; // keep the link bubble plain so the titles read well
    const tint = paintTint(colours, warp);
    if (gpu) {
        // Preserve the original highlight widths even when downsampling.
        gpu.render(A, { w: state.w, wet: state.wet, pixelSize: Math.sqrt(W * H / native) }, rx, ry, tint);
    }
    else {
        if (canvas.width !== rx || canvas.height !== ry) {
            canvas.width = rx;
            canvas.height = ry;
        }
        const ctx = canvas.getContext("2d", { willReadFrequently: true });
        ctx.drawImage(tint, 0, 0, rx, ry);
        const img = ctx.getImageData(0, 0, rx, ry);
        render(img, A, state);
        ctx.putImageData(img, 0, 0);
    }
    const showOver = (state.vor || state.arcs) && !warp;
    const opx = showOver ? Math.round(Math.min(cssW * dpr, 2400)) : 1;
    if (over.width !== opx) {
        over.width = opx;
        over.height = Math.max(1, Math.round((opx * H) / W));
    }
    if (showOver) {
        const octx = over.getContext("2d");
        octx.setTransform(1, 0, 0, 1, 0, 0);
        octx.clearRect(0, 0, over.width, over.height);
        if (state.vor)
            drawOverlay(octx, voronoi, false, true);
        if (state.arcs)
            drawOverlay(octx, A, true, false);
    }
    const ms = performance.now() - t0;
    if (layer && warp)
        warpLinkLayer(warp, s, ox, oy);
    else if (layer && !opened)
        updateLinkLayer(layer, outlines(), linkCells, s, ox, oy);
    if ($("panel").hidden)
        return;
    $("st-cells").textContent = String(F.N);
    $("st-ve").textContent = `${F.V} / ${F.E}`;
    $("st-angle").textContent = angleError(F).toFixed(F.iter ? 2 : 1) + "°";
    $("st-iter").textContent = relaxOn ? `${F.iter} / ${F.t1}` : "off";
    $("st-area").textContent = !relaxOn || !F.iter ? "–" : F.areaErr < 1e-4 ? "< 0.01%" : (100 * F.areaErr).toFixed(2) + "%";
    $("st-ms").textContent = full ? Math.round(ms) + " ms" : "…";
    $("status").textContent = !relaxOn ? "Vertices fixed at the starting (power-diagram) positions."
        : full && diffusing ? "Gas diffuses slowly from bubbles with fewer than six sides to those with more."
            : converged(F) ? "Converged: every junction at 120°, every arc at κ = Δp, every cell at its target area."
                : F.iter - episodeStart >= 6000 ? "Stopped after 6000 iterations." : "Relaxing…";
    const hist = new Map();
    for (const k of sideCounts(F))
        hist.set(k, (hist.get(k) || 0) + 1);
    const keys = [...hist.keys()].sort((a, b) => a - b), max = Math.max(...hist.values());
    $("hist").innerHTML = keys.map(k => `<div class="hr"><span>${k}</span><i style="width:${(100 * hist.get(k)) / max}%"></i><b>${hist.get(k)}</b></div>`).join("");
}
// Diffusion moves a fraction of a pixel between samples. Let the browser sleep
// between them and immediately switch back to animation frames on interaction.
// Software shading is more costly. At either rate, use real elapsed time.
const gasInterval = () => gpu ? 400 : 1200;
const FRAME_MS = 1000 / 60;
let nextFrame = 0;
let gasTimer = 0, lastGas = 0, diffusing = false;
let base, ids, poppable;
let popping = -1, popSteps = 0;
function wake() {
    clearTimeout(gasTimer);
    if (!anim && (relaxOn || transitioning()) && !document.hidden) {
        nextFrame = 0;
        lastFrame = performance.now();
        anim = requestAnimationFrame(tick);
    }
}
function sleepUntilDiffusion() {
    if (diffusing && !document.hidden) {
        gasTimer = window.setTimeout(() => {
            anim = requestAnimationFrame(tick);
        }, gasInterval());
    }
}
function atRest(F) {
    // The next diffusion sample will refine any remaining subpixel displacement.
    return F.iter - episodeStart >= 6000 || (diffusing
        ? F.iter > 0 && F.maxF < 0.005 && F.areaErr < 0.002
        : converged(F));
}
function advancePop(F) {
    const c = popping;
    shrinkStep(F, base, c);
    if (++popSteps < POP_STEPS)
        return F;
    const next = collapse(F, base, c);
    if (next) {
        ids.splice(c, 1);
        base = base.filter((_, i) => i !== c);
        linkCells = linkCells.map(i => i > c ? i - 1 : i);
        F = cur = next;
    }
    relax(F, 12);
    popping = -1;
    hovered = focusedLink >= 0 ? linkCells[focusedLink] : -1;
    outlineCache = null;
    applyTargets();
    return F;
}
function tick(now) {
    if (document.hidden) {
        anim = 0;
        return;
    }
    // Avoid redrawing at 120/144 Hz on high-refresh screens.
    if (now + 1 < nextFrame) {
        anim = requestAnimationFrame(tick);
        return;
    }
    nextFrame = Math.max(nextFrame + FRAME_MS, now + FRAME_MS / 2);
    advanceOpening(performance.now()); // the same clock as currentWarp()
    let F = cur;
    const t0 = performance.now();
    const idle = popping < 0 && !easing && atRest(F);
    if (!relaxOn || opened) {
        // vertices stay put: while a bubble is open, the warp would magnify any motion K times
    }
    else if (popping >= 0) {
        F = advancePop(F);
        episodeStart = F.iter;
        lastGas = now;
    }
    else {
        if (diffusing && now - lastGas >= gasInterval()) {
            const seconds = Math.min(1.5, (now - lastGas) / 1000);
            diffusing = diffuse(F, base, foam0.A0, ids, linkCells, seconds);
            lastGas = now;
        }
        easeTargets(F, now);
        if (idle) {
            episodeStart = F.iter;
            // Resolve small corrections in place. Drawing a low-resolution frame
            // between diffusion samples would cause a flash on the CPU fallback.
            do {
                relax(F, 12);
            } while (!atRest(F) && performance.now() - t0 < 4);
        }
        else {
            const steps = easing ? 12 : 30;
            for (let i = 0; i < steps && performance.now() - t0 < 6; i += 6) {
                if (!easing && atRest(F))
                    break;
                relax(F, 6);
            }
        }
    }
    outlineCache = null;
    const active = relaxOn && !opened && (popping >= 0 || easing || !atRest(F));
    const moving = transitioning();
    draw(!moving && (idle || !active));
    anim = active || moving ? requestAnimationFrame(tick) : 0;
    if (!anim)
        sleepUntilDiffusion();
}
// ---------------------------------------------------------------- hover: inflate the cell under the pointer
//
// Pressures here are the Lagrange multipliers of the area constraints, so
// raising one directly would just be undone by the solver. Instead the hovered
// cell's target area grows, which drives its pressure up until it has inflated;
// the extra area comes from the cells around it (weighted by distance, so the
// disturbance stays local and the cells still tile the torus). Leaving restores
// the targets and the pressure relaxes back.
const GROW = 0.6, GROW_LINK = 0.3; // fractional area gain: ordinary cells, link bubble
let hovered = -1, pointerCell = -1, focusedLink = -1;
let hoverOffset = null, easing = false, lastFrame = 0;
function applyTargets() {
    const F = cur;
    if (!F || !relaxOn || popping >= 0)
        return;
    const goal = new Float64Array(F.N);
    hoverOffset = goal;
    const c = hovered, oc = c >= 0 ? outlines()[c] : null;
    if (oc) {
        const grow = (linkCells.includes(c) ? GROW_LINK : GROW) * base[c];
        const sig2 = 2 * Math.max(2 * F.ell, 1.5 * Math.sqrt(base[c])) ** 2;
        const wts = new Float64Array(F.N);
        let sum = 0;
        outlines().forEach((o, k) => {
            if (!o || k === c)
                return;
            const dx = wrapX(o.cx - oc.cx), dy = wrapY(o.cy - oc.cy);
            sum += wts[k] = base[k] * Math.exp(-(dx * dx + dy * dy) / sig2);
        });
        if (sum > 0) {
            for (let k = 0; k < F.N; k++)
                goal[k] -= (grow * wts[k]) / sum;
            goal[c] += grow;
        }
    }
    easing = true;
    wake();
}
/**
 * Move the target areas towards the goal: exponential approach with time
 * constant ease/3, so ~95% of the change happens within `ease` ms whatever the
 * frame rate. Both ends sum to W·H, so every blend still tiles the torus.
 */
function easeTargets(F, now) {
    const dt = Math.min(100, Math.max(0, now - lastFrame));
    lastFrame = now;
    if (!easing || !hoverOffset)
        return;
    const a = state.ease > 0 ? 1 - Math.exp((-3 * dt) / state.ease) : 1;
    let off = 0;
    for (let k = 0; k < F.N; k++) {
        const target = base[k] + hoverOffset[k];
        F.A0[k] += a * (target - F.A0[k]);
        off = Math.max(off, Math.abs(target - F.A0[k]) / target);
    }
    if (off < 0.003) {
        for (let k = 0; k < F.N; k++)
            F.A0[k] = base[k] + hoverOffset[k];
        easing = false;
    }
    F.areaErr = Infinity; // targets moved: not converged, keep iterating
    episodeStart = F.iter; // the 6000-iteration limit counts from the end of the easing
}
function updateHover() {
    const c = focusedLink >= 0 ? linkCells[focusedLink] : pointerCell;
    if (c === hovered)
        return;
    hovered = c;
    $("stage").classList.toggle("poppable", relaxOn && poppable.has(ids[c]));
    if (layer)
        setHotLink(layer, linkCells.indexOf(c));
    if (linkCells.includes(c))
        prefetch(linkCells.indexOf(c));
    applyTargets();
}
function onPointer(e) {
    if (!cur || popping >= 0 || opened)
        return;
    const { s, ox, oy } = view();
    pointerCell = cellAt(outlines(), modX((e.clientX - ox) / s), modY((e.clientY - oy) / s));
    updateHover();
}
function onClick(e) {
    if (!relaxOn || popping >= 0 || opened || e.target.closest("a"))
        return;
    onPointer(e);
    if (!poppable.delete(ids[pointerCell]))
        return;
    diffusing = true;
    popping = pointerCell;
    popSteps = 0;
    pointerCell = -1;
    easing = false;
    updateHover();
    wake();
}
/** Reset to the starting network and, if relaxation is on, animate it. */
function restart() {
    cancelAnimationFrame(anim);
    anim = 0;
    clearTimeout(gasTimer);
    cur = cloneFoam(foam0);
    linkCells = initialLinks;
    base = cur.A0.slice();
    ids = Array.from({ length: cur.N }, (_, c) => c);
    poppable = choosePoppable(cur.N, linkCells);
    $("stage").classList.remove("poppable");
    popping = -1;
    diffusing = state.relax;
    lastGas = performance.now();
    outlineCache = null;
    episodeStart = 0;
    hovered = pointerCell = -1; // cell indices belong to the old foam
    hoverOffset = null;
    easing = false;
    if (layer)
        setHotLink(layer, -1);
    relaxOn = state.relax;
    draw(!relaxOn);
    wake();
}
function schedule() {
    const before = state.relax;
    readInputs();
    if (compute() || state.relax !== before || state.relax !== relaxOn) {
        clearTimeout(timer);
        restart();
        return;
    }
    if (anim)
        return; // the running animation picks up the new look on its next frame
    draw(false);
    clearTimeout(timer);
    timer = window.setTimeout(() => { if (!anim)
        draw(true); }, 200);
}
/** Regenerate if the shape of the window changed a lot. */
function refit() {
    if (Math.abs(Math.log(viewAspect() / sceneAspect)) <= Math.log(1.15))
        return false;
    compute(true);
    restart();
    return true;
}
function onResize() {
    clearTimeout(timer);
    if (opened) { // the article covers the foam; catch up when it closes
        resizedWhileOpen = true;
        return;
    }
    timer = window.setTimeout(() => {
        if (!refit() && !anim && cur)
            draw(true); // otherwise just re-cover
    }, 250);
    if (cur) { // keep the bubbles glued to the foam while dragging
        const { s, ox, oy } = view();
        if (layer)
            updateLinkLayer(layer, outlines(), linkCells, s, ox, oy);
        for (const c of [$("field"), $("over")]) {
            c.style.width = `${W * s}px`;
            c.style.height = `${H * s}px`;
            c.style.left = `${ox}px`;
            c.style.top = `${oy}px`;
        }
    }
}
// ---------------------------------------------------------------- opening a link bubble
//
// Clicking a link bubble warps the picture about it (see warp.js) until it
// covers the screen, then shows the article on a sheet of the same colour.
// The foam itself never changes, so going back just runs the warp in reverse.
// Article pages are fetched and the address is pushed, so Back, Forward and
// reloading all behave like ordinary pages. Other links expand, then navigate.
const bubbleRoot = new URL("./", location.href), baseTitle = document.title;
let opened = null; // { link, phase: "opening" | "open" | "closing", t0, url, article, doc, keyboard }
let resizedWhileOpen = false, reduceMotion = false;
const phaseMs = (phase) => reduceMotion ? 0 : phase === "opening" ? 950 : 800;
const smooth = (t) => t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2; // symmetric: smooth(1 − t) = 1 − smooth(t)
const transitioning = () => opened !== null && opened.phase !== "open";
const isArticle = (url) => url.origin === bubbleRoot.origin && url.pathname.startsWith(bubbleRoot.pathname) && url.pathname !== bubbleRoot.pathname;
const linkURL = (i) => new URL(layer.anchors[i].getAttribute("href"), bubbleRoot);
function phaseT(now) {
    const dur = phaseMs(opened.phase);
    return dur > 0 ? Math.min(1, Math.max(0, (now - opened.t0) / dur)) : 1;
}
/** The warp for this frame: log K runs smoothly from 0 to the K that covers the screen. */
function currentWarp() {
    if (!opened)
        return null;
    const o = outlines()[linkCells[opened.link]];
    if (!o)
        return null;
    const t = phaseT(performance.now()), amount = opened.phase === "opening" ? smooth(t) : 1 - smooth(t);
    const warp = makeWarp(o), { s, ox, oy } = view();
    const kmax = warp.coverK(-ox / s, -oy / s, (window.innerWidth - ox) / s, (window.innerHeight - oy) / s, 2 * (state.w + 5 * state.wet));
    return warp.setK(Math.exp(Math.log(kmax) * amount));
}
/** Keep the link bubbles' translucent fills on their warped cells (their titles fade out). */
function warpLinkLayer(warp, s, ox, oy) {
    linkCells.forEach((c, i) => {
        const o = outlines()[c];
        if (!o)
            return;
        // the copy nearest the warp's centre
        const sx = W * Math.round((warp.cx - o.cx) / W), sy = H * Math.round((warp.cy - o.cy) / H);
        layer.paths[i].setAttribute("d", svgPath(warpOutline(o, warp, sx, sy), s, ox, oy));
    });
}
function setPhase(phase, link) {
    const now = performance.now();
    let t0 = now;
    if (opened && opened.phase !== "open" && opened.phase !== phase)
        t0 = now - (1 - phaseT(now)) * phaseMs(phase); // reverse from where it is
    opened ??= { link };
    Object.assign(opened, { link, phase, t0 });
    $("stage").classList.add("opening");
    wake();
}
function advanceOpening(now) {
    if (!transitioning() || phaseT(now) < 1)
        return;
    if (opened.phase === "opening") {
        opened.phase = "open";
        if (opened.article)
            showReader();
        else
            location.assign(opened.url);
        return;
    }
    const { link, keyboard } = opened;
    opened = null;
    $("stage").classList.remove("opening");
    pointerCell = -1; // the foam thaws: let the bubble deflate unless it has focus
    focusedLink = -1;
    if (keyboard)
        layer.anchors[link].focus({ preventScroll: true });
    hovered = -2; // force updateHover() to re-apply the targets
    updateHover();
}
const articles = new Map();
function loadArticle(url) {
    const key = url.origin + url.pathname;
    if (!articles.has(key)) {
        articles.set(key, fetch(key)
            .then(r => { if (!r.ok)
            throw new Error(`${r.status} ${key}`); return r.text(); })
            .then(text => new DOMParser().parseFromString(text, "text/html"))
            .catch(e => { articles.delete(key); throw e; }));
    }
    return articles.get(key);
}
function prefetch(i) {
    const url = linkURL(i);
    if (isArticle(url))
        loadArticle(url).catch(() => { });
}
function openLink(i, { push = true, keyboard = false } = {}) {
    if (!layer || !cur || (opened && opened.link === i && opened.phase !== "closing"))
        return;
    if (opened && opened.link !== i) { // jumped straight from one article to another
        hideReader(true);
        opened = null;
    }
    const url = linkURL(i), article = isArticle(url);
    if (article && push)
        history.pushState({ bubble: i }, "", url);
    setPhase("opening", i);
    Object.assign(opened, { url, article, keyboard, doc: null });
    if (!article)
        return;
    loadArticle(url).then(doc => {
        if (opened?.link !== i)
            return;
        opened.doc = doc;
        if (opened.phase === "open")
            showReader();
    }, () => location.assign(url)); // let the browser try (and show any error page)
}
function showReader() {
    const { doc, url } = opened;
    if (!doc)
        return; // still loading: the bubble already fills the screen
    const reader = $("reader"), sheet = reader.firstElementChild;
    const main = doc.querySelector("main");
    sheet.replaceChildren(...Array.from(main ? main.childNodes : [], n => document.importNode(n, true)));
    // any styles the article needs that this page lacks (KaTeX, say)
    const have = new Set(Array.from(document.querySelectorAll('link[rel="stylesheet"]'), l => l.href));
    have.add(new URL("page.css", bubbleRoot).href);
    for (const l of doc.querySelectorAll('link[rel="stylesheet"]')) {
        const href = new URL(l.getAttribute("href"), url).href;
        if (have.has(href))
            continue;
        const link = document.createElement("link");
        link.rel = "stylesheet";
        link.href = href;
        document.head.appendChild(link);
    }
    document.title = doc.title || baseTitle;
    for (const id of ["stage", "panel-toggle", "panel"])
        $(id).inert = true;
    reader.classList.remove("leaving");
    reader.hidden = false;
    reader.scrollTop = 0;
    reader.focus({ preventScroll: true });
    requestAnimationFrame(() => reader.classList.add("shown"));
}
function hideReader(now = false) {
    const reader = $("reader");
    reader.classList.remove("shown");
    for (const id of ["stage", "panel-toggle", "panel"])
        $(id).inert = false;
    document.title = baseTitle;
    if (reader.hidden)
        return;
    if (now || reduceMotion) {
        reader.hidden = true;
        return;
    }
    reader.classList.add("leaving"); // fades out over the shrinking bubble
    setTimeout(() => {
        if (reader.classList.contains("leaving")) {
            reader.hidden = true;
            reader.classList.remove("leaving");
        }
    }, 300);
}
function closeArticle() {
    if (!opened || opened.phase === "closing")
        return;
    hideReader();
    if (resizedWhileOpen) {
        resizedWhileOpen = false;
        refit();
    }
    setPhase("closing", opened.link);
}
/** The article's own way back: the history entry if we pushed one. */
function leaveArticle() {
    if (Number.isInteger(history.state?.bubble))
        history.back();
    else {
        history.replaceState(null, "", bubbleRoot);
        closeArticle();
    }
}
const plainClick = (e) => e.button === 0 && !e.metaKey && !e.ctrlKey && !e.shiftKey && !e.altKey && !e.defaultPrevented;
function wireOpening() {
    // the bubble's own colour: its tone under the link layer's 10% white
    $("reader").style.background = `rgb(${LINK_TONE.map(v => Math.round(v + 0.1 * (255 - v))).join(",")})`;
    $("links").addEventListener("click", e => {
        const i = layer.anchors.indexOf(e.target.closest("a"));
        if (i < 0 || !plainClick(e))
            return;
        e.preventDefault();
        openLink(i, { keyboard: e.detail === 0 });
    });
    $("reader").addEventListener("click", e => {
        const a = e.target.closest("a[href]");
        if (!a || !plainClick(e))
            return;
        const u = new URL(a.href);
        if (u.origin === bubbleRoot.origin && u.pathname === bubbleRoot.pathname && !u.hash) {
            e.preventDefault();
            leaveArticle();
        }
    });
    window.addEventListener("popstate", e => {
        const i = e.state?.bubble;
        if (Number.isInteger(i) && i >= 0 && i < layer.anchors.length)
            openLink(i, { push: false });
        else
            closeArticle();
    });
    // back from a page we navigated to, restored from the back/forward cache
    window.addEventListener("pageshow", e => {
        if (e.persisted && opened && !opened.article)
            setPhase("closing", opened.link);
    });
}
function start() {
    Object.assign(state, patternById(state.pattern).defaults, readHash());
    const sel = $("pattern");
    for (const p of PATTERNS)
        sel.add(new Option(p.label, p.id));
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
        reduceMotion = true;
        state.relax = false;
        state.ease = 0;
    }
    writeInputs();
    layer = createLinkLayer(document.getElementById("links"), $("labels"), i => { focusedLink = i; updateHover(); });
    wireOpening();
    const stage = $("stage");
    stage.addEventListener("pointermove", onPointer);
    stage.addEventListener("pointerdown", onPointer);
    stage.addEventListener("click", onClick);
    document.addEventListener("visibilitychange", () => {
        if (document.hidden) {
            cancelAnimationFrame(anim);
            anim = 0;
            clearTimeout(gasTimer);
        }
        else {
            lastGas = performance.now();
            wake();
        }
    });
    stage.addEventListener("pointerleave", () => { pointerCell = -1; updateHover(); });
    for (const f of fields)
        $(f).addEventListener("input", schedule);
    sel.addEventListener("input", () => {
        state.pattern = sel.value;
        Object.assign(state, { tint: "none" }, patternById(state.pattern).defaults);
        writeInputs();
        schedule();
    });
    $("new-dots").addEventListener("click", () => { state.seed = (Math.random() * 1e9) | 0; schedule(); });
    $("new-p").addEventListener("click", () => { state.pseed = (Math.random() * 1e9) | 0; schedule(); });
    $("replay").addEventListener("click", () => { readInputs(); compute(); restart(); });
    const toggle = $("panel-toggle"), panel = $("panel");
    toggle.addEventListener("click", () => {
        panel.hidden = !panel.hidden;
        toggle.setAttribute("aria-expanded", String(!panel.hidden));
        if (!panel.hidden && cur && !anim)
            draw(true);
    });
    document.addEventListener("keydown", e => {
        if (e.key === "Escape" && opened && opened.phase !== "closing") {
            leaveArticle();
            return;
        }
        if (e.key === "Escape" && !panel.hidden) {
            panel.hidden = true;
            toggle.setAttribute("aria-expanded", "false");
            toggle.focus();
        }
    });
    window.addEventListener("resize", onResize);
    window.addEventListener("hashchange", () => {
        const h = readHash();
        if (h.pattern === state.pattern && h.seed === state.seed && h.pseed === state.pseed)
            return;
        Object.assign(state, h);
        writeInputs();
        schedule();
    });
    readInputs();
    compute();
    restart();
}
start();
$("directory").hidden = true;
$("panel-toggle").hidden = false;
