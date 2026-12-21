// Implicit-field rendering: f(x) = smin_k(distance to arcs) − w, positive inside
// cells and negative in the Plateau borders. The smooth-min gives rounded, wet
// junctions; a sigmoid of f gives the anti-aliased edge.
import { W, H } from "./domain.js";
import { arcBins, arcDist } from "./arcs.js";
// palette
export const NAVY = [16, 55, 93], TEAL = [5, 100, 122], AQUA = [109, 184, 187];
export const CREAM = [224, 226, 213], SAGE = [134, 150, 132], HIGHLIGHT = [246, 247, 239];
// diverging colours for "colour by pressure / sides": cool = low / 7-sided, warm = high / 5-sided
export const LOW = [62, 145, 162], MID = CREAM, HIGH = [221, 138, 102];
const mix = (a, b, t) => a.map((v, j) => v + (b[j] - v) * t);
export function pressureColour(v) {
    const t = Math.max(-1, Math.min(1, v / 2));
    const c = t < 0 ? LOW : HIGH, a = Math.abs(t) * 0.75;
    return mix(MID, c, a);
}
/** A cell's resting tone: cream nudged a little towards sage or aqua, stable per (cell, seed). */
export function cellTone(c, seed) {
    let h = Math.imul(c + 1, 0x9e3779b1) ^ Math.imul(seed | 0, 0x85ebca77);
    h = Math.imul(h ^ (h >>> 15), 0x2c1b3c6d);
    h ^= h >>> 12;
    const t1 = (h & 0xffff) / 0xffff, t2 = ((h >>> 16) & 0xffff) / 0xffff;
    return mix(mix(CREAM, SAGE, 0.04 + 0.16 * t1), AQUA, 0.12 * t2 * t2);
}
/** Link bubble: a plain, slightly lighter cream so their titles read well. */
export const LINK_TONE = mix(CREAM, HIGHLIGHT, 0.35);
/** Shade the films directly over the same cell colours used by WebGL. */
export function render(img, A, look) {
    const rx = img.width, ry = img.height;
    const { w, wet } = look;
    const u = W / rx; // world units per pixel (square pixels: H / ry ≈ u)
    const soft = 0.7 * u; // sigmoid width ≈ one pixel
    const cut = w + 5 * wet + 2 * u; // arcs farther than this don't matter
    const core2 = (0.9 * u + 0.06 * w) ** 2;
    const reach = Math.max(cut, 1.5 * w + 3 * (0.12 * w + u));
    const { bs, nbx, nby, bins, idx } = arcBins(A, reach);
    // Sample the colour ramps at 1/64 of a pixel instead of evaluating five
    // exponentials per pixel. The smooth minimum can be negative at junctions.
    const scale = 64 / u, n = Math.ceil(reach * scale) + 1;
    const teal = new Float32Array(n), aqua = new Float32Array(n);
    const inside = new Float32Array(n * 2), highlight = new Float32Array(n * 2), shadow = new Float32Array(n * 2);
    for (let i = 0; i < n; i++) {
        const d = i / scale;
        teal[i] = 0.85 * Math.exp(-9 * (d / w) ** 2);
        aqua[i] = 0.75 * Math.exp(-(d * d) / core2);
    }
    for (let i = 0; i < 2 * n; i++) {
        const f = (i - n) / scale - w;
        inside[i] = 1 / (1 + Math.exp(-f / soft));
        highlight[i] = 0.5 * Math.exp(-((f / (1.5 * u + 0.1 * w)) ** 2));
        shadow[i] = 0.35 * Math.exp(-(((f - 0.5 * w) / (0.12 * w + u)) ** 2));
    }
    const data = img.data;
    for (let j = 0; j < ry; j++) {
        const y = (j + 0.5) * H / ry, row = Math.min(nby - 1, (y / bs) | 0) * nbx;
        for (let i = 0; i < rx; i++) {
            const x = (i + 0.5) * u, b = 2 * (row + Math.min(nbx - 1, (x / bs) | 0));
            let dmin = Infinity, sum = 0;
            for (let q = bins[b], end = q + bins[b + 1]; q < end; q++) {
                const d = arcDist(A, idx[q], x, y);
                if (d < dmin)
                    dmin = d;
                if (d < cut)
                    sum += Math.exp(-d / wet);
            }
            if (dmin > reach)
                continue;
            const d = Math.round(dmin * scale);
            const sm = sum > 0 ? -wet * Math.log(sum) : dmin;
            const m = Math.max(0, n + Math.round(sm * scale));
            const t = inside[m], a1 = teal[d], a2 = aqua[d], h = highlight[m], s = shadow[m];
            const o = 4 * (j * rx + i);
            for (let k = 0; k < 3; k++) {
                let border = NAVY[k] + (TEAL[k] - NAVY[k]) * a1;
                border += (AQUA[k] - border) * a2;
                const tint = data[o + k];
                let ci = tint + (AQUA[k] - tint) * s;
                ci += (HIGHLIGHT[k] - ci) * h;
                data[o + k] = border + (ci - border) * t;
            }
        }
    }
}
export function drawOverlay(ctx, A, showArcs, showVor) {
    const px = ctx.canvas.width, s = px / W;
    if (!showArcs && !showVor)
        return;
    ctx.setTransform(s, 0, 0, s, 0, 0);
    ctx.lineWidth = Math.max(1, px / 700) / s;
    if (showVor) {
        ctx.strokeStyle = "#ff2d2d";
        ctx.beginPath();
        for (let i = 0; i < A.n; i++) {
            ctx.moveTo(A.ax[i], A.ay[i]);
            ctx.lineTo(A.bx[i], A.by[i]);
        }
        ctx.stroke();
    }
    if (showArcs) {
        ctx.strokeStyle = "#2bff4a";
        ctx.beginPath();
        for (let i = 0; i < A.n; i++) {
            ctx.moveTo(A.ax[i], A.ay[i]);
            if (A.R[i] === 0) {
                ctx.lineTo(A.bx[i], A.by[i]);
                continue;
            }
            const t0 = Math.atan2(A.ay[i] - A.cy[i], A.ax[i] - A.cx[i]);
            const t1 = Math.atan2(A.by[i] - A.cy[i], A.bx[i] - A.cx[i]);
            let dt = t1 - t0;
            while (dt > Math.PI)
                dt -= 2 * Math.PI;
            while (dt < -Math.PI)
                dt += 2 * Math.PI;
            ctx.arc(A.cx[i], A.cy[i], A.R[i], t0, t1, dt < 0);
        }
        ctx.stroke();
    }
}
