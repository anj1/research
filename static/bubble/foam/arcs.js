// Every film as a circular arc: geometry queries for the renderer and the overlay.
import { W, H, wrapX, wrapY } from "./domain.js";
import { MAXHALF } from "./solver.js";
/** Every film as a circular arc, with periodic copies that touch the picture. */
export function arcsFromFoam(F) {
    const rows = [];
    const M = F.ell;
    for (let e = 0; e < F.E; e++) {
        const a = F.e0[e], b = F.e1[e];
        const dx = wrapX(F.vx[b] - F.vx[a]), dy = wrapY(F.vy[b] - F.vy[a]), len = Math.hypot(dx, dy);
        if (len < 1e-9)
            continue;
        let k = F.p[F.el[e]] - F.p[F.er[e]];
        if (Math.abs(k) * len / 2 > MAXHALF)
            k = (Math.sign(k) * 2 * MAXHALF) / len;
        for (let sx = -1; sx <= 1; sx++)
            for (let sy = -1; sy <= 1; sy++) {
                const ax = F.vx[a] + sx * W, ay = F.vy[a] + sy * H, bx = ax + dx, by = ay + dy;
                if (Math.max(ax, bx) < -M || Math.min(ax, bx) > W + M || Math.max(ay, by) < -M || Math.min(ay, by) > H + M)
                    continue;
                let cx = 0, cy = 0, R = 0, o = 0;
                if (Math.abs(k) > 1e-9) {
                    R = 1 / Math.abs(k);
                    const h = Math.sqrt(Math.max(0, R * R - len * len / 4)), s = Math.sign(k);
                    // centre on the high-pressure side, so the film bulges into the low-pressure cell
                    cx = ax + dx / 2 - (dy / len) * s * h;
                    cy = ay + dy / 2 + (dx / len) * s * h;
                    o = (ax - cx) * (by - cy) - (ay - cy) * (bx - cx);
                }
                rows.push([ax, ay, bx, by, cx, cy, R, o]);
            }
    }
    const f = (j) => Float64Array.from(rows, r => r[j]);
    return {
        n: rows.length, ax: f(0), ay: f(1), bx: f(2), by: f(3), cx: f(4), cy: f(5), R: f(6), o: f(7),
    };
}
export function arcDist(A, i, x, y) {
    const ax = A.ax[i], ay = A.ay[i], bx = A.bx[i], by = A.by[i], R = A.R[i];
    if (R === 0) {
        const dx = bx - ax, dy = by - ay;
        let t = ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy);
        t = t < 0 ? 0 : t > 1 ? 1 : t;
        return Math.sqrt((x - ax - t * dx) ** 2 + (y - ay - t * dy) ** 2);
    }
    const cx = A.cx[i], cy = A.cy[i], vx = x - cx, vy = y - cy;
    const ca = (ax - cx) * vy - (ay - cy) * vx, cb = vx * (by - cy) - vy * (bx - cx);
    const inWedge = A.o[i] > 0 ? ca >= 0 && cb >= 0 : ca <= 0 && cb <= 0;
    if (inWedge)
        return Math.abs(Math.sqrt(vx * vx + vy * vy) - R);
    return Math.sqrt(Math.min((x - ax) ** 2 + (y - ay) ** 2, (x - bx) ** 2 + (y - by) ** 2));
}
export function arcBBox(A, i) {
    const xs = [A.ax[i], A.bx[i]], ys = [A.ay[i], A.by[i]];
    if (A.R[i] > 0) {
        for (const [ux, uy] of [[1, 0], [0, 1], [-1, 0], [0, -1]]) {
            const x = A.cx[i] + ux * A.R[i], y = A.cy[i] + uy * A.R[i];
            if (arcDist(A, i, x, y) < 1e-6) {
                xs.push(x);
                ys.push(y);
            }
        }
    }
    return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
}
/** Counting sort the nearby films into spatial bins. Pad to full rows for WebGL. */
export function arcBins(A, reach) {
    const bs = 16, nbx = Math.ceil(W / bs), nby = Math.ceil(H / bs), nb = nbx * nby;
    // An arc outside the bin's circumscribed circle plus the shading
    // radius cannot affect any pixel in it. Test once here, not per pixel.
    const radius = reach + bs * Math.SQRT1_2;
    const candidates = [], count = new Uint32Array(nb);
    for (let i = 0; i < A.n; i++) {
        const [x0, y0, x1, y1] = arcBBox(A, i);
        const i0 = Math.max(0, Math.floor((x0 - reach) / bs)), i1 = Math.min(nbx - 1, Math.floor((x1 + reach) / bs));
        const j0 = Math.max(0, Math.floor((y0 - reach) / bs)), j1 = Math.min(nby - 1, Math.floor((y1 + reach) / bs));
        for (let j = j0; j <= j1; j++)
            for (let k = i0; k <= i1; k++) {
                if (arcDist(A, i, (k + 0.5) * bs, (j + 0.5) * bs) > radius)
                    continue;
                const b = j * nbx + k;
                count[b]++;
                candidates.push(b, i);
            }
    }
    const bins = new Uint32Array(2 * nb);
    let total = 0;
    for (let b = 0; b < nb; b++) {
        bins[2 * b] = total;
        bins[2 * b + 1] = count[b];
        total += count[b];
    }
    const ih = Math.max(1, Math.ceil(total / 4096)), idx = new Uint32Array(4096 * ih);
    count.fill(0);
    for (let j = 0; j < candidates.length; j += 2) {
        const b = candidates[j];
        idx[bins[2 * b] + count[b]++] = candidates[j + 1];
    }
    return { bs, nbx, nby, bins, idx };
}
export function cellOutline(F, c) {
    // films of c, oriented so c is on their left
    const next = new Map();
    for (let e = 0; e < F.E; e++) {
        if (F.el[e] === c && F.er[e] !== c)
            next.set(F.e0[e], { to: F.e1[e], e });
        else if (F.er[e] === c && F.el[e] !== c)
            next.set(F.e1[e], { to: F.e0[e], e });
    }
    return outlineFromSteps(F, c, next);
}
/** Outlines of every cell, in one pass over the films. */
export function allCellOutlines(F) {
    const steps = Array.from({ length: F.N }, () => new Map());
    for (let e = 0; e < F.E; e++) {
        const l = F.el[e], r = F.er[e];
        if (l === r)
            continue;
        steps[l].set(F.e0[e], { to: F.e1[e], e });
        steps[r].set(F.e1[e], { to: F.e0[e], e });
    }
    return steps.map((m, c) => outlineFromSteps(F, c, m));
}
function outlineFromSteps(F, c, next) {
    if (next.size < 2)
        return null;
    const v0 = next.keys().next().value;
    const x = [], y = [], k = [];
    let v = v0, px = F.vx[v0], py = F.vy[v0];
    for (let guard = 0; guard <= next.size; guard++) {
        const step = next.get(v);
        if (!step)
            return null;
        x.push(px);
        y.push(py);
        const e = step.e;
        // κ = p_left − p_right; c on the left. If c has the lower pressure (κ < 0
        // when c is left) the film bulges into c, i.e. inwards.
        const leftIsC = F.el[e] === c;
        const dx = wrapX(F.vx[step.to] - F.vx[v]), dy = wrapY(F.vy[step.to] - F.vy[v]), len = Math.hypot(dx, dy);
        let kk = F.p[c] - F.p[leftIsC ? F.er[e] : F.el[e]];
        if (Math.abs(kk) * len / 2 > MAXHALF)
            kk = (Math.sign(kk) * 2 * MAXHALF) / (len || 1);
        k.push(kk); // > 0: c has the higher pressure, film bulges outwards
        px += dx;
        py += dy;
        v = step.to;
        if (v === v0)
            break;
    }
    if (v !== v0)
        return null;
    let A = 0, gx = 0, gy = 0;
    const n = x.length;
    for (let i = 0; i < n; i++) {
        const j = (i + 1) % n, cr = x[i] * y[j] - x[j] * y[i];
        A += cr;
        gx += (x[i] + x[j]) * cr;
        gy += (y[i] + y[j]) * cr;
    }
    A /= 2;
    const cx = gx / (6 * A), cy = gy / (6 * A);
    let area = Math.abs(A);
    for (let i = 0; i < n; i++) {
        const j = (i + 1) % n, L = Math.hypot(x[j] - x[i], y[j] - y[i]);
        if (k[i] === 0 || L === 0)
            continue;
        const R = 1 / Math.abs(k[i]), th = 2 * Math.asin(Math.min(1, L / (2 * R)));
        area += Math.sign(k[i]) * (R * R * (th - Math.sin(th))) / 2;
    }
    // arcs bulge at most half a chord past it (MAXHALF < 1), so pad by the longest chord
    let pad = 0;
    for (let i = 0; i < n; i++) {
        const j = (i + 1) % n;
        pad = Math.max(pad, Math.hypot(x[j] - x[i], y[j] - y[i]));
    }
    pad = pad / 2 + 1;
    return {
        x, y, k, cx, cy, area, ccw: A > 0,
        x0: Math.min(...x) - pad, y0: Math.min(...y) - pad, x1: Math.max(...x) + pad, y1: Math.max(...y) + pad,
    };
}
/** SVG path data for an outline, mapped through x' = s·x + ox, y' = s·y + oy. */
export function svgPath(o, s, ox, oy) {
    const n = o.x.length, f = (v) => v.toFixed(1);
    let d = `M${f(s * o.x[0] + ox)} ${f(s * o.y[0] + oy)}`;
    for (let i = 0; i < n; i++) {
        const j = (i + 1) % n, X = f(s * o.x[j] + ox), Y = f(s * o.y[j] + oy);
        if (Math.abs(o.k[i]) < 1e-9) {
            d += `L${X} ${Y}`;
            continue;
        }
        // sweep 1 = centre on the left of travel. Walking with the interior on the
        // left (ccw), an outward bulge (k > 0) has its centre inside, i.e. on the left.
        const sweep = (o.k[i] > 0) === o.ccw ? 1 : 0;
        d += `A${f(s / Math.abs(o.k[i]))} ${f(s / Math.abs(o.k[i]))} 0 0 ${sweep} ${X} ${Y}`;
    }
    return d + "Z";
}
/**
 * Is (x, y) inside the outline? Even–odd test against the straight chords,
 * then corrected by the circular segments between each chord and its arc:
 * an outward bulge adds its segment to the cell, an inward one removes it.
 * (x, y) must be in the outline's unwrapped frame.
 */
export function outlineContains(o, x, y) {
    const n = o.x.length;
    let inside = false;
    for (let i = 0, j = n - 1; i < n; j = i++) {
        const yi = o.y[i], yj = o.y[j];
        if ((yi > y) !== (yj > y) && x < ((o.x[j] - o.x[i]) * (y - yi)) / (yj - yi) + o.x[i])
            inside = !inside;
    }
    for (let i = 0; i < n; i++) {
        const k = o.k[i];
        if (Math.abs(k) < 1e-9)
            continue;
        const j = (i + 1) % n, dx = o.x[j] - o.x[i], dy = o.y[j] - o.y[i], L = Math.hypot(dx, dy);
        if (L === 0)
            continue;
        // outward normal: right of travel when the loop runs ccw (interior on the left)
        const sgn = (o.ccw ? 1 : -1) * (k > 0 ? 1 : -1);
        const bx = (sgn * dy) / L, by = (-sgn * dx) / L; // unit vector towards the bulge
        const R = 1 / Math.abs(k), h = Math.sqrt(Math.max(0, R * R - (L * L) / 4));
        const mx = (o.x[i] + o.x[j]) / 2, my = (o.y[i] + o.y[j]) / 2;
        if ((x - mx) * bx + (y - my) * by <= 0)
            continue; // wrong side of the chord
        if (Math.hypot(x - (mx - bx * h), y - (my - by * h)) < R)
            inside = k > 0;
    }
    return inside;
}
/** The cell containing world point (x, y) ∈ [0, W) × [0, H), or −1. */
export function cellAt(outlines, x, y) {
    for (let c = 0; c < outlines.length; c++) {
        const o = outlines[c];
        if (!o)
            continue;
        for (let i = -1; i <= 1; i++)
            for (let j = -1; j <= 1; j++) {
                const px = x + i * W, py = y + j * H;
                if (px < o.x0 || px > o.x1 || py < o.y0 || py > o.y1)
                    continue;
                if (outlineContains(o, px, py))
                    return c;
            }
    }
    return -1;
}
