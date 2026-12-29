// Opening a link bubble: a radial warp of the foam's vertices about the bubble's centre.
// The bubble's own vertices scale by K; every other vertex is pushed out by the
// bubble's growth and squeezed radially by M < 1, so the neighbours flatten into
// crescents as the bubble swallows the screen. Each film keeps its bulge (the
// angle its arc subtends, κ·chord), so the bubble's films scale exactly and the
// rest follow their vertices smoothly. The foam itself is untouched, which is
// what makes the way back exact. DOM-free.
import { W, H, modX, modY } from "./foam/domain.js";
/**
 * Points along an outline (in its unwrapped frame, shifted by dx, dy), n per
 * film. Each film is the quadratic through its arc midpoint, as in the tint map.
 */
export function outlinePoints(o, n, dx = 0, dy = 0) {
    const xs = [], ys = [], m = o.x.length;
    for (let i = 0; i < m; i++) {
        const j = (i + 1) % m;
        const x0 = o.x[i] + dx, y0 = o.y[i] + dy, ex = o.x[j] - o.x[i], ey = o.y[j] - o.y[i];
        const sin = o.k[i] * Math.hypot(ex, ey) / 2;
        const bend = sin / (1 + Math.sqrt(Math.max(0, 1 - sin * sin)));
        const qx = x0 + ex / 2 + ey * bend, qy = y0 + ey / 2 - ex * bend;
        for (let s = 0; s < n; s++) {
            const t = s / n, u = 1 - t;
            xs.push(u * u * x0 + 2 * u * t * qx + t * t * (x0 + ex));
            ys.push(u * u * y0 + 2 * u * t * qy + t * t * (y0 + ey));
        }
    }
    return { xs, ys };
}
/**
 * The warp for one bubble outline, about its centroid. The boundary is the
 * polygon through the bubble's vertices (star-shaped about the centroid), so
 * those vertices sit exactly on it. Call setK() before mapping points.
 */
export function makeWarp(o) {
    const sx = modX(o.cx) - o.cx, sy = modY(o.cy) - o.cy; // the copy whose centre is on the torus
    const cx = o.cx + sx, cy = o.cy + sy;
    const px = o.x.map(x => x + sx), py = o.y.map(y => y + sy), n = px.length;
    // inscribed radius of the real (curved) cell, for the K that covers the screen
    const { xs, ys } = outlinePoints(o, 8, sx, sy);
    let rmin = Infinity;
    for (let i = 0; i < xs.length; i++)
        rmin = Math.min(rmin, Math.hypot(xs[i] - cx, ys[i] - cy));
    /** Distance from the centre to the polygon along the unit direction (ux, uy). */
    const boundary = (ux, uy) => {
        let best = Infinity;
        for (let i = 0; i < n; i++) {
            const j = (i + 1) % n, dx = px[j] - px[i], dy = py[j] - py[i];
            const den = ux * dy - uy * dx;
            if (Math.abs(den) < 1e-12)
                continue;
            const wx = px[i] - cx, wy = py[i] - cy;
            const t = (wx * dy - wy * dx) / den, s = (wx * uy - wy * ux) / den;
            if (t > 0 && s >= -1e-9 && s <= 1 + 1e-9 && t < best)
                best = t;
        }
        return Number.isFinite(best) ? best : rmin;
    };
    const w = {
        cx, cy, rmin, K: 1, M: 1,
        /** Inside scale K; the squeeze outside follows it. */
        setK(K) {
            w.K = K;
            w.M = K ** -0.6;
            return w;
        },
        /** K at which the bubble covers the rectangle [x0, x1] × [y0, y1] with `pad` to spare. */
        coverK(x0, y0, x1, y1, pad) {
            let d = 0;
            for (const x of [x0, x1])
                for (const y of [y0, y1])
                    d = Math.max(d, Math.hypot(x - cx, y - cy));
            return Math.max(1, (d + pad) / rmin);
        },
        point(x, y) {
            const dx = x - cx, dy = y - cy, r = Math.hypot(dx, dy);
            if (r < 1e-9 || w.K === 1)
                return [x, y];
            const b = boundary(dx / r, dy / r);
            const k = (r <= b ? w.K * r : w.K * b + w.M * (r - b)) / r;
            return [cx + dx * k, cy + dy * k];
        },
    };
    return w;
}
/** An outline with its vertices warped (shifted by dx, dy first). Films keep κ·chord. */
export function warpOutline(o, w, dx = 0, dy = 0) {
    const n = o.x.length, x = new Array(n), y = new Array(n), k = new Array(n);
    for (let i = 0; i < n; i++)
        [x[i], y[i]] = w.point(o.x[i] + dx, o.y[i] + dy);
    for (let i = 0; i < n; i++) {
        const j = (i + 1) % n;
        const L = Math.hypot(o.x[j] - o.x[i], o.y[j] - o.y[i]), L2 = Math.hypot(x[j] - x[i], y[j] - y[i]);
        k[i] = L2 > 1e-9 ? (o.k[i] * L) / L2 : 0;
    }
    return { ...o, x, y, k };
}
/**
 * Warp every film: move its ends, keep the angle its arc subtends. The arc's
 * radius and centre offset scale with its chord, on the same side as before.
 * Films that leave the picture are dropped.
 */
export function warpArcs(A, w) {
    const rows = [];
    for (let i = 0; i < A.n; i++) {
        const [ax, ay] = w.point(A.ax[i], A.ay[i]), [bx, by] = w.point(A.bx[i], A.by[i]);
        const dx = bx - ax, dy = by - ay, L2 = Math.hypot(dx, dy);
        // a minor arc stays within half a chord of its ends; 60 covers the film shading
        const e = L2 / 2 + 60;
        if (L2 < 1e-9 || Math.max(ax, bx) < -e || Math.min(ax, bx) > W + e || Math.max(ay, by) < -e || Math.min(ay, by) > H + e)
            continue;
        const R = A.R[i];
        if (R === 0) {
            rows.push([ax, ay, bx, by, 0, 0, 0, 0]);
            continue;
        }
        const ex = A.bx[i] - A.ax[i], ey = A.by[i] - A.ay[i], L = Math.hypot(ex, ey);
        // which side of the chord the centre was on, and how far from its midpoint
        const side = Math.sign(ex * (A.cy[i] - A.ay[i]) - ey * (A.cx[i] - A.ax[i]));
        const h = Math.sqrt(Math.max(0, R * R - (L * L) / 4)), f = L2 / L;
        const cx = ax + dx / 2 - (dy / L2) * side * h * f, cy = ay + dy / 2 + (dx / L2) * side * h * f;
        rows.push([ax, ay, bx, by, cx, cy, R * f, (ax - cx) * (by - cy) - (ay - cy) * (bx - cx)]);
    }
    const g = (j) => Float64Array.from(rows, r => r[j]);
    return { n: rows.length, ax: g(0), ay: g(1), bx: g(2), by: g(3), cx: g(4), cy: g(5), R: g(6), o: g(7) };
}
