// Topology: periodic regular (weighted Delaunay) triangulation, by Bowyer–Watson
// on the seeds and their periodic copies near the border. Its dual is the power
// diagram: cell i = { x : |x − p_i|² − w_i ≤ |x − p_j|² − w_j ∀ j }. With all
// weights zero this is the ordinary Delaunay / Voronoi pair.
//
// Seeds are always non-overlapping disks (w = r²). A point inside disk i has
// negative power to i and non-negative power to every other disk, so each
// power cell contains its own disk and no seed is ever redundant.
import { W, H, modX, modY } from "./domain.js";
/** Power centre of three weighted points, and its power radius² relative to them. */
export function powerCentre(ax, ay, aw, bx, by, bw, cx, cy, cw) {
    const bx_ = bx - ax, by_ = by - ay, cx_ = cx - ax, cy_ = cy - ay;
    const d = 2 * (bx_ * cy_ - by_ * cx_);
    const b2 = bx_ * bx_ + by_ * by_ + aw - bw, c2 = cx_ * cx_ + cy_ * cy_ + aw - cw;
    const ux = (cy_ * b2 - by_ * c2) / d, uy = (bx_ * c2 - cx_ * b2) / d;
    return [ax + ux, ay + uy, ux * ux + uy * uy - aw];
}
/** Weighted Bowyer–Watson. Returns a flat list of triangles (3 point indices each). */
export function delaunay(X, Y, Wt) {
    const n = X.length, S = 1e5, K = n + 3;
    const px = X.concat([-S, S, 0]), py = Y.concat([-S, -S, S]), pw = Wt.concat([0, 0, 0]);
    const mk = (a, b, c) => {
        const [x, y, r2] = powerCentre(px[a], py[a], pw[a], px[b], py[b], pw[b], px[c], py[c], pw[c]);
        return { a, b, c, x, y, r2 };
    };
    let tris = [mk(n, n + 1, n + 2)];
    const cnt = new Map();
    const add = (u, v) => {
        const k = u < v ? u * K + v : v * K + u;
        cnt.set(k, (cnt.get(k) || 0) + 1);
    };
    for (let i = 0; i < n; i++) {
        const x = px[i], y = py[i], w = pw[i];
        const keep = [];
        cnt.clear();
        for (const t of tris) {
            const dx = x - t.x, dy = y - t.y;
            if (dx * dx + dy * dy - w < t.r2) {
                add(t.a, t.b);
                add(t.b, t.c);
                add(t.c, t.a);
            }
            else
                keep.push(t);
        }
        for (const [k, c] of cnt)
            if (c === 1)
                keep.push(mk(Math.floor(k / K), k % K, i));
        tris = keep;
    }
    const out = [];
    for (const t of tris)
        if (t.a < n && t.b < n && t.c < n)
            out.push(t.a, t.b, t.c);
    return out;
}
export function buildMesh(seeds) {
    const N = seeds.length, ell = Math.sqrt((W * H) / N);
    const mx = Math.min(W, 3.5 * ell), my = Math.min(H, 3.5 * ell);
    const X = seeds.map(s => s.x), Y = seeds.map(s => s.y), Wt = seeds.map(s => s.w), own = seeds.map((_, i) => i);
    for (let ox = -1; ox <= 1; ox++)
        for (let oy = -1; oy <= 1; oy++) {
            if (!ox && !oy)
                continue;
            for (let i = 0; i < N; i++) {
                const x = seeds[i].x + ox * W, y = seeds[i].y + oy * H;
                if (x > -mx && x < W + mx && y > -my && y < H + my) {
                    X.push(x);
                    Y.push(y);
                    Wt.push(seeds[i].w);
                    own.push(i);
                }
            }
        }
    const T = delaunay(X, Y, Wt);
    const nt = T.length / 3, K = X.length;
    const CX = [], CY = [];
    const edges = new Map();
    const around = Array.from({ length: N }, () => []);
    for (let t = 0; t < nt; t++) {
        const a = T[3 * t], b = T[3 * t + 1], c = T[3 * t + 2];
        const [x, y] = powerCentre(X[a], Y[a], Wt[a], X[b], Y[b], Wt[b], X[c], Y[c], Wt[c]);
        CX.push(x);
        CY.push(y);
        for (const [u, v] of [[a, b], [b, c], [c, a]]) {
            const k = u < v ? u * K + v : v * K + u;
            const e = edges.get(k);
            if (e)
                e.push(t);
            else
                edges.set(k, [t]);
        }
        for (const v of [a, b, c])
            if (v < N)
                around[v].push(t);
    }
    // cell polygons: vertices around each original site, sorted by angle about
    // their own mean (a weighted site can lie outside its power cell)
    const area = [], gx = [], gy = [], sides = [];
    for (let i = 0; i < N; i++) {
        const ar = around[i];
        let mxv = 0, myv = 0;
        for (const t of ar) {
            mxv += CX[t];
            myv += CY[t];
        }
        mxv /= ar.length || 1;
        myv /= ar.length || 1;
        const ts = ar.slice().sort((p, q) => Math.atan2(CY[p] - myv, CX[p] - mxv) - Math.atan2(CY[q] - myv, CX[q] - mxv));
        let A = 0, cx = 0, cy = 0;
        for (let j = 0; j < ts.length; j++) {
            const p = ts[j], q = ts[(j + 1) % ts.length];
            const cr = CX[p] * CY[q] - CX[q] * CY[p];
            A += cr;
            cx += (CX[p] + CX[q]) * cr;
            cy += (CY[p] + CY[q]) * cr;
        }
        A /= 2;
        area.push(Math.abs(A));
        gx.push(cx / (6 * A));
        gy.push(cy / (6 * A));
        sides.push(ts.length);
    }
    return { N, X, Y, Wt, own, T, CX, CY, K, edges, area, gx, gy, sides };
}
/** Build the mesh, moving the unpinned, unweighted seeds to their cell centroids `lloyd` times. */
export function makeMesh(seeds, lloyd) {
    let mesh = buildMesh(seeds);
    for (let k = 0; k < lloyd; k++) {
        if (seeds.every(s => s.pin || s.w > 0))
            break;
        seeds = seeds.map((s, i) => s.pin || s.w > 0 ? s : { ...s, x: modX(mesh.gx[i]), y: modY(mesh.gy[i]) });
        mesh = buildMesh(seeds);
    }
    return mesh;
}
