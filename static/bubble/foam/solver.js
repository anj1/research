// Pressures, the foam network and its relaxation to Plateau equilibrium.
import { W, H, wrapX, wrapY, modX, modY, mulberry32, gauss } from "./domain.js";
export function standardize(p) {
    const m = p.reduce((a, b) => a + b, 0) / p.length;
    const sd = Math.sqrt(p.reduce((a, b) => a + (b - m) ** 2, 0) / p.length) || 1;
    return p.map(v => (v - m) / sd);
}
export function makePressures(mesh, model, seed) {
    const rng = mulberry32(seed);
    if (model === "random")
        return standardize(mesh.area.map(() => rng() * 2 - 1));
    // physically motivated alternatives: small bubble (Laplace) or few-sided
    // bubble (von Neumann) get higher pressure, plus some noise
    const base = standardize(model === "laplace" ? mesh.area.map(a => 1 / Math.sqrt(a)) : mesh.sides.map(s => 6 - s));
    return standardize(base.map(v => v + 0.35 * gauss(rng)));
}
export function cloneFoam(F) {
    return {
        ...F, vx: F.vx.slice(), vy: F.vy.slice(), e0: F.e0.slice(), e1: F.e1.slice(),
        el: F.el.slice(), er: F.er.slice(), ve: F.ve.slice(), p: F.p.slice(), A0: F.A0.slice(), A: F.A.slice(),
    };
}
export function foamFromMesh(m, p, strength) {
    const { X, Y, own, T, CX, CY, K, N } = m;
    const rel = (sites) => {
        const s = sites.map(i => [own[i], Math.round((X[i] - X[own[i]]) / W), Math.round((Y[i] - Y[own[i]]) / H)])
            .sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
        return s.map(([o, x, y]) => `${o},${x - s[0][1]},${y - s[0][2]}`).join(";");
    };
    const tri = (t) => [T[3 * t], T[3 * t + 1], T[3 * t + 2]];
    const vid = new Map();
    const canon = [];
    for (let t = 0; t < CX.length; t++) {
        if (CX[t] < 0 || CX[t] >= W || CY[t] < 0 || CY[t] >= H)
            continue;
        const k = rel(tri(t));
        if (!vid.has(k)) {
            vid.set(k, canon.length);
            canon.push(t);
        }
    }
    const V = canon.length;
    if (V !== 2 * N)
        return null;
    const vx = new Float64Array(V), vy = new Float64Array(V);
    const e0 = [], e1 = [], el = [], er = [];
    const seen = new Set();
    for (let a = 0; a < V; a++) {
        const t = canon[a], vs = tri(t);
        vx[a] = modX(CX[t]);
        vy[a] = modY(CY[t]);
        for (let j = 0; j < 3; j++) {
            const u = vs[j], v = vs[(j + 1) % 3];
            const ek = rel([u, v]);
            if (seen.has(ek))
                continue;
            const ts = m.edges.get(u < v ? u * K + v : v * K + u);
            if (ts.length !== 2)
                return null;
            const tn = ts[0] === t ? ts[1] : ts[0];
            const b = vid.get(rel(tri(tn)));
            if (b === undefined)
                return null;
            seen.add(ek);
            const dx = CX[tn] - CX[t], dy = CY[tn] - CY[t];
            const left = dx * (Y[u] - CY[t]) - dy * (X[u] - CX[t]) > 0 ? u : v;
            e0.push(a);
            e1.push(b);
            el.push(own[left]);
            er.push(own[left === u ? v : u]);
        }
    }
    const E = e0.length;
    if (E !== 3 * N)
        return null;
    const ve = new Int32Array(3 * V).fill(-1), fill = new Int32Array(V);
    for (let e = 0; e < E; e++)
        for (const v of [e0[e], e1[e]]) {
            if (fill[v] > 2)
                return null;
            ve[3 * v + fill[v]++] = e;
        }
    const ell = Math.sqrt((W * H) / N);
    const F = {
        N, V, E, ell, vx, vy, e0: Int32Array.from(e0), e1: Int32Array.from(e1),
        el: Int32Array.from(el), er: Int32Array.from(er), ve,
        p: Float64Array.from(p, v => (strength * v) / ell),
        A0: new Float64Array(N), A: new Float64Array(N), iter: 0, t1: 0, maxF: 0, areaErr: 0,
    };
    // the starting (pressure-curved) areas become the targets, floored so that
    // strongly squeezed cells keep a sensible size
    areas(F, F.A0);
    for (let c = 0; c < N; c++)
        F.A0[c] = Math.min(2.5 * m.area[c], Math.max(F.A0[c], 0.4 * m.area[c]));
    const total = F.A0.reduce((a, b) => a + b, 0);
    for (let c = 0; c < N; c++)
        F.A0[c] *= (W * H) / total; // the cells must tile the torus
    F.A.set(F.A0);
    return F;
}
// Step sizes, tuned across all patterns: pressure gain (per unit dA/dp), and
// the vertex step as a fraction of the cell size and of the shortest film at
// that vertex. Instability sets in around hl ≈ 0.45.
const GAIN = 0.4, HMAX = 0.08, HL = 0.3;
export const MAXHALF = 0.9; // cap on κL/2 = sin(half the angle an arc subtends)
/** Signed half-angle φ of film e: sin φ = κL/2, κ = p_left − p_right. */
export function halfAngle(F, e, L) {
    const s = ((F.p[F.el[e]] - F.p[F.er[e]]) * L) / 2;
    return Math.asin(s > MAXHALF ? MAXHALF : s < -MAXHALF ? -MAXHALF : s);
}
/** Cell areas: polygon (shoelace, minimum image) plus the circular segments. */
export function areas(F, out) {
    const { vx, vy, e0, e1, el, er, N } = F;
    out.fill(0);
    const rx = new Float64Array(N).fill(NaN), ry = new Float64Array(N);
    for (let e = 0; e < F.E; e++) {
        const a = e0[e], b = e1[e];
        const dx = wrapX(vx[b] - vx[a]), dy = wrapY(vy[b] - vy[a]), L = Math.hypot(dx, dy);
        for (const c of [el[e], er[e]]) {
            if (isNaN(rx[c])) {
                rx[c] = vx[a];
                ry[c] = vy[a];
            }
            const ax = wrapX(vx[a] - rx[c]), ay = wrapY(vy[a] - ry[c]);
            const cr = (ax * (ay + dy) - ay * (ax + dx)) / 2;
            out[c] += c === el[e] ? cr : -cr;
        }
        const phi = halfAngle(F, e, L);
        if (phi !== 0 && L > 0) {
            const R = L / (2 * Math.abs(Math.sin(phi))), th = 2 * Math.abs(phi);
            const seg = (R * R * (th - Math.sin(th))) / 2;
            // the film bulges into the low-pressure cell
            if (phi > 0) {
                out[el[e]] += seg;
                out[er[e]] -= seg;
            }
            else {
                out[el[e]] -= seg;
                out[er[e]] += seg;
            }
        }
    }
}
/**
 * Unit tangents of every film at both ends, pointing along the film away from
 * the vertex: t0 at e0, t1 at e1. The tension force on a vertex is Σ t.
 */
export function tangents(F, t, len) {
    const { vx, vy, e0, e1 } = F;
    for (let e = 0; e < F.E; e++) {
        const dx = wrapX(vx[e1[e]] - vx[e0[e]]), dy = wrapY(vy[e1[e]] - vy[e0[e]]);
        const L = Math.hypot(dx, dy) || 1e-12, ux = dx / L, uy = dy / L, nx = -uy, ny = ux;
        const phi = halfAngle(F, e, L), c = Math.cos(phi), s = Math.sin(phi);
        t[4 * e] = c * ux - s * nx;
        t[4 * e + 1] = c * uy - s * ny;
        t[4 * e + 2] = -c * ux - s * nx;
        t[4 * e + 3] = -c * uy - s * ny;
        len[e] = L;
    }
}
/** T1 neighbour swap on a vanishing film e. Returns false if it would leave a 2-sided cell. */
export function flip(F, e, sides) {
    const a = F.e0[e], b = F.e1[e], L = F.el[e], R = F.er[e];
    const other = (v) => [0, 1, 2].map(j => F.ve[3 * v + j]).filter(x => x !== e);
    const borders = (x, c) => F.el[x] === c || F.er[x] === c;
    const [a1, a2] = other(a), [b1, b2] = other(b);
    const aL = borders(a1, L) ? a1 : a2, aR = aL === a1 ? a2 : a1;
    const bL = borders(b1, L) ? b1 : b2, bR = bL === b1 ? b2 : b1;
    const cA = F.el[aL] === L ? F.er[aL] : F.el[aL];
    const cB = F.el[bL] === L ? F.er[bL] : F.el[bL];
    if (sides[L] <= 3 || sides[R] <= 3 || cA === cB)
        return false;
    // aR moves from a to b, bL moves from b to a
    const setEnd = (x, from, to) => { if (F.e0[x] === from)
        F.e0[x] = to;
    else
        F.e1[x] = to; };
    const swapIn = (v, x, y) => { for (let j = 0; j < 3; j++)
        if (F.ve[3 * v + j] === x)
            F.ve[3 * v + j] = y; };
    setEnd(aR, a, b);
    setEnd(bL, b, a);
    swapIn(a, aR, bL);
    swapIn(b, bL, aR);
    // new film is perpendicular to the old one: a now sits on L's side, b on R's
    const dx = wrapX(F.vx[b] - F.vx[a]), dy = wrapY(F.vy[b] - F.vy[a]), l = Math.hypot(dx, dy) || 1e-12;
    const mx = F.vx[a] + dx / 2, my = F.vy[a] + dy / 2, nx = -dy / l, ny = dx / l, h = 0.05 * Math.sqrt(Math.min(F.A0[L], F.A0[R], F.A0[cA], F.A0[cB]));
    F.vx[a] = modX(mx + nx * h);
    F.vy[a] = modY(my + ny * h);
    F.vx[b] = modX(mx - nx * h);
    F.vy[b] = modY(my - ny * h);
    F.el[e] = cB;
    F.er[e] = cA;
    sides[L]--;
    sides[R]--;
    sides[cA]++;
    sides[cB]++;
    F.t1++;
    return true;
}
const scratchOf = new WeakMap();
function scratch(F) {
    let S = scratchOf.get(F);
    if (!S) {
        const { E, V, N } = F;
        S = {
            dx: new Float64Array(E), dy: new Float64Array(E), len: new Float64Array(E),
            fx: new Float64Array(V), fy: new Float64Array(V), lmin: new Float64Array(V),
            stiff: new Float64Array(N), refX: new Float64Array(N), refY: new Float64Array(N), mark: new Int32Array(N),
            sqA0: Float64Array.from(F.A0, Math.sqrt), sides: new Int32Array(N), tag: 0,
        };
        scratchOf.set(F, S);
    }
    return S;
}
/**
 * Relaxation to mechanical equilibrium at fixed cell areas (Uzawa iteration):
 *   vertices move along their net tension  Σ t  (zero ⇔ 120° junctions),
 *   pressures rise in cells that are too small and fall in cells too large,
 *   films stay circular arcs with κ = Δp, and vanishing films undergo T1 swaps.
 *
 * Each step is two passes over the films. Pass 1 computes the geometry, the
 * stiffness and the areas; pass 2 the tangents with the updated pressures.
 * With sin φ = s = κL/2, cos φ = √(1 − s²), so only the segment area needs
 * an asin.
 */
export function relax(F, steps) {
    const S = scratch(F);
    const { E, V, N, vx, vy, e0, e1, el, er, p, A, A0, ell } = F;
    const { dx: DX, dy: DY, len, fx, fy, lmin, stiff, refX, refY, mark, sqA0, sides } = S;
    sides.fill(0);
    for (let e = 0; e < E; e++) {
        sides[el[e]]++;
        sides[er[e]]++;
    }
    for (let c = 0; c < N; c++)
        sqA0[c] = Math.sqrt(A0[c]); // targets can change between calls (hover)
    for (let st = 0; st < steps; st++) {
        // pass 1: geometry, stiffness dA/dp ≈ Σ L³/12, and areas (polygon + circular segments)
        const tag = ++S.tag;
        stiff.fill(0);
        A.fill(0);
        for (let e = 0; e < E; e++) {
            const a = e0[e], b = e1[e], l = el[e], r = er[e];
            const ax0 = vx[a], ay0 = vy[a];
            const dx = wrapX(vx[b] - ax0), dy = wrapY(vy[b] - ay0), L = Math.sqrt(dx * dx + dy * dy);
            DX[e] = dx;
            DY[e] = dy;
            len[e] = L;
            const l3 = (L * L * L) / 12;
            stiff[l] += l3;
            stiff[r] += l3;
            if (mark[l] !== tag) {
                mark[l] = tag;
                refX[l] = ax0;
                refY[l] = ay0;
            }
            if (mark[r] !== tag) {
                mark[r] = tag;
                refX[r] = ax0;
                refY[r] = ay0;
            }
            let qx = wrapX(ax0 - refX[l]), qy = wrapY(ay0 - refY[l]);
            A[l] += (qx * dy - qy * dx) / 2;
            qx = wrapX(ax0 - refX[r]);
            qy = wrapY(ay0 - refY[r]);
            A[r] -= (qx * dy - qy * dx) / 2;
            let s = ((p[l] - p[r]) * L) / 2;
            if (s !== 0 && L > 0) {
                s = s > MAXHALF ? MAXHALF : s < -MAXHALF ? -MAXHALF : s;
                const as = Math.abs(s);
                // R = L/(2|s|), θ = 2 asin|s|, segment = R²(θ − sin θ)/2 with sin θ = 2|s|√(1 − s²)
                const seg = ((L * L) / (8 * as * as)) * (2 * Math.asin(as) - 2 * as * Math.sqrt(1 - as * as));
                // the film bulges into the low-pressure cell
                if (s > 0) {
                    A[l] += seg;
                    A[r] -= seg;
                }
                else {
                    A[l] -= seg;
                    A[r] += seg;
                }
            }
        }
        let mean = 0, aerr = 0;
        for (let c = 0; c < N; c++) {
            const d = A0[c] - A[c];
            p[c] += (GAIN * d) / (stiff[c] > 1e-9 ? stiff[c] : 1e-9);
            mean += p[c];
            const rel = Math.abs(d) / A0[c];
            if (rel > aerr)
                aerr = rel;
        }
        mean /= N;
        for (let c = 0; c < N; c++)
            p[c] -= mean;
        // pass 2: unit tangents at both ends (pointing away from the vertex) with the new pressures
        fx.fill(0);
        fy.fill(0);
        lmin.fill(Infinity);
        for (let e = 0; e < E; e++) {
            const a = e0[e], b = e1[e], L = len[e], Lt = L || 1e-12;
            const ux = DX[e] / Lt, uy = DY[e] / Lt;
            let s = ((p[el[e]] - p[er[e]]) * Lt) / 2;
            s = s > MAXHALF ? MAXHALF : s < -MAXHALF ? -MAXHALF : s;
            const c = Math.sqrt(1 - s * s);
            // t0 = c·u − s·n, t1 = −c·u − s·n with n = (−uy, ux)
            fx[a] += c * ux + s * uy;
            fy[a] += c * uy - s * ux;
            fx[b] += -c * ux + s * uy;
            fy[b] += -c * uy - s * ux;
            if (L < lmin[a])
                lmin[a] = L;
            if (L < lmin[b])
                lmin[b] = L;
        }
        let maxF2 = 0;
        const hmax = HMAX * ell;
        for (let v = 0; v < V; v++) {
            const hl = HL * lmin[v], h = hl < hmax ? hl : hmax, gx = fx[v], gy = fy[v];
            vx[v] = modX(vx[v] + h * gx);
            vy[v] = modY(vy[v] + h * gy);
            const f2 = gx * gx + gy * gy;
            if (f2 > maxF2)
                maxF2 = f2;
        }
        // T1 when a film is short compared with the cells beside it
        for (let e = 0; e < E; e++) {
            const ql = sqA0[el[e]], qr = sqA0[er[e]];
            if (len[e] < 0.04 * (ql < qr ? ql : qr))
                flip(F, e, sides);
        }
        F.maxF = Math.sqrt(maxF2);
        F.areaErr = aerr;
        F.iter++;
    }
}
/** Mean |angle − 120°| over all vertices, in degrees. */
export function angleError(F) {
    const t = new Float64Array(4 * F.E), len = new Float64Array(F.E);
    tangents(F, t, len);
    let sum = 0;
    for (let v = 0; v < F.V; v++) {
        const angs = [0, 1, 2].map(j => {
            const e = F.ve[3 * v + j], o = F.e0[e] === v ? 0 : 2;
            return Math.atan2(t[4 * e + o + 1], t[4 * e + o]);
        }).sort((x, y) => x - y);
        const gaps = [angs[1] - angs[0], angs[2] - angs[1], 2 * Math.PI - angs[2] + angs[0]];
        for (const g of gaps)
            sum += Math.abs(g - (2 * Math.PI) / 3);
    }
    return ((sum / (3 * F.V)) * 180) / Math.PI;
}
export const converged = (F) => F.iter > 0 && F.maxF < 2e-3 && F.areaErr < 1e-4;
/** Number of films around each cell. */
export function sideCounts(F) {
    const sides = new Int32Array(F.N);
    for (let e = 0; e < F.E; e++) {
        sides[F.el[e]]++;
        sides[F.er[e]]++;
    }
    return sides;
}
