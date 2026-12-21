// Slow gas exchange and click-driven bubble collapse on the periodic foam.
import { modX, modY, wrapX, wrapY } from "./domain.js";
import { flip, relax, sideCounts } from "./solver.js";
export function choosePoppable(n, links, random = Math.random) {
    const pool = Array.from({ length: n }, (_, c) => c).filter(c => !links.includes(c));
    const count = Math.round(pool.length / 3);
    for (let i = 0; i < count; i++) {
        const j = i + Math.floor(random() * (pool.length - i));
        [pool[i], pool[j]] = [pool[j], pool[i]];
    }
    return new Set(pool.slice(0, count));
}
/**
 * von Neumann's law in two dimensions: dA/dt = K (sides − 6).
 * The signed rates sum to zero on the torus. Bound coarsening to preserve
 * the layout, especially the titles. When a bound clips one side of the
 * exchange, scale the other to match, leaving six-sided cells unchanged.
 */
export function diffuse(F, base, initial, ids, links, seconds) {
    const sides = sideCounts(F), delta = new Float64Array(F.N);
    const step = 0.005 * F.ell ** 2 * seconds;
    let gain = 0, loss = 0;
    for (let c = 0; c < F.N; c++) {
        const a = initial[ids[c]], link = links.includes(c);
        const lower = a * (link ? 1 : 0.25), upper = a * (link ? 1.1 : 2.5);
        const d = step * (sides[c] - 6);
        if (d > 0) {
            delta[c] = Math.min(d, Math.max(0, upper - base[c]));
            gain += delta[c];
        }
        else if (d < 0) {
            delta[c] = Math.max(d, Math.min(0, lower - base[c]));
            loss -= delta[c];
        }
    }
    if (Math.min(gain, loss) < 1e-8)
        return false;
    for (let c = 0; c < F.N; c++) {
        const d = delta[c] * Math.min(1, delta[c] > 0 ? loss / gain : gain / loss);
        base[c] += d;
        F.A0[c] += d; // preserve the temporary hover offset
    }
    return true;
}
function boundary(F, c) {
    const edges = [];
    for (let e = 0; e < F.E; e++)
        if (F.el[e] === c || F.er[e] === c)
            edges.push(e);
    return edges;
}
/** Release area locally, in small steps so the solver can follow the retreating films. */
function shrink(F, base, c, fraction) {
    const edges = boundary(F, c);
    for (const areas of [base, F.A0]) {
        const released = areas[c] * fraction;
        areas[c] -= released;
        for (const e of edges)
            areas[F.el[e] === c ? F.er[e] : F.el[e]] += released / edges.length;
    }
}
// Shrink to ~3% of the resting area over about 200 ms at 60 Hz. Tie
// shrinkage to solver steps so a slow frame cannot invert a cell.
export const POP_STEPS = 12;
export function shrinkStep(F, base, c) {
    shrink(F, base, c, 0.26);
    relax(F, 12);
}
/** T2 transition: replace a tiny triangular bubble with one three-way junction. */
export function collapse(F, base, c) {
    const { vx, vy, e0, e1, el, er } = F;
    const length = (e) => Math.hypot(wrapX(vx[e1[e]] - vx[e0[e]]), wrapY(vy[e1[e]] - vy[e0[e]]));
    const sides = sideCounts(F);
    let edges = boundary(F, c);
    // A fast collapse can outrun the solver's usual short-film threshold.
    while (edges.length > 3) {
        edges.sort((a, b) => length(a) - length(b));
        if (!edges.some(e => flip(F, e, sides)))
            return null;
        edges = boundary(F, c);
    }
    if (edges.length !== 3)
        return null;
    const corners = edges.map(e => el[e] === c ? e0[e] : e1[e]);
    const [v, a, b] = corners;
    vx[v] = modX(vx[v] + (wrapX(vx[a] - vx[v]) + wrapX(vx[b] - vx[v])) / 3);
    vy[v] = modY(vy[v] + (wrapY(vy[a] - vy[v]) + wrapY(vy[b] - vy[v])) / 3);
    shrink(F, base, c, 1);
    // Compact the three removed films, two redundant vertices and one cell.
    const keepVertex = (_, i) => i !== a && i !== b;
    const keepCell = (_, i) => i !== c;
    const vertex = (i) => {
        if (i === a || i === b)
            i = v;
        return i - Number(i > a) - Number(i > b);
    };
    const cell = (i) => i > c ? i - 1 : i;
    const N = F.N - 1, V = F.V - 2, E = F.E - 3;
    const next = {
        ...F, N, V, E, vx: vx.filter(keepVertex), vy: vy.filter(keepVertex),
        p: F.p.filter(keepCell), A0: F.A0.filter(keepCell), A: F.A.filter(keepCell),
        e0: new Int32Array(E), e1: new Int32Array(E), el: new Int32Array(E), er: new Int32Array(E),
        ve: new Int32Array(3 * V), areaErr: Infinity,
    };
    const degree = new Int32Array(V);
    for (let e = 0, j = 0; e < F.E; e++) {
        if (edges.includes(e))
            continue;
        next.el[j] = cell(el[e]);
        next.er[j] = cell(er[e]);
        next.e0[j] = vertex(e0[e]);
        next.e1[j] = vertex(e1[e]);
        for (const u of [next.e0[j], next.e1[j]])
            next.ve[3 * u + degree[u]++] = j;
        j++;
    }
    return next;
}
