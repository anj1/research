// Seed patterns: structured starting states for the foam solver. Each returns
// non-overlapping weighted disks on the W × H torus. Lattices pick integer
// counts that fit the torus and absorb the small leftover strain.
import { W, H, wrapX, wrapY, gauss } from "./domain.js";
const SQ3 = Math.sqrt(3);
const pt = (x, y, pin = true, w = 0) => ({ x, y, w, pin });
const dist2 = (ax, ay, bx, by) => wrapX(ax - bx) ** 2 + wrapY(ay - by) ** 2;
/** Tiny seeded jitter so no four sites are exactly cocircular. */
function jitter(s, amount, rng) {
    for (const p of s) {
        p.x += (rng() - 0.5) * amount;
        p.y += (rng() - 0.5) * amount;
    }
    return s;
}
/**
 * Triangular lattice of sites (Voronoi = honeycomb) filling x ∈ [x0, x1), y ∈ [y0, y1)
 * with spacing ≈ a. With the full width/height it is periodic on the torus
 * (row count is then kept even so the stagger wraps).
 */
function hexLattice(a, x0 = 0, x1 = W, y0 = 0, y1 = H) {
    const fullH = y0 === 0 && y1 === H;
    const nx = Math.max(1, Math.round((x1 - x0) / a));
    let ny = Math.max(1, Math.round((y1 - y0) / (a * SQ3 / 2)));
    if (fullH && ny % 2)
        ny++;
    const ax = (x1 - x0) / nx, ay = (y1 - y0) / ny;
    const out = [];
    for (let j = 0; j < ny; j++)
        for (let i = 0; i < nx; i++)
            out.push(pt(x0 + (i + 0.25 + 0.5 * (j % 2)) * ax, y0 + (j + 0.5) * ay));
    return out;
}
/**
 * Maximal random sequential addition inside `inside`, with local spacing ℓ(x, y),
 * avoiding the seeds already in `existing`. Min distance 0.83ℓ gives ≈ 1/ℓ² sites
 * per unit area at jamming.
 */
function rsa(inside, ell, existing, rng) {
    const out = [];
    const all = existing.slice();
    let fails = 0;
    while (fails < 3000) {
        const x = rng() * W, y = rng() * H;
        if (!inside(x, y))
            continue;
        const lx = ell(x, y);
        let ok = true;
        for (const p of all) {
            const d = 0.83 * 0.5 * (lx + ell(p.x, p.y));
            if (dist2(x, y, p.x, p.y) < d * d) {
                ok = false;
                break;
            }
        }
        if (ok) {
            const s = pt(x, y, false);
            out.push(s);
            all.push(s);
            fails = 0;
        }
        else
            fails++;
    }
    return out;
}
/** The original generator: polydisperse random sequential addition of disks, as Voronoi sites. */
function polydisperse(n, poly, rng) {
    // log-normal radii, largest placed first, scaled to ~40% area coverage
    const r = Array.from({ length: n }, () => Math.exp(poly * gauss(rng))).sort((a, b) => b - a);
    const scale = Math.sqrt((0.4 * W * H) / (Math.PI * r.reduce((s, v) => s + v * v, 0)));
    const xs = [], ys = [], rs = [];
    for (const r0 of r) {
        let rk = r0 * scale;
        let placed = false;
        while (!placed) {
            for (let t = 0; t < 300 && !placed; t++) {
                const x = rng() * W, y = rng() * H;
                let ok = true;
                for (let j = 0; j < xs.length; j++) {
                    const m = rk + rs[j];
                    if (dist2(x, y, xs[j], ys[j]) < m * m) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    xs.push(x);
                    ys.push(y);
                    rs.push(rk);
                    placed = true;
                }
            }
            rk *= 0.92; // shrink the disk if there was no room
        }
    }
    return xs.map((x, i) => pt(x, ys[i], false));
}
const spacing = (n) => Math.sqrt((W * H) / n);
export const PATTERNS = [
    {
        id: "random",
        label: "Random foam",
        blurb: "Polydisperse random disks, Lloyd-smoothed, with random pressures. The 'polydispersity' slider sets the spread of sizes.",
        defaults: { n: 110, strength: 0.7, model: "random", lloyd: 2 },
        seeds: (n, poly, rng) => polydisperse(n, poly, rng),
    },
    {
        id: "honeycomb",
        label: "Honeycomb",
        blurb: "A perfect hexagonal lattice: already at equilibrium, except where the link bubble push it aside.",
        defaults: { n: 180, strength: 0, model: "laplace", lloyd: 0 },
        seeds: (n, _p, rng) => jitter(hexLattice(spacing(n) * Math.sqrt(2 / SQ3)), 1e-3 * spacing(n), rng),
    },
    {
        id: "rim",
        label: "Honeycomb rim, random core",
        blurb: "Crystalline near the edges of the screen, disordered in the middle. Watch where the order gives way.",
        defaults: { n: 160, strength: 0, model: "laplace", lloyd: 3 },
        seeds: (n, _p, rng) => {
            const ell = spacing(n);
            const inCore = (x, y) => ((x - W / 2) / (0.3 * W)) ** 2 + ((y - H / 2) / (0.3 * H)) ** 2 < 1;
            const rim = jitter(hexLattice(ell * Math.sqrt(2 / SQ3)), 1e-3 * ell, rng).filter(s => !inCore(s.x, s.y));
            return rim.concat(rsa(inCore, () => ell, rim, rng));
        },
    },
    {
        id: "bilayer",
        label: "Fine / coarse bilayer",
        blurb: "A fine honeycomb below, a coarse one (1.8× the spacing) above. The solver works out the boundary between them.",
        defaults: { n: 150, strength: 0, model: "laplace", lloyd: 0 },
        seeds: (n, _p, rng) => {
            // choose the fine spacing so the total cell count is about n
            const af = Math.sqrt((W * H * (1 + 1 / 3.24)) / (SQ3 * n));
            const fine = hexLattice(af, 0, W, H / 2, H), coarse = hexLattice(1.8 * af, 0, W, 0, H / 2);
            return jitter(fine.concat(coarse), 1e-3 * af, rng);
        },
    },
    {
        id: "flaws",
        label: "Crystal flaws",
        blurb: "A honeycomb with a dislocation pair near the bottom (two 5–7 defects at the ends of a row of slipped cells) and a missing cell (a vacancy) on the left. Coloured by side count: orange = 5, blue = 7.",
        defaults: { n: 200, strength: 0, model: "laplace", lloyd: 0, tint: "sides" },
        seeds: (n, _p, rng) => {
            const a = spacing(n) * Math.sqrt(2 / SQ3);
            const lat = hexLattice(a);
            const nx = Math.max(1, Math.round(W / a)), ax = W / nx;
            let ny = Math.max(2, Math.round(H / (a * SQ3 / 2)));
            if (ny % 2)
                ny++;
            const ay = H / ny;
            // Edge-dislocation dipole: Burgers vector ±(ax, 0), cores on a glide line
            // between two rows. Isotropic displacement field with ν = 1/3; the branch
            // cuts of θ cancel outside the segment between the cores, and inside it
            // the lattice has slipped by exactly one spacing.
            const nu = 1 / 3, y0 = Math.round(0.88 * ny) * ay; // between two rows
            const cores = [{ x: 0.25 * W, s: 1 }, { x: 0.75 * W, s: -1 }];
            const out = lat.map(p => {
                let ux = 0, uy = 0;
                for (const c of cores) {
                    const x = p.x - c.x, y = wrapY(p.y - y0), r2 = x * x + y * y || 1e-9, bb = (c.s * ax) / (2 * Math.PI);
                    ux += bb * (Math.atan2(y, x) + (x * y) / (2 * (1 - nu) * r2));
                    uy -= bb * (((1 - 2 * nu) / (4 * (1 - nu))) * Math.log(r2) + (x * x - y * y) / (4 * (1 - nu) * r2));
                }
                return pt(p.x + ux, p.y + uy);
            });
            // vacancy: drop the site nearest (0.1 W, 0.3 H)
            let best = 0, bd = Infinity;
            out.forEach((s, i) => { const d = dist2(s.x, s.y, 0.1 * W, 0.3 * H); if (d < bd) {
                bd = d;
                best = i;
            } });
            out.splice(best, 1);
            return jitter(out, 1e-3 * a, rng);
        },
    },
    {
        id: "hexsquare",
        label: "Hex | square",
        blurb: "Hexagonal lattice on the left, square lattice on the right, same cell area. Four films can't meet at a point in a foam (Plateau), so the square side breaks into a staggered three-way network.",
        defaults: { n: 180, strength: 0, model: "laplace", lloyd: 0 },
        seeds: (n, _p, rng) => {
            const ell = spacing(n), a = ell * Math.sqrt(2 / SQ3);
            const hex = jitter(hexLattice(a, 0, W / 2, 0, H), 1e-3 * ell, rng);
            const nx = Math.max(1, Math.round(W / 2 / ell)), ny = Math.max(1, Math.round(H / ell));
            const sx = W / 2 / nx, sy = H / ny, sq = [];
            for (let j = 0; j < ny; j++)
                for (let i = 0; i < nx; i++)
                    sq.push(pt(W / 2 + (i + 0.5) * sx, (j + 0.5) * sy));
            return hex.concat(jitter(sq, 0.04 * ell, rng));
        },
    },
    {
        id: "octagons",
        label: "Octagons & squares (4.8.8)",
        blurb: "A weighted (power) diagram of big and small disks gives the truncated square tiling. The squares have to bulge to make 120° corners.",
        defaults: { n: 200, strength: 0, model: "laplace", lloyd: 0 },
        seeds: (n, _p, rng) => {
            const b0 = Math.sqrt((2 * W * H) / n);
            const nx = Math.max(1, Math.round(W / b0)), ny = Math.max(1, Math.round(H / b0));
            const bx = W / nx, by = H / ny, b = Math.min(bx, by);
            // power bisector between big and small sites lands at the octagon's inradius b/2
            const wBig = b * b * (Math.SQRT1_2 - 0.5);
            const out = [];
            for (let j = 0; j < ny; j++)
                for (let i = 0; i < nx; i++) {
                    out.push(pt(i * bx + bx / 4, j * by + by / 4, true, wBig));
                    out.push(pt((i + 0.5) * bx + bx / 4, (j + 0.5) * by + by / 4, true, 0));
                }
            return jitter(out, 1e-3 * b, rng);
        },
    },
    {
        id: "grains",
        label: "Grain boundary",
        blurb: "Two honeycomb crystals tilted ±10.9° (a 21.8° misorientation, the Σ7 coincidence boundary), meeting along vertical seams.",
        defaults: { n: 180, strength: 0, model: "laplace", lloyd: 0 },
        seeds: (n, _p, rng) => {
            // lattice vector v = −2·a1 + 6·a2 = a(1, 3√3) is made vertical, so each grain is H-periodic
            const vlen = Math.sqrt(28), q = Math.max(1, Math.round(H / (vlen * spacing(n) * Math.sqrt(2 / SQ3))));
            const a = H / (vlen * q), alpha = Math.atan2(1, 3 * SQ3);
            const grain = (beta, x0, x1) => {
                const c = Math.cos(beta), s = Math.sin(beta), out = [];
                const R = Math.ceil((Math.hypot(W, H) / a) * 1.2);
                for (let j = -R; j <= R; j++)
                    for (let i = -R; i <= R; i++) {
                        const lx = a * (i + j / 2), ly = a * (j * SQ3 / 2);
                        const x = W / 2 + c * lx - s * ly, y = H / 2 + s * lx + c * ly;
                        if (x >= x0 && x < x1 && y >= 0 && y < H)
                            out.push(pt(x, y));
                    }
                return out;
            };
            const left = grain(alpha, 0, W / 2), right = grain(-alpha, W / 2, W);
            // drop sites crowding the seams (x = W/2 and the wrap at x = 0)
            const keep = right.filter(r => left.every(l => dist2(l.x, l.y, r.x, r.y) > (0.6 * a) ** 2));
            return jitter(left.concat(keep), 1e-3 * a, rng);
        },
    },
    {
        id: "gradient",
        label: "Size gradient",
        blurb: "Random cells whose size swells smoothly from fine at the top and bottom edges to coarse in the middle.",
        defaults: { n: 140, strength: 0.4, model: "laplace", lloyd: 1 },
        seeds: (n, _p, rng) => {
            const amp = 0.5, l0 = Math.sqrt((W * H) / (n * (1 - amp * amp) ** 1.5));
            return rsa(() => true, (_x, y) => l0 * (1 - amp * Math.cos((2 * Math.PI * y) / H)), [], rng);
        },
    },
];
export const patternById = (id) => PATTERNS.find(p => p.id === id) ?? PATTERNS[0];
