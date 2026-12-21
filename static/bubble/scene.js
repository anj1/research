// Assemble a scene: pattern seeds + link bubbles → mesh → pressures → foam.
// DOM-free, so the headless check script can use it too.
import { W, H, setDomain, mulberry32 } from "./foam/domain.js";
import { makeMesh } from "./foam/mesh.js";
import { foamFromMesh, makePressures } from "./foam/solver.js";
import { patternById } from "./foam/patterns.js";
import { layoutLinks, withLinks } from "./links.js";
export function buildScene(P) {
    setDomain(P.aspect);
    const pattern = patternById(P.pattern);
    const ell = Math.sqrt((W * H) / P.n);
    for (let tries = 0; tries < 6; tries++) {
        const rng = mulberry32(P.seed + 7919 * tries);
        const disks = layoutLinks(mulberry32(P.seed * 31 + 1), ell, P.pxPerUnit);
        const { seeds, cells } = withLinks(pattern.seeds(P.n, P.poly, rng), disks, ell);
        const mesh = makeMesh(seeds, P.lloyd);
        const p = makePressures(mesh, P.model, P.pseed);
        // big bubbles have the lowest pressure, so their neighbours bow gently into them
        const lo = Math.min(...p.filter((_, i) => !cells.includes(i)));
        for (const c of cells)
            p[c] = lo - 0.25;
        const foam = foamFromMesh(mesh, p, P.strength);
        if (foam) {
            // link bubbles keep their full (uncurved) power-cell area as the target, so
            // inward-bulging neighbours can't shrink them; the rest share what is left
            let linkA = 0, restA = 0;
            for (const c of cells) {
                foam.A0[c] = mesh.area[c];
                linkA += mesh.area[c];
            }
            for (let c = 0; c < foam.N; c++)
                if (!cells.includes(c))
                    restA += foam.A0[c];
            const k = (W * H - linkA) / restA;
            for (let c = 0; c < foam.N; c++)
                if (!cells.includes(c))
                    foam.A0[c] *= k;
            foam.A.set(foam.A0);
            return { mesh, foam, linkCells: cells };
        }
        // a degenerate triangulation is rare; jitter differently and retry
    }
    throw new Error("could not build a foam for these parameters");
}
