// The link bubble: big cells near the middle of the foam that lead to sub-pages.
import { W, H, wrapX, wrapY } from "./foam/domain.js";
import { svgPath } from "./foam/arcs.js";
// Use the plain HTML navigation as the source for both the layout and the labels.
const LINKS = Array.from(document.querySelectorAll("#directory a"), link => ({
    title: link.textContent,
    href: link.getAttribute("href"),
    size: Number(link.dataset.size || 1)
}));
/**
 * Centres and radii of the link disks: a seeded, jittered ring around the
 * middle, pushed apart until they clear each other by about one cell.
 * `pxPerUnit` (screen pixels per world unit) keeps the bubble big enough to
 * hold their titles on small screens.
 */
export function layoutLinks(rng, ell, pxPerUnit = 1.3) {
    const minSide = Math.min(W, H);
    // at least ~3× the mean cell area, and big enough on screen for the titles
    const base = Math.min(0.17 * minSide, Math.max(0.095 * minSide, 72 / pxPerUnit, 1.05 * ell));
    const n = LINKS.length, phase = rng() * 2 * Math.PI;
    const rx = 0.24 * W, ry = 0.24 * H;
    const d = LINKS.map((l, i) => {
        const t = phase + (2 * Math.PI * i) / n + (rng() - 0.5) * 0.4;
        return { x: W / 2 + rx * Math.cos(t), y: H / 2 + ry * Math.sin(t), r: base * l.size };
    });
    const gap = 0.9 * ell;
    for (let it = 0; it < 300; it++) {
        for (let i = 0; i < n; i++)
            for (let j = i + 1; j < n; j++) {
                const dx = d[j].x - d[i].x, dy = d[j].y - d[i].y, dist = Math.hypot(dx, dy) || 1e-6;
                const want = d[i].r + d[j].r + gap;
                if (dist < want) {
                    const push = (want - dist) / 2, ux = dx / dist, uy = dy / dist;
                    d[i].x -= ux * push;
                    d[i].y -= uy * push;
                    d[j].x += ux * push;
                    d[j].y += uy * push;
                }
            }
        for (const p of d) { // gentle pull to the middle, and stay on screen
            p.x += (W / 2 - p.x) * 0.01;
            p.y += (H / 2 - p.y) * 0.01;
            p.x = Math.max(p.r + 0.6 * ell, Math.min(W - p.r - 0.6 * ell, p.x));
            p.y = Math.max(p.r + 0.6 * ell, Math.min(H - p.r - 0.6 * ell, p.y));
        }
    }
    return d;
}
/**
 * Replace the seeds under each link disk by one big weighted seed. Sites closer
 * than r + r_i + ell/2 are dropped, which keeps all disks disjoint (so the power
 * diagram has no redundant sites) and gives the ring of neighbours about the
 * right size. Returns the seeds and the cell index of each link.
 */
export function withLinks(seeds, disks, ell) {
    const kept = seeds.filter(s => disks.every(d => {
        const m = d.r + Math.sqrt(s.w) + 0.5 * ell;
        return wrapX(s.x - d.x) ** 2 + wrapY(s.y - d.y) ** 2 >= m * m;
    }));
    const cells = disks.map((_, i) => kept.length + i);
    return { seeds: kept.concat(disks.map(d => ({ x: d.x, y: d.y, w: d.r * d.r, pin: true }))), cells };
}
// ---------------------------------------------------------------- DOM overlay
const SVGNS = "http://www.w3.org/2000/svg";
/** `onFocus(i)` fires when link i gains keyboard focus, `onFocus(-1)` when it loses it. */
export function createLinkLayer(svg, labelHost, onFocus) {
    svg.replaceChildren();
    labelHost.replaceChildren();
    const anchors = [], paths = [], labels = [];
    LINKS.forEach((l, i) => {
        const a = document.createElementNS(SVGNS, "a");
        a.setAttribute("href", l.href);
        a.setAttribute("aria-label", l.title);
        a.classList.add("bubble");
        const p = document.createElementNS(SVGNS, "path");
        a.appendChild(p);
        svg.appendChild(a);
        const lab = document.createElement("div");
        lab.className = "bubble-label" + (l.size < 0.9 ? " small" : "");
        lab.textContent = l.title;
        lab.setAttribute("aria-hidden", "true");
        labelHost.appendChild(lab);
        a.addEventListener("focus", () => onFocus(i));
        a.addEventListener("blur", () => onFocus(-1));
        anchors.push(a);
        paths.push(p);
        labels.push(lab);
    });
    return { svg, anchors, paths, labels };
}
/** Make link i's label glow (−1: none). */
export function setHotLink(L, i) {
    L.labels.forEach((lab, j) => lab.classList.toggle("hot", j === i));
}
/**
 * Move the bubble to follow the current foam. World → screen is
 * x' = s·x + ox, y' = s·y + oy (the same cover transform as the canvas).
 */
export function updateLinkLayer(L, outlines, cells, s, ox, oy) {
    cells.forEach((c, i) => {
        const o = outlines[c];
        const a = L.anchors[i], lab = L.labels[i];
        if (!o) {
            a.style.display = "none";
            lab.style.display = "none";
            return;
        }
        a.style.display = "";
        lab.style.display = "";
        L.paths[i].setAttribute("d", svgPath(o, s, ox, oy));
        const req = Math.sqrt(o.area / Math.PI) * s; // equivalent radius on screen
        // Narrow cells need two lines to keep the label away from the film.
        const small = LINKS[i].size < 0.9;
        const w = small ? Math.max(64, req) : 1.4 * req;
        lab.style.width = `${w.toFixed(0)}px`;
        lab.style.fontSize = `${Math.max(15, Math.min(34, req * (small ? 0.22 : 0.26))).toFixed(1)}px`;
        lab.style.transform = `translate(${(s * o.cx + ox - w / 2).toFixed(1)}px, ${(s * o.cy + oy).toFixed(1)}px) translateY(-50%)`;
    });
}
