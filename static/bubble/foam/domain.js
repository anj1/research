// The periodic domain: a W × H torus with W·H = 1000², so that lengths keep the
// same scale whatever the aspect ratio. Everything else reads W and H through
// these live bindings; call setDomain() before building a mesh.
export let W = 1000;
export let H = 1000;
/** Set the torus to the given aspect ratio (width / height), keeping the area fixed. */
export function setDomain(aspect) {
    const a = Math.max(0.4, Math.min(3, aspect));
    W = 1000 * Math.sqrt(a);
    H = 1000 / Math.sqrt(a);
}
export const wrapX = (d) => d - W * Math.round(d / W);
export const wrapY = (d) => d - H * Math.round(d / H);
export const modX = (x) => ((x % W) + W) % W;
export const modY = (y) => ((y % H) + H) % H;
export function mulberry32(seed) {
    let a = seed >>> 0;
    return () => {
        a = (a + 0x6d2b79f5) >>> 0;
        let t = a;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}
export function gauss(rng) {
    let u = 0;
    while (u === 0)
        u = rng();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
}
