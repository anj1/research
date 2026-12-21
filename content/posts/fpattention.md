+++
title = 'Long Context Transformers with Finely Crafted State Spaces'
date = 2025-08-02T07:01:49-07:00
author = "A Nejati"
edited = 2026-12-20
description = "How factorized polynomial attention lets you tune the state size of a linear transformer."
draft = false
math = true
+++

Attention costs $\Theta(L^2)$ [1].

$$
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^{\top}}{\sqrt{d}}\right)V,\qquad Q,K,V\in\mathbb{R}^{L\times d}
$$

```python
import numpy as np
from math import comb, factorial, prod
from itertools import combinations_with_replacement
from collections import Counter

rng = np.random.default_rng(0)

def causal(L):
    return np.tril(np.ones((L, L), dtype=bool))

def softmax_attention(Q, K, V):
    L, d = Q.shape
    scores = np.where(causal(L), Q @ K.T / np.sqrt(d), -np.inf)
    weights = np.exp(scores - scores.max(-1, keepdims=True))
    return (weights / weights.sum(-1, keepdims=True)) @ V

for L in [10**3, 10**6]:
    print(f"L = {L:>9,}   scores = {L * L:>19,}")
```

```text
L =     1,000   scores =           1,000,000
L = 1,000,000   scores =   1,000,000,000,000
```

## Fewer pairs

You can keep softmax but just drop some pairs [2, 3, 4].

```python
def window_mask(L, w):
    i, j = np.indices((L, L))
    return (j <= i) & (i - j < w)

def strided_mask(L, s):
    i, j = np.indices((L, L))
    return (j <= i) & ((i - j < s) | (j % s == s - 1))

def linformer_scores(Q, K, E):
    return Q @ (E @ K).T

L, w = 4096, 256
assert window_mask(L, w).sum() < w * L
```

But then recall will break on distant tokens [9].

$$
i-j \ge w \implies A\_{ij}=0
$$

## A different kernel

You can swap the kernel instead [5].

$$
\kappa(q,k)=\varphi(q)^{\top}\varphi(k)
$$

$$
\begin{aligned}
o\_t &= \frac{\sum\_{i\le t}\kappa(q\_t,k\_i)\ v\_i^{\top}}{\sum\_{i\le t}\kappa(q\_t,k\_i)}
      = \frac{\varphi(q\_t)^{\top}\sum\_{i\le t}\varphi(k\_i)v\_i^{\top}}{\varphi(q\_t)^{\top}\sum\_{i\le t}\varphi(k\_i)}
      = \frac{\varphi(q\_t)^{\top}S\_t}{\varphi(q\_t)^{\top}Z\_t} \\\\
S\_t &= S\_{t-1}+\varphi(k\_t)v\_t^{\top},\qquad Z\_t = Z\_{t-1}+\varphi(k\_t)
\end{aligned}
$$

What you've made is an RNN with a fixed state.

$$
h\_t=f(h\_{t-1},x\_t),\qquad h\_t=(S\_t,Z\_t),\qquad \mathrm{cost}=O(L)
$$

```python
def kernel_attention(Q, K, V, kernel):
    L = len(Q)
    A = np.array([[kernel(Q[i], K[j]) if j <= i else 0.0 for j in range(L)]
                  for i in range(L)])
    return A @ V

def linear_attention(Q, K, V, phi):
    S = np.zeros((phi(K[0]).size, V.shape[1]))
    out = []
    for q, k, v in zip(Q, K, V):
        S += np.outer(phi(k), v)
        out.append(phi(q) @ S)
    return np.array(out)

L, d = 32, 8
Q, K, V = rng.normal(size=(3, L, d))
identity = lambda x: x
assert np.allclose(linear_attention(Q, K, V, identity),
                   kernel_attention(Q, K, V, np.dot))
```

You can add variance with random features [6].

$$
\hat\kappa\_m(q,k)=\frac{1}{m}\sum\_{r=1}^{m}e^{\omega\_r^{\top}q-\lVert q\rVert^2/2}e^{\omega\_r^{\top}k-\lVert k\rVert^2/2},\qquad
\mathbb{E}\hat\kappa\_m=e^{q^{\top}k},\qquad
\mathrm{sd}\big(\hat\kappa\_m\big)=O\big(m^{-1/2}\big)
$$

```python
def favor_plus(x, omegas):
    return np.exp(omegas @ x - x @ x / 2) / np.sqrt(len(omegas))

q, k = 0.3 * rng.normal(size=(2, 8))

def spread(m, trials=2000):
    estimates = [favor_plus(q, om) @ favor_plus(k, om)
                 for om in rng.normal(size=(trials, m, 8))]
    return np.std(estimates)

spreads = {m: spread(m) for m in [16, 64, 256, 1024]}
for m, s in spreads.items():
    print(f"m = {m:>4}   sd = {s:.4f}")
assert 6 < spreads[16] / spreads[1024] < 10
```

```text
m =   16   sd = 0.7546
m =   64   sd = 0.3473
m =  256   sd = 0.1859
m = 1024   sd = 0.0962
```

Power attention is exact, but the size of the state blows up [7].

$$
\mathrm{attn}\_{\mathrm{pow}}^{p}(Q,K,V)\_i=\sum\_{j=1}^{i}\left(Q\_i^{\top}K\_j\right)^{p}V\_j
$$

```python
d = 64
print(f"{'p':>2} {'d^p':>12} {'C(d+p-1,p)':>12}")
for p in [1, 2, 3, 4]:
    print(f"{p:>2} {d**p:>12,} {comb(d + p - 1, p):>12,}")
```

```text
 p          d^p   C(d+p-1,p)
 1           64           64
 2        4,096        2,080
 3      262,144       45,760
 4   16,777,216      766,480
```

You can set the recall–throughput trade-off by tweaking state size [7, 8, 9].

$$
\mathrm{mem}\_{\mathrm{softmax}}(L)=2Ld\xrightarrow{L\to\infty}\infty,
\qquad
\mathrm{mem}\_{\mathrm{linear}}(L)=D\ d\_v=\mathrm{const}
$$

BASED combines a Taylor kernel with a sliding window [9].

$$
e^{x}\approx 1+x+\tfrac{x^2}{2},\qquad
\varphi\_{\mathrm{T}}(x)=\left[1,\ x,\ \tfrac{1}{\sqrt{2}}\ \mathrm{vec}(xx^{\top})\right]
$$

```python
def taylor_features(x):
    return np.concatenate([[1.0], x, np.outer(x, x).ravel() / np.sqrt(2)])

q, k = rng.normal(size=(2, 8))
s = q @ k
assert np.isclose(taylor_features(q) @ taylor_features(k), 1 + s + s**2 / 2)
```

## Tensor powers

In TPOW, you turns powers into dot products [7].

$$
\begin{aligned}
(q^{\top}k)^{p}
&=\Big(\sum\_{i}q\_ik\_i\Big)^{p}
=\sum\_{i\_1,\dots,i\_p}\prod\_{r=1}^{p}q\_{i\_r}\prod\_{r=1}^{p}k\_{i\_r} \\\\
&=\mathrm{flat}(q^{\otimes p})^{\top}\mathrm{flat}(k^{\otimes p})
=\mathrm{TPOW}\_p(q)^{\top}\mathrm{TPOW}\_p(k)
\end{aligned}
$$

```python
def tpow(x, p):
    out = np.ones(1)
    for _ in range(p):
        out = np.kron(out, x)
    return out

for p in [1, 2, 3]:
    assert tpow(q, p).size == q.size ** p
    assert np.isclose(tpow(q, p) @ tpow(k, p), (q @ k) ** p)
```

TSPOW removes the duplicates [7].

$$
\mathrm{TSPOW}\_p(x)\_{i\_1\le\cdots\le i\_p}=\sqrt{\binom{p}{c\_1,\dots,c\_d}}\ \prod\_{r=1}^{p}x\_{i\_r},
\qquad
d^{p}\ \longrightarrow\ \binom{d+p-1}{p}
$$

```python
def multinomial(index_tuple):
    p = len(index_tuple)
    return factorial(p) // prod(factorial(c) for c in Counter(index_tuple).values())

def tspow(x, p):
    return np.array([np.sqrt(multinomial(t)) * prod(x[i] for i in t)
                     for t in combinations_with_replacement(range(len(x)), p)])

for p in [1, 2, 3]:
    assert tspow(q, p).size == comb(q.size + p - 1, p)
    assert np.isclose(tspow(q, p) @ tspow(k, p), (q @ k) ** p)
```

## Factorized Polynomial Attention

In FPA (the new idea here), you project first, then take a tensor product¹.

$$
z^{(\ell)}=W^{(\ell)}z,\qquad W^{(\ell)}\in\mathbb{R}^{d\_\ell\times d\_{\mathrm{in}}},\qquad
\varphi\_{\mathrm{FPA}}(z)=\bigotimes\_{\ell=1}^{n}W^{(\ell)}z\in\mathbb{R}^{D},\qquad D=\prod\_{\ell=1}^{n}d\_\ell
$$

```python
def fpa_features(x, Ws):
    out = np.ones(1)
    for W in Ws:
        out = np.kron(out, W @ x)
    return out
```

The big vector never needs to exist.

$$
(a\otimes b)^{\top}(c\otimes e)=(a^{\top}c)(b^{\top}e)
$$

$$
\varphi\_{\mathrm{FPA}}(q)^{\top}\varphi\_{\mathrm{FPA}}(k)
=\Big(\bigotimes\_{\ell}W^{(\ell)}q\Big)^{\top}\Big(\bigotimes\_{\ell}W^{(\ell)}k\Big)
=\prod\_{\ell=1}^{n}(W^{(\ell)}q)^{\top}(W^{(\ell)}k)
=:\kappa\_{\mathrm{FPA}}(q,k)
$$

```python
def fpa_kernel(q, k, Ws):
    return prod((W @ q) @ (W @ k) for W in Ws)

d = 8
Ws = [rng.normal(size=(r, d)) for r in (3, 5, 2)]
assert fpa_features(q, Ws).size == 3 * 5 * 2
assert np.isclose(fpa_features(q, Ws) @ fpa_features(k, Ws), fpa_kernel(q, k, Ws))
```

So FPA is linear attention.

$$
\mathrm{attn}\_{\mathrm{FPA}}(Q,K,V)\_i=\sum\_{j=1}^{i}\left(\prod\_{\ell=1}^{n}(W^{(\ell)}Q\_i)^{\top}(W^{(\ell)}K\_j)\right)V\_j
$$

```python
Q, K, V = rng.normal(size=(3, 32, d))
assert np.allclose(linear_attention(Q, K, V, lambda x: fpa_features(x, Ws)),
                   kernel_attention(Q, K, V, lambda a, b: fpa_kernel(a, b, Ws)))
```

The older kernels fall out as special cases.

$$
n=1,\ W^{(1)}=I\ \Rightarrow\ \kappa=q^{\top}k,
\qquad
W^{(\ell)}=I\ \ \forall \ell\ \Rightarrow\ \kappa=(q^{\top}k)^{n}
$$

```python
I = np.eye(d)
assert np.isclose(fpa_kernel(q, k, [I]), q @ k)
for p in [2, 3]:
    assert np.allclose(fpa_features(q, [I] * p), tpow(q, p))
```

The Taylor kernel is a degree-2 FPA too [9].

$$
\tilde{x}=[1,x],\qquad
1+s+\tfrac{s^2}{2}=\tfrac12(1+s)^2+\tfrac12=\tfrac12\ \kappa\_{\mathrm{FPA}}(\tilde q,\tilde k)\big\vert\_{n=2,\ W=I}+\tfrac12
$$

```python
aug = lambda x: np.concatenate([[1.0], x])
I_aug = np.eye(d + 1)
assert np.isclose(taylor_features(q) @ taylor_features(k),
                  0.5 * fpa_kernel(aug(q), aug(k), [I_aug, I_aug]) + 0.5)
```

The state size becomes a dial.

$$
D=\prod\_{\ell=1}^{n}d\_\ell,\qquad d\_\ell\in\lbrace 1,\dots,d\rbrace
$$

```python
d = 64
power_sizes = [d**p for p in (1, 2, 3)]
fpa_sizes = sorted({a * b for a in range(1, d + 1) for b in range(1, d + 1)})

def best_under(budget, sizes):
    return max(s for s in sizes if s <= budget)

print(f"{'budget':>7} {'power':>6} {'FPA n=2':>8}")
for budget in [300, 1000, 2500, 4000]:
    print(f"{budget:>7} {best_under(budget, power_sizes):>6} {best_under(budget, fpa_sizes):>8}")
print(len(power_sizes[:2]), "vs", len(fpa_sizes), "distinct sizes in [1, 4096]")
```

```text
 budget  power  FPA n=2
    300     64      300
   1000     64     1000
   2500     64     2500
   4000     64     3969
2 vs 1263 distinct sizes in [1, 4096]
```

## Invariances

The kernel depends only on the Gram matrices.

$$
G^{(\ell)}=W^{(\ell)\top}W^{(\ell)},\qquad \kappa\_{\mathrm{FPA}}(q,k)=\prod\_{\ell=1}^{n}q^{\top}G^{(\ell)}k
$$

```python
d = 8
Ws = [rng.normal(size=(r, d)) for r in (3, 5, 2)]
Gs = [W.T @ W for W in Ws]
q, k = rng.normal(size=(2, d))
assert np.isclose(fpa_kernel(q, k, Ws), prod(q @ G @ k for G in Gs))
```

It is symmetric.

$$
\kappa\_{\mathrm{FPA}}(q,k)=\kappa\_{\mathrm{FPA}}(k,q)
$$

```python
assert np.isclose(fpa_kernel(q, k, Ws), fpa_kernel(k, q, Ws))
```

Branch order does not matter.

$$
\kappa\_{\mathrm{FPA}}\big(\cdot\ ;W^{(\sigma(1))},\dots,W^{(\sigma(n))}\big)=\kappa\_{\mathrm{FPA}}\big(\cdot\ ;W^{(1)},\dots,W^{(n)}\big)\quad\forall\sigma\in S\_n
$$

```python
assert np.isclose(fpa_kernel(q, k, Ws), fpa_kernel(q, k, Ws[::-1]))
```

Shared isometries leave it unchanged.

$$
\mathcal{G}=\left\lbrace U\in O(d\_{\mathrm{in}})\ :\ U^{\top}G^{(\ell)}U=G^{(\ell)}\ \ \forall\ell\right\rbrace,
\qquad
\kappa\_{\mathrm{FPA}}(Uq,Uk)=\kappa\_{\mathrm{FPA}}(q,k)\quad\forall U\in\mathcal{G}
$$

$$
G^{(\ell)}\propto I\ \ \forall\ell\ \Rightarrow\ \mathcal{G}=O(d\_{\mathrm{in}})
$$

```python
r = 5
Ws_sub = [np.hstack([rng.normal(size=(m, r)), np.zeros((m, d - r))]) for m in (3, 4)]
R, _ = np.linalg.qr(rng.normal(size=(d - r, d - r)))
U = np.block([[np.eye(r), np.zeros((r, d - r))], [np.zeros((d - r, r)), R]])
assert all(np.allclose(U.T @ W.T @ W @ U, W.T @ W) for W in Ws_sub)
assert np.isclose(fpa_kernel(U @ q, U @ k, Ws_sub), fpa_kernel(q, k, Ws_sub))
```

Scale moves between branches freely.

$$
W^{(\ell)}\mapsto\alpha W^{(\ell)}\ \Rightarrow\ \kappa\mapsto\alpha^{2}\kappa,
\qquad
\prod\_\ell\alpha\_\ell=1\ \Rightarrow\ \kappa\ \text{unchanged}
$$

```python
alpha = 3.0
assert np.isclose(fpa_kernel(q, k, [alpha * Ws[0], *Ws[1:]]), alpha**2 * fpa_kernel(q, k, Ws))
assert np.isclose(fpa_kernel(q, k, [alpha * Ws[0], Ws[1] / alpha, Ws[2]]), fpa_kernel(q, k, Ws))
```

It is linear in each factor.

$$
\kappa\big(G^{(1)}+H,\ G^{(2)},\dots\big)=\kappa\big(G^{(1)},G^{(2)},\dots\big)+\kappa\big(H,G^{(2)},\dots\big)
$$

```python
gram_kernel = lambda q, k, Gs: prod(q @ G @ k for G in Gs)
H = rng.normal(size=(d, d))
H = H @ H.T
assert np.isclose(gram_kernel(q, k, [Gs[0] + H, *Gs[1:]]),
                  gram_kernel(q, k, Gs) + gram_kernel(q, k, [H, *Gs[1:]]))
```

## Sub-families

Constraints on $G^{(\ell)}$ carve out sub-families.

| Name | Constraint | $\kappa(q,k)$ | $D$ |
| :--- | :--- | :--- | :--- |
| Linear | $n=1,\ W=I$ | $q^{\top}k$ | $d$ |
| Power | $n=p,\ W^{(\ell)}=I$ | $(q^{\top}k)^{p}$ | $d^{p}$ |
| Scaled-shared | $G^{(\ell)}=\alpha\_\ell G\_0$ | $\left(\prod\_\ell\alpha\_\ell\right)(q^{\top}G\_0k)^{n}$ | $\mathrm{rank}(G\_0)^{n}$ |
| Commuting | $G^{(\ell)}G^{(m)}=G^{(m)}G^{(\ell)}$ | $\prod\_\ell\sum\_i\lambda^{(\ell)}\_i(u\_i^{\top}q)(u\_i^{\top}k)$ | $\prod\_\ell d\_\ell$ |
| Diagonal | $G^{(\ell)}=\mathrm{diag}(g^{(\ell)})$ | $\prod\_\ell\sum\_i g^{(\ell)}\_iq\_ik\_i$ | $\prod\_\ell d\_\ell$ |
| Rank-1 | $G^{(\ell)}=a^{(\ell)}a^{(\ell)\top}$ | $\prod\_\ell(a^{(\ell)\top}q)(a^{(\ell)\top}k)$ | $1$ |
| Orthogonal blocks | $\mathrm{tr}(G^{(\ell)}G^{(m)})=0,\ \ell\ne m$ | $\prod\_\ell q^{\top}G^{(\ell)}k$ | $\prod\_\ell d\_\ell$ |
| Projector | $(G^{(\ell)})^{2}=G^{(\ell)}$ | $\prod\_\ell(P\_\ell q)^{\top}(P\_\ell k)$ | $\prod\_\ell\mathrm{rank}(P\_\ell)$ |
| Coordinate select | $G^{(\ell)}=\mathrm{diag}(g^{(\ell)}),\ g^{(\ell)}\in\lbrace0,1\rbrace^{d}$ | $\prod\_\ell q\_{s\_\ell}^{\top}k\_{s\_\ell}$ | $\prod\_\ell\lvert s\_\ell\rvert$ |
| TSPOW | block-identity $W^{(\ell)}\_h$ per head | $(q^{\top}k)^{p}$ | $\binom{m+p-1}{p}b^{p}$ |

Coordinate select is just indexing.

$$
W^{(\ell)}=I\_{s\_\ell,:}\ \Rightarrow\ W^{(\ell)}x=x\_{s\_\ell}
$$

```python
subsets = [np.array([0, 2, 5]), np.array([1, 3]), np.array([4, 6, 7, 0])]
selectors = [np.eye(d)[s] for s in subsets]
assert np.allclose(fpa_features(q, selectors),
                   np.kron(np.kron(q[subsets[0]], q[subsets[1]]), q[subsets[2]]))
assert np.isclose(fpa_kernel(q, k, selectors), prod(q[s] @ k[s] for s in subsets))
```

Rank-1 factors collapse to a scalar state.

$$
W^{(\ell)}=a^{(\ell)\top}\in\mathbb{R}^{1\times d}\ \Rightarrow\ \varphi\_{\mathrm{FPA}}(x)=\prod\_\ell a^{(\ell)\top}x\in\mathbb{R}
$$

```python
rank_one = [rng.normal(size=(1, d)) for _ in range(3)]
assert fpa_features(q, rank_one).shape == (1,)
```

## Efficient implementation

If you want efficiency, don't materialize the features [13, 7].

$$
\mathrm{mem}\big(\varphi\_{\mathrm{FPA}}(K)\big)=L\prod\_\ell d\_\ell
\quad\longrightarrow\quad
\mathrm{mem}\big(\lbrace W^{(\ell)}K\rbrace\_\ell\big)=L\sum\_\ell d\_\ell
$$

The parallel form uses tiles of $n$ matmuls.

$$
S\_{\mathrm{blk}}=\bigodot\_{\ell=1}^{n}\left(Q\_{\mathrm{blk}}W^{(\ell)\top}\right)\left(K\_{\mathrm{blk}}W^{(\ell)\top}\right)^{\top}
$$

```python
def fpa_parallel(Q, K, V, Ws, block=16):
    L = len(Q)
    out = np.zeros((L, V.shape[1]))
    for i0 in range(0, L, block):
        Qb = Q[i0:i0 + block]
        for j0 in range(0, i0 + 1, block):
            Kb = K[j0:j0 + block]
            S = np.ones((len(Qb), len(Kb)))
            for W in Ws:
                S *= (Qb @ W.T) @ (Kb @ W.T).T
            if j0 == i0:
                S *= causal(len(Qb))[:, :len(Kb)]
            out[i0:i0 + block] += S @ V[j0:j0 + block]
    return out

L = 100
Q, K, V = rng.normal(size=(3, L, d))
reference = kernel_attention(Q, K, V, lambda a, b: fpa_kernel(a, b, Ws))
assert np.allclose(fpa_parallel(Q, K, V, Ws), reference)
```

The recurrent form carries a factored state across chunks.

$$
S\_c\in\mathbb{R}^{d\_1\times\cdots\times d\_n\times d\_v},\qquad
S\_{c+1}=S\_c+\sum\_{t\in c}\Big(\bigotimes\_\ell W^{(\ell)}k\_t\Big)\otimes v\_t,\qquad
o\_t=\underbrace{S\_c\times\_{1..n}\big(W^{(\ell)}q\_t\big)\_\ell}\_{\text{inter}}+\underbrace{\mathrm{parallel}(c)\_t}\_{\text{intra}}
$$

```python
def fpa_recurrent(Q, K, V, Ws, chunk=16):
    axes = "abcdefgh"[:len(Ws)]
    write = ",".join(f"t{a}" for a in axes) + ",tv->" + axes + "v"
    read = ",".join(f"t{a}" for a in axes) + "," + axes + "v->tv"
    S = np.zeros([W.shape[0] for W in Ws] + [V.shape[1]])
    out = []
    for c0 in range(0, len(Q), chunk):
        Qc, Kc, Vc = Q[c0:c0 + chunk], K[c0:c0 + chunk], V[c0:c0 + chunk]
        inter = np.einsum(read, *[Qc @ W.T for W in Ws], S)
        intra = fpa_parallel(Qc, Kc, Vc, Ws, block=chunk)
        out.append(inter + intra)
        S += np.einsum(write, *[Kc @ W.T for W in Ws], Vc)
    return np.concatenate(out), S.size

out, state_size = fpa_recurrent(Q, K, V, Ws)
assert np.allclose(out, reference)
assert state_size == 3 * 5 * 2 * d
```

Hybrids still work [9].

$$
o=\mathrm{attn}\_{\mathrm{FPA}}(Q,K,V)+\mathrm{softmax}\_{\lvert i-j\rvert\lt w}(Q,K,V)
$$

```python
def windowed_softmax(Q, K, V, w):
    L, d = Q.shape
    scores = np.where(window_mask(L, w), Q @ K.T / np.sqrt(d), -np.inf)
    weights = np.exp(scores - scores.max(-1, keepdims=True))
    return (weights / weights.sum(-1, keepdims=True)) @ V

def hybrid(Q, K, V, Ws, w=16):
    return fpa_recurrent(Q, K, V, Ws)[0] + windowed_softmax(Q, K, V, w)

assert hybrid(Q, K, V, Ws).shape == V.shape
```

The closest relatives are either quadratic or fixed-width [10, 11, 12].

$$
\lbrace[10],[11],[12]\rbrace\subset\lbrace\mathrm{cost}\in\Theta(L^2)\rbrace\cup\lbrace D\ \text{fixed}\rbrace,
\qquad
\mathrm{FPA}\in\lbrace\mathrm{cost}\in O(L)\rbrace\cap\lbrace D\ \text{tunable}\rbrace
$$

Benchmarks are future work.

```python
def evaluate_on_sequence_modeling_tasks(model):
    raise NotImplementedError
```

---

¹ Code: `github.com/anj1/fpa`.

## Notes

### TSPOW is a special case of FPA

Degree 2 needs one head per block.

$$
S\_h=\lbrace hb+1,\dots,(h+1)b\rbrace,\qquad
W^{(1)}\_h x=x\_{S\_h},\qquad
W^{(2)}\_h x\_j=
\begin{cases}
x\_j, & j\in S\_h\\\\
\sqrt{2}\ x\_j, & j\gt(h+1)b\\\\
0, & j\lt hb+1
\end{cases}
$$

The heads telescope to the full square.

$$
a\_h=\sum\_{i\in S\_h}q\_ik\_i,\qquad
\sum\_{h}\kappa\_h=\sum\_h a\_h\Big(a\_h+2\sum\_{h'\gt h}a\_{h'}\Big)=\Big(\sum\_h a\_h\Big)^{2}=(q^{\top}k)^{2}
$$

```python
def tspow2_heads(d, b):
    heads = []
    for h in range(-(-d // b)):
        lo, hi = h * b, min((h + 1) * b, d)
        W1 = np.eye(d)[lo:hi]
        scale = np.where(np.arange(d) < hi, 1.0, np.sqrt(2))
        W2 = (np.eye(d) * scale)[lo:]
        heads.append([W1, W2])
    return heads

for d, b in [(8, 2), (9, 2), (12, 4)]:
    q, k = rng.normal(size=(2, d))
    heads = tspow2_heads(d, b)
    assert np.isclose(sum(fpa_kernel(q, k, Ws) for Ws in heads), (q @ k) ** 2)
    assert sum(fpa_features(q, Ws).size for Ws in heads) < d * d
```

Degree $p$ needs one head per sorted block tuple.

$$
\mathbf{h}=(h\_1\le\cdots\le h\_p),\qquad
W^{(1)}\_{\mathbf{h}}=\sqrt{\binom{p}{c(\mathbf{h})}}\ I\_{S\_{h\_1},:},\qquad
W^{(r)}\_{\mathbf{h}}=I\_{S\_{h\_r},:}\ \ (r\ge2)
$$

$$
\sum\_{\mathbf{h}}\kappa\_{\mathbf{h}}=\sum\_{h\_1\le\cdots\le h\_p}\binom{p}{c(\mathbf{h})}\prod\_{r=1}^{p}a\_{h\_r}=\Big(\sum\_h a\_h\Big)^{p}=(q^{\top}k)^{p}
$$

```python
def tspow_heads(d, b, p):
    blocks = [np.arange(lo, min(lo + b, d)) for lo in range(0, d, b)]
    heads = []
    for tup in combinations_with_replacement(range(len(blocks)), p):
        Ws = [np.eye(d)[blocks[h]] for h in tup]
        Ws[0] = np.sqrt(multinomial(tup)) * Ws[0]
        heads.append(Ws)
    return heads

for d, b, p in [(8, 2, 3), (9, 3, 3), (8, 4, 4)]:
    q, k = rng.normal(size=(2, d))
    heads = tspow_heads(d, b, p)
    m = -(-d // b)
    assert len(heads) == comb(m + p - 1, p)
    assert np.isclose(sum(fpa_kernel(q, k, Ws) for Ws in heads), (q @ k) ** p)
```

Heads get ragged shapes, so kernels stay specialized [7].

```python
print([tuple(W.shape for W in Ws) for Ws in tspow2_heads(8, 2)])
```

```text
[((2, 8), (8, 8)), ((2, 8), (6, 8)), ((2, 8), (4, 8)), ((2, 8), (2, 8))]
```

---

## References

[1] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. Attention is all you need. *Advances in neural information processing systems*, 30, 2017.

[2] Iz Beltagy, Matthew E Peters, and Arman Cohan. Longformer: The long-document transformer. *arXiv preprint arXiv:2004.05150*, 2020.

[3] Rewon Child, Scott Gray, Alec Radford, and Ilya Sutskever. Generating long sequences with sparse transformers. *arXiv preprint arXiv:1904.10509*, 2019.

[4] Sinong Wang, Belinda Z Li, Madian Khabsa, Han Fang, and Hao Ma. Linformer: Self-attention with linear complexity. *arXiv preprint arXiv:2006.04768*, 2020.

[5] Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, and François Fleuret. Transformers are rnns: Fast autoregressive transformers with linear attention. In *International conference on machine learning*, pages 5156–5165. PMLR, 2020.

[6] Krzysztof Choromanski, Valerii Likhosherstov, David Dohan, Xingyou Song, Andreea Gane, Tamas Sarlos, Peter Hawkins, Jared Davis, Afroz Mohiuddin, Lukasz Kaiser, et al. Rethinking attention with performers. *arXiv preprint arXiv:2009.14794*, 2020.

[7] Carles Gelada, Jacob Buckman, Sean Zhang, and Txus Bach. Scaling context requires rethinking attention. *arXiv preprint arXiv:2507.04239*, 2025.

[8] Imanol Schlag, Kazuki Irie, and Jürgen Schmidhuber. Linear transformers are secretly fast weight programmers. In *International conference on machine learning*, pages 9355–9366. PMLR, 2021.

[9] Simran Arora, Sabri Eyuboglu, Michael Zhang, Aman Timalsina, Silas Alberti, Dylan Zinsley, James Zou, Atri Rudra, and Christopher Ré. Simple linear attention language models balance the recall-throughput tradeoff. *arXiv preprint arXiv:2402.18668*, 2024.

[10] Yao-Hung Hubert Tsai, Shaojie Bai, Makoto Yamada, Louis-Philippe Morency, and Ruslan Salakhutdinov. Transformer dissection: a unified understanding of transformer's attention via the lens of kernel. *arXiv preprint arXiv:1908.11775*, 2019.

[11] Hongyang Gao, Zhengyang Wang, and Shuiwang Ji. Kronecker attention networks. In *Proceedings of the 26th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining*, pages 229–237, 2020.

[12] Soroush a d Rabusseau Omranpour, Guillaume and Reihaneh Rabbany. Higher order transformers: Efficient attention mechanism for tensor structured data. *arXiv preprint arXiv:2412.02919*, 2024.

[13] Tri Dao, Dan Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. Flashattention: Fast and memory-efficient exact attention with io-awareness. *Advances in neural information processing systems*, 35:16344–16359, 2022.
