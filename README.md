# PALMS image partitioning
PALMS is originally a Matlab/C++ toolbox for image partitioning 
using the piecewise affine-linear Mumford-Shah model (also known as "affine-linear Potts model"), 
see https://github.com/lu-kie/PALMS_ImagePartitioning for the original source code and references 
below for the creators. 

This is a wrapper for Python, which can also handle pointcloud data, i.e., solve the model on "stripes" through a pointcloud.

## Installation
To use the wrapper, you need to install OpenMP and Armadillo.

For MacOS:
```
brew install libomp armadillo
```

For Linux: 
```
sudo apt-get install libarmadillo-dev
sudo apt-get install libomp-dev
```

## References
- L. Kiefer, M. Storath, A. Weinmann.
    "An efficient algorithm for the piecewise affine-linear Mumford-Shah model based on a Taylor jet splitting."
    IEEE Transactions on Image Processing, 2020.
- L. Kiefer, M. Storath, A. Weinmann.
    "PALMS image partitioning – a new parallel algorithm for the piecewise affine-linear Mumford-Shah model."
     Image Processing On Line, 2020.


## Problems irregular point clouds

The original `sparse_solver` was a near-direct port of the image solver and silently
inherited the image solver's **unit-step spacing** assumption. On point clouds with
irregular spacing along stripes, fitted slopes collapsed toward zero. We replaced the
sparse path's Givens-precomputation machinery with a **position-aware, normal-equations
OLS** that respects per-point physical positions while preserving the same Mumford–Shah
piecewise-affine partitioning behaviour (eave/ridge detection).

After the fix, on synthetic irregularly-spaced data with `z = 0.5·x`, recovered
`a = 0.4994 ± 0.001` (true `0.5`); on a two-plane ridge with `a = ±0.4`, each face
shows `std(a) = 1e-4` — i.e. essentially piecewise-constant within face, jumping
sharply at the ridge.

### Symptom

`palms_point_cloud(...)` returned `(a, b) ≈ (0, 0)` everywhere on roof faces that a
local plane fit clearly identified as ~25° tilted. The downstream
`get_partitioning_sparse` then over-segmented because the slope-difference filter saw
no slope difference at ridges (both sides were 0).

### Root cause

The least-squares system the C++ solver triangularises is built in
[`GenerateSystemMatrices.cpp`](src/cpp/GenerateSystemMatrices.cpp):

```cpp
A(i,0) = eta*(i/2 + 1);   // = eta*1, eta*2, eta*3, …
```

That `1, 2, 3, …` is the **stripe step index**, hard-coded as integer positions. The
model the solver fits, per segment, is

```
z_k = slope · k + c,    k = 1, 2, …, n
```

For an image (pixel grid, step = 1), this is exactly correct. For a point cloud, the
physical step varies per stripe and per pair of consecutive points. A roof tilted
`a · m/m` produces fitted `slope ≈ a · meanstep`, in *m/step*. After back-rotation
in Python (`as_[s] = p_out·cos − q_out·sin`), the *m/step* number is mixed into a
quantity that should be in *m/m*. Combined with averaging across directions and
ADMM coupling, the effective output collapsed.

A second part of the same bug: the irregular *lateral* scatter inside a stripe (in
graph mode with the wider tolerance the user had set) means the heights along stripe
don't actually follow `z(k) = slope·k + c` even *up to scaling* — there's genuine
2D variation `b·y` that the 1D model can't fit, so the OLS slope is pushed toward
whatever minimises that residual, often near zero.

### Things that did *not* fix it

We tried, in order:

1. **Seeding `a, b` from a per-point local PCA fit** before iteration 1 — slopes
   collapsed to ~0 within one iteration.
2. **Pre-scaling `in_par` by an expected per-stripe step** and post-dividing the
   returned `p_out` by the same factor — fixed the scaling on stripes with regular
   spacing but failed where spacing was irregular within a stripe (a single mean
   step is a poor proxy for per-segment spacing).

Either of these alone would have masked a deeper issue. The proper fix is to teach
the solver about per-point physical positions.

## Fix for irregular pointclouds

### Strategy

Replace the Givens-precomputation machinery on the sparse path with **direct
normal-equations OLS using running sufficient statistics** per segment. Each segment
stores `n_pts`, `Σpos`, `Σpos²`, `Σz`, `Σz²`, `Σpos·z`, `Σa`, `Σa²`, `Σb`, `Σb²`;
extending by one point is `O(1)`; the per-segment fit and residual are a 2×2 closed
form. The Mumford–Shah dynamic programming structure (`O(n²)` per stripe, with the
same gamma-penalised jump search the original used) is preserved end-to-end, so
**eave/ridge detection still works**. Image PALMS continues to use the original
Givens-based code.

### Concretely, per segment

The OLS minimised (single channel):

```
sum_k [ (eta · pos_k · a + eta · c − eta · z_k)²
      + (a − a_data_k)²
      + (b − b_data_k)²]
```

`a` (slope along stripe) and `c` (intercept) come out of the 2×2 normal equations
with positions baked in:

```
M = [[ η²·Σpos² + n,  η²·Σpos     ],
     [ η²·Σpos,        η²·n        ]]
r = [  η²·Σpos·z + Σa,  η²·Σz       ]
```

`b` (perpendicular slope) is `mean(b_data)` on the segment — the same closed form as
the original `b_data` averaging in `ReconstructionFromPartition`. The residual `eps`
is the value of the objective above; it folds into the DP cost
`B(r) = min_l B(l−1) + γ + eps(l, r)` exactly like in the image solver.

### Reconstruction

For each segment `[l, r]`, predicted heights at every point use the actual physical
position:

```
u_out[t] = slope · positions[t] + intercept,   for t ∈ [l, r]
```

versus the original `u_out[t] = slope · t_local + intercept` where `t_local ∈ {1, …, length}`.

## Files changed

### New

- **`src/cpp/IntervalPos.h`**, **`src/cpp/IntervalPos.cpp`** — single-channel,
  position-aware segment with running sufficient statistics. `addPoint(pos, z, a, b)`
  is `O(1)`. `recomputeFit()` solves the 2×2 normal equations and computes the full
  residual in closed form. Lazy-cached: getters refresh only if the stats are dirty.
- **`src/cpp/sparseSolverPositioned.h`**, **`src/cpp/SparseSolverPositioned.cpp`** —
  position-aware versions of `Compute1rErrors`, `FindBest1DPartition`,
  `ReconstructionFromPartition`, plus the per-stripe driver `RunSparseSolverPositioned`.
  Mirrors the structure of the image solver one-to-one; differs only in (a) using
  `IntervalPos` instead of the Givens-based `Interval`, and (b) passing `positions`
  through the call chain.
- **`POINT_CLOUD_FIX.md`** — this file.
- **`pyproject.toml`** — proper PEP 621 metadata + `setuptools + pybind11` build
  backend so `uv` (or any frontend) can build the extension.

### Modified

- **`src/cpp/Stripe.h`**, **`src/cpp/Stripe.cpp`** — added optional `vec positions`
  field, getter, setter, and a constructor overload. Existing two-arg constructor and
  image-PALMS callers are unchanged. Getters made `const` so they work on
  `const Stripe&` references.
- **`src/cpp/bindings.cpp`** — `sparse_solver_py` API simplified:
  - dropped the unused `(u_in, a_in, b_in)` dummy arguments;
  - dropped `(c_lin, s_lin, c_const, s_const)` — no longer used on the sparse path;
  - added `stripe_positions: list[np.ndarray]` (one array per stripe, length matching
    that stripe's index list);
  - asserts `nr_channels == 1` and throws otherwise (point-cloud path is single-channel);
  - calls `RunSparseSolverPositioned`.
  - The image-PALMS entry point `linewise_solver` is byte-for-byte unchanged.
- **`setup.py`** — added the two new sources.
- **`src/palms/pointcloud.py`**:
  - per stripe, computes `pos_along = (x·cos + y·sin) − pos₀` (zero-offset for
    numerical conditioning of the normal equations);
  - passes the positions through the new `sparse_solver` signature;
  - removed the per-iteration `calc_givens_angles(...)` call (dead path on the sparse
    side now);
  - removed the per-stripe step-scaling hack on `in_par` / `p_out`.

## Building

The package uses pybind11 + Armadillo. On macOS install the system deps via Homebrew
once:

```bash
brew install armadillo libomp
```

In a uv workspace (this repo's setup):

```bash
uv sync --reinstall-package palms
```

Outside a workspace:

```bash
cd palms
pip install -e .
```

The build prints a few harmless warnings about `install_requires` being overridden by
`pyproject.toml`'s `dependencies` — that's expected because `setup.py` carries the
extension config and `pyproject.toml` carries the metadata.

## Verification

Two synthetic sanity checks (run from the repo root):

```python
import numpy as np
from palms import palms_point_cloud

# 1) Single tilted plane on irregular points: z = 0.5·x + 1
np.random.seed(0)
N = 400
x = np.sort(np.random.uniform(0, 20, N))
y = np.random.uniform(0, 5, N)
z = 0.5 * x + 1.0
u, part, a, b, c = palms_point_cloud(
    np.column_stack([x, y, z]), resolution=0.5, gamma=0.5,
    max_iter=20, nr_directions=4, mode='direction_vector', verbose=False)
# a ≈ 0.4994 ± 0.001, b ≈ -0.0004 ± 0.0005, 1 partition.

# 2) Ridge: two planes meeting at x=10
z = np.where(x < 10, -0.4 * x + 4.0, 0.4 * x - 4.0)
u, part, a, b, c = palms_point_cloud(
    np.column_stack([x, y, z]), resolution=0.5, gamma=0.5,
    max_iter=30, nr_directions=4, mode='direction_vector', verbose=False)
# left:  a ≈ -0.3993, std ≈ 1e-4
# right: a ≈ +0.3990, std ≈ 1e-4
# 2 partitions, jump correctly placed at x≈10.
```

The tight per-face standard deviation (`~1e-4`) is the key qualitative win over a
local-PCA fit: PALMS gives genuinely piecewise-constant slopes within a face, with
sharp transitions exactly where the DP places jumps.

## When you might still want a local-PCA drop-in

PALMS gives you piecewise-constant slopes and globally-optimal segment boundaries,
which a local-PCA-per-neighborhood fit cannot. The cost is iteration count and a
larger constant factor. If your downstream pipeline only consumes a per-point
`(a, b, c)` field for use with `get_partitioning_sparse` and you don't care about
the within-face piecewise-constant property, a local-PCA fit is faster and simpler.
A local-PCA helper (`_local_plane_fits`) is already in `pointcloud.py` and is used
both for the optional `seed_slopes_from_local_fit` warm-start and for the
disagreement overlay in `plot_partitioning_debug`.

## Known limitations / non-goals

- **Single channel only.** The sparse path now asserts `nr_channels == 1`. Point
  clouds carry one height value per `(x, y)` location; multi-channel was never used
  on this path. If you ever need multi-channel sparse, the `IntervalPos` would need
  vectorised running sums (straightforward, just not done).
- **Stripe order matters.** The Python side passes `idx` arrays already ordered
  along the stripe direction (both stripe modes produce sorted output). The C++ side
  trusts that order — out-of-order indices would silently produce a bad fit.
- **Conditioning.** Positions are zero-offset per stripe (`pos − pos[0]`) before
  being passed to C++ to keep `Σpos²` from blowing up and to keep the 2×2 normal
  matrix well-conditioned even for stripes far from the world origin.
