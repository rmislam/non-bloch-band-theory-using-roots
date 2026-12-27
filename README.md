# Amoebic spectra and GBZ from polynomial roots

This repository contains fixed-grid RootGap and Ronkin solvers, example models,
finite-size scaling, GBZ calculations and plots, and a ten-model CPU/GPU speed
benchmark. Generated data use stable paths under `results/` and are overwritten
when the corresponding calculation is rerun. The output layout is defined in
`reproduction_paths.py`.

## Repository structure

- `implementations/rootgap/`: shared JAX core and dimension/backend solvers.
- `implementations/ronkin/`: shared dimension-specific cores and backend solvers.
- `implementations/gbz/`: root-count GBZ solver.
- `visualization/`: OBC spectrum and interpolated GBZ plotters.
- `example_models/`: short-range, long-range, and exactly solvable 3D models.
- `finite_size_scaling/`: open square and disk exact diagonalization and scaling plots.
- `speed_benchmark/`: literature Hamiltonians, fixed energy grids, and benchmark.
- `speed_benchmark/MODEL_HAMILTONIANS.md`: literature Hamiltonians and citations.

## Example model Hamiltonians

The two-dimensional models use the scalar Laurent convention
\(h(\beta_x,\beta_y)=\sum_{m,n}t_{m,n}\beta_x^m\beta_y^n\); their coefficients
are in `example_models/<model>/model.py`. The exactly solvable 3D example is a
four-band Hamiltonian. Here \(\beta_j\) are the complex Laurent variables (on
the periodic Brillouin zone, \(\beta_j=e^{ik_j}\)).

### 2D short-range model

\[
\begin{aligned}
h_{\mathrm{SR}}(\beta_x,\beta_y)={}&
1.2\beta_x+0.8\beta_x^{-1}
+1.4\beta_y+1.0\beta_y^{-1}\\
&+\tfrac12(\beta_x+\beta_x^{-1})(\beta_y+\beta_y^{-1}).
\end{aligned}
\]

### 2D long-range model

\[
\begin{aligned}
h_{\mathrm{LR}}(\beta_x,\beta_y)={}&
1.2\beta_x+0.8\beta_x^{-1}
+1.2\beta_y+0.8\beta_y^{-1}\\
&+\tfrac12(\beta_x+\beta_x^{-1})(\beta_y+\beta_y^{-1})
+0.18\beta_x^2+0.09\beta_x^{-2}\\
&+0.045i\,\beta_x^2\beta_y+0.025\beta_x^{-2}\beta_y^{-1}.
\end{aligned}
\]

### Exactly solvable 3D model

For \(j=1,2,3\), define \(a_j=t_j+\gamma_j\) and \(b_j=t_j-\gamma_j\), with
\((t_1,t_2,t_3)=(1.8,1.8,1.5)\) and \(\gamma_j=\sqrt{3}\). Its four-band Bloch Hamiltonian is
\[
H_{3\mathrm{D}}(\boldsymbol\beta)=
\begin{pmatrix}
0 & a_1+\beta_1^{-1} & a_2+\beta_2^{-1} & a_3+\beta_3^{-1}\\
b_1+\beta_1 & 0 & 0 & 0\\
b_2+\beta_2 & 0 & 0 & 0\\
b_3+\beta_3 & 0 & 0 & 0
\end{pmatrix}.
\]
The full characteristic determinant factors as
\[
\det(EI-H_{3\mathrm{D}})=E^2 f(E,\boldsymbol\beta),\qquad
f=E^2-C-\sum_{j=1}^3\left(a_j\beta_j+b_j\beta_j^{-1}\right),
\quad C=\sum_{j=1}^3(a_jb_j+1).
\]
The exactly solvable 3D RootGap example classifies the dispersive factor `f`;
the `E²` factor gives two flat zero-energy bands.

## Environment

Python 3.11 is recommended. The pinned dependencies include JAX CPU support and
the JAX CUDA 13 plugin. GPU runs require a compatible NVIDIA driver and GPU.
The recorded settings were developed on an NVIDIA RTX 4070 with 12 GiB VRAM.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -c 'import jax; print(jax.devices())'
```

## Frozen solver settings

These are the settings used by the shared solver implementations and their
example-model and benchmark runners. CPU and GPU use the same classifier grids
and numerical thresholds; their energy batch sizes differ. The 2D model
coefficients are defined in [`example_models/short_range/model.py`](example_models/short_range/model.py)
and [`example_models/long_range/model.py`](example_models/long_range/model.py).

### OBC energy grids

| Run | Energy grid |
|---|---|
| Short-range and long-range 2D scans | Re \(E=-2.8\ldots6.8\), step 0.05; Im \(E=-0.85\ldots0.85\), step 0.005; 193 × 341 = **65,813 energies**. |
| Exactly solvable 3D RootGap example | Re \(E=-2.4\ldots2.4\), 201 points; Im \(E=-0.9\ldots0.9\), 161 points; **32,361 energies**. The polynomial input is \(E^2-C\). |
| 10-model speed benchmark | Ten uniform centered 10 × 10 Cartesian grids (**1,000 energies total**), one per model. Centers and real/imaginary step sizes are in [`speed_benchmark/literature_models/grid_settings.py`](speed_benchmark/literature_models/grid_settings.py). |

### RootGap OBC

| Dimension | Radius grid | Phase grid | Log-radius interval | Shift |
|---|---:|---:|---:|---:|
| 2D CPU/GPU default | 513 points per axis | 64 points | [−0.75, 0.75] | 0.5 phase-grid steps |
| 3D CPU/GPU default | 64 points per radius coordinate | 64 points per transverse phase coordinate | [−4, 1] | 0.5 phase-grid steps |

Shared settings: gap cutoff **0.0016** and root tolerance **1e−10**. The JAX
root kernel uses direct linear/quadratic formulas, Cardano for cubics, Ferrari
for quartics, two guarded Newton polishing steps for quartics, and a
256-iteration Aberth fallback when the residual/Vieta audit fails. The audit
limit is `max(100 × tolerance, 1e−9)`. The 3D phase and radial grids are
Cartesian products over the two transverse coordinates.

Energy batches: 2D GPU RootGap uses one shared batch size of **1,024 energies**
for both example models and all five 2D benchmark models; CPU processes one
energy at a time. If a scan contains fewer energies than the configured GPU
batch, the run uses the scan's energy count instead (for example, a 100-energy
benchmark call uses batch 100). On D2-05 (19 Laurent terms, degree 4 in both
axes), batch 1,024 completed with 32 MiB peak JAX live allocations. RootGap
maps each energy through the single-energy kernel, so its VRAM use is nearly
independent of batch length; 1,024 is the shared operational cap, not a
measured VRAM ceiling. 3D RootGap defaults to **100 energies per GPU call** and
one per CPU call, likewise capped to the available energy count. The 100-energy
GPU batch was measured on the 14-term D3-02 model: it matched all 100 scalar
classifications and peaked at 512 MiB total VRAM on the 12 GiB card.

### Ronkin OBC

The first phase integral is evaluated with Jensen's formula and polynomial
roots. The remaining phase integral uses fixed trapezoid grids with shifts
**0.3** and **0.7**. The 2D μ window is [−0.75, 0.75]; the 3D μ window is
[−4, 1] on each coordinate, matching the shared 3D RootGap log-radius
interval. Both dimensions use four global-search candidates, 48 fixed descent
steps (16 each at 0.15, 0.075, and 0.0375), finite-difference step **0.01**,
flatness stencil steps **3/4096** and **3/2048**, and flatness tolerance
**1e−10**.

| Dimension | Phase sides: global / optimization / certification | μ-grid side |
|---|---|---:|
| 2D CPU/GPU frozen setting | 64 / 128 / 4,096 samples on the remaining phase coordinate | 33 (33² candidate points) |
| 3D CPU/GPU frozen setting | 64 / 128 / 2,048 samples **per remaining phase coordinate**; each stage therefore has side² phase points per shift | 12 per μ coordinate (12³ = 1,728 candidate points) |

Ronkin energy batches: 2D GPU uses one shared default of **100 energies** for
both example models and all five 2D benchmark models; CPU processes one energy
at a time. When the input has fewer energies, the run uses that smaller count.
On D2-05 (the largest 2D polynomial, with 19 Laurent terms and degree 4 in
both axes), batch 100 completed with 6.0 GiB peak JAX live allocations. Batch
111 also completed at 6.69 GiB, while batch 112 ran out of memory requesting a
6.72 GiB allocation; 100 is the frozen default with additional headroom on the
12 GiB RTX 4070. 3D Ronkin defaults to **2 energies per GPU call** and one per
CPU call; its solver and runners cap calls to the available energy count. A
D3-02 batch of 2 matched the scalar classifications and peaked at 10,824 MiB
VRAM; batch 4 ran out of GPU memory. The 3D grids are shared across the five
3D speed-benchmark models. Example-model runners use the frozen solver
settings. The 2D literature benchmark runner additionally exposes
`--rootgap-radius-count` and the GPU-only `--ronkin-batch-size` options; custom
or partial benchmark runs require `--output-dir` to keep them separate from
the canonical results. The 3D benchmark runner has no solver-resolution or
energy-batch override.

Ronkin conditional roots use the quadratic formula for degree two and the
specialized Ferrari path for degree four in the 2D runs; the shared 3D
implementation also includes Cardano for degree three.

### GBZ solvers

The root-count GBZ run uses only energies marked inside by its RootGap OBC
input spectrum.

| Method | Fixed settings |
|---|---|
| Root-count GPU seed | 256 samples along the conditional phase coordinate, 64 outer sweeps, 96 fixed Durand–Kerner root iterations per conditional polynomial, energy batch 1,024. |
| Root-count CPU refinement | 8 initial, 12/20 audit, 14 fallback, 24 final phase-grid side lengths; acceptance validation at sides 24 and 36. Meshes are 2D products. Default process workers: 8. Acceptance requires count-gradient <1e−7, characteristic residual <1e−8, phase-set mismatch <1e−6, and regularity ratio >1e−8. |

The GBZ visualization grid is separate from solver resolution:
`visualization/plot_gbz.py` defaults to a 450 × 450 display grid. Interpolation
affects only the rendered surface.

## Reproduce everything

From the repository root, run:

```bash
.venv/bin/python run_reproduction.py
```

This runs both 2D GPU OBC methods and plots, the 2D root-count GBZ and plots, the
full exactly solvable 3D RootGap spectrum with analytical energies and plot, the
ten-model CPU/GPU speed benchmark, and both finite-size scaling calculations.
It can take a long time, especially the GBZ calculations and dense finite-size
diagonalizations. Optional flags skip expensive sections:

```bash
.venv/bin/python run_reproduction.py --skip-gbz
.venv/bin/python run_reproduction.py --skip-speed-benchmark --skip-finite-size-scaling
```

The script stops if a stage fails and leaves completed outputs in their
canonical locations, so rerunning replaces results at those same paths.

## Canonical output layout

```text
results/
  spectra/<model>/<method>/<backend>/
    <model>_<method>_spectrum.npz
    <model>_<method>_summary.json
    spectrum.png and spectrum.pdf
  spectra/exactly_solvable_3D/rootgap/gpu/
    exactly_solvable_3D_rootgap_spectrum.npz
    exactly_solvable_3D_rootgap_summary.json
    analytical_bulk_N26.npz
    comparison_summary.json
    spectrum.png and spectrum.pdf
  gbz/
    <model>_<method>_mu_<x|y>.png and .pdf
    <model>/root_count/
      cases, summaries, meshes, and interpolated display grids
  speed_benchmark/
    timings.json
    disagreements.json
    2d/<backend>/ and 3d/<backend>/ for standalone dimension runs
  finite_size_scaling/<short_range|long_range>/
    <model>_<geometry>_L<L>_spectrum.npz
    finite_size_scaling.csv and finite_size_scaling.json
    finite_size_scaling_<square|disk|combined>.{png,pdf}
```

`results/` is ignored by Git because these files are generated. Full runs replace
the fixed filenames. Pilot scans require an explicit output directory so they
cannot replace canonical full-scan results. Any runner's `--output-dir` (or the
3D runner's `--output`) can redirect outputs for experiments.

## Run individual calculations

The 2D OBC energy grids contain 65,813 points. For GPU scans, CPU scans, and
spectrum plots:

```bash
.venv/bin/python implementations/rootgap/d2/gpu/run.py short_range
.venv/bin/python implementations/ronkin/d2/gpu/run.py short_range
.venv/bin/python implementations/rootgap/d2/gpu/run.py long_range
.venv/bin/python implementations/ronkin/d2/gpu/run.py long_range

.venv/bin/python implementations/rootgap/d2/cpu/run.py short_range
.venv/bin/python implementations/ronkin/d2/cpu/run.py short_range
.venv/bin/python implementations/rootgap/d2/cpu/run.py long_range
.venv/bin/python implementations/ronkin/d2/cpu/run.py long_range

.venv/bin/python visualization/render_obc_spectrum.py --model short_range --method rootgap
.venv/bin/python visualization/render_obc_spectrum.py --model long_range --method rootgap
```

The canonical 2D RootGap plots mark disagreements against Ronkin on the same
energy grid. Generate both data files before plotting. The plotter also accepts `--method ronkin` and `--backend cpu`. Model
coefficients are defined in `example_models/<model>/model.py`.

For the exactly solvable 3D model, the default commands write to the same
canonical directory:

```bash
.venv/bin/python example_models/exactly_solvable_3D/run_rootgap3d.py
.venv/bin/python example_models/exactly_solvable_3D/calculate_analytical_bulk.py
.venv/bin/python example_models/exactly_solvable_3D/plot_spectrum_comparison.py
```

The full OBC scan uses a 201×161 energy grid, 127 log-radius points per axis,
and 96 phase points per transverse axis. The shared solver and speed benchmark
retain their 64-radius, 64-phase defaults. The 3D plot marks disagreements
against the exact continuum on the RootGap energy grid. Use
`--pilot --output /tmp/3d-pilot` for a separate pilot run.

Run the full ten-model speed benchmark with:

```bash
.venv/bin/python speed_benchmark/run_full_benchmark.py
```

This writes `results/speed_benchmark/timings.json` and
`results/speed_benchmark/disagreements.json`. The individual 2D/3D benchmark
runners default to fixed directories under `results/speed_benchmark/` as well.

Run finite-size scaling after the canonical 2D GPU RootGap spectra exist:

```bash
.venv/bin/python finite_size_scaling/finite_size_scaling.py short_range
.venv/bin/python finite_size_scaling/finite_size_scaling.py long_range
```

The default sizes are `10 15 20 25 30 35 40 50 60 70 80 90 100`.
For each model and size the script diagonalizes an open clean square, a square
with ten independent boundary-disorder realizations, and an open clean disk.
The square has side length `L`. The disk retains square-lattice sites within
radius `L/2` of the center of the same square. Both retain every model hopping
whose endpoints are inside the sample. Real on-site shifts are applied to the
outermost square perimeter, with default uniform bounds `[-0.5, 0.5]` and
base seed `0`. Use `--disorder-half-width` and `--disorder-seed` to vary them.

The script computes the largest distance from any inside point of the sampled
GPU RootGap spectrum to its nearest finite-size eigenvalue. It computes coverage
for each disorder realization before averaging. The plots show mean coverage against `1/L`, with separate power-law fits for each
geometry over `L >= --fit-from` (default 30). The largest square matrix is
10,000 × 10,000 and the dense diagonalizations can take substantial CPU time.

Reruns overwrite `finite_size_scaling.{csv,json}`,
and `finite_size_scaling_<square|disk|combined>.{png,pdf}` in `results/finite_size_scaling/<model>/`.
The combined plot shows the disordered square and clean disk together. The
clean-square control is saved in the data. Raw spectra and the applied potentials
are saved as `<model>_<geometry>_L<L>_spectrum.npz` in the same directory.
The JSON records per-realization coverage and actual site counts. Use
`--reuse-existing` to resume from matching spectra or `--plot-only` to rebuild
plots from the summary. For concurrent disorder solves, use `--jobs` and set
`OPENBLAS_NUM_THREADS=1` to avoid oversubscribing CPU cores. Use `--output-dir` to keep sensitivity runs separately.

## Run GBZ stages individually

After the corresponding OBC scans finish, each solver finds its canonical OBC
input and output directories from the model name:

```bash
.venv/bin/python implementations/gbz/gbz_rootcount.py short_range
.venv/bin/python visualization/plot_gbz.py --model short_range
```

Repeat with `long_range`. Every command accepts explicit path overrides for
custom runs; defaults use the fixed `results/` layout.
