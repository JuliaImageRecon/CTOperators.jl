# Benchmarks of CTOperators.jl

Compares the projectors of CTOperators.jl (Siddon, Joseph, distance-driven, voxel-driven) with parallelproj (Joseph's
method, C/OpenMP, Python) and RadonKA.jl (exact intersection lengths, as Siddon's method). Run from the
repository root with any Julia; the orchestrator uses the standard library only.

```
julia benchmark/bench.jl list                       # suites, problems, libraries
julia benchmark/bench.jl run quick                  # all libraries, 128³ problems, ≈ 3 min
julia benchmark/bench.jl run standard --threads 1,24
julia benchmark/bench.jl run quick --libs ctoperators-joseph,parallelproj --budget 1
julia benchmark/bench.jl run standard --libs ctoperators-siddon-rocm,ctoperators-joseph-rocm,radonka-rocm --threads 1
julia benchmark/bench.jl run standard --libs ctoperators-siddon-cuda,ctoperators-joseph-cuda,radonka-cuda,parallelproj-cuda --threads 1
```

GPU libraries (`*-rocm`: AMD GPUs through AMDGPU.jl; `*-cuda`: NVIDIA GPUs through CUDA.jl, and
`parallelproj-cuda`, the CUDA build of parallelproj with CuPy arrays in its own environment
`envs/parallelproj-cuda`) run only when named with `--libs`. Before a first CUDA run,
`julia --project=benchmark/envs/parallelproj-cuda benchmark/check_parallelproj_cuda.jl` checks that
parallelproj computes on CuPy arrays directly (otherwise its timings would include transfers). To choose
a `LaunchConfig` for a device, `julia --project=benchmark/envs/ctoperators [-t N] benchmark/tune_launch.jl
<cpu|cuda|rocm> [device] [problem] [projector]` times workgroup sizes and layouts (tiles of detector
cells, runs of voxels) of one projector (`Siddon`, `Joseph`, `DistanceDriven`, `VoxelDriven`) on
one problem. The layout has no effect on a back projection by voxels, the default of Siddon and Joseph for
most cone beams on GPUs.

To check the defaults on another GPU, `julia --project=benchmark/envs/ctoperators benchmark/survey_launch.jl <cuda|rocm>
[device] [sizes]` prints tables of the ways to project (whole rays, blocks of 32 to 256 layers) and back project (rays,
voxels) for cone, helical and parallel beams, with the name of the GPU and the defaults in bold.

Options: `--libs` (comma separated), `--threads` (comma separated, default all cores), `--device`
(the GPU of GPU libraries, counted from 1, default 1; e.g. a free one on a shared machine), `--budget`
(seconds of repeated calls per measurement, default 2). Measure on a quiet machine.

## How it works

Each library runs in a worker process with its own environment (`envs/<lib>/Project.toml`,
instantiated on first use; the methods of CTOperators.jl share `envs/ctoperators`), so competitors never become dependencies of CTOperators.jl, and each
library gets exactly the requested number of threads (`--threads` for Julia, `OMP_NUM_THREADS` for
OpenMP).

- `src/problems.jl`: the problems (image geometry, projection geometry), a phantom of three
  ellipsoids (ImagePhantoms.jl) and the rays on which the error is measured, generated
  deterministically so that every worker sees the same problem. `src/suites.jl`: the suites.
- `worker/worker.jl`: per problem the setup time (second call), forward and back projection
  (minimum and median of repeated calls within the budget; the back projection of random data), and
  the relative error of the forward projection of the voxelized phantom against its analytic line
  integrals on up to 20 000 rays (where the library takes our rays).
- `worker/adapters/<lib>.jl`: maps our problem onto the library:
  - `ctoperators-siddon`, `ctoperators-joseph`, `ctoperators-distancedriven`,
    `ctoperators-voxeldriven`: the projectors, Float32, KernelAbstractions' CPU backend, default
    launch; distance-driven and voxel-driven only on detector geometries.
  - `parallelproj`: `parallelproj_core.joseph3d_fwd/back` with the rays of our geometry as start
    and end points (parallel-beam lines become segments through the volume). Installed from
    conda-forge by CondaPkg.jl into `envs/parallelproj/.CondaPkg` (its compiled backend is not on
    PyPI); arrays are passed without copies (a Julia `(nx, ny, nz)` array is a C-ordered
    `(nz, ny, nx)` array).
  - `radonka`: `radon!`/`backproject!` with the rays of our geometry, for the circular cone beams
    (`RadonFlexibleCone`) and the parallel beams (`RadonParallelRectangle`); it has no helical scans. Its
    projection data have the order `(u, view, v)`, ours `(u, v, view)`.
  - `ctoperators-<method>-rocm` and `-cuda`, `radonka-rocm` and `-cuda`: the same on a GPU,
    with image, data (and RadonKA's angles) as `ROCArray`s or `CuArray`s. Adapters for devices define
    `device_array` (moves the worker's arrays to the device), `synchronize` (the timings wait for
    the device) and `device_name`; the defaults are those of the CPU.

Results go to `out/<time>-<suite>.csv` (not versioned), one row per library, problem and thread
count, with the device.

The methods differ: Siddon's and RadonKA's weights are exact intersection lengths, Joseph's interpolate linearly
within planes. The error column shows what each costs in accuracy on the same phantom.

## Results

CPU only, Float32, AMD Ryzen 9 9900X (12 cores, 24 threads), Julia 1.13.3, CTOperators at e427496,
parallelproj 2.0.7; quick suite, minimum time, 2026-10-31. CTOperators (Joseph) measured
later the same day; Siddon and parallelproj, measured again in that run, agree with these rows to
10 %.

| problem | library | forward, 24 threads | back, 24 threads | forward, 1 thread | back, 1 thread | phantom error |
|---|---|---|---|---|---|---|
| cone128 | CTOperators (Siddon) | 82 ms | 167 ms | 1.26 s | 2.17 s | 0.0091 |
| cone128 | CTOperators (Joseph) | 136 ms | 333 ms | 1.74 s | 5.05 s | 0.0086 |
| cone128 | parallelproj (Joseph) | 139 ms | 375 ms | 1.62 s | 5.40 s | 0.0086 |
| parallel128 | CTOperators (Siddon) | 62 ms | 133 ms | 0.79 s | 2.01 s | 0.0124 |
| parallel128 | CTOperators (Joseph) | 104 ms | 302 ms | 1.32 s | 5.08 s | 0.0085 |
| parallel128 | parallelproj (Joseph) | 146 ms | 363 ms | 1.61 s | 5.50 s | 0.0085 |

cone128: 128³ volume, cone beam with a 128² detector and 180 views (2.95 M rays). parallel128: 128³
volume, parallel beam with a 128² detector and 180 views. Phantom error: relative error of the
projected voxelized phantom against its analytic line integrals.

CTOperators' Joseph gives the same phantom error as parallelproj's (the same method). It runs at the
same speed for cone128 and 1.1 to 1.4× faster for parallel128. On the CPU, Siddon is 1.4 to 1.7×
faster than Joseph forward and 2.0 to 2.5× back.

### GPU

AMD Radeon RX 7900 XT (ROCm 7.2, AMDGPU.jl 2.10), Float32, standard suite, minimum
time, 2026-11-01. CTOperators with `LaunchConfig(; layout=(8, 8), backprojection=:rays)`, workgroups of 64.
The defaults are faster for most of these problems, see [Tiles over the views](#tiles-over-the-views-gpu) and
[Back projection by voxels](#back-projection-by-voxels-gpu). The column "forward, before" is the earlier run
at 4d3b472 with the backend's workgroups and data order. The CPU columns (24 threads)
were measured with the earlier run; the CPU code path is unchanged. The phantom errors on the GPU equal those
on the CPU.

| problem | library | forward, GPU | forward, before | back, GPU | forward, CPU | back, CPU | speedup forward / back |
|---|---|---|---|---|---|---|---|
| cone128 | CTOperators (Siddon) | 5.6 ms | 5.6 ms | 13.5 ms | 77 ms | 160 ms | 14× / 12× |
| cone128 | CTOperators (Joseph) | 6.3 ms | 7.2 ms | 30.7 ms | 138 ms | 336 ms | 22× / 11× |
| parallel128 | CTOperators (Siddon) | 4.9 ms | 5.6 ms | 10.9 ms | 57 ms | 134 ms | 12× / 12× |
| parallel128 | CTOperators (Joseph) | 5.9 ms | 7.2 ms | 28.8 ms | 105 ms | 310 ms | 18× / 11× |
| cone256 | CTOperators (Siddon) | 109 ms | 147 ms | 260 ms | 1.21 s | 2.48 s | 11× / 10× |
| cone256 | CTOperators (Joseph) | 108 ms | 231 ms | 537 ms | 2.26 s | 5.15 s | 21× / 10× |
| helix256 | CTOperators (Siddon) | 53 ms | 61 ms | 118 ms | 0.65 s | 1.29 s | 12× / 11× |
| helix256 | CTOperators (Joseph) | 59 ms | 104 ms | 272 ms | 1.30 s | 2.82 s | 22× / 10× |
| parallel256 | CTOperators (Siddon) | 102 ms | 166 ms | 236 ms | 0.89 s | 2.05 s | 9× / 9× |
| parallel256 | CTOperators (Joseph) | 111 ms | 224 ms | 512 ms | 1.74 s | 4.85 s | 16× / 9× |

cone256: 256³ volume, cone beam with a 256² detector and 360 views (23.6 M rays); helix256: 256³
volume, helical cone beam with 540 views over three turns; parallel256: 256³ volume, parallel beam
with a 256² detector and 360 views.

Observations:

- Launch configuration (`LaunchConfig`): workgroups of 64 instead of the backend's default (chosen
  for maximal occupancy) make the forward projection 1.2–1.9× faster even in data order; tiles of
  8 × 8 detector cells per workgroup instead of consecutive cells of a row give Joseph another
  1.4–1.8×, Siddon little. Together at 256³: Joseph about 2×, Siddon 1.2–1.6× faster, at 128³ up
  to 1.25×. The back projection by rays gains nothing (1–6 % slower, close to the noise). On the CPU tiles
  change the forward projection by less than 4 % (8², 16², 32², 24 threads), so the CPU keeps data
  order and the backend's workgroups. A count of the cache lines per load instruction of a
  wavefront (32 lanes) gives about 17 in both orders. The cause of the gain was not measured.
- Ray setup is negligible: computing and clipping all rays of cone256 takes 0.8 ms, and a
  precomputed ray list (540 MB) gives the same times.
- From 128³ to 256³ the work grows 16× (8× the rays, each twice as long), our GPU times 17–21×
  forward (26–32× before) and 17–22× back.
- By rays with these tiles, Joseph's back projection takes 4–5× its forward projection, Siddon's about 2.3×.

### RadonKA on the same rays

[RadonKA.jl](https://github.com/roflmaostc/RadonKA.jl) 0.7.1 and CTOperators with the default launch
configuration, both with KernelAbstractions 0.10, Float32, minimum time. GPU: CTOperators 0.6.0 (parallel beams with the
back projection for level rays, `launch/level.jl`), 2026-12-28; CPU: branch
`nh/perf` (0.5.0), 2026-12-27. Siddon and RadonKA compute
the same operator and have the same phantom errors. Forward / back.

AMD Radeon RX 7900 XT, AMDGPU.jl 2.13 (also the desktop GPU in use: approximate):

| problem | Siddon | Joseph | RadonKA |
|---|---|---|---|
| cone128 | 1.5 / 4.9 ms | 1.6 / 3.8 ms | 1.5 / 3.8 ms |
| cone256 | 28 / 67 ms | 26 / 49 ms | 22 / 49 ms |
| helix256 | 21 / 45 ms | 21 / 35 ms | – |
| parallel128 | 1.0 / 1.3 ms | 1.5 / 1.3 ms | 1.4 / 1.5 ms |
| parallel256 | 15 / 16 ms | 22 / 17 ms | 7.4 / 7.5 ms |

AMD Ryzen 9 9900X, 24 threads:

| problem | Siddon | Joseph | RadonKA |
|---|---|---|---|
| cone128 | 63 / 161 ms | 70 / 335 ms | 72 / 77 ms |
| parallel128 | 42 / 126 ms | 68 / 317 ms | 4.1 / 45 ms |

- Cone beams on the GPU: RadonKA's forward projection takes as long as Siddon's for 128³ and is 1.3× faster for
  256³, its back projection is 1.3 to 1.4× faster. Joseph's back projection takes about as long as RadonKA's.
- Parallel beams on the GPU: about equal for 128³, for 256³ RadonKA is twice as fast as Siddon's method in both
  directions. It handles the slices together; CTOperators does so in the back projection only.
- Parallel beams on the CPU: RadonKA is faster, 10× in the forward projection. CTOperators traces every ray on its
  own there.
- Cone beam on the CPU: the forward projections take about the same time, RadonKA's back projection is 2.1×
  faster than Siddon's.

### Forward projection by layers

Siddon's forward projection on GPUs goes through the image layer by layer, instead of from plane to plane as on
CPUs. Joseph's method checks the bounds of the image only near the ends of a ray. Both handle four layers per
step of the loop. Forward projection before and after these changes, Float32, minimum of up to 8 runs,
2026-12-27 (GPU: AMD Radeon RX 7900 XT, also the desktop GPU in use: approximate; CPU: 24 threads). The other
tables below were measured before.

| problem | Siddon, before | Siddon | Joseph, before | Joseph |
|---|---|---|---|---|
| cone256, GPU | 52 ms | 31 ms | 63 ms | 44 ms |
| helix, curved detector, 540 views, GPU | 54 ms | 30 ms | 55 ms | 41 ms |
| parallel beam, 256³, 180 views, GPU | 15.5 ms | 7.5 ms | 20.4 ms | 12.4 ms |
| 2D fan beam, 1024², 720 views, GPU | 5.8 ms | 1.9 ms | 6.3 ms | 6.3 ms |
| cone128, CPU | 62 ms | unchanged | 155 ms | 69 ms |
| parallel128, CPU | 41 ms | unchanged | 117 ms | 68 ms |

- By layers, Siddon's back projection by rays takes 15 to 55 % longer on the GPU, so it still goes from plane to
  plane. Joseph's back projection by rays takes the same time as before.
- In images of one layer, Joseph's method has no part without checks and gains nothing.

### Forward projection by blocks (GPU)

Forward projection over whole rays (`forwardprojection=:rays`) and in blocks of 128 layers (`:blocks`), Float32, AMD Radeon RX
7900 XT (also the desktop GPU in use: approximate), minimum of 3 to 6 runs, 2026-12-28. Bold: the default.

| problem | Siddon, whole / blocks | Joseph, whole / blocks | distance-driven, whole / blocks |
|---|---|---|---|
| cone128, 180 views | **1.5** / 2.0 ms | **1.7** / 1.9 ms | **6.6** / 6.8 ms |
| cone256, 360 views | 32 / **30** ms | 47 / **28** ms | 109 / **108** ms |
| cone256, curved detector | 33 / **31** ms | 45 / **29** ms | 110 / **118** ms |
| cone256, 36 of the 360 views | 5.8 / **4.2** ms | 9.4 / **4.3** ms | 18 / **16** ms |
| cone256, 90 views, 2 x 2 rays per cell | 50 / **34** ms | 69 / **33** ms | - |
| cone256, 180 views, as a ray list | 41 / **20** ms | 122 / **25** ms | - |
| helix256, 540 views | 29 / **22** ms | 41 / **23** ms | 138 / **65** ms |
| laminography, 256³, 180 views | 57 / **43** ms | 41 / **35** ms | 49 / **52** ms |
| cone384, 240 views | 85 / **71** ms | 130 / **64** ms | 274 / **252** ms |
| cone512, 180 views | 230 / **142** ms | 318 / **131** ms | 761 / **475** ms |
| helix512, 270 views | 170 / **101** ms | 215 / **91** ms | 559 / **271** ms |
| laminography, 512³, 60 views | 249 / **160** ms | 263 / **141** ms | 222 / **153** ms |
| cone beam, 512 x 512 x 128, 360 views | 41 / **45** ms | 110 / **52** ms | 216 / **212** ms |
| cone beam, 512 x 512 x 64, 360 views | **18** / 23 ms | 51 / **27** ms | **102** / 104 ms |
| parallel256, 360 views | **16** / 19 ms | **24** / 26 ms | **102** / 110 ms |
| parallel512, 180 views | **62** / 80 ms | 146 / **108** ms | **426** / 464 ms |
| parallel beam, 1024 x 1024 x 32, 180 views | **23** / 21 ms | 59 / **28** ms | **147** / 114 ms |
| 2D fan beam, 1024², 720 views | **3.5** / 4.5 ms | 11 / **10** ms | **20** / 22 ms |
| 2D fan beam, 2048², 720 views | **20** / 20 ms | 58 / **36** ms | **75** / 82 ms |

- Blocks of 64 layers need half the memory and take up to 20 % longer than 128.
- The rays along `x` take twice as long as the others in cone256 over whole rays. For 512³, the other rays gain as well.
- By buffer size (`buffersize`), forward / back projection by voxels of Joseph's method. The back projection hardly
  depends on the number of views in the buffer:

| buffer | cone256: layers, views | time | cone512: layers, views | time |
|---|---|---|---|---|
| 4 MB | 12, 15 | 74 / 51 ms | | |
| 9 MB | 30, 34 | 44 / 50 ms | | |
| 18 MB | 64, 68 | 33 / 50 ms | | |
| 35 MB | 128, 133 | 29 / 50 ms | 30, 33 | 189 / 198 ms |
| 70 MB | 260, 267 | 29 / 53 ms | 63, 66 | 151 / 195 ms |
| 138 MB | | | 127, 131 | 142 / 199 ms |
| 276 MB | | | 258, 180 | 155 / 203 ms |

- Subsets share the buffer of their projector. Forward projection of all interleaved subsets, in sum, with whole rays,
  a shared buffer and one buffer per subset:

| problem | subsets | whole rays | shared buffer | own buffers | memory, shared / own |
|---|---|---|---|---|---|
| Siddon, cone256 | 10 | 58 ms | 45 ms | 44 ms | 35 / 347 MB |
| Siddon, cone256 | 30 | 66 ms | 59 ms | 60 ms | 35 / 1042 MB |
| Joseph, cone256 | 30 | 125 ms | 65 ms | 65 ms | 35 / 1042 MB |
| Joseph, helix256 | 30 | 72 ms | 34 ms | 33 ms | 35 / 1042 MB |
| Siddon, cone512 | 10 | 274 ms | 269 ms | 269 ms | 138 / 1382 MB |
| Siddon, cone512 | 30 | 287 ms | 298 ms | - | 138 MB / - |
| Joseph, cone512 | 10 | 411 ms | 247 ms | 247 ms | 138 / 1382 MB |
| Joseph, helix512 | 30 | 296 ms | 201 ms | - | 138 MB / - |

### Tiles over the views (GPU)

AMD Radeon RX 7900 XT, Float32, minimum of up to 6 runs, 2026-12-27, branch `nh/perf` (the GPU was also the
desktop GPU in use: approximate). `layout=(8, 8)`, tiles of one view, against the default for the geometry
(see `LaunchConfig`); all back projections by rays (`backprojection=:rays`). The forward projections are
identical, the back projections agree to 1e-6.

| problem | default | Siddon, `(8, 8)` forward / back | Siddon, default | Joseph, `(8, 8)` forward / back | Joseph, default |
|---|---|---|---|---|---|
| cone128 | (8, 1, 8) | 5.5 / 13.5 ms | 2.4 / 10.1 ms | 5.5 / 30.6 ms | 2.4 / 26.3 ms |
| cone256 | (8, 1, 8) | 109 / 262 ms | 53 / 201 ms | 98 / 542 ms | 65 / 433 ms |
| cone256, detector `u` along the axis | (1, 8, 8) | 132 / 290 ms | 54 / 202 ms | 115 / 577 ms | 66 / 433 ms |
| cone256, 36 of the 360 views | (8, 1, 8) | 12.8 / 25.7 ms | 9.2 / 20.0 ms | 13.1 / 53.7 ms | 14.0 / 45.3 ms |
| parallel256 | (8, 1, 8) | 101 / 237 ms | 32 / 166 ms | 104 / 512 ms | 37 / 465 ms |
| 2D fan beam, 1024², 720 views | (8, 1, 8) | 24.6 / 27.9 ms | 5.9 / 20.4 ms | 29.5 / 35.0 ms | 6.4 / 28.2 ms |

Geometries whose detector rows do not stay at one height take `(8, 8, 1)`. For laminography
`(4, 4, 4)` is faster, for helical scans it is 2–4 % slower over forward plus back. Minimum of
up to 6 runs, same day (`helix256` as above; laminography: 256³ volume, 256² detector, 360 views,
parallel rays inclined by 30°; axis along `x`: cone128 rotated about the `x` axis):

| problem | projector | (8, 8, 1) | (4, 4, 4) | (8, 1, 8) |
|---|---|---|---|---|
| helix256 | Siddon | 51 / 114 ms | 48 / 121 ms | 47 / 113 ms |
| helix256 | Joseph | 55 / 269 ms | 51 / 279 ms | 73 / 232 ms |
| laminography256 | Siddon | 137 / 270 ms | 94 / 247 ms | 119 / 273 ms |
| laminography256 | Joseph | 101 / 400 ms | 73 / 402 ms | 95 / 396 ms |
| cone128, axis along `x` | Siddon | 2.7 / 8.7 ms | 2.8 / 8.8 ms | 14.5 / 30.0 ms |
| cone128, axis along `x` | Joseph | 2.5 / 14.7 ms | 2.2 / 15.5 ms | 7.4 / 73.2 ms |

### Back projection by voxels (GPU)

AMD Radeon RX 7900 XT, Float32, minimum of up to 8 runs, 2026-12-27, branch `nh/perf` (the GPU was also the
desktop GPU in use: approximate). `SiddonProjector` and `JosephProjector`, back projection with one thread per
ray (`LaunchConfig(; backprojection=:rays)`) and with one thread per 16 voxels (`:voxels`, the default on GPUs
for the 3D problems of the table), 16 views per batch. Both agree to 1e-5. Joseph with batches of 8 views,
half the buffer, takes at most 3 % longer for the 256³ volumes and up to 30 % longer for the smaller problems.

| problem | Siddon `:rays` | Siddon `:voxels` | Joseph `:rays` | Joseph `:voxels` |
|---|---|---|---|---|
| cone128 | 10.0 ms | 5.0 ms | 26.2 ms | 3.7 ms |
| cone256 | 200 ms | 67.9 ms | 433 ms | 49.3 ms |
| cone256, 36 of the 360 views | 20.2 ms | 7.3 ms | 45.4 ms | 5.3 ms |
| cone, 256³ volume, detector 1024² with cells of a quarter of the size, 48 views | 490 ms | 68.1 ms | 1074 ms | 63.9 ms |
| helix, curved detector (256³ volume, 256 × 128 detector, 360 views, 3 turns) | 77.4 ms | 36.8 ms | 181 ms | 29.1 ms |
| 2D fan beam, 512², 360 views | not measured | not measured | 4.7 ms | 3.0 ms |
| 2D fan beam, 1024², 720 views | 20.0 ms | 28.3 ms | 28.1 ms | 22.8 ms |

The fan beams of the table have a flat detector. With a curved one, Joseph's method takes 4.7 ms by rays and
4.3 ms by voxels for 512², and 28.1 ms by rays and 36.3 ms by voxels for 1024². These fan beams were measured with the
way for cone beams. The way for level rays (`launch/level.jl`), which parallel beams and images of one layer take now,
2026-12-28, CTOperators 0.6.0 with this change, minimum time, 64 views per batch for one layer, else 16:

| problem | Siddon `:rays` | Siddon `:voxels` | Joseph `:rays` | Joseph `:voxels` |
|---|---|---|---|---|
| parallel128 | 9.0 ms | 1.8 ms | 27.3 ms | 1.8 ms |
| parallel256 | 165 ms | 15.5 ms | 479 ms | 16.7 ms |
| parallel beam, 256² × 8, 360 views | 5.3 ms | 1.4 ms | 15.0 ms | 1.5 ms |
| 2D parallel beam, 128², 180 views | 0.17 ms | 0.22 ms | 0.19 ms | 0.21 ms |
| 2D parallel beam, 256², 360 views | 0.89 ms | 0.69 ms | 1.7 ms | 0.67 ms |
| 2D parallel beam, 512², 360 views | 2.5 ms | 1.9 ms | 3.9 ms | 1.8 ms |
| 2D parallel beam, 1024², 720 views | 15.6 ms | 14.1 ms | 26.5 ms | 13.3 ms |
| 2D parallel beam, 2048², 720 views | 73.2 ms | 54.2 ms | 107.5 ms | 51.4 ms |
| 2D fan beam, 1024², 720 views | 19.9 ms | 14.3 ms | 28.0 ms | 13.1 ms |

On the CPU (6 threads) Joseph's `:voxels` is faster
for a cone beam (64³ volume, 90 views: 27 ms against 61 ms), about equal for a helix (27 against 23 ms) and
slower for a 2D fan beam (76 against 22 ms), so the default there is `:rays`, too.

Several rays per cell, `sampled(op; detector=DetectorSampling(RegularPoints(2)))` with 2 × 2 rays, 256³
volume, 256² detector, 72 views at 1° (2026-12-27, minimum of 4 runs), back projection:

| detector | Siddon `:rays` | Siddon `:voxels` | Joseph `:rays` | Joseph `:voxels` |
|---|---|---|---|---|
| flat | 145 ms | 58 ms | 322 ms | 41 ms |
| curved | 144 ms | 61 ms | 319 ms | 44 ms |

### Masks (GPU)

AMD Radeon RX 7900 XT, Float32, cone256 (256³ volume, 256² detector, 360 views), minimum time,
2026-11-02, branch `nh/masks` (the GPU was also the desktop GPU in use: approximate). Image masks:
the circular field of view (the circle inscribed in the volume, one voxel inside its border) and a
box of 64³ voxels in the center; ray mask: 20 % of the rays masked at random.

| image mask | ray mask | Siddon forward / back | Joseph forward / back |
|---|---|---|---|
| none | none | 111 / 264 ms | 113 / 537 ms |
| none | 20 % masked | 96 / 212 ms | 108 / 438 ms |
| circle | none | 111 / 257 ms | 115 / 542 ms |
| box 64³ | none | 2.6 / 6.7 ms | 3.1 / 18.0 ms |
| box 64³ | 20 % masked | 2.2 / 5.5 ms | 2.9 / 15.0 ms |

Rays are clipped to the bounding box of the image mask: a small region of interest makes the projections 30 to
43× faster; the circle fills its box and gains nothing. Masked rays are not traced: the back projection by
rays, measured here, gets faster by about the masked fraction. A back projection by voxels reads zeros for
them and saves no time.

### Several rays per cell (GPU)

AMD Radeon RX 7900 XT, Float32, 128³ volume, 128² detector, 180 views (circular cone beam),
minimum of 5 runs, 2026-11-03, branch `nh/multiray` (the GPU was also the desktop GPU in use:
approximate). Measured with the geometry wrapper `MultiRay` of that time; the same kernels sample
the cells with `sampled(op; detector=DetectorSampling(points; weights))`.

| geometry | Siddon forward / back | Joseph forward / back |
|---|---|---|
| plain | 6.0 / 13.7 ms | 6.8 / 31.0 ms |
| `RegularPoints(1)` | 5.8 / 13.5 ms | 6.8 / 31.0 ms |
| `RegularPoints(2)` | 24.7 / 53.3 ms | 29.9 / 123.7 ms |
| `JitteredPoints(2)` | 25.8 / 54.9 ms | 30.2 / 125.4 ms |
| `JitteredPoints(2)`, `GaussianWeights(0.4)` | 24.1 / 54.9 ms | 29.8 / 125.7 ms |

One ray per cell costs the same as the plain geometry; 4 rays per cell take about 4 times as long.
Random positions (a hash per ray) and Gaussian weights are not measurable.

### Voxel indices in Int32 (GPU)

AMD Radeon RX 7900 XT, Float32, 128³ volume, 128² detector, 180 views (circular cone beam), one ray
per cell, minimum of 15 runs, two runs per version, 2026-11-04 (the GPU was also the desktop GPU in
use: approximate).

| voxel indices | Siddon forward / back | Joseph forward / back |
|---|---|---|
| Int64 | 5.9–6.4 / 13.4–13.6 ms | 6.6–6.8 / 30.6 ms |
| Int32 | 6.0–6.1 / 13.3–13.4 ms | 5.7–6.0 / 30.5 ms |

### Float16 and BFloat16 images (GPU)

AMD Radeon RX 7900 XT, projectors in Float32, one ray per cell, random images, circular cone beam
(`n³` volume, `n²` detector, `dso = 2n`, `dsd = 4n`), minimum of 10 or 15 runs, 2026-11-05 to
2026-11-08 (the GPU was also the desktop GPU in use: approximate). Two runs per case at 256³.

| case | image | Siddon | Joseph |
|---|---|---|---|
| forward, 256³, 360 views | Float32 | 109.3, 109.3 ms | 98.5, 97.8 ms |
| forward, 256³, 360 views | Float16 | 93.2, 94.4 ms | 84.1, 84.1 ms |
| forward, 128³, 180 views | Float32 | 6.14 ms | 5.41 ms |
| forward, 128³, 180 views | Float16 | 5.16 ms | 5.08 ms |
| back, 128³, 180 views, from Float32 / Float16 data | Float32 | 13.69 / 13.36 ms | 30.53 / 30.51 ms |

The forward projection with a Float16 image took about 14 % less time at 256³; the back projection
did not change. The 256³ forward times, measured again with values converted on reading
(`nh/mixedprecision`), were 108.9 and 109.2 ms against 94.2 and 94.5 ms (Siddon) and 98.3 and
101.0 ms against 83.1 and 83.7 ms (Joseph).

BFloat16 (`nh/bfloat16`, 2026-11-09, same GPU, measured with a script: minimum of 3 runs, 128³, 180
views, random images and data). Images and data stored in the given type, projectors in Float32;
the last column is the back projection into an image of the given type (atomic additions in that
type):

| projector | storage | forward | back into Float32 | back into the storage type |
|---|---|---|---|---|
| Siddon | Float32 | 6.5 ms | 15.1 ms | – |
| Siddon | Float16 | 5.0 ms | 14.9 ms | 17.5 ms |
| Siddon | BFloat16 | 5.2 ms | 14.8 ms | 17.1 ms |
| Joseph | Float32 | 5.8 ms | 34.5 ms | – |
| Joseph | Float16 | 4.7 ms | 34.6 ms | 38.7 ms |
| Joseph | BFloat16 | 5.1 ms | 34.5 ms | 36.5 ms |
| distance driven | Float32 | 12.9 ms | 32.1 ms | – |
| distance driven | Float16 | 10.1 ms | 32.1 ms | 41.8 ms |
| distance driven | BFloat16 | 10.5 ms | 32.1 ms | 41.2 ms |

BFloat16 storage took about as long as Float16 storage; the back projection into a Float16 or
BFloat16 image took longer than into a Float32 image.

### Voxel-driven projector: per-view tables and runs of voxels

`julia --project=benchmark/envs/ctoperators -t 24 benchmark/tune_launch.jl cpu 1 cone128 VoxelDriven`
and `... tune_launch.jl rocm 1 cone128 VoxelDriven` (forward and back projection, default scale).
`project_point` is computed from a 3 × 4 matrix per view (an affine map for parallel beams), and within a run the matrix
row values of a voxel follow from those of its neighbor by adding a step.

Float32, AMD Ryzen 9 9900X (24 threads, KernelAbstractions' CPU backend), Radeon RX 7900 XT (ROCm),
Julia 1.13.3, CTOperators at 9523bdb, 2026-11-15; workgroups of the size KernelAbstractions chooses:

| layout | cone128, CPU forward / back | cone128, ROCm forward / back |
|---|---|---|
| () one voxel per thread | 317 / 280 ms | 5.36 / 6.26 ms |
| (2,) | 258 / 222 ms | 5.20 / 5.80 ms |
| (4,) | 234 / 164 ms | 6.09 / 5.90 ms |
| (8,) | 234 / 100 ms | 7.17 / 6.72 ms |
| (16,) | 258 / 108 ms | 7.46 / 7.32 ms |
| default | 231 / 100 ms (8,) | 5.11 / 5.77 ms (2,) |

- CPU: runs of 8 make the back projection 2.8× faster than one voxel per thread, the forward
  projection 1.4×; longer runs are not faster.
- ROCm: the differences between runs of 1, 2 and 4 are at most 0.9 ms, longer runs are slower.
  Workgroups of 64 or 256 instead of KernelAbstractions' choice change the times by at most 0.3 ms
  for runs of 1 and 2, for longer runs by up to 1.0 ms.
- Before the per-view tables (e60ce11, one voxel per thread, `project_point` of the geometry, on
  a circular scan with 360 views, 256 × 128 cells and 128³ voxels): CPU back 864 ms, forward 1134 ms; ROCm back 19.3 ms, forward
  50.2 ms; the same scan at 9523bdb with the default launch: CPU back 205 ms, forward 824 ms; ROCm
  back 13.5 ms, forward 48.8 ms.
