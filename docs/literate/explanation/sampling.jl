# # Sampling the Detector Cells
#
# A ray-driven projector traces one ray per data element, from the source to the center of a
# detector cell.
# A real measurement averages over the area of the cell. This page explains what [`sampled`](@ref)
# computes with samples of the detector cells ([`DetectorSampling`](@ref)), how the samples are placed
# and weighted, how they are executed, and where random positions come from.
# [Use Several Rays per Cell](@ref) shows how to use them.

using CTOperators, CairoMakie
include(joinpath(pkgdir(CTOperators), "docs", "utils", "multiray_figures.jl")) #hide
nothing #hide

# ## What is computed
#
# A ray-driven projector such as [Siddon's Method](@ref) or [Joseph's Method](@ref) treats a
# detector cell as a point: one ray from the source to the center of the cell. When the cells are
# large compared to the voxels, the back projection of such rays has gaps (Miao 2013, p. 29). A real
# cell integrates over its area. `sampled(op; detector=DetectorSampling(points; weights))` replaces
# the one ray by `K` rays per cell, ending at the offsets given by `points`, and averages their line
# integrals with the ray weights ``w_{ik}`` given by `weights`:
#
# ```math
# y_i = \sum_{k=1}^K \frac{w_{ik}}{\sum_l w_{il}} \int_{\text{ray } (i, k)} x
# ```
#
# The back projection is the exact adjoint: every ray adds its share ``w_{ik} / \sum_l w_{il}`` of
# ``y_i``. Miao (2013) calls the integral over the area of a ray path the "area integral" model; the
# rays of a cell sample such an integral.
#
# ### Averaging intensities
#
# The weights above average **line integrals** ``p_k``, which keeps the operator linear. A detector
# counts the photons of all rays of a cell, ``\exp(-p_k)`` each, and the logarithm is taken after
# that sum. With the same samples and normalized weights, this gives
#
# ```math
# p_i = -\log \sum_k w_{ik} \exp(-p_{ik}).
# ```
#
# It is never larger than the mean of the ``p_{ik}``, and differs from it where the rays of one data
# element see different line integrals, at edges. The `IntensityModel` of
# [CTReco.jl](https://JuliaImageRecon.github.io/CTReco.jl/dev/generated/explanation/intensity_model/)
# computes it.

# ## Positions on the detector
#
# Positions are counted in cells: cell `(iu, iv)` has its center at `(iu, iv)` and its edges at
# half-integers. Every detector geometry knows the ray that ends at any position
# (`CTOperators.cell_ray`): on a flat detector a point on the plane, on an arc detector a point on
# the cylinder around the source at the angle that belongs to the position, on a parallel-beam
# detector a line through that point. So the rays of a cell sample its actual shape, also on curved
# detectors.
#
# The point strategies give the offsets of the rays from the cell center, where ±1/2 are the cell
# edges; some go beyond them. The weighting strategies give a ray weight for every offset. In the
# figure the blue square is one cell, the dotted lines its subcells, and the orange points the rays,
# with the marker area relative to the largest ray weight in the panel:

fig = points_figure([("RegularPoints(3, 3)", RegularPoints(3, 3), UniformWeights()), #hide
                     ("JitteredPoints(3, 3)", JitteredPoints(3, 3; seed=1), UniformWeights()), #hide
                     ("RandomPoints(9)", RandomPoints(9; seed=3), UniformWeights()), #hide
                     ("GaussianPoints(9, 0.3)", GaussianPoints(9, 0.3; seed=1), UniformWeights()), #hide
                     ("RegularPoints(3, 3),\nGaussianWeights(0.3)", RegularPoints(3, 3), GaussianWeights(0.3))]) #hide
save("sampling_points.png", fig) #hide
nothing #hide
# ![Point strategies in one cell](sampling_points.png)

# * **Regular points** sit at the centers of `su × sv` subcells: the midpoint rule for the integral
#   over the cell, a sum at equal distances.
# * **Jittered points** move each regular point to a random position within its subcell ("jittered
#   sampling", Cook 1986, also called stratified sampling). They keep the even spread, and
#   neighboring cells do not share the same pattern.
# * **Random points** are spread anywhere in the cell, so their mean differs from the average over
#   the cell by a random amount. [Use Several Rays per Cell](@ref) shows an example with 4 rays per
#   cell.
# * **Gaussian points** are normally distributed around the cell center, and all rays count equally:
#   the distribution of the positions is the weighting. Points may land outside the cell, which
#   models blur across neighboring cells.
# * **Given points** (`Points`) are the same in every cell and may lie outside it.
# * **Gaussian weights** describe a similar response with fixed positions: the points stay where
#   they are, and the rays near the edges count less.
#
# For images one voxel thick in `z` (2D images, or 3D images with `nz = 1`) the projectors keep all
# rays in the image plane: `RegularPoints` and `JitteredPoints` with several subcells along `v` are
# rejected, and the other strategies get offsets along `v` of 0. Joseph's method
# interpolates along `z` between voxel centers, so a ray away from the plane through the voxel
# centers is weighted down, and a tilted ray may leave the image.

# ## Shifted geometries
#
# A projector that does not sample in its kernel gets one geometry per detector sample, with the
# positions on the detector shifted by the offset of the sample. For a flat detector and a parallel
# beam these are plain `ConeBeam`s and `ParallelBeam`s with a moved detector center. A detector on an
# arc is a cylinder about the source, so its samples are [`CTOperators.Shifted`](@ref) geometries,
# which move the end of the rays along the cylinder.
#
# ## Fused and sequential
#
# A projector samples in one of two ways:
#
# * **In its kernel** ("fused"): Siddon's and Joseph's methods sample the detector cells in their
#   kernels. Each thread handles one data element and traces its `K` rays; the operator is a
#   projector on a geometry with several rays per cell. On GPUs, the back projection goes by voxels
#   instead if the points are the same in every cell and the geometry allows it (see [Back Projection
#   by Voxels](@ref)).
# * **One projector per sample** ("sequential"): every other projector. `sampled` builds a projector
#   on a shifted geometry for each sample and sums them with their weights per view in a
#   [`SampleSum`](@ref). It costs `K` projections and holds one data and one image buffer, and the
#   buffer of every projector that back projects by voxels. Shifting a geometry moves all its cells
#   alike, so sequential detector sampling needs points that are the same in every cell
#   ([`CTOperators.varies_per_cell`](@ref)); jittered, random and Gaussian points need a projector
#   that samples in its kernel.
#
# The keyword `execution` chooses: `:auto` (in the kernel where the projector can, else one projector
# per sample), `:fused` or `:sequential`. What is possible at all is decided by dispatch on the
# projector, the geometry and the sampling ([`CTOperators.supports_sampling`](@ref)): a ray list has
# no cells, and the distance-driven projector refuses detector sampling, since its footprint already
# covers the cell. Whether a kernel samples is
# [`CTOperators.fuses_sampling`](@ref); a projector of another package declares it with one method
# (see [Write a Sampling Strategy](@ref)).
#
# [`stacked`](@ref) keeps the projections of the samples side by side, a [`SampleStack`](@ref) with
# data `K` times the size, for models that are not a mean of line integrals.
#
# ## Random positions without a random number generator
#
# The random positions must be the same in the forward and in the back projection, in every call
# and on every device: otherwise the back projection would not be the adjoint of the forward
# projection, and an iterative solver would see a different matrix in every iteration. A random
# number generator with state cannot give that in parallel kernels. Instead the positions are
# computed from the indices with a hash function, as GPU renderers do: `pcg4d` of Jarzynski and
# Olano (2020) maps four numbers, here the detector cell, the view, the number of the ray in the cell
# and the seed, to four numbers that look independent even for neighboring inputs; two of them
# give the offsets.
#
# The view is numbered as in the full scan: `subset` of a sampled operator keeps these numbers, so
# the rays of a subset are those of the same views of the full operator, as [ordered-subset
# methods](@ref "Use Ordered Subsets and Normalizations") require. A different seed gives a
# different, again fixed, set of positions: `DetectorSampling(JitteredPoints(4, 1; seed=2))`.
#
# ## Implementation
#
# * The number of rays per cell `K` is a type parameter of the point strategy. The loop over the
#   rays of a cell has a length known to the compiler. With `K = 1` the projector is as fast as on
#   the plain geometry in our benchmark (128³ on a GPU, see below).
# * The kernels are those of the plain projectors: each thread handles one data element. For a cell
#   with several rays it traces the `K` rays one after the other and adds them up (forward), or
#   first sums the ray weights and then lets every ray add its share (back, by rays). By voxels, the
#   threads go over the image once per ray of the cell. No memory per ray is needed.
# * The time is about `K` times that of one ray; jittered offsets and Gaussian ray weights added
#   nothing measurable on a GPU (see the
#   [benchmarks](https://github.com/JuliaImageRecon/CTOperators.jl/blob/main/benchmark/README.md#several-rays-per-cell-gpu)).
# * The ray mask applies per data element (a masked element skips all its rays), the clipping to the
#   bounding box of the image mask per ray; by voxels, the data of masked elements are set to zero.
# * `sampled(subset(op, views); ...)` numbers the views of the subset anew, so its random offsets
#   differ from those of the same views of `sampled(op; ...)`: subset after sampling.
# * The voxel-driven projector samples the detector cells through one projector per sample.
# * A geometry with several rays per cell has no single ray per data element. A projector that
#   traces only one ray per cell fails with a `MethodError` for `ray` when applied, instead of
#   silently ignoring the other rays.
#
# ## References
#
# - R. L. Cook, "Stochastic sampling in computer graphics", ACM Transactions on Graphics 5(1),
#   51–72, 1986.
# - M. Jarzynski, M. Olano, "Hash functions for GPU rendering", Journal of Computer Graphics
#   Techniques 9(3), 21–38, 2020.
# - C. Miao, "Comparative studies of different system models for iterative CT image
#   reconstruction", master's thesis, Wake Forest University, 2013.
