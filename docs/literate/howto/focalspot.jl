# # Model the Focal Spot
#
# The X-ray source is not a point: the rays start from a focal spot of some size. This guide models
# it with [`FocalSpot`](@ref) and [`sampled`](@ref): it shows the blur of a point at two
# magnifications, the shapes of a spot, and a reconstruction with and without the spot in the model.
# [Sampling the Beam](@ref) explains what is computed.

using CTOperators, ImagePhantoms, RegularizedLeastSquares, LinearOperatorCollection, CairoMakie, LinearAlgebra
using CTOperators.Tomograms: axiscoords
include(joinpath(pkgdir(CTOperators), "docs", "utils", "tutorial_figures.jl")) #hide
include(joinpath(pkgdir(CTOperators), "docs", "utils", "multiray_figures.jl")) #hide
nothing #hide

# ## The scan
#
# A 2D image of 128 × 128 pixels of 0.5 mm and a fan beam with a flat detector: 360 views over one
# turn, the source 100 mm from the axis, the detector 300 mm from the source, 256 cells of 1 mm. A
# point at distance `r` from the source is magnified by `M = 300 / r` onto the detector. In an image
# one voxel thick in `z` the rays stay in the image plane, so the spot is sampled along the detector
# rows (`u`) only: it needs one row of points (`RegularPoints(n, 1)`); several rows and `DiskPoints`
# are rejected. [Sampling the Beam](@ref) shows why the spot blurs the projections.

image = GridGeometry((128, 128); spacing=(0.5, 0.5), center=(0, 0))
geometry = circular_cone_beam(; angles=range(0, 2pi, 361)[1:360], dso=100, dsd=300, nu=256, nv=1, du=1.0)
op = JosephProjector(image, geometry);

# ## The blur of a point
#
# One pixel, once 30 mm toward the source (`M = 300/70 ≈ 4.3` in the first view, where the source is
# at `y = 100` mm) and once 30 mm toward the detector (`M = 300/130 ≈ 2.3`). The detector profiles of
# the first view, for a point source and for spots of 0.5 and 1 mm, each sampled by 15 regular
# points along its width:

y_axis = collect(axiscoords(image, 2))
pixel_at(y) = (x = zeros(Float32, 128, 128); x[64, argmin(abs.(y_axis .- y))] = 1; x)
sizes = (0.0, 0.5, 1.0)
profile(x, f) = (sampled(op; source=FocalSpot(f; points=RegularPoints(15, 1))) * x)[:, 1, 1]
profiles = Dict((y, f) => profile(pixel_at(y), f) for y in (30, -30), f in sizes);

#-

fig = Figure(size=(820, 300)) #hide
for (j, (y, M)) in enumerate(((30, "M = 4.3"), (-30, "M = 2.3"))) #hide
  ax = Axis(fig[1, j]; xlabel="u (cells)", ylabel="value", title="pixel at y = $y mm, $M") #hide
  for f in sizes #hide
    lines!(ax, 1:256, profiles[(y, f)]; label=f == 0 ? "point source" : "spot $f mm") #hide
  end #hide
  xlims!(ax, 116, 141) #hide
  j == 2 && axislegend(ax) #hide
end #hide
save("focalspot_profiles.png", fig) #hide
nothing #hide
# ![Detector profiles of a pixel for a point source and two spot sizes](focalspot_profiles.png)

# Each source sample shifts the shadow of the pixel on the detector by `-(M - 1)` times its offset,
# so the profile with the spot is that of the point source, convolved with the positions of the
# samples scaled by `M - 1`. Variances add under convolution: the variance of the profile (in
# cells²) grows by that of the 15 regular points over the width `f`, `f² (15² - 1) / (12 · 15²)`,
# times `(M - 1)²`, divided by the cell size squared. Measured against this prediction, with
# `M = 300 / (100 - y)` for the pixel at `y`:

centroid_var(p) = (c = sum((1:256) .* p) / sum(p); sum(((1:256) .- c) .^ 2 .* p) / sum(p))
magnification(y) = 300 / (100 - y_axis[argmin(abs.(y_axis .- y))])
spot_var(f, y) = f^2 * (15^2 - 1) / (12 * 15^2) * (magnification(y) - 1)^2 / 1.0^2
[(y=y, f=f, measured=round(sqrt(centroid_var(profiles[(y, f)])); digits=3),
  predicted=round(sqrt(centroid_var(profiles[(y, 0.0)]) + spot_var(f, y)); digits=3))
 for y in (30, -30) for f in sizes]

# `measured` and `predicted` are standard deviations of the profiles in cells. The blur grows with
# the spot size and is larger for the pixel near the source: with the same spot, the two pixels are
# blurred by different amounts, the depth-dependent blur of the source (Tilley et al. 2016).
# Measurement and prediction differ by up to 0.024 cells: the prediction treats the profile as
# shifted copies of a continuous one, while the cells of 1 mm sample each shifted copy at other
# positions.
#
# ## Shapes of the spot
#
# The points of a spot are given in units of its size, `±1/2` at its edges, by a point strategy, and
# weighted by a weighting strategy, as for the detector cells ([Use Several Rays per Cell](@ref)): a
# rectangle (`RegularPoints`), a circle or ellipse (`DiskPoints`), or a profile with Gaussian
# weights. In the figure the blue square spans the offsets `±1/2` (for `DiskPoints` the spot is the
# inscribed disk), the dotted lines divide it into the subcells of `RegularPoints`, and the orange
# points are the samples, with the marker area relative to the largest weight. These shapes have
# several rows of points: they are for 3D images.

fig = points_figure([("RegularPoints(5, 5)", RegularPoints(5, 5), UniformWeights()), #hide
                     ("DiskPoints(3, 8)", DiskPoints(3, 8), UniformWeights()), #hide
                     ("RegularPoints(5, 5),\nGaussianWeights(0.25)", RegularPoints(5, 5), GaussianWeights(0.25))]) #hide
save("focalspot_shapes.png", fig) #hide
nothing #hide
# ![Samples of a rectangular, a circular and a Gaussian spot](focalspot_shapes.png)

# In 3D (`fu × fv`, with `fv` along the detector columns), for example a circular spot of 0.4 mm:
#
# ```julia
# spot = FocalSpot(0.4; points=DiskPoints(3, 8))
# ```
#
# No projector samples a spot in its kernel, so the spot is sampled sequentially (see [Sampling the
# Beam](@ref)): `sampled` builds one projector per sample, on a geometry whose source is shifted, and
# sums them in a [`SampleSum`](@ref) of 7 projectors here. Its cost is
# the number of samples times that of one projection; that works for every projector. On GPUs, each
# projector that back projects by voxels holds a buffer (see [Back Projection by Voxels](@ref)):

A = sampled(op; source=FocalSpot(0.6; points=RegularPoints(7, 1)));

# ## A reconstruction with the spot in the model
#
# The data are simulated on an image with twice the resolution, with a spot of 1.5 mm (15 samples)
# and 4 rays per detector cell: [`sampled`](@ref) takes both in one call. The reconstructions use
# Joseph's method with one ray per cell, once with a point source and once with the spot (7 samples),
# 30 iterations of CGNR each:

fine = GridGeometry((256, 256); spacing=(0.25, 0.25), center=(0, 0))
shepp = shepp_logan(SheppLoganToft(); fovs=(64, 64))
x_true = Float32.(phantom(axiscoords(image, 1), axiscoords(image, 2), shepp, 2))
x_fine = Float32.(phantom(axiscoords(fine, 1), axiscoords(fine, 2), shepp, 2))
y = sampled(JosephProjector(fine, geometry); source=FocalSpot(1.5; points=RegularPoints(15, 1)),
            detector=DetectorSampling(RegularPoints(4, 1))) * x_fine;

function reconstruct(A, y; iterations=30)
  solver = createLinearSolver(CGNR, A; AHA=normalOperator(A), iterations)
  reshape(solve!(solver, vec(y)), size(x_true))
end
spot = FocalSpot(1.5; points=RegularPoints(7, 1))
x_point = reconstruct(op, y)
x_spot = reconstruct(sampled(op; source=spot), y);

#-

fig = images_figure([("phantom", x_true), ("point source", x_point), ("focal spot", x_spot)]; #hide
                    colorrange=(0, 0.4), truth=x_true) #hide
save("focalspot_reconstructions.png", fig) #hide
nothing #hide
# ![Reconstructions with a point source and with the spot in the model](focalspot_reconstructions.png)

# The titles give the relative error to the phantom, `norm(x - x_true) / norm(x_true)`: 0.18 with a
# point source, 0.16 with the spot in the model; the window 0 to 0.4 shows the soft tissue. With the
# spot in the model the skull is sharper, and rings appear outside it. A profile through the middle
# row:

fig = Figure(size=(820, 300)) #hide
ax = Axis(fig[1, 1]; xlabel="x (mm)", ylabel="value") #hide
for (name, x) in (("phantom", x_true), ("point source", x_point), ("focal spot", x_spot)) #hide
  lines!(ax, collect(axiscoords(image, 1)), x[:, 64]; label=name) #hide
end #hide
axislegend(ax; position=:ct) #hide
save("focalspot_profile.png", fig) #hide
nothing #hide
# ![A profile through the reconstructions](focalspot_profile.png)

# With the spot in the model the skull reaches the value of the phantom (1.0, against 0.87 with a
# point source), and next to it the profile over- and undershoots.

# ## Notes
#
# * A focal spot works with every projector on `ConeBeam` and `ArcConeBeam`. Detector sampling works
#   on every detector geometry (`ParallelBeam` too) with every projector except the distance-driven
#   one. Both also run on a GPU (`storage=CuArray` etc. when building the projector).
# * A detector cell counts the photons of all rays from the spot before the logarithm is taken:
#   [From Intensities to Line Integrals](@ref) explains the difference to the mean of the line integrals
#   that `sampled` computes.
#
# ## References
#
# - S. Tilley II, J. H. Siewerdsen, J. W. Stayman, "Model-based iterative reconstruction for
#   flat-panel cone-beam CT with focal spot blur, detector blur, and correlated noise", Physics in
#   Medicine and Biology 61(1), 296–319, 2016.
