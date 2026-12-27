# # Tomosynthesis
#
# Not every scanner rotates. In digital tomosynthesis, used in mammography and chest imaging, the
# detector stays fixed below the object and the source moves along a short path above it. This
# tutorial builds the geometry view by view as a general [`ConeBeam`](@ref) and shows
# what the small angular range does: sharp slices parallel to the detector, but little resolution in
# depth.

using CTOperators, ImagePhantoms, RegularizedLeastSquares, LinearOperatorCollection, CairoMakie
using CTOperators.Tomograms: axiscoords
include(joinpath(pkgdir(CTOperators), "docs", "utils", "tutorial_figures.jl")) #hide
nothing #hide

# ## The object
#
# A slab of 64 × 64 × 32 voxels of 1 mm, the `z` axis pointing from the detector to the source.
# Three balls of radius 5 mm lie side by side along `x`, at three depths: `z = -8`, `0` and `8` mm.

image = GridGeometry((64, 64, 32); center=(0, 0, 0))
balls = [ellipsoid((x, 0, z), (5, 5, 5), (0, 0, 0), 1.0) for (x, z) in ((-15, -8), (0, 0), (15, 8))]
x_true = Float32.(phantom(axiscoords(image, 1), axiscoords(image, 2), axiscoords(image, 3), balls, 2));

# ## The scan
#
# The detector, 160 × 160 cells of 1 mm, lies in the plane `z = -40` mm, its rows along `x`. The
# source moves along `x` at the height `z = 160` mm, 41 views between -20 and 20 degrees seen from
# the center of the object. A [`ConeBeam`](@ref) takes the source position, the detector center and
# the detector directions of every view, as the columns of `3 × nviews` matrices:

angles = range(-deg2rad(20), deg2rad(20), 41)
m = length(angles)
source = reduce(hcat, [[160 * tan(a), 0.0, 160.0] for a in angles])
center = repeat([0.0, 0.0, -40.0], 1, m)
u = repeat([1.0, 0.0, 0.0], 1, m)
v = repeat([0.0, 1.0, 0.0], 1, m)
geometry = ConeBeam(source, center, u, v; nu=160, nv=160)

# The middle view: the source (orange dot) on its path (orange line), the cone of rays through the
# slab to the detector below.

fig = Figure(size=(620, 480)) #hide
draw_cone_view!(scene_axis(fig, (1, 1); title="tomosynthesis, middle view", azimuth=1.7pi, elevation=0.05pi), #hide
                geometry, image; view=21) #hide
save("tomo_scan.png", fig) #hide
nothing #hide
# ![The tomosynthesis scan](tomo_scan.png)

# ## Data and reconstruction
#
# The figure shows the central part of the detector (`x` to the right) for the first, the middle and
# the last view. The middle view shows the three balls side by side; the side views shift them
# against each other, the more the farther a ball is from the detector: the ball at `z = 8` mm (on
# the right) appears largest and shifts most. This parallax carries the depth information.

op = JosephProjector(image, geometry)
y = op * x_true
fig = Figure(size=(1000, 300)) #hide
for (j, k) in enumerate((1, 21, 41)) #hide
  ax = Axis(fig[1, j]; aspect=DataAspect(), title="view $k ($(round(Int, rad2deg(angles[k]))) degrees)") #hide
  hidedecorations!(ax) #hide
  heatmap!(ax, y[21:140, 41:120, k]; colormap=:grays) #hide
end #hide
save("tomo_views.png", fig) #hide
nothing #hide
# ![Three views, the central part of the detector](tomo_views.png)

# 20 CGNR iterations:

solver = createLinearSolver(CGNR, op; AHA=normalOperator(op), iterations=20)
x = reshape(solve!(solver, vec(y)), size(x_true));

# Slices parallel to the detector at the depths of the three balls, and the `x-z` slice through
# their centers (`z` up). The gray scale runs from 0 to 1.2, the value of the balls is 1:

fig = depth_figure([("phantom", x_true), ("reconstruction", x)], image; zs=(-8, 0, 8), iy=32, #hide
                   colorrange=(0, 1.2)) #hide
save("tomo_reconstruction.png", fig) #hide
nothing #hide
# ![Slices of phantom and reconstruction](tomo_reconstruction.png)

# In each slice the ball at that depth is sharp, and the others appear as faint, blurred copies. In
# the `x-z` slice the balls are stretched along `z` into tilted streaks along the extreme ray
# directions, and their values are too low: with rays from only 40 degrees, a structure is located
# well across the rays but poorly along them. The depth resolution improves with the angular range
# of the source; at a full turn it becomes ordinary CT.
#
# The same construction, per view source, detector center and directions, covers any other scanner
# whose source does not follow a circle or helix: robotic C-arms, inverse geometries with several
# sources, or a moving object in front of a fixed scanner (see [Set Up a Geometry](@ref)).
