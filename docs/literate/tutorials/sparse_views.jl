# # Sparse Views and Limited Angles
#
# Fewer views mean less dose and faster scans, and some scanners cannot turn all the way around. This
# tutorial takes views away from a 2D parallel-beam scan like the one of [Parallel Beam in 2D](@ref)
# (with a finer detector) in two ways, few views over the full half turn and many views over a
# limited arc, and shows what a regularized reconstruction recovers on this example: much in the
# first case, little in the second.

using CTOperators, ImagePhantoms, RegularizedLeastSquares, LinearOperatorCollection, CairoMakie
using CTOperators.Tomograms: axiscoords
include(joinpath(pkgdir(CTOperators), "docs", "utils", "tutorial_figures.jl")) #hide
nothing #hide

# The Shepp-Logan phantom on 128 × 128 pixels of 1 mm:

n = 128
image = GridGeometry((n, n); center=(0, 0))
x_true = Float32.(phantom(axiscoords(image, 1), axiscoords(image, 2), shepp_logan(SheppLoganToft(); fovs=(n, n)), 2));

# ## Three scans
#
# Parallel beam with a detector row of 256 cells of 0.5 mm:
#
# * **full**: 180 views over half a turn, one per degree;
# * **sparse**: 20 views over half a turn, one every 9 degrees;
# * **limited angle**: 81 views over 120 degrees, 1.5 degrees apart, a gap of 60 degrees.

scan(angles) = parallel_beam(; angles, nu=2n, nv=1, du=0.5)
full = scan(range(0, pi, 181)[1:180])
sparse = scan(range(0, pi, 21)[1:20])
limited = scan(range(0, 2pi / 3, 81));

# The directions of the rays of all views:

fig = directions_figure([("full, 180 views", full), ("sparse, 20 views", sparse), #hide
                        ("limited, 120 degrees", limited)], image) #hide
save("sparse_directions.png", fig) #hide
nothing #hide
# ![Ray directions of the three scans](sparse_directions.png)

# ## Least squares
#
# CGNR, 30 iterations, for each scan. The titles give the relative error `‖x − x_true‖ / ‖x_true‖`;
# the gray scale runs from 0 to 0.4, so the skull, at 1, is saturated:

function least_squares(geometry)
  op = JosephProjector(image, geometry)
  solver = createLinearSolver(CGNR, op; AHA=normalOperator(op), iterations=30)
  reshape(solve!(solver, vec(op * x_true)), n, n)
end
x_full, x_sparse, x_limited = least_squares(full), least_squares(sparse), least_squares(limited);

#-

fig = images_figure([("full", x_full), ("sparse", x_sparse), ("limited angle", x_limited)]; #hide
                    colorrange=(0, 0.4), truth=x_true, size=(900, 330)) #hide
save("sparse_least_squares.png", fig) #hide
nothing #hide
# ![Least-squares reconstructions](sparse_least_squares.png)

# With few views the data no longer determines the image: many images match it, and the
# least-squares solution shows streaks along the measured directions. Over a limited angle, edges
# that run parallel to the missing ray directions are lost, because only rays along an edge see it
# sharply; the image is smeared along the measured ray directions.
#
# ## Total variation
#
# Prior knowledge picks one of the images that match the data. The phantom is piecewise constant, an
# image with little total variation (TV), the summed magnitude of its gradient. FISTA minimizes
# `½ ‖A x − y‖² + λ TV(x)` with `x ≥ 0`. It needs a step size below the inverse of the largest
# eigenvalue of `AᵀA` (the normal operator), which power iterations estimate:

function total_variation(geometry; lambda=0.1f0, iterations=100)
  op = JosephProjector(image, geometry)
  AHA = normalOperator(op)
  L = RegularizedLeastSquares.power_iterations(AHA, zeros(Float32, n * n))
  reg = [TVRegularization(lambda; shape=(n, n)), PositiveRegularization()]
  solver = createLinearSolver(FISTA, op; AHA, reg, rho=0.95f0 / L, iterations)
  reshape(solve!(solver, vec(op * x_true)), n, n)
end
x_sparse_tv, x_limited_tv = total_variation(sparse), total_variation(limited);

#-

fig = images_figure([("phantom", x_true), ("sparse, least squares", x_sparse), ("sparse, TV", x_sparse_tv), #hide
                     ("limited, least squares", x_limited), ("limited, TV", x_limited_tv)]; #hide
                    colorrange=(0, 0.4), truth=x_true, size=(1400, 330)) #hide
save("sparse_tv.png", fig) #hide
nothing #hide
# ![Least squares and TV](sparse_tv.png)

# With 20 views TV removes most of the streaks and comes close to the phantom, though small details
# are blurred. Over the limited angle TV sharpens the measured edges but cannot restore those the
# scan never saw. On this example TV lowers the error from 0.40 to 0.055 for 20 views and from 0.40
# to 0.33 for the limited arc.
#
# The phantom is piecewise constant, the case TV is made for; images with texture are not tested
# here. The weight `λ` trades noise and streaks against loss of detail.
