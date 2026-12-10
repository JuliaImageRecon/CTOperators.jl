# Benchmark problems, shared by all workers: image geometry, projection geometry, a phantom and the
# rays on which the projection error against the analytic line integrals is measured. Generated
# deterministically, so every worker process sees the same problem.

using CTOperators, LinearAlgebra, StaticArrays
using ImagePhantoms: ellipsoid, phantom, radon
using Tomograms: axiscoords, spacing

struct Problem
  name::String
  image::GridGeometry
  geometry::AbstractProjectionGeometry
end

# n³ volume of unit voxels, off center so that no ray lies in a plane between voxels
volume(n) = GridGeometry((n, n, n); center=(-0.37, -0.11, 0.23))

# Cone beam with magnification 2, a detector covering the volume, views over a full turn.
cone(n, nviews) = circular_cone_beam(; angles=range(0, 2pi, nviews + 1)[1:nviews], dso=2n, dsd=4n,
                                     nu=n, nv=n, du=2.0, dv=2.0)
# Helical cone beam: three turns, the object moves by half the volume height per turn.
helix(n, nviews) = helical_cone_beam(; angles=range(0, 6pi, nviews), pitch=n / 2, z0=-3n / 4, dso=2n,
                                     dsd=4n, nu=n, nv=n ÷ 2, du=2.0, dv=2.0)
# Parallel beam over half a turn, one detector cell per voxel.
parallel(n, nviews) = parallel_beam(; angles=range(0, pi, nviews + 1)[1:nviews], nu=n, nv=n, du=1.0)

# The problem of the reconstruction suite (FDK): a full circular scan with a flat detector, 360 views,
# 256 x 128 cells of 2 mm (1 mm at the axis), the source 500 mm from the axis, a volume of 128³ voxels
# of 1 mm. Sinograms.jl's CtFanFlat(; ns=256, nt=128, ds=2, dt=2, na=360, dsd=1000, dod=500) is the
# same geometry (checked by its adapter).
fdk_volume() = GridGeometry((128, 128, 128); spacing=(1.0f0, 1.0f0, 1.0f0), center=(0.0f0, 0.0f0, 0.0f0))
fdk_scan() = circular_cone_beam(; angles=range(0, 2pi, 361)[1:360], dso=500, dsd=1000, nu=256, nv=128, du=2.0)

const PROBLEMS = Dict(
  "cone128" => () -> Problem("cone128", volume(128), cone(128, 180)),
  "cone256" => () -> Problem("cone256", volume(256), cone(256, 360)),
  "helix256" => () -> Problem("helix256", volume(256), helix(256, 540)),
  "parallel128" => () -> Problem("parallel128", volume(128), parallel(128, 180)),
  "parallel256" => () -> Problem("parallel256", volume(256), parallel(256, 360)),
  "fdk128" => () -> Problem("fdk128", fdk_volume(), fdk_scan()),
)

include("suites.jl")

# Three ellipsoids inside the volume (radius n/2): body, an inner structure, a small dense insert.
function phantom_objects(n)
  r = n / 2
  [ellipsoid((0.0, 0.0, 0.0), (0.8r, 0.65r, 0.85r), (0.0, 0.0, 0.0), 1.0),
   ellipsoid((0.2r, -0.1r, 0.1r), (0.3r, 0.2r, 0.35r), (0.4, 0.0, 0.0), 0.5),
   ellipsoid((-0.3r, 0.25r, -0.2r), (0.08r, 0.1r, 0.12r), (0.0, 0.0, 0.0), 2.0)]
end

# the phantom on the image grid (voxel averages of 2³ samples), Float32
function phantom_image(p::Problem)
  objects = phantom_objects(size(p.image, 1))
  Float32.(phantom(axiscoords(p.image, 1), axiscoords(p.image, 2), axiscoords(p.image, 3), objects, 2))
end

# Coordinates (u, v, phi, theta) of ImagePhantoms' 3D `radon` for the line through a and b.
function line_coordinates(a, b)
  d = normalize(b - a)
  theta = asin(clamp(d[3], -1, 1))
  phi = atan(-d[1], d[2])
  sphi, cphi = sincos(phi)
  stheta, ctheta = sincos(theta)
  dot(a, SVector(cphi, sphi, 0)), dot(a, SVector(sphi * stheta, -cphi * stheta, ctheta)), phi, theta
end

# Rays on which the error is measured (evenly spaced linear indices into the projection data) and
# the exact line integrals of the phantom along them.
function error_rays(p::Problem; n=20_000)
  idx = unique(round.(Int, range(1, nrays(p.geometry), length=min(n, nrays(p.geometry)))))
  objects = phantom_objects(size(p.image, 1))
  exact = [radon(objects)(line_coordinates(ray(p.geometry, i)...)...) for i in idx]
  idx, exact
end

# The data of a reconstruction: the forward projection of the phantom with Joseph's method, Float32,
# on the CPU (the same for every library).
projection_data(p::Problem) = JosephProjector(p.image, p.geometry) * phantom_image(p)

