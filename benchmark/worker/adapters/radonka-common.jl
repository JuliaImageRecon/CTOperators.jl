# RadonKA.jl with the rays of our geometry, for the adapters radonka.jl and radonka-rocm.jl, which define the
# device: its cone beam and its parallel beam with a detector grid, on an image of n x n x nz unit voxels. Its
# angles are ours plus 90 degrees, its detector coordinate is -u, and its data have the size (u, view, v).

using RadonKA
using CTOperators.Tomograms: axiscoords

library_version() = string(pkgversion(RadonKA))
method_name() = "RadonKA (exact lengths)"
supports(p) = startswith(p.name, "cone") || startswith(p.name, "parallel")      # no helical scans
measures_error(p) = true

struct RKState{A,G}
  angles::A
  geometry::G
end

# the angle of the views of the circular scans in problems.jl
scan_angles(g::ConeBeam) = range(0, 2pi, nviews(g) + 1)[1:nviews(g)]
scan_angles(g::ParallelBeam) = range(0, pi, nviews(g) + 1)[1:nviews(g)]
centered(n) = (1:n) .- (n + 1) / 2

function setup(p)
  g, dims = p.geometry, size(p.image)
  n = dims[1]
  center = ntuple(d -> 1 - first(axiscoords(p.image, d)), 3)          # the rotation axis in voxels
  nu, nv = CTOperators.detectorsize(g)
  geometry = if g isa ConeBeam                     # as `cone` in problems.jl: magnification 2, cells of 2 x 2
    RadonFlexibleCone(dims, (0, 0), (-2 .* centered(nu), (2 .* centered(nv))'); center, distance=(2n, 2n))
  else
    RadonParallelRectangle((n, n), -1.0 .* centered(nu); center=center[1:2])
  end
  RKState(device_angles(Float32.(scan_angles(g) .+ pi / 2)), geometry)
end

datashape(s, p) = (datasize(p.geometry)[1], nviews(p.geometry), datasize(p.geometry)[2])
our_layout(::RKState, y) = permutedims(y, (1, 3, 2))

# Qualified names: `radon` of ImagePhantoms (problems.jl) is in scope too.
forward!(s, y, x) = RadonKA.radon!(y, x, s.angles; geometry=s.geometry)
backward!(s, x, y) = RadonKA.backproject!(x, y, s.angles; geometry=s.geometry)
