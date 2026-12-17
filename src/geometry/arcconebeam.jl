"""
    ArcConeBeam(source, center, u, v; nu, nv)

Cone beam with a curved detector of `nu × nv` cells on a cylinder about the source, as in clinical
CT scanners, and an arbitrary trajectory, given per view `k` (columns
of `3 × nviews` matrices):

* `source[:, k]`: position of the source, on the axis of the detector cylinder (the axis runs
  along `v`)
* `center[:, k]`: center of the detector; its distance from the axis is the radius of the
  cylinder
* `u[:, k]`: the direction of the detector rows at the center (tangent to the arc); its length is
  the cell size along the arc
* `v[:, k]`: vector from one detector row to the next along the cylinder axis; its length is the
  cell size

Cell `(iu, iv)` sits at the fan angle `γ = (iu − (nu + 1)/2) |u| / r` from the center, with `r` the
radius, and is offset by `(iv − (nv + 1)/2) v` along the cylinder axis; ray `(iu, iv, k)` runs
from the source to it. The projection data has size `(nu, nv, nviews)`. `u` must be orthogonal to
`v` and to `center − source` (checked for CPU arrays).

The arguments are also the fields of the geometry, part of its interface: `g.source`, `g.center`,
`g.u`, `g.v` (with the arrays on the device of the geometry) and `g.nu`, `g.nv`.

[`circular_cone_beam`](@ref) and [`helical_cone_beam`](@ref) with `detector=:arc` construct the
common trajectories.
"""
struct ArcConeBeam{T,M<:AbstractMatrix{T}} <: AbstractDetectorGeometry{T}
  source::M
  center::M
  u::M
  v::M
  nu::Int
  nv::Int
  function ArcConeBeam{T,M}(source::M, center::M, u::M, v::M, nu::Int, nv::Int) where {T,M<:AbstractMatrix{T}}
    check_views("ArcConeBeam", source, center, u, v)
    check_detector(nu, nv)
    new{T,M}(source, center, u, v, nu, nv)
  end
end

function ArcConeBeam(source::AbstractMatrix, center::AbstractMatrix, u::AbstractMatrix, v::AbstractMatrix;
                     nu::Integer, nv::Integer)
  ms = promote(source, center, u, v)
  check_arc_frames(ms...)
  ArcConeBeam{eltype(ms[1]),typeof(ms[1])}(ms..., Int(nu), Int(nv))
end

# The arc model needs the row tangent orthogonal to the central ray and to the column direction
# (checked on the host, where the geometry is built; device arrays are not checked).
function check_arc_frames(source, center, u, v)
  source isa Array || return nothing
  for k in axes(source, 2)
    w = center[:, k] - source[:, k]
    tol = 1e-6 * norm(w) * max(norm(u[:, k]), norm(v[:, k]))
    (abs(dot(w, u[:, k])) <= tol && abs(dot(u[:, k], v[:, k])) <= 1e-6 * norm(u[:, k]) * norm(v[:, k])) ||
      throw(ArgumentError("ArcConeBeam view $k: u must be orthogonal to v and to center - source"))
  end
end

nviews(g::ArcConeBeam) = size(g.source, 2)
detectorsize(g::ArcConeBeam) = (g.nu, g.nv)
raytype(::ArcConeBeam) = RaySegment()
subset(g::ArcConeBeam, views) =
  ArcConeBeam(g.source[:, views], g.center[:, views], g.u[:, views], g.v[:, views]; nu=g.nu, nv=g.nv)
storage_array(g::ArcConeBeam) = g.source

@inline function ray(g::ArcConeBeam, i)
  iu, iv, k = pixel_index(i, g.nu, g.nv)
  T = eltype(g)
  cell_ray(g, T(iu), T(iv), k)
end

@inline function cell_ray(g::ArcConeBeam, cu, cv, k)
  s = column(g.source, k)
  w = column(g.center, k) - s
  u = column(g.u, k)
  v = column(g.v, k)
  T = eltype(s)
  # the central ray split into its part along the cylinder axis (h) and the radius (w - h)
  h = (dot(w, v) / dot(v, v)) * v
  radial = w - h
  r = norm(radial)
  du = norm(u)
  sg, cg = sincos((cu - T(g.nu + 1) / 2) * du / r)
  b = s + h + cg * radial + (sg * r / du) * u + (cv - T(g.nv + 1) / 2) * v
  s, b
end

@inline function project_point(g::ArcConeBeam, p, k)
  s = column(g.source, k)
  w = column(g.center, k) - s
  u = column(g.u, k)
  v = column(g.v, k)
  T = eltype(s)
  du, dv = norm(u), norm(v)
  # the frame of the cylinder: radial direction of the center, the row tangent, the axis
  ev = v / dv
  hv = dot(w, ev)
  radial = w - hv * ev
  r = norm(radial)
  d = p - s
  x, y, z = dot(d, radial) / r, dot(d, u) / du, dot(d, ev)
  rho = sqrt(x * x + y * y)                   # distance of p from the cylinder axis
  t = r / rho                                 # R / r: the detector point is s + t d
  # (R/r)^2 / (a cos phi) with a = du dv and cos phi = rho / |d| (the normal of the cylinder is radial)
  DetectorHit(atan(y, x) * r / du + T(g.nu + 1) / 2, (t * z - hv) / dv + T(g.nv + 1) / 2,
              t * t * norm(d) / (rho * du * dv), t, dv, x > 0)
end

Adapt.adapt_structure(to, g::ArcConeBeam) =
  ArcConeBeam(adapt(to, g.source), adapt(to, g.center), adapt(to, g.u), adapt(to, g.v); nu=g.nu, nv=g.nv)
