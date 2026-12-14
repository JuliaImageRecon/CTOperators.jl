# A detector geometry with the detector positions shifted per view: one sample of the detector
# cells (offsets in cell units), as `sampled` builds them for projectors that sample sequentially. A
# flat detector and a parallel beam move their detector center, so `shift` returns a plain geometry
# for them; a detector on an arc keeps its shape about the source, hence the wrapper.

"""
    Shifted(geometry, detector)

`geometry` (an [`ArcConeBeam`](@ref), or another detector geometry without a method of `shift` of
its own) with the rays of view `k` ending at the detector position shifted by `detector[:, k]` cells
along `u` and `v` (a `2 × nviews` matrix). Built by [`sampled`](@ref) for the samples of the
detector cells; for `ConeBeam` and `ParallelBeam` it builds plain geometries instead.
"""
struct Shifted{T,G<:AbstractDetectorGeometry{T},D} <: AbstractDetectorGeometry{T}
  geometry::G
  detector::D   # 2 x nviews: offsets on the detector, in cells
end

nviews(g::Shifted) = nviews(g.geometry)
detectorsize(g::Shifted) = detectorsize(g.geometry)
raytype(g::Shifted) = raytype(g.geometry)
storage_array(g::Shifted) = storage_array(g.geometry)

subset(g::Shifted, views) = Shifted(subset(g.geometry, views), g.detector[:, views])

Adapt.adapt_structure(to, g::Shifted) = Shifted(adapt(to, g.geometry), adapt(to, g.detector))

function Base.show(io::IO, ::MIME"text/plain", g::Shifted)
  print(io, "Shifted ")
  show(io, MIME("text/plain"), g.geometry)
end

@inline detector_offset(m, k) = @inbounds (m[1, k], m[2, k])

@inline function cell_ray(g::Shifted, cu, cv, k)
  eu, ev = detector_offset(g.detector, k)
  cell_ray(g.geometry, cu + eu, cv + ev, k)
end

@inline function ray(g::Shifted{T}, i) where {T}
  nu, nv = detectorsize(g)
  iu, iv, k = pixel_index(i, nu, nv)
  cell_ray(g, T(iu), T(iv), k)
end

# the hit on the unshifted detector, in the cell coordinates of the shifted one
@inline function project_point(g::Shifted, p, k)
  h = project_point(g.geometry, p, k)
  eu, ev = detector_offset(g.detector, k)
  DetectorHit(h.cu - eu, h.cv - ev, h.density, h.magnification, h.rowsize, h.ok)
end

"""
    shift(geometry; detector)

`geometry` with its detector positions shifted by `detector[:, k]` cells along `u` and `v` in view
`k`, a matrix on the device of the geometry, or `nothing`. A `ConeBeam` and a `ParallelBeam` become
plain geometries of their type (the center of the detector moves by the offset); an `ArcConeBeam`
becomes a [`Shifted`](@ref) geometry.
"""
function shift end

shift(g::AbstractDetectorGeometry; detector=nothing) = isnothing(detector) ? g : Shifted(g, detector)

moved_center(c, u, v, e) = c .+ e[1:1, :] .* u .+ e[2:2, :] .* v

shift(g::ConeBeam; detector=nothing) =
  isnothing(detector) ? g : ConeBeam(g.source, moved_center(g.center, g.u, g.v, detector), g.u, g.v; nu=g.nu, nv=g.nv)

shift(g::ParallelBeam; detector=nothing) =
  isnothing(detector) ? g :
  ParallelBeam(g.direction, moved_center(g.center, g.u, g.v, detector), g.u, g.v; nu=g.nu, nv=g.nv)
