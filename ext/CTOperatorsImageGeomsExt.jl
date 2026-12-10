# Image grids of ImageGeoms.jl for the projectors and FDK: an `ImageGeom` gives the grid (converted by
# the ImageGeoms extension of Tomograms.jl) and its mask the default image mask.
module CTOperatorsImageGeomsExt

using CTOperators, ImageGeoms
using Tomograms: GridGeometry

for P in (:SiddonProjector, :JosephProjector, :DistanceDrivenProjector, :VoxelDrivenProjector, :FDK)
  @eval CTOperators.$P(image::ImageGeom, geometry; imagemask=image.mask, kwargs...) =
    CTOperators.$P(GridGeometry(image), geometry; imagemask, kwargs...)
end

CTOperators.fdk(image::ImageGeom, geometry, y; imagemask=image.mask, kwargs...) =
  CTOperators.fdk(GridGeometry(image), geometry, y; imagemask, kwargs...)

end
