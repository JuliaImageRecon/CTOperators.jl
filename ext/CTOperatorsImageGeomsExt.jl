# Image grids of ImageGeoms.jl for the projectors: an `ImageGeom` gives the grid (converted by
# the ImageGeoms extension of Tomograms.jl) and its mask the default image mask.
module CTOperatorsImageGeomsExt

using CTOperators, ImageGeoms
using Tomograms: GridGeometry

for P in (:SiddonProjector, :JosephProjector, :DistanceDrivenProjector, :VoxelDrivenProjector)
  @eval CTOperators.$P(image::ImageGeom, geometry; imagemask=image.mask, kwargs...) =
    CTOperators.$P(GridGeometry(image), geometry; imagemask, kwargs...)
end

end
