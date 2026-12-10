# Images

Image grids are described by `GridGeometry` from
[Tomograms.jl](https://github.com/JuliaImageRecon/Tomograms.jl), exported by CTOperators.jl, for
example `GridGeometry((128, 128, 64); spacing=(1, 1, 2), center=(0, 0, 0))`. Voxel `i` has its
center at `origin + (i - 1) * spacing` per dimension; the axes of the grid may be flipped but not
rotated. A 2D image is treated as a slice at `z = 0` that is 1 length unit thick. Lengths have no
fixed unit: image and projection geometry must use the same one. The voxel centers along an axis
are `Tomograms.axiscoords(image, d)`.

The image mask of a projector, the voxels that are reconstructed, is its keyword `imagemask` (see
[Use Masks](@ref)). With ImageGeoms.jl loaded, the projectors and `FDK` also take an `ImageGeom` of
[ImageGeoms.jl](https://github.com/JuliaImageRecon/ImageGeoms.jl), whose mask is then the default
image mask.

How the projectors use the image geometry internally (`VoxelGrid`) is described under
[Internals](@ref).
