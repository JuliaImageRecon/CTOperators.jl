# Forward projection by blocks of layers, for Siddon's, Joseph's and the distance-driven method on GPUs. Rays that run
# together are fast if they read voxels that are close in memory. The image is stored with x fastest: neighboring rays
# with the principal axis y or z read neighbors along x, but those with the principal axis x read voxels of different
# rows. So these rays read a copy of the image with x and y swapped. To keep it small, it has only a block of layers
# along x at a time: all these rays are traced through the block, add their sums to the data, then the next block is
# copied.
#
# In large images the other rays go through the image in blocks as well, along their own principal axis and without a
# copy: rays that run shortly after each other then read the same part of the image, which fits into the cache.
#
# A block ends between two layers, so every voxel is visited by the same rays with the same weights as without
# blocks; only the order of the additions differs. A launch computes the rays anew and starts at the first layer of
# the block (`LayerBlock` in raytracing/actions.jl).
#
# RadonKA.jl (https://github.com/roflmaostc/RadonKA.jl, MIT license) reads a swapped copy of the whole volume for these
# rays and follows rays through large images in bands; the ideas are from there, the code is our own.

"""
    ImageBlocks

What the forward projection by blocks needs: `nlayers`, the number of layers of the image in a block, and the views
with rays that have the principal axis `x` (`along_x`) and with others (`others`); a view can be in both. The views
are `nothing` for geometries without views, where every launch goes over all rays. `dims` is the size of the copy of a
block in the buffer of the projector.
"""
struct ImageBlocks{V}
  nlayers::Int
  dims::NTuple{3,Int}
  along_x::V
  others::V
end

buffer_length(blocks::ImageBlocks) = prod(blocks.dims)

# The blocks of a projector, or `nothing` if it traces whole rays, by the option `forwardprojection` of `launch`, the
# device and the image. `axes(grid, geometry, i)` says which principal axes the rays of data element i have in the
# method: whether some have x, and whether some have another one. `gains(grid, slices)` says whether the method is
# faster by blocks if the rays cross up to `slices` slices of the image.
function image_blocks(launch, geometry, grid::VoxelGrid{T}, raymask, axes, gains) where {T}
  way = isnothing(launch) ? :auto : launch.forwardprojection
  nx, ny, nz = Int.(grid.dims)
  (way === :rays || nrays(geometry) == 0) && return nothing
  # small images fit into the cache, and every launch takes time
  way === :auto && (KA.get_backend(storage_array(geometry)) isa KA.CPU || max(nx, ny) < 256 ||
                    !gains(grid, slices_crossed(geometry, grid))) && return nothing
  # The copy is padded: sizes that are powers of two can be slow, with voxels that compete for the same place in the
  # cache.
  my = ny + 3
  nlayers = max(batch_length(launch, 128 + 3, my * nz, T) - 3, 1)
  along_x, others = views_by_axis(geometry, grid, raymask, axes)
  copied = isnothing(along_x) || !isempty(along_x)
  ImageBlocks(nlayers, (my, copied ? min(nlayers, nx) + 3 : 0, nz), along_x, others)
end

# Rays that stay in few slices read a part of the image that fits into the cache. Joseph's method reads twice as many
# voxels as Siddon's and gains also there, once the slices are large. The limits were measured (benchmark/README.md).
crosses_slices(grid, slices) = slices >= 24
crosses_slices_or_large(grid, slices) = Int(grid.dims[1]) * Int(grid.dims[2]) * (slices + 1) >= 2^18

# How many slices along z a ray crosses at most on its way through the image, from the rays at the corners of the
# detector. Ray lists are not looked at: their rays run in the order of the list, for which blocks are faster.
slices_crossed(geometry, grid) = Int(grid.dims[3])
slices_crossed(geometry::CellSampled, grid) = slices_crossed(geometry.geometry, grid)
function slices_crossed(geometry::AbstractDetectorGeometry, grid)
  g = adapt(Array{Float64}, geometry)
  nu, nv = detectorsize(g)
  slope = maximum(Iterators.product((1, nu), (1, nv), 1:nviews(g))) do (iu, iv, k)
    a, b = cell_ray(g, Float64(iu), Float64(iv), k)
    d = abs.(b - a) ./ abs.(grid.deltas)
    d[3] / max(d[1], d[2])
  end
  floor(Int, min(slope * max(grid.dims[1], grid.dims[2]), grid.dims[3]))
end

# The partial sums are added in the element type of the data: not in one of lower precision than the weights
uses_blocks(::Nothing, y, T) = false
uses_blocks(::ImageBlocks, y, ::Type{T}) where {T} = promote_type(T, eltype(y)) === eltype(y)

# the views with rays along x and with other rays, as arrays on the device
views_by_axis(geometry, grid, raymask, axes) = nothing, nothing
function views_by_axis(geometry::Union{AbstractDetectorGeometry,CellSampled}, grid, raymask, axes)
  backend = KA.get_backend(storage_array(geometry))
  found = KA.allocate(backend, Bool, nviews(geometry), 2)
  fill!(found, false)
  views_by_axis_kernel!(backend)(found, grid, geometry, raymask, axes; ndrange=nrays(geometry))
  host = Array(found)
  ntuple(2) do m
    views = Int32.(findall(@view host[:, m]))
    copyto!(KA.allocate(backend, Int32, length(views)), views)
  end
end

@kernel inbounds = true function views_by_axis_kernel!(found, grid, geometry, raymask, axes)
  i = @index(Global, Linear)
  if !is_masked(raymask, i)
    nu, nv = detectorsize(geometry)
    view = div(i - 1, nu * nv) + 1
    along_x, others = axes(grid, geometry, i)
    # several threads may write here, all of them the same value
    if along_x
      found[view, 1] = true
    end
    if others
      found[view, 2] = true
    end
  end
end

# the principal axes of the rays of data element i
@inline function ray_axes(grid, geometry, i)
  a, b = ray(geometry, i)
  along_x = principal_axis((b - a) ./ grid.deltas) == 1
  along_x, !along_x
end
@inline function ray_axes(grid, geometry::CellSampled, i)
  cell = element_cell(geometry, i)
  along_x, others = false, false
  for k in 1:nsubrays(geometry)
    a, b, _ = cell_subray(geometry, cell, k)
    x = principal_axis((b - a) ./ grid.deltas) == 1
    along_x |= x
    others |= !x
  end
  along_x, others
end

# y = A x by blocks. `trace(action, grid, geometry, i)` is the method: the value of data element i
function project_blocks!(trace::F, y, op, x, blocks::ImageBlocks) where {F}
  grid = op.grid
  I = eltype(grid.dims)
  nx, ny, nz = size(grid)
  # the layers within the bounding box of the image mask
  first, n = voxel_box(grid)
  last = first .+ n .- 1
  fill!(y, zero(eltype(y)))
  launch!(image, layers, views) =
    !isnothing(views) && isempty(views) ? y : launch_rays!(add_layers_kernel!, op, y, image, layers, trace; views)

  low, high = Int(min(first[2], first[3])), Int(max(last[2], last[3]))
  for k in low:blocks.nlayers:high
    layers = LayerBlock{I}((1, nx, nx * ny), k, min(k + blocks.nlayers - 1, high), 0, false)
    launch!(vec(x), layers, blocks.others)
  end
  buffer_length(blocks) == 0 && return y

  my, mx, _ = blocks.dims
  image, buffer = reshape(x, nx, ny, nz), buffer_array(op.buffer, blocks.dims...)
  for k in Int(first[1]):blocks.nlayers:Int(last[1])
    stop = min(k + blocks.nlayers - 1, Int(last[1]))
    swap_layers_kernel!(op.backend)(buffer, image, k - 1; ndrange=(ny, stop - k + 1, nz))
    launch!(vec(buffer), LayerBlock{I}((my, 1, my * mx), k, stop, k - 1, true), blocks.along_x)
  end
  y
end

@kernel inbounds = true function swap_layers_kernel!(buffer, @Const(image), skipped)
  iy, ix, iz = @index(Global, NTuple)
  buffer[iy, ix, iz] = image[ix+skipped, iy, iz]
end

@kernel inbounds = true function add_layers_kernel!(y, @Const(image), grid, geometry, order, raymask, layers, trace)
  i = ray_index(order, @index(Global, Linear))
  if i > 0 && !is_masked(raymask, i)
    v = trace(Gather(image, layers), grid, geometry, i)
    if !iszero(v)                    # most rays of the launch that belong to the other axis
      y[i] += v
    end
  end
end
