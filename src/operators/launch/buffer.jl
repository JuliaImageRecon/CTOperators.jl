# The buffer that a projector holds: for a block of the image in the forward projection by blocks (blocks.jl) and for
# the weighted data of some views in the back projection by voxels (columns.jl), one after the other.

# How many parts of `n` elements of type T (layers of the image, views of the data) a projector takes at a time: as
# many as fit into the buffer, or `default`
function batch_length(launch, default, n, ::Type{T}) where {T}
  size = isnothing(launch) ? nothing : launch.buffersize
  isnothing(size) ? default : max(fld(size, n * sizeof(T)), 1)
end

# The buffer of a projector, for its forward projection by blocks and its back projection by voxels, `nothing` if it
# has neither: `given` (of the projector it is made from) if that is large enough and of the same kind, else a new one
function work_buffer(given, ::Type{T}, backend, blocks, tables) where {T}
  n = max(buffer_length(blocks), buffer_length(tables))
  n == 0 && return nothing
  fits = !isnothing(given) && length(given) >= n && eltype(given) === T && KA.get_backend(given) == backend
  fits ? given : KA.allocate(backend, T, n)
end
buffer_length(::Nothing) = 0

# the first elements of the buffer as an array of size dims
buffer_array(buffer, dims...) = reshape(view(buffer, 1:prod(dims)), dims)
