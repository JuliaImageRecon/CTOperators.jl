"""
    Gather(image)

What a ray does in the forward projection: it sums the weighted values of the voxels it visits.
`image` is indexed linearly. Its values are converted to the element type of the weights when read,
so an image stored in lower precision (e.g. `Float16`) is summed in the precision of the projector.
"""
struct Gather{A,L}
  image::A
  layers::L     # which layers of the image `image` holds and in which order, see below
end
Gather(image) = Gather(image, AllLayers())

"""
    Scatter(image, value)

What a ray does in the back projection: it adds its weighted `value` to the voxels it visits.
`image` is indexed linearly.
"""
struct Scatter{A,T}
  image::A
  value::T
end

# The layers of the image that a ray visits in one launch. Normally all of them, in the memory order of the
# image. The forward projection by blocks (operators/launch/blocks.jl) launches the rays once per block of layers: a
# `LayerBlock` has the layers first:last along the principal axis of the ray, of an array with the strides
# `strides` along x, y and z that starts `skipped` layers into the image. It is for the rays with the principal
# axis x if `along_x`, else for all others.
struct AllLayers end
struct LayerBlock{I<:Integer}
  strides::NTuple{3,I}
  first::I
  last::I
  skipped::I
  along_x::Bool
end

@inline image_layers(g::Gather) = g.layers
@inline image_layers(::Scatter) = AllLayers()

# whether a ray with the principal axis k belongs to the launch
@inline takes_axis(::AllLayers, k) = true
@inline takes_axis(b::LayerBlock, k) = (k == 1) == b.along_x

@inline memory_strides(::AllLayers, dims::NTuple{3,I}) where {I} = (one(I), dims[1], dims[1] * dims[2])
@inline memory_strides(b::LayerBlock, dims) = b.strides

# what to add to the linear index of a voxel, for the stride `sa` along the principal axis
@inline block_offset(::AllLayers, sa) = zero(sa)
@inline block_offset(b::LayerBlock, sa) = -b.skipped * sa

# Of the steps 0:n of a ray from layer to layer, start + m * step, those in the block: m1:m2, empty if m1 > m2
@inline layer_steps(::AllLayers, start, step, n) = zero(n), n
@inline function layer_steps(b::LayerBlock, start, step, n)
  before, last = step > 0 ? (b.first - start, b.last - start) : (start - b.last, start - b.first)
  max(before, zero(n)), min(last, n)
end

"""
    visit(action, acc, lin, w) -> acc

A ray meets the voxel with linear index `lin`, with weight `w`: [`CTOperators.Gather`](@ref) adds to
the accumulated value `acc`, [`CTOperators.Scatter`](@ref) writes to the image. Called in kernels.
"""
@inline visit(g::Gather, acc, lin, w) = @inbounds muladd(w, oftype(w, g.image[lin]), acc)

@inline function visit(s::Scatter, acc, lin, w)
  @inbounds Atomix.@atomic :monotonic s.image[lin] += w * s.value
  acc
end
