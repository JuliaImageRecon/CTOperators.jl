# How the projection kernels are launched: the workgroup size and the layout of the work over the
# threads (for projectors that take rays the order in which the threads take the rays: thread j
# (1-based) traces ray `ray_index(order, j)`, or none if that is 0, padding). Both affect the speed,
# and the best values depend on the device, hence the configuration. What it does not give is
# derived per projector: the layout from the device (`launch_layout`), the workgroup size from the
# layout if the device allows it, else KernelAbstractions.jl's choice (`launch_workgroupsize`). The
# methods per projector are next to the projectors (operators.jl, voxeldriven/kernels.jl).

"""
    LaunchConfig(; workgroupsize=nothing, layout=nothing, forwardprojection=:auto, backprojection=:auto,
                 buffersize=nothing)

How a projector launches its kernels (forward and back projection), for tuning on a particular
device. Pass it to a projector with the keyword `launch`.

* `layout`: how the work is laid out over the threads, a tuple whose meaning depends on the
  projector; `nothing` for the default of the device. Each projector checks the length it accepts:
  * [`SiddonProjector`](@ref), [`JosephProjector`](@ref), [`DistanceDrivenProjector`](@ref): `()`,
    `(tu, tv)` or `(tu, tv, tk)`. Every thread traces one ray. With `()` the threads take the rays in
    the order of the data (consecutive cells of a detector row); with `(tu, tv, tk)` the threads take
    the rays of tiles of `tu × tv` detector cells in `tk` views (detector geometries only; ray lists
    keep their order), and `(tu, tv)` is `(tu, tv, 1)`. The tiles follow each other view by view (`tk`
    views at a time), except tiles of several views of one detector row, `(tu, 1, tk)`, or of one
    column, `(1, tv, tk)`: these take all views of a row (column) before the next one. Tiles at the
    edges of the data are padded with idle threads.
  * [`VoxelDrivenProjector`](@ref): `()` or `(R,)`.
    With `(R,)` every thread takes a run of `R` neighboring voxels along `x` (the last run of a row
    may be shorter); `()` is one voxel per thread, the same as `(1,)`.
* `workgroupsize`: the number of threads per workgroup (threads that run together on one part of
  the device). `nothing` derives it: for tiles `tu * tv * tk`, one tile per workgroup, and 8 × 8 threads
  for the back projection by voxels on GPUs, if the device allows workgroups that large; otherwise the
  choice of KernelAbstractions.jl. A number is used as
  given; one the device or the kernel does not allow gives an error when the projector runs.
* `backprojection`: how [`SiddonProjector`](@ref) and [`JosephProjector`](@ref) back project. `:rays` runs one
  thread per ray, which adds to the voxels with atomic operations, for every geometry. `:voxels` runs one
  thread per 16 voxels along `z`, which collects the rays that pass them, without atomic operations; it needs
  a cone beam, or a parallel beam perpendicular to `z`, whose detector columns run along `z`, with one ray per cell
  or points that are the same in every cell, and the further conditions of [`CTOperators.column_reach`](@ref), and
  gives an `ArgumentError` for other geometries. `:auto` takes `:voxels` on GPUs for the geometries that allow it
  (for images of one layer only if the rays lie in the layer), and `:rays` in all other cases. The results are
  the same up to rounding. The other projectors have only one way and accept `:auto` and their own (`:voxels` for
  [`VoxelDrivenProjector`](@ref), `:rays` for the rest). See [Back Projection by Voxels](@ref).
* `forwardprojection`: how [`SiddonProjector`](@ref), [`JosephProjector`](@ref) and
  [`DistanceDrivenProjector`](@ref) project. `:rays` traces every ray through the whole image at once. `:blocks`
  takes the image in blocks of layers, and the rays that run mainly along `x` read a copy of the block with `x` and
  `y` swapped, for every geometry. `:auto` takes `:blocks` on GPUs where they were faster in our benchmarks: for
  images with at least 256 voxels along `x` or `y` and rays that cross many slices, in Joseph's method also for rays
  that stay in large slices. The results are the same up to rounding. The voxel-driven projector accepts only
  `:auto`. See [Forward Projection by Blocks](@ref).
* `buffersize`: the size in bytes of the buffer that a projector holds if it projects by blocks or back projects by
  voxels. Both use the same buffer, in turn: for a block of the image or for the data of some views. A block has as
  many layers, and a batch as many views, as fit (at least one). `nothing` takes the size for 128 layers or 16
  views, whichever is larger. See [How a Projection Runs](@ref).
  Projectors made with [`subset`](@ref) share the buffer of their parent.

`layout` does not apply to the back projection by voxels, `workgroupsize` does.

The defaults (`launch=nothing` or `LaunchConfig()`) of the device the projector is on, also after
`adapt` to another device:

* all projectors but the voxel-driven one: on GPUs tiles of 64 rays (in workgroups of 64), on the CPU the order of
  the data. If every detector row stays at one height (`z`) over the whole scan, as in circular cone-beam
  and parallel-beam scans about the `z` axis, the tiles are 8 cells of a row in 8 views,
  `(8, 1, 8)`; if the columns do, `(1, 8, 8)`; otherwise 8 × 8 cells of a
  view, `(8, 8, 1)`. In scans of fewer than 8 views, tiles over several views have more cells;
* the voxel-driven projector: on GPUs runs of 2 voxels, on the CPU runs of 8 voxels, in the
  workgroups KernelAbstractions.jl chooses.

The layouts were chosen on one AMD GPU and one AMD CPU; tune them for yours. See the explanation
page [Workgroups, Ray Order and Runs of Voxels](@ref) in the documentation.

# Example

```julia
using CUDA
launch = LaunchConfig(; layout=(16, 8))        # workgroups of 128 threads, one tile each
op = JosephProjector(image, geometry; storage=CuArray, launch)
```
"""
struct LaunchConfig{L<:Union{Nothing,Tuple{Vararg{Int}}}}
  workgroupsize::Union{Nothing,Int}
  layout::L
  forwardprojection::Symbol
  backprojection::Symbol
  buffersize::Union{Nothing,Int}
  function LaunchConfig(workgroupsize::Union{Nothing,Integer}, layout::Union{Nothing,Tuple{Vararg{Integer}}},
                        forwardprojection::Symbol=:auto, backprojection::Symbol=:auto,
                        buffersize::Union{Nothing,Integer}=nothing)
    isnothing(workgroupsize) || workgroupsize > 0 ||
      throw(ArgumentError("workgroupsize must be positive, got $workgroupsize"))
    isnothing(layout) || all(>(0), layout) ||
      throw(ArgumentError("the entries of layout must be positive, got $layout"))
    forwardprojection in (:auto, :rays, :blocks) ||
      throw(ArgumentError("forwardprojection must be :auto, :rays or :blocks, got :$forwardprojection"))
    backprojection in (:auto, :rays, :voxels) ||
      throw(ArgumentError("backprojection must be :auto, :rays or :voxels, got :$backprojection"))
    isnothing(buffersize) || buffersize > 0 || throw(ArgumentError("buffersize must be positive, got $buffersize"))
    l = isnothing(layout) ? nothing : Int.(layout)
    new{typeof(l)}(isnothing(workgroupsize) ? nothing : Int(workgroupsize), l, forwardprojection, backprojection,
                   isnothing(buffersize) ? nothing : Int(buffersize))
  end
end

LaunchConfig(; workgroupsize=nothing, layout=nothing, forwardprojection=:auto, backprojection=:auto,
             buffersize=nothing) =
  LaunchConfig(workgroupsize, layout, forwardprojection, backprojection, buffersize)

# The layouts a projector accepts: `lengths` the accepted lengths of the layout, `meaning` what the
# layout means for it (for the message).
function check_layout(launch, name, lengths, meaning)
  isnothing(launch) || isnothing(launch.layout) || length(launch.layout) in lengths ||
    throw(ArgumentError("$name: the layout of LaunchConfig must be $meaning, got $(launch.layout)"))
  launch
end

# For projectors without a forward projection by blocks
function check_forwardprojection(launch, name)
  isnothing(launch) || launch.forwardprojection === :auto ||
    throw(ArgumentError("$name: forwardprojection of LaunchConfig must be :auto, got :$(launch.forwardprojection)"))
  launch
end

# For projectors with one way to back project, `only` (:rays or :voxels)
function check_backprojection(launch, name, only)
  isnothing(launch) || launch.backprojection in (:auto, only) ||
    throw(ArgumentError("$name: backprojection of LaunchConfig must be :auto or :$only, got :$(launch.backprojection)"))
  launch
end

check_ray_layout(launch, name) =
  check_layout(launch, name, (0, 2, 3), "(), (tu, tv) or (tu, tv, tk), tiles of detector cells and views")

# The layout of a launch of `op`: that of the configuration `launch` (`nothing`: LaunchConfig()), or
# else the projector's default on the device, `launch_layout(op, geometry, backend)`.
function launch_layout(op, launch, geometry, backend)
  layout = isnothing(launch) ? nothing : launch.layout
  isnothing(layout) ? launch_layout(op, geometry, backend) : layout
end

# The workgroup size of a launch of `op` with `layout`: that of the configuration `launch`, or else
# the size the projector asks for, `launch_workgroupsize(op, layout)` (an Int, or `nothing` for none),
# if the device allows workgroups that large; otherwise `nothing`, KernelAbstractions' choice. The
# compiled kernel's own limit can be lower; KernelAbstractions checks it at the launch.
function launch_workgroupsize(op, launch, layout, backend)
  given = isnothing(launch) ? nothing : launch.workgroupsize
  isnothing(given) || return given
  wanted = launch_workgroupsize(op, layout)
  isnothing(wanted) || wanted > KA.KernelInterface.max_work_group_size(backend) ? nothing : wanted
end
