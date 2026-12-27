# How the projection kernels are launched: the workgroup size and the layout of the work over the
# threads (for the ray-driven projectors the order in which the threads take the rays: thread j
# (1-based) traces ray `ray_index(order, j)`, or none if that is 0, padding). Both affect the speed,
# and the best values depend on the device, hence the configuration. What it does not give is
# derived per projector: the layout from the device (`launch_layout`), the workgroup size from the
# layout if the device allows it, else KernelAbstractions.jl's choice (`launch_workgroupsize`). The
# methods per projector are next to the projectors (operators.jl, voxeldriven/kernels.jl).

"""
    LaunchConfig(; workgroupsize=nothing, layout=nothing, backprojection=:auto, viewbatch=16)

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
  a cone beam whose detector columns run along `z`, with one ray per cell or points that are the same in every
  cell, and the further conditions of [`CTOperators.column_reach`](@ref), and gives an `ArgumentError` for
  other geometries. `:auto` takes `:voxels` on GPUs for the geometries that allow it, but `:rays` for images
  of one layer and in all other cases. The results are the same up to rounding. The other projectors have only
  one way and accept `:auto` and their own (`:voxels` for [`VoxelDrivenProjector`](@ref), `:rays` for the
  rest). See [Back Projection by Voxels](@ref).
* `viewbatch`: the number of views that the back projection by voxels takes at a time. It holds a buffer of
  this many views of projection data.

`layout` does not apply to the back projection by voxels, `workgroupsize` does.

The defaults (`launch=nothing` or `LaunchConfig()`) of the device the projector is on, also after
`adapt` to another device:

* ray-driven projectors: on GPUs tiles of 64 rays (in workgroups of 64), on the CPU the order of the
  data. If every detector row stays at one height (`z`) over the whole scan, as in circular cone-beam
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
  backprojection::Symbol
  viewbatch::Int
  function LaunchConfig(workgroupsize::Union{Nothing,Integer}, layout::Union{Nothing,Tuple{Vararg{Integer}}},
                        backprojection::Symbol=:auto, viewbatch::Integer=16)
    isnothing(workgroupsize) || workgroupsize > 0 ||
      throw(ArgumentError("workgroupsize must be positive, got $workgroupsize"))
    isnothing(layout) || all(>(0), layout) ||
      throw(ArgumentError("the entries of layout must be positive, got $layout"))
    backprojection in (:auto, :rays, :voxels) ||
      throw(ArgumentError("backprojection must be :auto, :rays or :voxels, got :$backprojection"))
    viewbatch > 0 || throw(ArgumentError("viewbatch must be positive, got $viewbatch"))
    l = isnothing(layout) ? nothing : Int.(layout)
    new{typeof(l)}(isnothing(workgroupsize) ? nothing : Int(workgroupsize), l, backprojection, Int(viewbatch))
  end
end

LaunchConfig(; workgroupsize=nothing, layout=nothing, backprojection=:auto, viewbatch=16) =
  LaunchConfig(workgroupsize, layout, backprojection, viewbatch)

# The layouts a projector accepts: `lengths` the accepted lengths of the layout, `meaning` what the
# layout means for it (for the message).
function check_layout(launch, name, lengths, meaning)
  isnothing(launch) || isnothing(launch.layout) || length(launch.layout) in lengths ||
    throw(ArgumentError("$name: the layout of LaunchConfig must be $meaning, got $(launch.layout)"))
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

# the rays in data order
struct DataOrder end

# Tiles of tile = (tu, tv, tk) detector cells and views of data of size dims = (nu, nv, nviews), within
# a tile u fastest, then v, then the view; the tiles at the edges padded. `outer` is the dimension whose
# tiles change last; the tiles of the other two follow in data order.
struct TileOrder
  dims::NTuple{3,Int}
  tile::NTuple{3,Int}
  outer::Int
end

# view by view, but all views of a row (column) first for tiles of several views of one row (column)
function TileOrder(dims::NTuple{3,Int}, tile::NTuple{3,Int})
  tu, tv, tk = tile
  TileOrder(dims, tile, tk == 1 ? 3 : tv == 1 ? 2 : tu == 1 ? 1 : 3)
end

# tiles only for detector geometries (also with several rays per cell); ray lists keep their order
ray_order(layout, geometry) = DataOrder()
ray_order(layout::NTuple{2,Int}, geometry::Union{AbstractDetectorGeometry,CellSampled}) =
  ray_order((layout..., 1), geometry)
ray_order(layout::NTuple{3,Int}, geometry::Union{AbstractDetectorGeometry,CellSampled}) =
  TileOrder((detectorsize(geometry)..., nviews(geometry)), layout)

nthreads(::DataOrder, geometry) = nrays(geometry)
nthreads(o::TileOrder, geometry) = prod(map(cld, o.dims, o.tile)) * prod(o.tile)

@inline ray_index(::DataOrder, j) = j

@inline function ray_index(o::TileOrder, j)
  nu, nv, nk = o.dims
  tu, tv, tk = o.tile
  mu, mv, mk = map(cld, o.dims, o.tile)           # tiles per dimension
  t, w = divrem(j - 1, tu * tv * tk)              # tile, thread within the tile
  # 0-based tile (cu, cv, ck): c1 changes fastest, then c2, then c3
  t, c1 = divrem(t, ifelse(o.outer == 1, mv, mu))
  c3, c2 = divrem(t, ifelse(o.outer == 3, mv, mk))
  cu = ifelse(o.outer == 1, c3, c1)
  cv = ifelse(o.outer == 1, c1, ifelse(o.outer == 2, c3, c2))
  ck = ifelse(o.outer == 3, c3, c2)
  w, wu = divrem(w, tu)
  wk, wv = divrem(w, tv)
  iu, iv, k = cu * tu + wu, cv * tv + wv, ck * tk + wk   # 0-based detector cell and view
  ifelse(iu < nu && iv < nv && k < nk, 1 + iu + nu * (iv + nv * k), 0)
end

# The tiles of 64 rays that the ray-driven projectors trace on GPUs when their LaunchConfig gives no
# layout; computed once per projector (`launch_tile`). Rays that run together are fast if they read
# voxels that are close in memory, where z varies slowest. If every detector row stays at one height
# over the scan, its rays in all views read the same few layers of the image: tiles of 8 cells of one
# row in 8 views (in fewer views, more cells). The same for the columns. Otherwise tiles of 8 x 8 cells
# of one view.
function default_tile(geometry::AbstractDetectorGeometry, grid::VoxelGrid)
  tk = prevpow(2, clamp(nviews(geometry), 1, 8))
  tk == 1 && return (8, 8, 1)
  host = adapt(Array{Float64}, geometry)
  lines_level(host, grid, 1) && return (div(64, tk), 1, tk)
  lines_level(host, grid, 2) && return (1, div(64, tk), tk)
  (8, 8, 1)
end
default_tile(geometry::CellSampled, grid::VoxelGrid) = default_tile(geometry.geometry, grid)
default_tile(geometry::AbstractProjectionGeometry, grid::VoxelGrid) = (8, 8, 1)   # not used, see ray_order

# Whether the lines of detector cells along dimension `along` (1: rows, 2: columns) stay level over the
# scan, tested on the rays of the first and the last line at their end cells: over all views the
# heights of the two points of these rays spread by at most one voxel, the detector is upright (its
# lines differ only in height), and rays given as whole lines run horizontally. `geometry` is on the host.
function lines_level(geometry, grid, along)
  dims = datasize(geometry)
  index = LinearIndices(dims)
  n, m = dims[along], dims[3-along]               # cells of a line, number of lines
  rays(line) = [ray(geometry, along == 1 ? index[cell, line, k] : index[line, cell, k])
                for cell in (1, n), k in 1:dims[3]]
  bottom, top = rays(1), rays(m)
  dx, dy, dz = abs.(grid.deltas)
  diagonal = hypot(grid.dims[1] * dx, grid.dims[2] * dy)     # of a layer of the image
  spread(heights) = maximum(heights) - minimum(heights)
  level(line) = all(p -> spread(r[p][3] for r in line) <= dz, 1:2)
  above(r, s) = abs(r[2][1] - s[2][1]) <= dx && abs(r[2][2] - s[2][2]) <= dy
  horizontal(r) = abs(r[2][3] - r[1][3]) * diagonal <= dz * norm(r[2] - r[1])
  level(bottom) && level(top) && all(map(above, bottom, top)) &&
    (raytype(geometry) isa RaySegment || all(horizontal, bottom))
end

# Launches `kernel(out, in, grid, geometry, order, raymask, args...)` of the projector `op` over its
# rays; `raymask` is `nothing` or the ray mask on the device (the kernels skip masked rays). Further
# arguments `args...` of a kernel are passed after `raymask`, in order (positional, as kernels of
# KernelAbstractions.jl take no keywords).
function launch_rays!(kernel, op, out, in, args...)
  g = projection_geometry(op)
  nrays(g) == 0 && return out
  backend = KA.get_backend(op)
  layout = launch_layout(op, op.launch, g, backend)
  wg = launch_workgroupsize(op, op.launch, layout, backend)
  order = ray_order(layout, g)
  k = isnothing(wg) ? kernel(backend) : kernel(backend, wg)
  k(out, in, op.grid, g, order, ray_mask(op), args...; ndrange=nthreads(order, g))
  out
end
