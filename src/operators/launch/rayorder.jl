# The order in which the threads take the rays, and the launch of a kernel over them. Tiles of rays that read
# neighboring voxels are faster on GPUs than the order of the data.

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

# The tiles of 64 rays that the ray projectors trace on GPUs when their LaunchConfig gives no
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

# The views `views` of a geometry with `cells` detector cells, in the order `order` of a geometry that has only these
struct ListedViews{O,V}
  order::O
  cells::Int
  views::V
end
Adapt.adapt_structure(to, o::ListedViews) = ListedViews(o.order, o.cells, adapt(to, o.views))

@inline function ray_index(o::ListedViews, j)
  i = ray_index(o.order, j)
  i == 0 && return 0
  k, cell = divrem(i - 1, o.cells)
  @inbounds 1 + cell + o.cells * (Int(o.views[k+1]) - 1)
end

# Launches `kernel(out, in, grid, geometry, order, raymask, args...)` of the projector `op` over its
# rays; `raymask` is `nothing` or the ray mask on the device (the kernels skip masked rays). Further
# arguments `args...` of a kernel are passed after `raymask`, in order (positional, as kernels of
# KernelAbstractions.jl take no keywords). `views` is `nothing` for all rays, or an array on the device with the
# views of a detector geometry whose rays are traced.
function launch_rays!(kernel, op, out, in, args...; views=nothing)
  g = projection_geometry(op)
  nrays(g) == 0 && return out
  backend = KA.get_backend(op)
  layout = launch_layout(op, op.launch, g, backend)
  wg = launch_workgroupsize(op, op.launch, layout, backend)
  order, n = isnothing(views) ? (ray_order(layout, g), nthreads(ray_order(layout, g), g)) :
             listed_views(layout, g, views)
  k = isnothing(wg) ? kernel(backend) : kernel(backend, wg)
  k(out, in, op.grid, g, order, ray_mask(op), args...; ndrange=n)
  out
end

function listed_views(layout, geometry, views)
  dims = (detectorsize(geometry)..., length(views))
  tile = length(layout) == 2 ? (layout..., 1) : layout
  order = isempty(layout) ? DataOrder() : TileOrder(dims, tile)
  ListedViews(order, prod(detectorsize(geometry)), views), order isa DataOrder ? prod(dims) : nthreads(order, geometry)
end
