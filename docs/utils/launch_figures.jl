# Figures of the explanation page "Workgroups, Ray Order and Runs of Voxels" (CairoMakie). Included
# invisibly by the page. Both show the same small scan: a circular cone beam with 4 views of 16 x 8
# cells and an image of 16^3 voxels, workgroups of 16 threads. The first two workgroups have the same
# colors in both figures.

using CTOperators, CairoMakie
using CTOperators: TileOrder, DataOrder, ray_index, nthreads, VoxelGrid, to_index, clip

const LAUNCH_WG = 16
const LAUNCH_FIRST, LAUNCH_SECOND, LAUNCH_OTHER = "#257de0", "#f47230", "#cbcac4"
const LAUNCH_INK = "#52514e"

launch_scan() = circular_cone_beam(; angles=range(0, 2pi, 5)[1:4], dso=32, dsd=64, nu=16, nv=8, du=2.0, dv=4.0)
launch_color(w) = w == 1 ? LAUNCH_FIRST : w == 2 ? LAUNCH_SECOND : LAUNCH_OTHER

# the workgroup of every data element when the threads take the rays in `order`
function workgroup_map(g, order)
  groups = zeros(Int, datasize(g))
  for j in 1:nthreads(order, g)
    i = ray_index(order, j)
    i > 0 && (groups[i] = cld(j, LAUNCH_WG))
  end
  groups
end

# One row per order, one small detector per view: the cells of the first two workgroups
function launch_figure()
  g = launch_scan()
  nu, nv, nk = datasize(g)
  orders = (("data order\n()", DataOrder()), ("tiles of one view\n(4, 4, 1)", TileOrder((nu, nv, nk), (4, 4, 1))),
            ("tiles of one row\nin 4 views\n(4, 1, 4)", TileOrder((nu, nv, nk), (4, 1, 4))))
  fig = Figure(size=(760, 390), fontsize=14, figure_padding=12)
  for (row, (name, order)) in enumerate(orders)
    Label(fig[row+1, 1], name; halign=:left, justification=:left)
    groups = workgroup_map(g, order)
    for k in 1:nk
      row == 1 && Label(fig[1, k+1], "view $k"; font=:bold)
      ax = Axis(fig[row+1, k+1]; aspect=DataAspect(), limits=(0.4, nu + 0.6, 0.4, nv + 0.6))
      hidedecorations!(ax)
      hidespines!(ax)
      cells = [Rect2f(iu - 0.44, iv - 0.44, 0.88, 0.88) for iu in 1:nu for iv in 1:nv]
      poly!(ax, cells; color=[launch_color(groups[iu, iv, k]) for iu in 1:nu for iv in 1:nv])
    end
  end
  Legend(fig[5, 2:nk+1], [PolyElement(; color=c) for c in (LAUNCH_FIRST, LAUNCH_SECOND, LAUNCH_OTHER)],
         ["workgroup 1", "workgroup 2", "later workgroups"]; orientation=:horizontal, framevisible=false)
  foreach(k -> colsize!(fig.layout, k + 1, Fixed(136)), 1:nk)
  foreach(row -> rowsize!(fig.layout, row + 1, Fixed(70)), eachindex(orders))
  colgap!(fig.layout, 14)
  rowgap!(fig.layout, 18)
  fig
end

# The z layers of the image that the rays of each workgroup cross: the first and the last one
function workgroup_layers(g, image, order)
  grid = VoxelGrid{Float64}(image)
  map(Iterators.partition(1:nthreads(order, g), LAUNCH_WG)) do threads
    heights = Float64[]
    for i in ray_index.(Ref(order), threads)
      i == 0 && continue
      a, b = ray(g, i)
      p, d = to_index(grid, a), (b - a) ./ grid.deltas
      amin, amax = clip(p, d, grid.dims, raytype(g))
      amin < amax && append!(heights, (p[3] + amin * d[3], p[3] + amax * d[3]))
    end
    clamp.(round.(Int, extrema(heights)), 1, size(image, 3))
  end
end

# One bar per workgroup, in the order of the launch, for the two orders with tiles
function layers_figure()
  g = launch_scan()
  dims = datasize(g)
  image = GridGeometry((16, 16, 16); center=(0, 0, 0))
  fig = Figure(size=(760, 480), fontsize=14)
  panels = (((4, 4, 1), "Tiles of one view (4, 4, 1): each workgroup crosses 8 layers", "view", 8),
            ((4, 1, 4), "Tiles of one row in 4 views (4, 1, 4): each workgroup crosses 2 to 4 layers", "row", 4))
  for (row, (tile, title, part, per_part)) in enumerate(panels)
    layers = workgroup_layers(g, image, TileOrder(dims, tile))
    n = length(layers)
    ax = Axis(fig[row, 1]; title, titlealign=:left, ylabel="z layer", yticks=[1, 8, 16],
              limits=(0.4, n + 0.6, 0.3, 19), xgridvisible=false, ygridvisible=false,
              xlabel=row == 2 ? "workgroup, in the order of the launch" : "", xticks=[1; 4:4:n])
    hidespines!(ax, :t, :r)
    poly!(ax, [Rect2f(w - 0.4, lo - 0.5, 0.8, hi - lo + 1) for (w, (lo, hi)) in enumerate(layers)];
          color=[launch_color(w) for w in 1:n])
    for q in 1:div(n, per_part)
      q > 1 && vlines!(ax, (q - 1) * per_part + 0.5; color="#e1e0d9", linewidth=1)
      text!(ax, (q - 0.5) * per_part + 0.5, 18.8; text="$part $q", align=(:center, :top), color=LAUNCH_INK, fontsize=13)
    end
  end
  fig
end
