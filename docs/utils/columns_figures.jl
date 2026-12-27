# Figures of the explanation page "Back Projection by Voxels" (CairoMakie), included invisibly by the
# page.

using CTOperators, CairoMakie

const FIRST, SECOND, BOTH = "#257de0", "#f47230", "#191919"

# One view of a fan beam and an image of 8 x 8 voxels; the weights come from the package, as back
# projections of single rays.
function threads_figure(; n=8, nu=11, angle=0.3)
  image = GridGeometry((n, n); center=(0, 0))
  g = circular_cone_beam(; angles=[angle], dso=12, dsd=19.5, nu, nv=1, du=1.9)
  op = JosephProjector(image, g; eltype=Float64)
  weights = [reshape(adjoint(op) * Float64.(1:nu .== i), n, n) for i in 1:nu]     # of every ray
  passes(i, v) = weights[i][v...] > 1e-9
  fig = Figure(size=(760, 400), fontsize=14, figure_padding=8)
  rays = (6, 7)                                                    # two threads of the left panel
  voxels = ((4, 5), (5, 5))                                        # two threads of the right panel
  titles = ("By rays: one thread per ray", "By voxels: one thread per voxel and those above it")
  for (col, title) in enumerate(titles)
    ax = Axis(fig[1, col]; title, aspect=DataAspect(), limits=(-9, 13, -11, 14))
    hidedecorations!(ax)
    hidespines!(ax)
    for ix in 1:n, iy in 1:n
      x, y = ix - n / 2 - 1, iy - n / 2 - 1
      poly!(ax, Rect2f(x, y, 1, 1); color="#f3f2ee", strokecolor="#d5d4cf", strokewidth=0.7)
      a, b = col == 1 ? (passes(rays[1], (ix, iy)), passes(rays[2], (ix, iy))) : ((ix, iy) == voxels[1], (ix, iy) == voxels[2])
      a && poly!(ax, Rect2f(x, y, b ? 0.5 : 1, 1); color=FIRST)
      b && poly!(ax, Rect2f(x + (a ? 0.5 : 0), y, a ? 0.5 : 1, 1); color=SECOND)
    end
    for ix in 1:n, iy in 1:n
      col == 1 && passes(rays[1], (ix, iy)) && passes(rays[2], (ix, iy)) &&
        poly!(ax, Rect2f(ix - n / 2 - 1, iy - n / 2 - 1, 1, 1); color=:transparent, strokecolor=BOTH, strokewidth=2)
    end
    for i in 1:nu
      a, b = ray(g, i)
      first, second = col == 1 ? (i == rays[1], i == rays[2]) : (passes(i, voxels[1]), passes(i, voxels[2]))
      line = [Point2f(a[1], a[2]), Point2f(b[1], b[2])]
      color = first ? FIRST : second ? SECOND : "#cbcac4"
      lines!(ax, line; color, linewidth=first || second ? 2 : 0.7)
      first && second && lines!(ax, line; color=SECOND, linewidth=2, linestyle=:dash)
      half = Point2f(0.43 * g.u[1, 1], 0.43 * g.u[2, 1])
      lines!(ax, [line[2] - half, line[2] + half]; color=first || second ? color : "#8a8983", linewidth=5)
      first && second && lines!(ax, [line[2], line[2] + half]; color=SECOND, linewidth=5)   # read by both
    end
    s = ray(g, 1)[1]
    scatter!(ax, Point2f(s[1], s[2]); color=BOTH, markersize=11)
    text!(ax, Point2f(s[1], s[2] + 0.7); text="source", align=(:center, :bottom), color="#52514e", fontsize=13)
  end
  Legend(fig[2, 1:2], [PolyElement(; color=FIRST), PolyElement(; color=SECOND),
                       PolyElement(; color=:transparent, strokecolor=BOTH, strokewidth=2)],
         ["first thread", "second thread", "written by both"]; orientation=:horizontal, framevisible=false)
  rowgap!(fig.layout, 4)
  fig
end

# Four voxels above each other, seen from the side, and the rays of one detector column that pass them: which
# voxel gets which part of a ray in Siddon's method, and which voxels share a ray in Joseph's method
function stack_figure(; K=4, source=(-7.0, 1.6), rows=range(-0.212, 0.288, 6))
  colors = (FIRST, SECOND)
  color(k) = 1 <= k <= K ? colors[mod1(k, 2)] : "#cbcac4"          # of voxel k, which covers k - 1 .. k
  height(slope, x) = source[2] + slope * (x - source[1])
  fig = Figure(size=(760, 400), fontsize=14, figure_padding=8)
  for (col, title) in enumerate(("Siddon: split at the faces", "Joseph: split between the centers"))
    ax = Axis(fig[1, col]; title, aspect=DataAspect(), limits=(-1.9, 2.9, -0.7, K + 0.7))
    hidedecorations!(ax)
    hidespines!(ax)
    for k in 1:K
      poly!(ax, Rect2f(0, k - 1, 1, 1); color=(color(k), 0.13), strokecolor="#8a8983", strokewidth=1)
    end
    for slope in rows
      lines!(ax, [Point2f(x, height(slope, x)) for x in (-1.6, 2.6)]; color="#cbcac4", linewidth=1)
      if col == 1
        z0, z1 = height(slope, 0), height(slope, 1)
        crossings = [(z - z0) / (z1 - z0) for z in 0:K if min(z0, z1) < z < max(z0, z1)]
        for (a, b) in zip([0; sort(crossings)], [sort(crossings); 1])
          k = floor(Int, height(slope, (a + b) / 2)) + 1
          lines!(ax, [Point2f(x, height(slope, x)) for x in (a, b)]; color=color(k), linewidth=4)
        end
      else
        z = height(slope, 0.5)
        k = floor(Int, z + 0.5)                                    # between the centers of voxels k and k + 1
        f = z + 0.5 - k
        # a circle with the shares of the lower and the upper voxel, from the top
        for (a, b, c) in ((0, f, color(k + 1)), (f, 1, color(k)))
          arc = [Point2f(0.5 + 0.13 * sinpi(2t), z + 0.13 * cospi(2t)) for t in range(a, b, 40)]
          poly!(ax, push!(arc, Point2f(0.5, z)); color=c, strokecolor=BOTH, strokewidth=0.7)
        end
      end
    end
    if col == 2
      lines!(ax, [Point2f(0.5, -0.4), Point2f(0.5, K + 0.4)]; color=BOTH, linewidth=1, linestyle=:dash)
      scatter!(ax, [Point2f(0.5, k - 0.5) for k in 1:K]; color=BOTH, marker=:hline, markersize=22)
    end
    text!(ax, Point2f(-1.75, -0.55); text="from the source →", align=(:left, :center), color="#52514e", fontsize=13)
    text!(ax, Point2f(1.15, K + 0.3); text="z ↑", align=(:left, :center), color="#52514e", fontsize=13)
  end
  fig
end
