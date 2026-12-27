# Figure of the explanation page "Back Projection by Voxels" (CairoMakie), included invisibly by the
# page. One view of a fan beam and an image of 8 x 8 voxels; the weights come from the package, as back
# projections of single rays.

using CTOperators, CairoMakie

const FIRST, SECOND, BOTH = "#257de0", "#f47230", "#191919"

function threads_figure(; n=8, nu=11, angle=0.3)
  image = GridGeometry((n, n); center=(0, 0))
  g = circular_cone_beam(; angles=[angle], dso=12, dsd=19.5, nu, nv=1, du=1.9)
  op = JosephProjector(image, g; eltype=Float64)
  weights = [reshape(adjoint(op) * Float64.(1:nu .== i), n, n) for i in 1:nu]     # of every ray
  passes(i, v) = weights[i][v...] > 1e-9
  fig = Figure(size=(760, 400), fontsize=14, figure_padding=8)
  rays = (6, 7)                                                    # two threads of the left panel
  voxels = ((4, 5), (5, 5))                                        # two threads of the right panel
  for (col, title) in enumerate(("One thread per ray", "One thread per 16 voxels along z"))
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
      half = 0.43 .* Point2f(g.u[1, 1], g.u[2, 1])
      lines!(ax, [line[2] - half, line[2] + half]; color=first || second ? color : "#8a8983", linewidth=5)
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
