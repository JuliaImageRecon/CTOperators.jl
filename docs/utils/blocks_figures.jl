# Figure of the explanation page "Forward Projection by Blocks" (CairoMakie), included invisibly by the page: one slice
# of an image, four neighboring rays, and the pixels they read in the same step.

using CTOperators, CairoMakie

const BLOCKS_FAST, BLOCKS_SLOW, BLOCKS_INK = :steelblue, :orange, "#52514e"

# The pixels of an image of n x n, with every second row shaded: a row is contiguous in memory
function memory_axis!(position, n; title, xlabel, ylabel, columns=1:n)
  ax = Axis(position; title, xlabel, ylabel, aspect=DataAspect(), limits=(-0.9, n + 1.9, -0.9, n + 1.9),
            xticksvisible=false, yticksvisible=false, xticklabelsvisible=false, yticklabelsvisible=false)
  hidespines!(ax)
  hidedecorations!(ax; label=false)
  for iy in 1:n
    poly!(ax, Rect2f(first(columns) - 0.5, iy - 0.5, length(columns), 1); color=isodd(iy) ? "#e4e2dc" : "#f6f5f2")
  end
  ax
end

# Four neighboring rays along the axis `along` (1: x, 2: y) through the layers `layers`, and the pixels they read in
# the layer `step`
function rays!(ax, n, along, start, slope, step, color; layers=1:n)
  point(s, t) = along == 1 ? Point2f(s, t) : Point2f(t, s)
  for r in 0:3
    across(s) = start + r + slope * (s - 1)
    pixel = point(step, round(across(step)))
    poly!(ax, Rect2f(pixel[1] - 0.5, pixel[2] - 0.5, 1, 1); color, strokecolor=:white, strokewidth=1.5)
    ends = (first(layers) - 0.5, last(layers) + 0.5)
    lines!(ax, [point(s, across(s)) for s in (-0.6, n + 1.6)]; color=(color, 0.35), linewidth=1.5)
    lines!(ax, [point(s, across(s)) for s in ends]; color, linewidth=2)
  end
end

function blocks_figure(; n=12, block=5:8)
  fig = Figure(size=(960, 390), fontsize=14, figure_padding=8)
  frame!(ax, x, y, w, h) = poly!(ax, Rect2f(x, y, w, h); color=:transparent, strokecolor=BLOCKS_INK, strokewidth=2)
  width = length(block)

  ax = memory_axis!(fig[1, 1], n; title="Whole rays", xlabel="x", ylabel="y")
  rays!(ax, n, 2, 2.0, 0.12, 10, BLOCKS_FAST)
  rays!(ax, n, 1, 2.6, 0.12, 10, BLOCKS_SLOW)

  ax = memory_axis!(fig[1, 2], n; title="Rays along x: one block of layers", xlabel="x", ylabel="y")
  rays!(ax, n, 1, 2.6, 0.12, 6, BLOCKS_SLOW; layers=block)
  frame!(ax, first(block) - 0.5, 0.5, width, n)

  # the copy: x upwards, y to the right
  ax = memory_axis!(fig[1, 3], n; title="The copy: x and y swapped", xlabel="y", ylabel="x")
  empty!(ax)
  for ix in block
    poly!(ax, Rect2f(0.5, ix - 0.5, n, 1); color=isodd(ix) ? "#e4e2dc" : "#f6f5f2")
  end
  rays!(ax, n, 2, 2.6, 0.12, 6, BLOCKS_SLOW; layers=block)
  frame!(ax, 0.5, first(block) - 0.5, n, width)

  Legend(fig[2, 1:3],
         [[PolyElement(; color="#e4e2dc", points=Point2f[(0, 0.5), (1, 0.5), (1, 1), (0, 1)]),
           PolyElement(; color="#f6f5f2", points=Point2f[(0, 0), (1, 0), (1, 0.5), (0, 0.5)])],
          PolyElement(; color=BLOCKS_FAST), PolyElement(; color=BLOCKS_SLOW)],
         ["pixels next to each other in memory", "read together by rays along y", "read together by rays along x"];
         orientation=:horizontal, framevisible=false)
  rowgap!(fig.layout, 4)
  fig
end
