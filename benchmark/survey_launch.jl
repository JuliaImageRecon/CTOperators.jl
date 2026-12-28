# Checks the default launch settings of CTOperators.jl on a GPU, and prints the times as Markdown tables with the name
# of the GPU, to compare devices:
#   julia --project=benchmark/envs/ctoperators -e 'using Pkg; Pkg.instantiate()'       # once
#   julia --project=benchmark/envs/ctoperators benchmark/survey_launch.jl <cuda|rocm|cpu> [device] [sizes]
# device: the GPU, counted from 1 (default 1); sizes: image sizes, comma separated (default 64,128,256; add 512 on a
# GPU with at least 8 GB of free memory).
#
# Per projector and scan: the forward projection over whole rays and by blocks of 32 to 256 layers, and the back
# projection by rays and by voxels. Bold is the default. The questions are from which image size blocks are faster (the
# default takes them from 256), and which number of layers is best (the default is 128). Use the GPU for nothing else
# meanwhile.

using CTOperators, Printf
using CTOperators: tune, projection_time
include(joinpath(@__DIR__, "src", "problems.jl"))

const BACKEND_NAME = get(ARGS, 1, "cuda")
const DEVICE = parse(Int, get(ARGS, 2, "1"))
const SIZES = parse.(Int, split(get(ARGS, 3, "64,128,256"), ","))

if BACKEND_NAME == "cuda"
  using CUDA
  const ArrayType = CuArray
  CTOperators.KA.device!(CUDABackend(), DEVICE)
  device_line() = "$(CUDA.name(CUDA.device())), $(round(Int, CUDA.totalmem(CUDA.device()) / 2^30)) GiB"
  reclaim() = (GC.gc(); CUDA.reclaim())
elseif BACKEND_NAME == "rocm"
  using AMDGPU
  const ArrayType = ROCArray
  CTOperators.KA.device!(ROCBackend(), DEVICE)
  function device_line()
    memory = AMDGPU.HIP.properties(AMDGPU.device()).totalGlobalMem
    "$(AMDGPU.HIP.name(AMDGPU.device())), $(round(Int, memory / 2^30)) GiB"
  end
  reclaim() = (GC.gc(); AMDGPU.reclaim())
elseif BACKEND_NAME == "cpu"
  const ArrayType = Array
  device_line() = "CPU, $(Threads.nthreads()) threads"
  reclaim() = GC.gc()
else
  error("backend must be cuda, rocm or cpu, got $BACKEND_NAME")
end

const LAYERS = (32, 64, 128, 256)
const SCANS = ("cone" => n -> cone(n, n), "helix" => n -> helix(n, 3n ÷ 2), "parallel" => n -> parallel(n, n))
const PROJECTORS = ("Siddon" => SiddonProjector, "Joseph" => JosephProjector,
                    "distance-driven" => DistanceDrivenProjector)

ms(t) = @sprintf("%.1f", 1000t)
cell(t, isdefault) = isdefault ? "**$(ms(t))**" : ms(t)

# the times of one projector and scan as a row of the table
function row(P, name, scan, n, geometry)
  image = volume(n)
  project(; options...) = P(image, geometry; storage=ArrayType, launch=LaunchConfig(; options...))
  x, y = ArrayType(ones(Float32, size(image))), ArrayType(ones(Float32, datasize(geometry)))
  forward(op) = projection_time(y, op, x)
  back(op) = projection_time(x, adjoint(op), y)
  default = P(image, geometry; storage=ArrayType)

  whole = forward(project(; forwardprojection=:rays, backprojection=:rays))
  blocks = map(LAYERS) do layers
    layers > 64 && layers >= 2n && return "-"            # the whole image fits into a smaller block
    buffersize = (layers + 3) * (n + 3) * n * sizeof(Float32)
    t = forward(project(; forwardprojection=:blocks, backprojection=:rays, buffersize))
    cell(t, !isnothing(default.blocks) && default.blocks.nlayers == layers)
  end
  voxels = P !== DistanceDrivenProjector            # all these scans allow it, see CTOperators.column_reach
  rays = project(; forwardprojection=:rays, backprojection=:rays)
  byrays = cell(back(rays), !voxels || isnothing(default.tables))
  byvoxels = "-"
  if voxels
    t = back(project(; forwardprojection=:rays, backprojection=:voxels))
    byvoxels = cell(t, !isnothing(default.tables))
  end
  forwards = join((cell(whole, isnothing(default.blocks)), blocks...), " | ")
  "| $scan $(n)³, $(nviews(geometry)) views | $name | $forwards | $byrays | $byvoxels |"
end

println("Device: ", device_line(), "; Julia ", VERSION, "; CTOperators ", pkgversion(CTOperators),
        "; Float32, times in ms\n")
println("| scan | projector | whole rays | ", join(("blocks of $l" for l in LAYERS), " | "),
        " | back, rays | back, voxels |")
println("|---|---|---|", "---|"^length(LAYERS), "---|---|")
for n in SIZES, (scan, geometry) in SCANS, (name, P) in PROJECTORS
  try
    println(row(P, name, scan, n, geometry(n)))
  catch e                                                # e.g. out of memory: go on with the others
    println("| $scan $(n)³ | $name | failed: ", first(split(sprint(showerror, e), '\n')), " |")
  end
  flush(stdout)
  reclaim()
end

println("\nWhat `CTOperators.tune` chooses:\n")
println("| scan | projector | forward | back | buffer |\n|---|---|---|---|---|")
for n in SIZES, (scan, geometry) in SCANS, (name, P) in PROJECTORS
  n <= 256 || continue
  c = tune(P, volume(n), geometry(n); storage=ArrayType)
  buffer = isnothing(c.buffersize) ? "-" : @sprintf("%.1f MB", c.buffersize / 1e6)
  println("| $scan $(n)³ | $name | $(c.forwardprojection) | $(c.backprojection) | $buffer |")
  flush(stdout)
  reclaim()
end
