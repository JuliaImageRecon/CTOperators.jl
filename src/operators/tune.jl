# Choosing the `LaunchConfig` of a projector by measurement. The defaults of the projectors are fixed rules, measured on
# one device; `tune` times the alternatives for one problem on the device it runs on.

"""
    CTOperators.tune(P, image, geometry; maxbuffer=nothing, kwargs...) -> LaunchConfig

The fastest of a few [`LaunchConfig`](@ref)s for the projector type `P` (e.g. `JosephProjector`), measured with
forward and back projections for this `image` and `geometry`. `kwargs` are the keywords of the projector
(`storage`, `eltype`, masks, …).

* [`SiddonProjector`](@ref), [`JosephProjector`](@ref) and [`DistanceDrivenProjector`](@ref): `forwardprojection`
  `:rays` against `:blocks` of 64, 128 and 256 layers (`buffersize`), and for the first two `backprojection` `:rays`
  against `:voxels` where the geometry allows it.
* [`VoxelDrivenProjector`](@ref): the `layout`, runs of 1 to 16 voxels.
* `maxbuffer`: the largest `buffersize` in bytes to consider, `nothing` for no limit.

An alternative that needs a buffer, or a larger one, is only taken if it is at least 5 % faster. Everything else keeps
its default. The projector constructors do the same with `launch=:tune`, without a limit on the buffer.

Every alternative runs a few times on the full problem, which takes a while, and needs device memory for one image and
one set of data. The times vary from run to run, so close alternatives may be chosen differently each time; the results
of the projections agree up to rounding. Nothing else should use the device meanwhile.

# Example

```julia
using CUDA
launch = CTOperators.tune(JosephProjector, image, geometry; storage=CuArray, maxbuffer=64 * 2^20)
op = JosephProjector(image, geometry; storage=CuArray, launch)
```
"""
function tune(::Type{P}, image::GridGeometry, geometry; maxbuffer::Union{Nothing,Integer}=nothing,
              kwargs...) where {P<:AbstractProjector}
  isnothing(maxbuffer) || maxbuffer > 0 || throw(ArgumentError("maxbuffer must be positive, got $maxbuffer"))
  project(launch) = P(image, geometry; kwargs..., launch)
  tune_projector(project, project(first_launch(P)), something(maxbuffer, typemax(Int)))
end

# the keyword `launch` of the projector constructors
tuned_launch(P, launch::Union{Nothing,LaunchConfig}, image, geometry; kwargs...) = launch
function tuned_launch(P, launch::Symbol, image, geometry; kwargs...)
  launch === :tune || throw(ArgumentError("launch must be nothing, a LaunchConfig or :tune, got :$launch"))
  tune(P, image, geometry; kwargs...)
end

# without a buffer
first_launch(::Type{<:VoxelDrivenProjector}) = LaunchConfig()
first_launch(::Type{<:AbstractProjector}) = LaunchConfig(; forwardprojection=:rays, backprojection=:rays)

function tune_projector(project, op::VoxelDrivenProjector, maxbuffer)
  x, y = tuning_arrays(op)
  fastest([LaunchConfig(; layout=(run,)) for run in (1, 2, 4, 8, 16)]) do launch
    candidate = project(launch)
    projection_time(y, candidate, x) + projection_time(x, adjoint(candidate), y)
  end
end

function tune_projector(project, op::RayProjector, maxbuffer)
  x, y = tuning_arrays(op)
  nx, ny, nz = size(op.grid)
  layer = (ny + 3) * nz * sizeof(eltype(op))
  sizes = [(n + 3) * layer for n in (64, 128, 256) if n == 64 || n < 2max(nx, ny, nz)]
  blocks = [LaunchConfig(; forwardprojection=:blocks, backprojection=:rays, buffersize) for buffersize in sizes
            if buffersize <= maxbuffer]
  forward = fastest([op.launch; blocks]) do launch
    with_projector(candidate -> projection_time(y, candidate, x), project, launch)
  end
  tune_back(project, op, forward, x, y, maxbuffer)
end

# the back projection, with the forward projection already chosen
tune_back(project, op::DistanceDrivenProjector, forward, x, y, maxbuffer) = forward
function tune_back(project, op, forward, x, y, maxbuffer)
  g = projection_geometry(op)
  isnothing(column_reach(g, op.grid)) && return forward
  # the buffer of the blocks, or the default number of views without blocks
  tables = column_tables(LaunchConfig(; backprojection=:voxels), "tune", g, op.grid)
  view = prod(tables.dims[1:2]) * sizeof(eltype(op))
  view <= maxbuffer || return forward
  buffersize = isnothing(forward.buffersize) ? min(tables.nviews * view, maxbuffer) : max(forward.buffersize, view)
  voxels = LaunchConfig(; forward.forwardprojection, backprojection=:voxels, buffersize)
  # The back projection by rays can take many times as long. A few views show that, without long launches on the whole
  # problem.
  few = round.(Int, range(1, nviews(g); length=min(nviews(g), 16)))
  time_few(launch) = with_projector(project, launch) do candidate
    projection_time(x, adjoint(subset(candidate, few)), similar(y, detectorsize(g)..., length(few)))
  end
  time_few(forward) > 2time_few(voxels) && return voxels
  fastest([forward, voxels]) do launch
    with_projector(candidate -> projection_time(x, adjoint(candidate), y), project, launch)
  end
end

# The candidate with the smallest `time(candidate)`; a later one has to be 5 % faster than the best before it
function fastest(time, candidates)
  best, shortest = first(candidates), time(first(candidates))
  for candidate in Iterators.drop(candidates, 1)
    t = time(candidate)
    if t < 0.95 * shortest
      best, shortest = candidate, t
    end
  end
  best
end

# f of the projector for `launch`, whose buffer is freed afterwards
function with_projector(f, project, launch)
  op = project(launch)
  result = f(op)
  isnothing(op.buffer) || KA.unsafe_free!(op.buffer)
  result
end

tuning_arrays(op) = KA.ones(KA.get_backend(op), eltype(op), imagesize(op)...),
                    KA.ones(KA.get_backend(op), eltype(op), datasize(op)...)

# The shortest time in seconds of out = op * in after a first run, which compiles: of up to 5 runs, as long as they take
# less than half a second together
function projection_time(out, op, in)
  backend = KA.get_backend(op)
  run() = (mul!(out, op, in); KA.synchronize(backend))
  run()
  shortest, total = Inf, 0.0
  for _ in 1:5
    t = @elapsed run()
    shortest, total = min(shortest, t), total + t
    total > 0.5 && break
  end
  shortest
end
