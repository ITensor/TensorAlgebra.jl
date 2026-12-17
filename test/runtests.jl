using ParallelTestRunner: find_tests, parse_args, runtests
using TensorAlgebra: TensorAlgebra

@info "CI CPU" model = Sys.cpu_info()[1].model cpu_name = Sys.CPU_NAME

# Device names select the array types the tests run on (see `setup.jl`) instead of filtering
# tests by name. Workers start with empty `ARGS`, so they are passed on in the environment.
const device_names = ("cpu", "cuda")
devices = filter(in(device_names), ARGS)
isempty(devices) && push!(devices, "cpu")
args = parse_args(filter(!in(device_names), ARGS))
env = ["TENSORALGEBRA_TEST_DEVICES" => join(devices, ",")]

testsuite = filter(find_tests(@__DIR__)) do (name, _)
    return startswith(name, "test_") && !contains(name, "setup")
end
examplesdir = joinpath(@__DIR__, "..", "examples")
for file in readdir(examplesdir)
    (endswith(file, ".jl") && !endswith(file, "_notest.jl")) || continue
    testsuite["examples/$(chopsuffix(file, ".jl"))"] =
        :(include($(joinpath(examplesdir, file))))
end

runtests(TensorAlgebra, args; testsuite, env)
