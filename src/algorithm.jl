"""
    TensorAlgebra.AbstractAlgorithm

Supertype for algorithm objects that select how an operation is performed, for example
subtypes of `ContractAlgorithm`. An instance passes through
[`TensorAlgebra.select_algorithm`](@ref) unchanged.
"""
abstract type AbstractAlgorithm end

"""
    TensorAlgebra.select_algorithm(f, alg, args::Tuple)

The algorithm that `f` uses for the arguments `args`, given the `alg` the caller passed. An `alg`
of `nothing` gives [`TensorAlgebra.default_algorithm`](@ref), an `AbstractAlgorithm` is returned
unchanged, and anything else is an error.
"""
select_algorithm(f, ::Nothing, args::Tuple) = default_algorithm(f, args)
select_algorithm(f, alg::AbstractAlgorithm, args::Tuple) = alg
function select_algorithm(f, alg, args::Tuple)
    return throw(ArgumentError("`$alg` is not an algorithm for `$f`"))
end

"""
    TensorAlgebra.default_algorithm(f, args::Tuple)
    TensorAlgebra.default_algorithm(f, Args::Type{<:Tuple})

The algorithm that `f` uses for the arguments `args` when the caller doesn't pass one. Overload it
on the arguments or on their types: the form taking the arguments forwards to the type form by
default.
"""
default_algorithm(f, args::Tuple) = default_algorithm(f, typeof(args))
function default_algorithm(f, Args::Type{<:Tuple})
    return throw(MethodError(default_algorithm, (f, Args)))
end
