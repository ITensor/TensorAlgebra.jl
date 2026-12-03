module TensorAlgebraMooncakeExt

using Mooncake: Mooncake, @zero_derivative, DefaultCtx
using TensorAlgebra: BiTuple, ContractAlgorithm, allocate_output, biperm, check_input,
    contract, contract!, contract_labels, contractpermalign, contractpermconjadd!,
    contractpermconjscalealign, contractpermopadd!, contractpermopalign,
    contractpermopscalealign, decode_contraction_labels, default_algorithm,
    encode_contraction_labels, labels_to_biperms, select_algorithm

Mooncake.tangent_type(::Type{<:BiTuple}) = Mooncake.NoTangent
Mooncake.tangent_type(::Type{<:ContractAlgorithm}) = Mooncake.NoTangent

@zero_derivative DefaultCtx Tuple{
    typeof(allocate_output), typeof(contract), Any, Any, Any, Any, Any, Any, Any, Any,
}
@zero_derivative DefaultCtx Tuple{
    typeof(allocate_output), typeof(contractpermalign), Any, Any, Any, Any, Any, Any, Any,
    Any,
}
@zero_derivative DefaultCtx Tuple{
    typeof(allocate_output), typeof(contractpermopalign), Any, Any, Any, Any, Any, Any, Any,
    Any, Any, Any,
}
@zero_derivative DefaultCtx Tuple{
    typeof(allocate_output), typeof(contractpermopscalealign), Any, Any, Any, Any, Any, Any,
    Any, Any, Any, Any, Any,
}
@zero_derivative DefaultCtx Tuple{
    typeof(allocate_output), typeof(contractpermconjscalealign), Any, Any, Any, Any, Any,
    Any, Any, Any, Any, Any, Any,
}
@zero_derivative DefaultCtx Tuple{typeof(biperm), Any, Any, Any}
@zero_derivative DefaultCtx Tuple{
    typeof(labels_to_biperms),
    typeof(contract),
    Any,
    Any,
    Any,
}
@zero_derivative DefaultCtx Tuple{
    typeof(labels_to_biperms),
    typeof(contract),
    Val,
    Any,
    Any,
    Any,
    Any,
}
@zero_derivative DefaultCtx Tuple{
    typeof(check_input), typeof(contract), Any, Any, Any, Any, Any, Any,
}
@zero_derivative DefaultCtx Tuple{
    typeof(check_input), typeof(contract!), Any, Any, Any, Any, Any, Any, Any, Any, Any,
}
@zero_derivative DefaultCtx Tuple{
    typeof(check_input), typeof(contractpermopadd!), Any, Any, Any, Any, Any, Any, Any, Any,
    Any, Any, Any, Any, Any,
}
@zero_derivative DefaultCtx Tuple{
    typeof(check_input), typeof(contractpermconjadd!), Any, Any, Any, Any, Any, Any, Any,
    Any, Any, Any, Any, Any, Any,
}
@zero_derivative DefaultCtx Tuple{typeof(contract_labels), Any, Any}
@zero_derivative DefaultCtx Tuple{typeof(contract_labels), Any, Any, Any, Any}
@zero_derivative DefaultCtx Tuple{typeof(encode_contraction_labels), Any, Any}
@zero_derivative DefaultCtx Tuple{typeof(decode_contraction_labels), Any, Any, Any}
@zero_derivative DefaultCtx Tuple{typeof(default_algorithm), Any, Any}
@zero_derivative DefaultCtx Tuple{typeof(select_algorithm), Any, Any, Any}

end
