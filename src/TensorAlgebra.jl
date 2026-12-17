module TensorAlgebra

export contract, contract!, contractalign, dual, isdual, MatrixAlgebra

if VERSION >= v"1.11.0-DEV.469"
    eval(
        Meta.parse(
            "public AbstractAlgorithm, add!, AddBroadcasted, addends, allocate_output, allocate_project, allocator_checkpoint!, allocator_reset!, arguments, axes, bipartition, bipermutedims, bipermutedims!, bipermutedimsadd!, bipermutedimsconj, bipermutedimsconj!, bipermutedimsconjadd, bipermutedimsconjadd!, bipermutedimsconjscale, bipermutedimsconjscale!, bipermutedimsop, bipermutedimsop!, bipermutedimsopadd, bipermutedimsopadd!, bipermutedimsopscale, bipermutedimsopscale!, cat_axis, cat_similar, check_input, checkpoint, concatenate, concatenate!, concatenatepermconj, concatenatepermconj!, concatenatepermop, concatenatepermop!, ConjArray, ConjBroadcasted, conjed, conjop, contractadd!, ContractAlgorithm, contractconj, contractconj!, contractconjadd!, contractconjalign, contractop, contractop!, contractopadd!, contractopalign, contractperm, contractperm!, contractpermadd!, contractpermalign, contractpermconj, contractpermconj!, contractpermconjadd!, contractpermconjalign, contractpermconjscale!, contractpermconjscalealign, contractpermop, contractpermop!, contractpermopadd!, contractpermopalign, contractpermopscale!, contractpermopscalealign, data, datatype, default_algorithm, default_backend, DefaultAlgorithm, DefaultAllocator, DefaultBackend, dims2cat, DirectContract, DirectPermute, directsum, dot, dotperm, eig_full, eig_trunc, eig_vals, eigh_full, eigh_trunc, eigh_vals, fill_map, flattenlinear, has_bipartition, hasbipartition, infer_aux_space, invsqrth_safe, is_output_view, is_projected, isprojected, isidentitybiperm, isopconj, isoutputview, label_type, left_null, left_orth, left_polar, LinearBroadcasted, linearbroadcasted, lq_compact, lq_full, matricize, matricizeconj, matricizeconj!, matricizeconjcopy, matricizeconjview, MatricizeContract, matricizeop, matricizeop!, matricizeopcopy, matricizeopview, MATRIX_FUNCTIONS, NativeBackend, ndims, ndims_codomain, ndims_domain, one, ones_map, operation, output_allocator, output_axes, parenttype, PermutedDims, PermutedDimsArray, permuteddims, permutedims, permutedims!, permutedimsadd!, permutedimsconj, permutedimsconj!, permutedimsconjadd!, permutedimsop, permutedimsop!, permutedimsopadd!, project, project!, project_aux, project_hermitian, projectto!, qr_compact, qr_full, rand_map, randn_map, right_null, right_orth, right_polar, scalar, scale!, scaleadd!, ScaledBroadcasted, select_algorithm, similar_map, size, sqrth_invsqrth_safe, sqrth_safe, sum, svd_compact, svd_full, svd_trunc, svd_vals, temporary_allocator, TensorOperationsContract, to_range, tr, trivialrange, tryflattenlinear, tryproject, tryproject_aux, twist!, unchecked_project, unchecked_project_aux, ungrade, unmatricize, unmatricize!, unmatricize_factors, unmatricizeadd!, unmatricizecopy, unmatricizeview, unproject, unscaled, zero!, zeros_map"
        )
    )
end

include("interface.jl")
include("datatype.jl")
include("inplace.jl")
include("MatrixAlgebra.jl")
include("bituple.jl")
include("algorithm.jl")
include("allocator.jl")
include("permutedimsadd.jl")
include("matricize.jl")
include("dotperm.jl")
include("concatenate.jl")
include("directsum.jl")
include("dual.jl")
include("to_range.jl")
include("contract/contractalgorithm.jl")
include("contract/contract.jl")
include("contract/contract_labels.jl")
include("contract/biperms.jl")
include("contract/allocate_output.jl")
include("diagonal.jl")
include("contract/contract_matricize.jl")
include("factorizations.jl")
include("matrixfunctions.jl")
include("similar_map.jl")
include("projectto.jl")
include("linearbroadcasted.jl")
include("conjarray.jl")
include("precompile.jl")

end
