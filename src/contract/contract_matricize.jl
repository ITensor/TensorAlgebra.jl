using LinearAlgebra: mul!

# Matricize both operands, multiply, and write the product into the destination.
function contractpermopadd!(
        ::MatricizeContract,
        a_dest::AbstractArray, biperm_dest_codomain, biperm_dest_domain,
        op1, a1::AbstractArray, biperm1_codomain, biperm1_domain,
        op2, a2::AbstractArray, biperm2_codomain, biperm2_domain,
        α::Number, β::Number
    )
    biperm_dest = (biperm_dest_codomain..., biperm_dest_domain...)
    TupleTools.isperm(biperm_dest) ||
        throw(ArgumentError("destination permutation is not a permutation"))
    invperm_codomain, invperm_domain =
        bipartition(TupleTools.invperm(biperm_dest), Val(length(biperm1_codomain)))
    check_input(
        contractpermconjadd!,
        a_dest, biperm_dest_codomain, biperm_dest_domain,
        isopconj(op1), a1, biperm1_codomain, biperm1_domain,
        isopconj(op2), a2, biperm2_codomain, biperm2_domain,
        α, β
    )
    a1_mat = matricizeconj(isopconj(op1), a1, biperm1_codomain, biperm1_domain)
    a2_mat = matricizeconj(isopconj(op2), a2, biperm2_codomain, biperm2_domain)
    if isoutputview(matricizeconj, false, a_dest, invperm_codomain, invperm_domain)
        a_dest_mat = matricizeconjview(false, a_dest, invperm_codomain, invperm_domain)
        mul!(a_dest_mat, a1_mat, a2_mat, α, β)
    else
        # Scatter the product into `a_dest` with `α` and `β` folded in, so `a_dest` is never
        # gathered.
        a_dest_mat = a1_mat * a2_mat
        unmatricizeadd!(a_dest, a_dest_mat, invperm_codomain, invperm_domain, α, β)
    end
    return a_dest
end
