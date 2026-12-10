module TensorAlgebraAdaptExt

using Adapt: Adapt, adapt
using TensorAlgebra: TensorAlgebra

function Adapt.adapt_structure(to, a::TensorAlgebra.PermutedDimsArray)
    return TensorAlgebra.PermutedDimsArray(adapt(to, parent(a)), a.perm)
end

end
