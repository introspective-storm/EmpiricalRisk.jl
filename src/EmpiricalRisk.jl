module EmpiricalRisk

# Standard library dependencies
using LinearAlgebra
using Statistics

# Public API exports
export EmpiricalProfile,
       AbstractKernel,
       GaussianKernel,
       ecdf,
       quantile,
       value_at_risk,
       cvar,
       kernel_weights,
       kernel_weights!,
       kish_neff

# Internal source files
include("types.jl")
include("ecdf.jl")
include("risk.jl")
include("kernels.jl")

end # module EmpiricalRisk
