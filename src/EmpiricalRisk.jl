module EmpiricalRisk

# External & stdlib dependenices
using LinerAlgebra
using Statistics
using StatsBase

# Public API exports
export EmpiricalProfile

# Internal source files
include("types.jl")

"""
    hello(who::String)

Return "Hello, `who`".
"""
hello(who::String) = "Hello, $who"

"""
    domath(x::Number)

Return `x + 5`.
"""
domath(x::Number) = x + 5

end # module EmpiricalRisk
