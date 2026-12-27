using CausalML
using Test
using Aqua
using JET
using Documenter
using LinearAlgebra
using Statistics
using Random

include("test_forests/test_forests.jl")

@testset "CausalML.jl" begin
    @testset "Code quality (Aqua.jl)" begin
        Aqua.test_all(CausalML)
    end
    @testset "Code linting (JET.jl)" begin
        JET.test_package(CausalML; target_modules=(CausalML,), toplevel_logger=nothing)
    end
end

DocMeta.setdocmeta!(CausalML, :DocTestSetup, :(using CausalELM); recursive=true)
