using CausalML
using Test
using Aqua
using JET

@testset "CausalML.jl" begin
    @testset "Code quality (Aqua.jl)" begin
        Aqua.test_all(CausalML)
    end
    @testset "Code linting (JET.jl)" begin
        JET.test_package(CausalML; target_defined_modules = true)
    end
    # Write your tests here.
end
