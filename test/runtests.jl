using ProductPartitionModels
using Test

@testset "ProductPartitionModels.jl" begin
    include("test_postPred_newcluster_draw.jl")
    include("test_postPred_common_scale.jl")
end
