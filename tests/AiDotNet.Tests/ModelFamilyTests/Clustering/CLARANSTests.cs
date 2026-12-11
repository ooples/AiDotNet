using AiDotNet.Interfaces;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Clustering.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Clustering;

public class CLARANSTests : ClusteringModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new CLARANS<double>(new AiDotNet.Clustering.Options.CLARANSOptions<double>
        {
            NumClusters = NumClusters,
            NumLocal = 5, // More restarts for better convergence
            Seed = 42
        });

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateSingleClusterModel()
        => new CLARANS<double>(new AiDotNet.Clustering.Options.CLARANSOptions<double>
        {
            NumClusters = 1,
            NumLocal = 5,
            Seed = 42
        });

    protected override string Reference => "kmedoids.pam(euclidean distances, 3, init='random')  # CLARANS minima are PAM swap minima";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(
        ClusteringReferenceCase reference, int seed)
        => new CLARANS<double>(new CLARANSOptions<double> { NumClusters = 3, NumLocal = 2, MaxNeighbor = 2000, Seed = seed });
}
