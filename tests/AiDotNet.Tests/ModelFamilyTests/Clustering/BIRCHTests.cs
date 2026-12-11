using AiDotNet.Interfaces;
using AiDotNet.Clustering.Hierarchical;
using AiDotNet.Clustering.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Clustering;

public class BIRCHTests : ClusteringModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new BIRCH<double>(new AiDotNet.Clustering.Options.BIRCHOptions<double>
        {
            NumClusters = NumClusters,
            Threshold = 5.0 // Data has cluster spacing of 10, std=1
        });

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateSingleClusterModel()
        => new BIRCH<double>(new AiDotNet.Clustering.Options.BIRCHOptions<double>
        {
            NumClusters = 1,
            Threshold = 5.0
        });

    protected override string Reference => "sklearn.cluster.Birch(threshold=0.5, branching_factor=50, n_clusters=3)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(
        ClusteringReferenceCase reference, int seed)
        => new BIRCH<double>(new BIRCHOptions<double> { Threshold = 0.5, BranchingFactor = 50, NumClusters = 3 });
}
