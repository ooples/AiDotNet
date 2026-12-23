using AiDotNet.Interfaces;
using AiDotNet.Clustering.Hierarchical;
using AiDotNet.Clustering.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Clustering;

public class CURETests : ClusteringModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new CURE<double>(new AiDotNet.Clustering.Options.CUREOptions<double> { NumClusters = NumClusters });

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateSingleClusterModel()
        => new CURE<double>(new AiDotNet.Clustering.Options.CUREOptions<double> { NumClusters = 1 });

    protected override string Reference => "pyclustering.cluster.cure.cure(data, 3, number_represent_points=5, compression=0.3)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(
        ClusteringReferenceCase reference, int seed)
        => new CURE<double>(new CUREOptions<double> { NumClusters = 3, NumRepresentatives = 5, ShrinkFactor = 0.3, RemoveOutliers = false });
}
