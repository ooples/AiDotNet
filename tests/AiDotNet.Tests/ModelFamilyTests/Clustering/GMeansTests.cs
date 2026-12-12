using AiDotNet.Interfaces;
using AiDotNet.Clustering.AutoK;
using AiDotNet.Clustering.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Clustering;

public class GMeansTests : ClusteringModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new GMeans<double>();

    protected override string Reference => "pyclustering.cluster.gmeans.gmeans(data, k_init=1, k_max=20)  # Anderson-Darling at 1%";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(
        ClusteringReferenceCase reference, int seed)
        => new GMeans<double>(new GMeansOptions<double> { MinClusters = 1, MaxClusters = 20, SignificanceLevel = 0.01, Seed = seed });
}
