using AiDotNet.Interfaces;
using AiDotNet.Clustering.AutoK;
using AiDotNet.Clustering.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Clustering;

public class XMeansTests : ClusteringModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new XMeans<double>();

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateSingleClusterModel()
        => new XMeans<double>(new AiDotNet.Clustering.Options.XMeansOptions<double>
        {
            MaxClusters = 2
        });

    protected override string Reference => "pyclustering.cluster.xmeans.xmeans(data, kmeans++ 2 centers, kmax=20, criterion=BIC)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(
        ClusteringReferenceCase reference, int seed)
        => new XMeans<double>(new XMeansOptions<double>
        {
            MinClusters = 2, MaxClusters = 20, Criterion = InformationCriterion.BIC, Seed = seed
        });
}
