using AiDotNet.Interfaces;
using AiDotNet.Clustering.Hierarchical;
using AiDotNet.Clustering.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Clustering;

public class BisectingKMeansTests : ClusteringModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new BisectingKMeans<double>(new AiDotNet.Clustering.Options.BisectingKMeansOptions<double> { NumClusters = NumClusters });

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateSingleClusterModel()
        => new BisectingKMeans<double>(new AiDotNet.Clustering.Options.BisectingKMeansOptions<double> { NumClusters = 1 });

    protected override string Reference => "sklearn.cluster.BisectingKMeans(n_clusters=3, n_init=5, bisecting_strategy='largest_cluster')";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(
        ClusteringReferenceCase reference, int seed)
        => new BisectingKMeans<double>(new BisectingKMeansOptions<double>
        {
            NumClusters = 3, NumBisectionTrials = 5, ClusterSelection = BisectionClusterSelection.Largest, Seed = seed
        });
}
