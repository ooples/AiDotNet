using AiDotNet.Interfaces;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Clustering.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Clustering;

public class MiniBatchKMeansTests : ClusteringModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new MiniBatchKMeans<double>(new AiDotNet.Clustering.Options.MiniBatchKMeansOptions<double> { NumClusters = NumClusters, Seed = 42 });

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateSingleClusterModel()
        => new MiniBatchKMeans<double>(new AiDotNet.Clustering.Options.MiniBatchKMeansOptions<double> { NumClusters = 1, Seed = 42 });

    protected override string Reference => "sklearn.cluster.MiniBatchKMeans(n_clusters=3, batch_size=1024, n_init=3)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(
        ClusteringReferenceCase reference, int seed)
        => new MiniBatchKMeans<double>(new MiniBatchKMeansOptions<double>
        {
            NumClusters = 3, BatchSize = 1024, NumInitializations = 3, MaxIterations = 100, MaxNoImprovement = 10,
            ReassignmentRatio = 0.01, Tolerance = 0, Seed = seed
        });
}
