using AiDotNet.Interfaces;
using AiDotNet.Clustering.Streaming;
using AiDotNet.Clustering.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Clustering;

public class OnlineKMeansTests : ClusteringModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new OnlineKMeans<double>(new AiDotNet.Clustering.Options.OnlineKMeansOptions<double>
        {
            NumClusters = NumClusters,
            LearningRate = 0.2,
            DecayLearningRate = false,
            MaxIterations = 10, // Multiple passes for convergence
            Seed = 42
        });

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateSingleClusterModel()
        => new OnlineKMeans<double>(new AiDotNet.Clustering.Options.OnlineKMeansOptions<double>
        {
            NumClusters = 1,
            LearningRate = 0.2,
            DecayLearningRate = false,
            MaxIterations = 10,
            Seed = 42
        });

    protected override string Reference => "river.cluster.KMeans(n_clusters=3, halflife=0.05)  # k-means++ start, 20 passes in row order";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(
        ClusteringReferenceCase reference, int seed)
        => new OnlineKMeans<double>(new OnlineKMeansOptions<double>
        {
            NumClusters = 3, LearningRate = 0.05, DecayLearningRate = false, MaxIterations = 20, Seed = seed
        });
}
