using AiDotNet.Interfaces;
using AiDotNet.Clustering.SemiSupervised;
using AiDotNet.Clustering.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Clustering;

public class COPKMeansTests : ClusteringModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new COPKMeans<double>(new AiDotNet.Clustering.Options.COPKMeansOptions<double>
        {
            Seed = 42
        });

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateSingleClusterModel()
        => new COPKMeans<double>(new AiDotNet.Clustering.Options.COPKMeansOptions<double>
        {
            NumClusters = 1,
            Seed = 42
        });

    protected override string Reference => "active_semi_clustering COPKMeans(n_clusters=3) with 15 must-link and 15 cannot-link pairs";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(
        ClusteringReferenceCase reference, int seed)
        => new COPKMeans<double>(new COPKMeansOptions<double>
        {
            NumClusters = 3, MaxIterations = 300, Seed = seed,
            // active_semi_clustering runs a single k-means++ start; match it rather than keep the best of 10.
            NumInitializations = 1,
            MustLink = Pairs(reference, "mustLink"), CannotLink = Pairs(reference, "cannotLink")
        });

    private static List<(int, int)> Pairs(ClusteringReferenceCase reference, string key)
        => ((Newtonsoft.Json.Linq.JArray)reference.Json[key]!).Select(p => ((int)p[0]!, (int)p[1]!)).ToList();
}
