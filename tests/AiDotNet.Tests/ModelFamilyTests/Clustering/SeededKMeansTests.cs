using AiDotNet.Interfaces;
using AiDotNet.Clustering.SemiSupervised;
using AiDotNet.Clustering.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Clustering;

public class SeededKMeansTests : ClusteringModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new SeededKMeans<double>(new AiDotNet.Clustering.Options.SeededKMeansOptions<double>
        {
            NumClusters = NumClusters,
            Seed = 42
        });

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateSingleClusterModel()
        => new SeededKMeans<double>(new AiDotNet.Clustering.Options.SeededKMeansOptions<double>
        {
            NumClusters = 1,
            Seed = 42
        });

    protected override string Reference =>
        "active_semi_clustering SeededKMeans(n_clusters=3) with the first 10 rows of each variety" +
        " seeded";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(
        ClusteringReferenceCase reference, int seed)
        => new SeededKMeans<double>(new SeededKMeansOptions<double>
        {
            NumClusters = 3, MaxIterations = 300, ConstrainSeeds = false,
            Seeds = ((Newtonsoft.Json.Linq.JArray)reference.Json["seeds"]!).ToDictionary(p => (int)p[0]!, p => (int)p[1]!)
        });
}
