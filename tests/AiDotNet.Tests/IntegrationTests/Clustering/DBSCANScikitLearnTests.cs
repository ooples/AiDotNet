using System.IO;
using System.Threading.Tasks;
using AiDotNet.Clustering.Density;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.SpatialIndex;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;
using static AiDotNet.Tests.IntegrationTests.Clustering.ClassicalUnsupervisedReference;

namespace AiDotNet.Tests.IntegrationTests.Clustering;

/// <summary>DBSCAN against scikit-learn 1.10.0 for every metric and search, and the trees against brute force.</summary>
public class DBSCANScikitLearnTests
{
    public static IEnumerable<object[]> Cases => Names("dbscan");

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task EverySearch_MatchesScikitLearn_Double(string name)
    {
        await Task.Yield();
        AssertMatches<double>(name);
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task EverySearch_MatchesScikitLearn_Float(string name)
    {
        await Task.Yield();
        AssertMatches<float>(name);
    }

    private static void AssertMatches<T>(string name)
    {
        var reference = Case("dbscan", name);
        var data = Matrix<T>(reference, "data");
        foreach (var algorithm in SearchesFor(Text(reference, "metric")))
        {
            foreach (int jobs in new[] { 1, 3, -1 })
            {
                var model = new DBSCAN<T>(new DBSCANOptions<T>
                {
                    Epsilon = Number(reference, "eps"),
                    MinPoints = Integer(reference, "minSamples"),
                    Algorithm = algorithm,
                    LeafSize = 7,
                    NumJobs = jobs,
                    DistanceMetric = Metric<T>(reference),
                });
                if (Has(reference, "weights")) model.Train(data, new Vector<T>(data.Rows), Vector<T>(reference, "weights"));
                else model.Train(data, new Vector<T>(data.Rows));

                Assert.Equal(Integers(reference, "labels"), Labels(model.Labels));
                Assert.Equal(Integers(reference, "core"), model.GetCoreSampleIndices());
                Assert.Equal(Integers(reference, "labels").Count(label => label == -1), model.GetNoiseCount());
            }
        }
    }

    private static NeighborAlgorithm[] SearchesFor(string metric) => metric switch
    {
        "cosine" => new[] { NeighborAlgorithm.Auto, NeighborAlgorithm.BruteForce },
        "mahalanobis" => new[] { NeighborAlgorithm.Auto, NeighborAlgorithm.BruteForce, NeighborAlgorithm.BallTree },
        _ => new[]
        {
            NeighborAlgorithm.Auto, NeighborAlgorithm.BruteForce, NeighborAlgorithm.BallTree, NeighborAlgorithm.KDTree,
        },
    };

    private static IDistanceMetric<T> Metric<T>(JToken reference) => Text(reference, "metric") switch
    {
        "euclidean" => new EuclideanDistance<T>(),
        "manhattan" => new ManhattanDistance<T>(),
        "chebyshev" => new ChebyshevDistance<T>(),
        "minkowski3" => new MinkowskiDistance<T>(3),
        "cosine" => new CosineDistance<T>(),
        "mahalanobis" => new MahalanobisDistance<T>(Matrix<T>(reference, "inverseCovariance")),
        var other => throw new InvalidOperationException($"No metric for {other}."),
    };

    [Fact(Timeout = 120000)]
    public async Task Defaults_AreScikitLearns()
    {
        await Task.Yield();
        var options = new DBSCANOptions<double>();
        Assert.Equal(0.5, options.Epsilon);
        Assert.Equal(5, options.MinPoints);
        Assert.Equal(NeighborAlgorithm.Auto, options.Algorithm);
        Assert.Equal(30, options.LeafSize);
        Assert.Equal(1, options.NumJobs);

        var reference = Case("dbscan", "default-options");
        var model = Fit(Matrix<double>(reference, "data"), options);
        Assert.Equal(Integers(reference, "labels"), Labels(model.Labels));
    }

    [Theory(Timeout = 120000)]
    [InlineData(NeighborAlgorithm.KDTree, "cosine")]
    [InlineData(NeighborAlgorithm.BallTree, "cosine")]
    [InlineData(NeighborAlgorithm.KDTree, "mahalanobis")]
    public async Task ATreeThatCannotSearchTheMetric_Throws(NeighborAlgorithm algorithm, string name)
    {
        await Task.Yield();
        var reference = Case("dbscan", name);
        var options = new DBSCANOptions<double> { Algorithm = algorithm, DistanceMetric = Metric<double>(reference) };
        Assert.ThrowsAny<ArgumentException>(() => Fit(Matrix<double>(reference, "data"), options));
    }

    [Theory(Timeout = 120000)]
    [InlineData("euclidean")]
    [InlineData("manhattan")]
    [InlineData("chebyshev")]
    [InlineData("minkowski3")]
    public async Task PublicTrees_AgreeWithBruteForce(string name)
    {
        await Task.Yield();
        var reference = Case("dbscan", name);
        var data = Matrix<double>(reference, "data");
        var metric = Metric<double>(reference);
        double radius = Number(reference, "eps");
        var kdTree = new KDTree<double>(metric, 4);
        var ballTree = new BallTree<double>(metric, 4);
        kdTree.Build(data);
        ballTree.Build(data);
        for (int i = 0; i < data.Rows; i++)
        {
            var query = data.GetRow(i);
            var distances = Enumerable.Range(0, data.Rows).Select(j => metric.Compute(query, data.GetRow(j))).ToArray();

            // Points on the boundary may round either way between the two ways of computing a distance.
            var within = Enumerable.Range(0, data.Rows).Where(j => distances[j] <= radius * (1 - 1e-9)).ToArray();
            var around = Enumerable.Range(0, data.Rows).Where(j => distances[j] <= radius * (1 + 1e-9)).ToArray();
            var nearest = distances.OrderBy(distance => distance).Take(6).ToArray();
            foreach (var found in new[]
            {
                kdTree.QueryRadius(query, radius).Select(pair => pair.Index).ToArray(),
                ballTree.QueryRadius(query, radius).Select(pair => pair.Index).ToArray(),
                kdTree.QueryRadiusIndices(query, radius * radius),
            })
            {
                Assert.Subset(new HashSet<int>(found), new HashSet<int>(within));
                Assert.Subset(new HashSet<int>(around), new HashSet<int>(found));
            }

            foreach (var found in new[] { kdTree.QueryKNearest(query, 6), ballTree.QueryKNearest(query, 6) })
            {
                Assert.Equal(6, found.Length);
                for (int k = 0; k < 6; k++) Assert.Equal(nearest[k], found[k].Distance, 9);
            }
        }
    }

    [Fact(Timeout = 120000)]
    public async Task PublicTrees_RejectMetricsTheyCannotSearchBy()
    {
        await Task.Yield();
        foreach (string name in new[] { "cosine", "mahalanobis" })
        {
            var reference = Case("dbscan", name);
            Assert.Throws<ArgumentException>(() => new KDTree<double>(Metric<double>(reference), 4).Build(Matrix<double>(reference, "data")));
        }

        var cosine = Case("dbscan", "cosine");
        Assert.Throws<ArgumentException>(() => new BallTree<double>(Metric<double>(cosine), 4).Build(Matrix<double>(cosine, "data")));

        // A ball tree can search by the Mahalanobis distance.
        var mahalanobis = Case("dbscan", "mahalanobis");
        var data = Matrix<double>(mahalanobis, "data");
        var metric = Metric<double>(mahalanobis);
        var tree = new BallTree<double>(metric, 4);
        tree.Build(data);
        for (int i = 0; i < data.Rows; i++)
        {
            var nearest = Enumerable.Range(0, data.Rows).Select(j => metric.Compute(data.GetRow(i), data.GetRow(j))).OrderBy(d => d).Take(6).ToArray();
            var found = tree.QueryKNearest(data.GetRow(i), 6);
            for (int k = 0; k < 6; k++) Assert.Equal(nearest[k], found[k].Distance, 9);
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData("euclidean")]
    [InlineData("minkowski3")]
    [InlineData("mahalanobis")]
    [InlineData("cosine")]
    public async Task SavedLoadedAndCloned_PredictTheSame(string name)
    {
        await Task.Yield();
        var reference = Case("dbscan", name);
        var data = Matrix<double>(reference, "data");
        var model = Fit(data, new DBSCANOptions<double>
        {
            Epsilon = Number(reference, "eps"), DistanceMetric = Metric<double>(reference),
        });
        var shifted = new Matrix<double>(data.Rows, data.Columns);
        for (int i = 0; i < data.Rows; i++)
        {
            for (int j = 0; j < data.Columns; j++) shifted[i, j] = data[i, j] + 0.03 * (1 + i % 5);
        }

        var loaded = new DBSCAN<double>();
        loaded.Deserialize(model.Serialize());
        // A border row that two clusters reach belongs to the first one. A file without the training rows cannot recognise that row.
        Assert.Equal(Labels(model.Predict(shifted)), Labels(loaded.Predict(shifted)));
        ((DBSCANOptions<double>)model.GetOptions()).SaveTrainingRows = true;
        var withRows = new DBSCAN<double>();
        withRows.Deserialize(model.Serialize());
        foreach (var copy in new[] { withRows, model.DeepCopy(), model.Clone() })
        {
            Assert.Equal(Labels(model.Predict(shifted)), Labels(copy.Predict(shifted)));
            Assert.Equal(Labels(model.Predict(data)), Labels(copy.Predict(data)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task BuiltSavedAndLoaded_PredictsTheSame()
    {
        await Task.Yield();
        var reference = Case("dbscan", "euclidean");
        var data = Matrix<double>(reference, "data");
        var built = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new DBSCAN<double>(new DBSCANOptions<double> { Epsilon = Number(reference, "eps") }))
            .Build(data);
        Assert.Equal(Integers(reference, "labels"), Labels(built.GetClusterLabels()));

        string path = Path.GetTempFileName();
        try
        {
            built.SaveModel(path);
            var loaded = AiModelResult<double, Matrix<double>, Vector<double>>.LoadModel(path, _ => new DBSCAN<double>());
            Assert.Equal(Labels(built.Predict(data)), Labels(loaded.Predict(data)));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task HardInputs_AreClusteredOrRejected()
    {
        await Task.Yield();
        var duplicates = Fit(new Matrix<double>(8, 2), new DBSCANOptions<double>());
        Assert.All(Labels(duplicates.Labels), label => Assert.Equal(0, label));

        var broken = new Matrix<double>(new double[,] { { 0, 1 }, { double.NaN, 1 } });
        Assert.Throws<ArgumentException>(() => Fit(broken, new DBSCANOptions<double>()));
        Assert.Throws<ArgumentException>(() => Fit(new Matrix<double>(3, 0), new DBSCANOptions<double>()));
        Assert.Throws<ArgumentException>(() => duplicates.Predict(broken));
        Assert.Throws<ArgumentException>(() => duplicates.Predict(new Matrix<double>(2, 3)));
        Assert.Throws<ArgumentException>(() => Fit(new Matrix<double>(3, 1), new DBSCANOptions<double> { Epsilon = 0 }));
        Assert.Throws<ArgumentException>(() => Fit(new Matrix<double>(3, 1), new DBSCANOptions<double> { MinPoints = 0 }));

        var noise = Fit(new Matrix<double>(new double[,] { { 0 }, { 10 }, { 20 } }), new DBSCANOptions<double>());
        Assert.Equal(3, noise.GetNoiseCount());
        Assert.Throws<InvalidOperationException>(() => noise.Transform(new Matrix<double>(1, 1)));

        var weighted = new DBSCAN<double>(new DBSCANOptions<double> { AutoEpsilon = true });
        Assert.Throws<InvalidOperationException>(
            () => weighted.Train(new Matrix<double>(8, 2), new Vector<double>(8), new Vector<double>(new double[] { 1, 1, 1, 1, 1, 1, 1, 1 })));
    }

    private static DBSCAN<double> Fit(Matrix<double> data, DBSCANOptions<double> options)
    {
        var model = new DBSCAN<double>(options);
        model.Train(data, new Vector<double>(data.Rows));
        return model;
    }
}
