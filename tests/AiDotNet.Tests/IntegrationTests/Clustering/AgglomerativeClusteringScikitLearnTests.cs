using System.Threading.Tasks;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Hierarchical;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;
using static AiDotNet.Tests.IntegrationTests.Clustering.ClassicalUnsupervisedReference;

namespace AiDotNet.Tests.IntegrationTests.Clustering;

/// <summary>AgglomerativeClustering against scikit-learn 1.10.0, and SciPy for the linkages scikit-learn lacks.</summary>
public class AgglomerativeClusteringScikitLearnTests
{
    public static IEnumerable<object[]> Cases => Names("agglomerative");

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task TreeAndLabels_MatchTheReference_Double(string name)
    {
        await Task.Yield();
        AssertMatches<double>(name, 1e-10);
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task TreeAndLabels_MatchTheReference_Float(string name)
    {
        await Task.Yield();
        AssertMatches<float>(name, 1e-5);
    }

    [Fact]
    public void Defaults_AreThoseOfScikitLearn()
    {
        var options = new HierarchicalOptions<double>();
        Assert.Equal(2, options.NumClusters);
        Assert.Equal(LinkageMethod.Ward, options.Linkage);
        Assert.Null(options.DistanceThreshold);
        Assert.Null(options.Connectivity);
        Assert.Null(options.ConnectivityPairs);
        Assert.Null(options.ConnectivityNeighbors);
        Assert.True(options.BuildFullTree);
        Assert.Equal(Integers(Case("agglomerative", "defaults"), "labels"), Labels(Fit<double>("defaults", keepRows: false)));
    }

    [Theory(Timeout = 120000)]
    [InlineData("ward-graph")]
    [InlineData("complete-graph")]
    [InlineData("average-graph")]
    [InlineData("single-graph")]
    [InlineData("ward-graph-in-parts")]
    [InlineData("average-graph-manhattan")]
    public async Task StoppingEarly_GivesTheClustersOfScikitLearn_AndNoFewer(string name)
    {
        await Task.Yield();
        var reference = Case("agglomerative", name);
        foreach (var stopped in ((JObject)Field(reference, "stopped")).Properties())
        {
            int clusters = int.Parse(stopped.Name);
            var expected = stopped.Value.Select(label => label.Value<int>()).ToArray();
            var model = Fit<double>(name, keepRows: false, options =>
            {
                options.NumClusters = clusters;
                options.BuildFullTree = false;
            });

            Assert.Equal(expected.Length - clusters, model.Dendrogram?.Count);
            Assert.Equal(expected, Labels(model));
            Assert.Equal(expected, model.GetLabelsForNClusters(clusters).ToArray().Select(label => (int)label).ToArray());
            Assert.Equal(20, model.GetLabelsForNClusters(20).ToArray().Distinct().Count());
            Assert.Contains("BuildFullTree", Assert.Throws<InvalidOperationException>(
                () => model.GetLabelsForNClusters(clusters - 1)).Message);
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData("ward")]
    [InlineData("complete")]
    [InlineData("average")]
    [InlineData("single")]
    public async Task PairsAndNearestNeighbors_GiveTheTreeOfTheSameGraph(string linkage)
    {
        await Task.Yield();
        // The graphs of the reference link each row to its 5 or 2 nearest rows; the second one has separate parts.
        foreach (var (suffix, neighbors) in new[] { ("-graph", 5), ("-graph-in-parts", 2) })
        {
            var expected = Fit<double>(linkage + suffix, keepRows: false);
            var graph = Matrix<double>(Case("agglomerative", linkage + suffix), "connectivity");
            var pairs = Enumerable.Range(0, graph.Rows)
                .SelectMany(i => Enumerable.Range(0, graph.Columns).Where(j => graph[i, j] != 0).Select(j => (j, i))).ToList();

            AssertSame(expected, FitWith(options => options.ConnectivityPairs = pairs));
            AssertSame(expected, FitWith(options => options.ConnectivityNeighbors = neighbors));
        }

        void AssertSame(AgglomerativeClustering<double> expected, AgglomerativeClustering<double> actual)
        {
            Assert.Equal(expected.Dendrogram, actual.Dendrogram);
            Assert.Equal(expected.ConnectedComponents, actual.ConnectedComponents);
        }

        AgglomerativeClustering<double> FitWith(Action<HierarchicalOptions<double>> constrain)
        {
            var reference = Case("agglomerative", linkage + "-graph");
            var options = new HierarchicalOptions<double>
            {
                NumClusters = 4, Linkage = (LinkageMethod)Enum.Parse(typeof(LinkageMethod), linkage, ignoreCase: true)
            };
            constrain(options);
            var model = new AgglomerativeClustering<double>(options);
            model.Train(Matrix<double>(reference, "data"));
            return model;
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData("ward")]
    [InlineData("average-manhattan")]
    [InlineData("single-graph")]
    public async Task SavedLoadedAndCloned_IsTheSameModel(string name)
    {
        await Task.Yield();
        var model = Fit<double>(name, keepRows: true);
        var fresh = Matrix<double>(Case("agglomerative", name), "data").GetSubMatrix(0, 0, 9, 3);
        for (int i = 0; i < fresh.Rows; i++) fresh[i, 0] += 0.37;

        var loaded = new AgglomerativeClustering<double>();
        loaded.Deserialize(model.Serialize());
        var clone = Assert.IsType<AgglomerativeClustering<double>>(model.DeepCopy());

        foreach (var other in new[] { loaded, clone })
        {
            Assert.Equal(model.Dendrogram, other.Dendrogram);
            Assert.Equal(model.ConnectedComponents, other.ConnectedComponents);
            Assert.Equal(model.Labels?.ToArray(), other.Labels?.ToArray());
            Assert.Equal(model.Predict(fresh).ToArray(), other.Predict(fresh).ToArray());
            Assert.Equal(model.GetLabelsForNClusters(7).ToArray(), other.GetLabelsForNClusters(7).ToArray());
        }
    }

    [Fact(Timeout = 120000)]
    public async Task BuiltSavedAndLoaded_PredictsTheSame()
    {
        await Task.Yield();
        var data = Matrix<double>(Case("agglomerative", "ward"), "data");
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new AgglomerativeClustering<double>(new HierarchicalOptions<double> { NumClusters = 4 })).Build(data);
        var fresh = data.GetSubMatrix(0, 0, 9, 3);
        for (int i = 0; i < fresh.Rows; i++) fresh[i, 0] += 0.37;

        var loaded = new AiModelResult<double, Matrix<double>, Vector<double>>();
        loaded.Deserialize(result.Serialize());

        Assert.Equal(result.Predict(fresh).ToArray(), loaded.Predict(fresh).ToArray());
        Assert.Equal(Integers(Case("agglomerative", "ward"), "labels"),
            result.Predict(data).ToArray().Select(label => (int)label).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task InvalidSettingsAndData_AreRejected()
    {
        await Task.Yield();
        var data = Matrix<double>(Case("agglomerative", "ward"), "data");
        void Rejects(HierarchicalOptions<double> options, Matrix<double> x)
            => Assert.Throws<ArgumentException>(() => new AgglomerativeClustering<double>(options).Train(x));

        Rejects(new() { NumClusters = 0 }, data);
        Rejects(new() { NumClusters = data.Rows + 1 }, data);
        Rejects(new() { DistanceThreshold = -1 }, data);
        Rejects(new() { DistanceThreshold = double.NaN }, data);
        Rejects(new() { DistanceThreshold = 1, BuildFullTree = false }, data);
        Rejects(new() { Connectivity = new Matrix<double>(3, 3) }, data);
        Rejects(new() { Connectivity = new Matrix<double>(data.Rows, data.Rows), Linkage = LinkageMethod.Median }, data);
        Rejects(new() { ConnectivityNeighbors = 0 }, data);
        Rejects(new() { ConnectivityNeighbors = data.Rows }, data);
        Rejects(new() { ConnectivityNeighbors = 3, Linkage = LinkageMethod.Weighted }, data);
        Rejects(new() { ConnectivityNeighbors = 3, ConnectivityPairs = new[] { (0, 1) } }, data);
        Rejects(new() { ConnectivityPairs = new[] { (0, data.Rows) } }, data);
        Rejects(new() { ConnectivityPairs = new[] { (-1, 0) } }, data);
        foreach (var linkage in new[] { LinkageMethod.Ward, LinkageMethod.Centroid, LinkageMethod.Median })
        {
            Rejects(new() { Linkage = linkage, DistanceMetric = new ManhattanDistance<double>() }, data);
        }

        Rejects(new(), new Matrix<double>(0, 3));
        var withNaN = data.Clone();
        withNaN[4, 1] = double.NaN;
        Rejects(new(), withNaN);
        Rejects(new() { Linkage = LinkageMethod.Average, DistanceMetric = new ManhattanDistance<double>() }, withNaN);
    }

    [Fact]
    public void OneRow_IsOneCluster()
    {
        var model = new AgglomerativeClustering<double>(new HierarchicalOptions<double> { NumClusters = 1 });
        model.Train(new Matrix<double>(new[,] { { 1.0, 2.0 } }));
        Assert.Equal(new[] { 0 }, Labels(model));
        Assert.Equal(new[] { 0.0 }, model.GetLabelsForNClusters(1).ToArray());
    }

    private static void AssertMatches<T>(string name, double tolerance)
    {
        var reference = Case("agglomerative", name);
        var ops = MathHelper.GetNumericOperations<T>();
        var model = Fit<T>(name, keepRows: false);

        Assert.Equal(Integer(reference, "clusters"), model.NumClusters);
        Assert.Equal(Has(reference, "components") ? Integer(reference, "components") : null, model.ConnectedComponents);
        Assert.NotNull(model.Dendrogram);
        var tree = model.Dendrogram ?? new();
        var children = Field(reference, "children").Select(pair => pair.Select(node => node.Value<int>()).ToArray()).ToArray();
        var distances = Numbers(reference, "distances");
        Assert.Equal(distances.Length, tree.Count);
        double scale = Math.Max(1, distances.Max());
        for (int i = 0; i < tree.Count; i++)
        {
            double height = ops.ToDouble(tree[i].Distance);
            Assert.True(Math.Abs(distances[i] - height) <= tolerance * scale, $"Merge {i}: {distances[i]:R}, got {height:R}.");
        }

        // With a graph and single linkage, the reference picks between equal edges in an order its sort leaves open.
        if (!name.StartsWith("single-graph", StringComparison.Ordinal))
        {
            Assert.Equal(children, tree.Select(merge => new[] { merge.Cluster1, merge.Cluster2 }).ToArray());
            Assert.Equal(Integers(reference, "labels"), Labels(model));
        }

        foreach (var cut in ((JObject)Field(reference, "cuts")).Properties())
        {
            var expected = cut.Value.Select(label => label.Value<int>()).ToArray();
            var actual = model.GetLabelsForNClusters(int.Parse(cut.Name)).ToArray().Select(ops.ToInt32).ToArray();
            Assert.Equal(expected.Distinct().Count(), actual.Distinct().Count());
            Assert.Equal(expected.Distinct().Count(), expected.Zip(actual, (a, b) => (a, b)).Distinct().Count());
        }
    }

    private static AgglomerativeClustering<T> Fit<T>(
        string name, bool keepRows, Action<HierarchicalOptions<T>>? change = null)
    {
        var reference = Case("agglomerative", name);
        var options = new HierarchicalOptions<T>
        {
            NumClusters = Integer(reference, "clusters"),
            Linkage = (LinkageMethod)Enum.Parse(typeof(LinkageMethod), Text(reference, "linkage"), ignoreCase: true),
            DistanceMetric = Metric<T>(Text(reference, "metric")),
            DistanceThreshold = Has(reference, "threshold") ? Number(reference, "threshold") : null,
            Connectivity = Has(reference, "connectivity") ? Matrix<T>(reference, "connectivity") : null,
            SaveTrainingRows = keepRows
        };
        change?.Invoke(options);
        var model = new AgglomerativeClustering<T>(options);
        model.Train(Matrix<T>(reference, "data"));
        return model;
    }

    private static IDistanceMetric<T> Metric<T>(string name) => name switch
    {
        "euclidean" => new EuclideanDistance<T>(),
        "manhattan" or "cityblock" => new ManhattanDistance<T>(),
        "chebyshev" => new ChebyshevDistance<T>(),
        "cosine" => new CosineDistance<T>(),
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, "Unknown metric.")
    };

    private static int[] Integers(JToken entry, string field) => Field(entry, field).Select(value => value.Value<int>()).ToArray();

    private static int[] Labels<T>(AgglomerativeClustering<T> model)
        => (model.Labels ?? throw new InvalidOperationException("No labels.")).ToArray()
            .Select(MathHelper.GetNumericOperations<T>().ToInt32).ToArray();
}
