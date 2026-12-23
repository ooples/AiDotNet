using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Clustering.Hierarchical;
using AiDotNet.Clustering.Options;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;
using static AiDotNet.Tests.IntegrationTests.Clustering.ClassicalUnsupervisedReference;

namespace AiDotNet.Tests.IntegrationTests.Clustering;

/// <summary>
/// Bisecting k-means against scikit-learn 1.10.0: exactly with given starting centers, and the scores of many random starts.
/// </summary>
public class BisectingKMeansScikitLearnTests
{
    public static IEnumerable<object[]> Cases => ClassicalUnsupervisedReference.Names("bisecting.cases");

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task EveryOption_MatchesScikitLearn_Double(string name)
    {
        await Task.Yield();
        AssertMatches<double>(name, 1e-9);
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task EveryOption_MatchesScikitLearn_Float(string name)
    {
        await Task.Yield();
        AssertMatches<float>(name, 1e-5);
    }

    /// <summary>Inertias of 200 seeds against those of 300 scikit-learn seeds, at the 0.1% level.</summary>
    [Theory(Timeout = 300000)]
    [InlineData(KMeansInitMethod.Random, "random")]
    [InlineData(KMeansInitMethod.KMeansPlusPlus, "plusPlus")]
    public async Task RandomStarts_HaveScikitLearnsInertiaDistribution(KMeansInitMethod init, string key)
    {
        await Task.Yield();
        var data = Matrix<double>(At("bisecting"), "data");
        var expected = Numbers(At("bisecting"), key);
        var actual = Enumerable.Range(0, 200).Select(seed =>
        {
            var model = new BisectingKMeans<double>(new BisectingKMeansOptions<double>
            {
                NumClusters = Integer(At("bisecting"), "clusters"), InitMethod = init, Seed = seed
            });
            model.Train(data, new Vector<double>(data.Rows));
            return model.Inertia;
        }).ToArray();

        // Rounded, because the same optimum differs in its last digits between the two libraries.
        double distance = expected.Concat(actual).Select(value => Math.Round(value, 6)).Distinct().Max(value =>
            Math.Abs(expected.Count(e => Math.Round(e, 6) <= value) / (double)expected.Length
                - actual.Count(a => Math.Round(a, 6) <= value) / (double)actual.Length));
        double critical = 1.95 * Math.Sqrt((expected.Length + actual.Length) / ((double)expected.Length * actual.Length));
        Assert.True(distance <= critical, $"Kolmogorov-Smirnov distance {distance:F4} exceeds {critical:F4}.");
    }

    [Fact]
    public void Defaults_AreThoseOfScikitLearn()
    {
        var options = new BisectingKMeansOptions<double>();
        Assert.Equal(8, options.NumClusters);
        Assert.Equal(KMeansInitMethod.Random, options.InitMethod);
        Assert.Equal(BisectionClusterSelection.HighestInertia, options.ClusterSelection);
        Assert.Equal(300, options.MaxIterations);
        Assert.Equal(1e-4, options.Tolerance);
        Assert.Null(options.NumInitializations);
    }

    [Fact(Timeout = 120000)]
    public async Task MoreInitializations_NeverGiveAWorseFirstSplit()
    {
        await Task.Yield();
        var data = Matrix<double>(At("bisecting"), "data");
        double Inertia(int starts, int seed)
        {
            var model = new BisectingKMeans<double>(
                new BisectingKMeansOptions<double> { NumClusters = 2, NumInitializations = starts, Seed = seed });
            model.Train(data);
            return model.Inertia;
        }

        for (int seed = 0; seed < 20; seed++) Assert.True(Inertia(10, seed) <= Inertia(1, seed) + 1e-9);
    }

    [Fact(Timeout = 120000)]
    public async Task Hierarchy_HasEveryNode_AndItsLeavesAreTheClusters()
    {
        await Task.Yield();
        var model = Create<double>("defaults", out var data);
        model.Train(data);
        var nodes = model.Hierarchy ?? throw new InvalidOperationException("No hierarchy.");

        Assert.Equal(15, nodes.Count);
        Assert.Equal(-1, nodes[0].ParentId);
        Assert.Equal(data.Rows, nodes[0].Size);
        foreach (var parent in nodes.Where(node => node.Label is null))
        {
            var children = nodes.Where(node => node.ParentId == parent.ClusterId).ToArray();
            Assert.Equal(2, children.Length);
            Assert.Equal(parent.Size, children.Sum(child => child.Size));
            Assert.True(children.Sum(child => child.Inertia) < parent.Inertia);
        }

        var labels = Labels(model.Labels);
        foreach (var leaf in nodes.Where(node => node.Label is not null)) Assert.Equal(leaf.Size, labels.Count(label => label == leaf.Label));
        Assert.Equal(Enumerable.Range(0, 8), nodes.Select(node => node.Label).OfType<int>().OrderBy(label => label));
    }

    [Fact(Timeout = 120000)]
    public async Task LargestDiameter_SplitsTheWidestCluster()
    {
        await Task.Yield();
        // Many rows with a high inertia on the left, two rows far apart on the right.
        var data = new Matrix<double>(42, 1);
        for (int i = 0; i < 40; i++) data[i, 0] = i % 2 == 0 ? -100 : -96;
        data[40, 0] = 100;
        data[41, 0] = 108;
        int[] Fit(BisectionClusterSelection selection)
        {
            var model = new BisectingKMeans<double>(new BisectingKMeansOptions<double>
            {
                NumClusters = 3, ClusterSelection = selection, NumInitializations = 10, Seed = 1
            });
            model.Train(data);
            return Labels(model.Labels);
        }

        var widest = Fit(BisectionClusterSelection.LargestDiameter);
        Assert.NotEqual(widest[40], widest[41]);
        var inertia = Fit(BisectionClusterSelection.HighestInertia);
        Assert.NotEqual(inertia[0], inertia[1]);
    }

    [Fact(Timeout = 120000)]
    public async Task Duplicates_GiveNoMoreClustersThanDifferentRows()
    {
        await Task.Yield();
        var data = new Matrix<double>(new[,] { { 1.0, 1 }, { 1, 1 }, { 1, 1 }, { 4, 4 }, { 4, 4 }, { 9, 9 } });
        var model = new BisectingKMeans<double>(new BisectingKMeansOptions<double> { NumClusters = 5, NumInitializations = 20 });
        model.Train(data);
        Assert.Equal(3, model.NumClusters);
        Assert.Equal(3, model.ClusterCenters?.Rows);
        Assert.Equal(0, model.Inertia);
    }

    [Fact(Timeout = 120000)]
    public async Task SavedLoadedAndCloned_PredictTheSame()
    {
        await Task.Yield();
        var model = Create<double>("defaults", out var data);
        model.Train(data);
        var other = Matrix<double>(Case("bisecting.cases", "defaults"), "other");
        var loaded = new BisectingKMeans<double>();
        loaded.Deserialize(model.Serialize());
        var clone = Assert.IsType<BisectingKMeans<double>>(model.DeepCopy());

        Assert.Equal(model.Predict(other).ToArray(), loaded.Predict(other).ToArray());
        Assert.Equal(model.Predict(other).ToArray(), clone.Predict(other).ToArray());
        Assert.Equal(model.UsedSeed, loaded.UsedSeed);
        Assert.Equal(15, loaded.Hierarchy?.Count);
    }

    [Fact(Timeout = 120000)]
    public async Task BuiltSavedAndLoaded_PredictsTheSame()
    {
        await Task.Yield();
        var reference = Case("bisecting.cases", "defaults");
        var data = Matrix<double>(reference, "data");
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new BisectingKMeans<double>(new BisectingKMeansOptions<double> { NumClusters = 5 })).Build(data);
        var loaded = new AiModelResult<double, Matrix<double>, Vector<double>>();
        loaded.Deserialize(result.Serialize());
        var other = Matrix<double>(reference, "other");
        Assert.Equal(result.Predict(other).ToArray(), loaded.Predict(other).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task InvalidSettingsAndData_AreRejected()
    {
        await Task.Yield();
        var data = Matrix<double>(At("bisecting"), "data");
        void Rejects(BisectingKMeansOptions<double> options, Matrix<double> x)
            => Assert.Throws<ArgumentException>(() => new BisectingKMeans<double>(options).Train(x));

        Rejects(new() { NumClusters = 0 }, data);
        Rejects(new() { NumClusters = data.Rows + 1 }, data);
        Rejects(new() { NumInitializations = 0 }, data);
        Rejects(new() { MinClusterSizeForBisection = 1 }, data);
        Rejects(new() { InitMethod = KMeansInitMethod.Custom }, data);
        Rejects(new(), new Matrix<double>(0, 2));
        var withNaN = data.Clone();
        withNaN[3, 1] = double.NaN;
        Rejects(new(), withNaN);
    }

    private static void AssertMatches<T>(string name, double tolerance)
    {
        var reference = Case("bisecting.cases", name);
        var model = Create<T>(name, out var data);
        if (Has(reference, "weights")) model.Train(data, new Vector<T>(data.Rows), Vector<T>(reference, "weights"));
        else model.Train(data);

        Assert.Equal(Integers(reference, "labels"), Labels(model.Labels));
        AssertClose(Matrix<double>(reference, "centers"), model.ClusterCenters, tolerance, "centers");
        double inertia = Number(reference, "inertia");
        double actual = MathHelper.GetNumericOperations<T>().ToDouble(
            model.Inertia ?? throw new InvalidOperationException("No inertia."));
        Assert.True(Math.Abs(inertia - actual) <= tolerance * Math.Max(1, inertia), $"inertia: scikit-learn {inertia:R}, got {actual:R}.");
        Assert.Equal(Integers(reference, "otherLabels"), Labels(model.Predict(Matrix<T>(reference, "other"))));
    }

    private static BisectingKMeans<T> Create<T>(string name, out Matrix<T> data)
    {
        var reference = Case("bisecting.cases", name);
        data = Matrix<T>(reference, "data");
        var options = new BisectingKMeansOptions<T> { BuildHierarchy = true };
        foreach (var option in ((JObject)Field(reference, "options")).Properties())
        {
            switch (option.Name)
            {
                case "n_clusters": options.NumClusters = option.Value.Value<int>(); break;
                case "max_iter": options.MaxIterations = option.Value.Value<int>(); break;
                case "tol": options.Tolerance = option.Value.Value<double>(); break;
                case "bisecting_strategy": options.ClusterSelection = BisectionClusterSelection.Largest; break;
                default: throw new ArgumentOutOfRangeException(nameof(name), option.Name, "Unknown option.");
            }
        }

        // The reference starts every bisection from the first and the last row of the cluster.
        return new BisectingKMeans<T>(options)
        {
            StartCenters = rows => AiDotNet.Tensors.LinearAlgebra.Matrix<T>.FromRows(new IEnumerable<T>[] { rows.GetRow(0), rows.GetRow(rows.Rows - 1) })
        };
    }
}
