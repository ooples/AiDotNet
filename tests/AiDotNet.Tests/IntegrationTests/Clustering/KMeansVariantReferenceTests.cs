using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Clustering.AutoK;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.SemiSupervised;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;
using static AiDotNet.Tests.IntegrationTests.Clustering.ClassicalUnsupervisedReference;

namespace AiDotNet.Tests.IntegrationTests.Clustering;

/// <summary>
/// G-means against a direct implementation of its paper on scikit-learn's k-means, seeded k-means against scikit-learn's
/// k-means from the means of the seeds, and the constraints of COP-k-means.
/// </summary>
public class KMeansVariantReferenceTests
{
    public static IEnumerable<object[]> GMeansCases => ClassicalUnsupervisedReference.Names("gMeans");

    public static IEnumerable<object[]> SeededCases => ClassicalUnsupervisedReference.Names("seeded");

    [Theory(Timeout = 120000)]
    [MemberData(nameof(GMeansCases))]
    public async Task GMeans_MatchesThePaper(string name)
    {
        await Task.Yield();
        AssertGMeans<double>(name, 1e-9);
        AssertGMeans<float>(name, 1e-4);
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(SeededCases))]
    public async Task SeededKMeans_MatchesScikitLearn(string name)
    {
        await Task.Yield();
        AssertSeeded<double>(name, 1e-9);
        AssertSeeded<float>(name, 1e-4);
    }

    [Fact]
    public void AndersonDarling_CriticalValues_AreThoseOfTheTableAndThePaper()
    {
        Assert.Equal(0.576, GMeans<double>.CriticalValue(0.15), 12);
        Assert.Equal(0.787, GMeans<double>.CriticalValue(0.05), 12);
        Assert.Equal(1.092, GMeans<double>.CriticalValue(0.01), 12);
        Assert.Equal(1.8692, GMeans<double>.CriticalValue(0.0001), 12);
        // Simulated with 3 million samples of 100 normal values: 1.192 and 1.486.
        Assert.InRange(GMeans<double>.CriticalValue(0.005), 1.17, 1.22);
        Assert.InRange(GMeans<double>.CriticalValue(0.001), 1.46, 1.50);
        Assert.True(GMeans<double>.CriticalValue(1e-6) > 1.8692);
        Assert.True(double.IsPositiveInfinity(GMeans<double>.AndersonDarling(Enumerable.Range(0, 3000).Select(i => i == 0 ? 1e6 : i % 7).ToArray()))
            || GMeans<double>.AndersonDarling(Enumerable.Range(0, 3000).Select(i => i == 0 ? 1e6 : i % 7).ToArray()) > 100);
    }

    [Fact(Timeout = 120000)]
    public async Task CopKMeans_SeparatesTheWholeGroupsOfACannotLink()
    {
        await Task.Yield();
        // Two groups of three linked rows each, all in one place, and one cannot-link between their first rows. Every pair of
        // the two groups follows from it, also the ones with neither of the two rows.
        var data = new Matrix<double>(40, 2);
        var random = new Random(3);
        for (int i = 0; i < 40; i++) (data[i, 0], data[i, 1]) = (random.NextDouble() + (i < 20 ? 0 : 6), random.NextDouble());
        var options = new COPKMeansOptions<double>
        {
            NumClusters = 3, Seed = 4,
            MustLink = new() { (30, 2), (30, 5), (31, 3), (31, 7) },
            CannotLink = new() { (30, 31) }
        };
        for (int seed = 0; seed < 20; seed++)
        {
            options.Seed = seed;
            var model = new COPKMeans<double>(options);
            model.Train(data);
            var labels = Labels(model.Labels);
            Assert.True(model.ConstraintsSatisfied);
            Assert.Single(new[] { labels[30], labels[2], labels[5] }.Distinct());
            Assert.Single(new[] { labels[31], labels[3], labels[7] }.Distinct());
            Assert.NotEqual(labels[30], labels[31]);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task CopKMeans_CountsEveryPairThatCannotBeSatisfied()
    {
        await Task.Yield();
        // Three rows that must all be apart do not fit in two clusters.
        var data = new Matrix<double>(new[,] { { 0.0 }, { 1 }, { 2 }, { 9 } });
        var model = new COPKMeans<double>(new COPKMeansOptions<double>
        {
            NumClusters = 2, Seed = 1, CannotLink = new() { (0, 1), (1, 2), (0, 2) }
        });
        model.Train(data);
        Assert.False(model.ConstraintsSatisfied);
        Assert.Equal(1, model.ConstraintViolations);
    }

    [Fact(Timeout = 120000)]
    public async Task SameSeed_RepeatsTheFit()
    {
        await Task.Yield();
        var data = Matrix<double>(Case("gMeans", "five-groups"), "data");
        void Repeats(Func<int?, ClusteringBase<double>> create)
        {
            var first = create(null);
            first.Train(data, new Vector<double>(data.Rows));
            var second = create(first.UsedSeed);
            second.Train(data, new Vector<double>(data.Rows));
            Assert.Equal(Labels(first.Labels), Labels(second.Labels));
        }

        Repeats(seed => new GMeans<double>(new GMeansOptions<double> { Seed = seed, MinClusters = 3 }));
        Repeats(seed => new XMeans<double>(new XMeansOptions<double> { Seed = seed }));
        Repeats(seed => new COPKMeans<double>(new COPKMeansOptions<double> { Seed = seed, NumClusters = 7, NumInitializations = 1 }));
        Repeats(seed => new SeededKMeans<double>(new SeededKMeansOptions<double> { Seed = seed, NumClusters = 7 }));
    }

    [Fact(Timeout = 120000)]
    public async Task SavedLoadedAndCloned_PredictTheSame()
    {
        await Task.Yield();
        var data = Matrix<double>(Case("gMeans", "five-groups"), "data");
        void Keeps(ClusteringBase<double> model, ClusteringBase<double> loaded)
        {
            model.Train(data, new Vector<double>(data.Rows));
            loaded.Deserialize(model.Serialize());
            Assert.Equal(model.Predict(data).ToArray(), loaded.Predict(data).ToArray());
            Assert.Equal(model.Predict(data).ToArray(), model.DeepCopy().Predict(data).ToArray());
        }

        Keeps(new GMeans<double>(), new GMeans<double>());
        Keeps(new XMeans<double>(), new XMeans<double>());
        Keeps(new COPKMeans<double>(new COPKMeansOptions<double> { MustLink = new() { (0, 99) } }), new COPKMeans<double>());
        Keeps(new SeededKMeans<double>(new SeededKMeansOptions<double> { Seeds = new() { [0] = 0, [70] = 1 } }), new SeededKMeans<double>());
    }

    [Fact(Timeout = 120000)]
    public async Task BuiltSavedAndLoaded_PredictsTheSame()
    {
        await Task.Yield();
        var reference = Case("gMeans", "five-groups");
        var data = Matrix<double>(reference, "data");
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>().ConfigureModel(new GMeans<double>()).Build(data);
        var loaded = new AiModelResult<double, Matrix<double>, Vector<double>>();
        loaded.Deserialize(result.Serialize());
        Assert.Equal(Integers(reference, "labels"), Labels(result.Predict(data)));
        Assert.Equal(result.Predict(data).ToArray(), loaded.Predict(data).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task InvalidSettingsAndData_AreRejected()
    {
        await Task.Yield();
        var data = Matrix<double>(Case("seeded", "seeds"), "data");
        var withNaN = data.Clone();
        withNaN[3, 1] = double.NaN;
        void Rejects(ClusteringBase<double> model, Matrix<double>? x = null)
            => Assert.ThrowsAny<ArgumentException>(() => model.Train(x ?? data, new Vector<double>((x ?? data).Rows)));

        Rejects(new GMeans<double>(new() { MinClusters = 0 }));
        Rejects(new GMeans<double>(new() { MinClusters = 5, MaxClusters = 4 }));
        Rejects(new GMeans<double>(new() { SignificanceLevel = 0 }));
        Rejects(new GMeans<double>(new() { DistanceMetric = new ManhattanDistance<double>() })); // it would have no effect
        Rejects(new GMeans<double>(), withNaN);
        Rejects(new XMeans<double>(new() { MinClusters = 0 }));
        Rejects(new XMeans<double>(new() { MinClusters = 5, MaxClusters = 4 }));
        Rejects(new XMeans<double>(new() { DistanceMetric = new ManhattanDistance<double>() }));
        Rejects(new XMeans<double>(), withNaN);
        Rejects(new COPKMeans<double>(new() { NumClusters = 0 }));
        Rejects(new COPKMeans<double>(new() { MustLink = new() { (0, data.Rows) } }));
        Rejects(new COPKMeans<double>(new() { CannotLink = new() { (4, 4) } }));
        Rejects(new COPKMeans<double>(), withNaN);
        Rejects(new SeededKMeans<double>(new() { Seeds = new() { [data.Rows] = 0 } }));
        Rejects(new SeededKMeans<double>(new() { Seeds = new() { [0] = -1 } }));
        Rejects(new SeededKMeans<double>(new() { NumClusters = 2, Seeds = new() { [0] = 2 } }));
        Rejects(new SeededKMeans<double>(), withNaN);
    }

    private static void AssertGMeans<T>(string name, double tolerance)
    {
        var reference = Case("gMeans", name);
        var data = Matrix<T>(reference, "data");
        var model = new GMeans<T>(new GMeansOptions<T>
        {
            SignificanceLevel = Number(reference, "level"), MaxClusters = Integer(reference, "most"), MaxIterations = 300, Tolerance = 1e-6
        });
        model.Train(data, new Vector<T>(data.Rows));
        Assert.Equal(Integers(reference, "labels"), Labels(model.Labels));
        Assert.Equal(Integers(reference, "labels"), Labels(model.Predict(data)));
        AssertCenters(reference, model, tolerance);
    }

    private static void AssertSeeded<T>(string name, double tolerance)
    {
        var reference = Case("seeded", name);
        var data = Matrix<T>(reference, "data");
        bool constrain = Field(reference, "constrain").Value<bool>();
        var model = new SeededKMeans<T>(new SeededKMeansOptions<T>
        {
            Seeds = ((JArray)Field(reference, "seeds")).ToDictionary(pair => pair.Values<int>().First(), pair => pair.Values<int>().Last()),
            ConstrainSeeds = constrain, MaxIterations = Integer(reference, "maxIterations"), Tolerance = Number(reference, "tolerance")
        });
        model.Train(data, new Vector<T>(data.Rows));
        Assert.Equal(Integers(reference, "labels"), Labels(model.Labels));
        if (!constrain) Assert.Equal(Integers(reference, "labels"), Labels(model.Predict(data)));
        AssertCenters(reference, model, tolerance);
    }

    private static void AssertCenters<T>(JToken reference, ClusteringBase<T> model, double tolerance)
    {
        var expected = Matrix<double>(reference, "centers");
        var actual = model.ClusterCenters ?? throw new InvalidOperationException("no centers");
        var ops = MathHelper.GetNumericOperations<T>();
        Assert.Equal(expected.Rows, actual.Rows);
        for (int i = 0; i < expected.Rows; i++)
        {
            for (int c = 0; c < expected.Columns; c++) Assert.InRange(ops.ToDouble(actual[i, c]) - expected[i, c], -tolerance, tolerance);
        }
    }
}
