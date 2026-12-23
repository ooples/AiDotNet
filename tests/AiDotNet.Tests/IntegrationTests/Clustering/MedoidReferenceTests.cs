using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Interfaces;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;
using static AiDotNet.Tests.IntegrationTests.Clustering.ClassicalUnsupervisedReference;

namespace AiDotNet.Tests.IntegrationTests.Clustering;

/// <summary>
/// k-medoids against the package by Schubert and Lenssen (kmedoids 0.5.5) from given starts, and CLARANS against a direct
/// implementation of its paper.
/// </summary>
public class MedoidReferenceTests
{
    public static IEnumerable<object[]> Cases => ClassicalUnsupervisedReference.Names("medoids.cases");

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task EveryAlgorithm_MatchesTheReference_Double(string name)
    {
        await Task.Yield();
        AssertMatches<double>(name, 1e-9);
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task EveryAlgorithm_MatchesTheReference_Float(string name)
    {
        await Task.Yield();
        AssertMatches<float>(name, 1e-3);
    }

    [Fact]
    public void Defaults_AreThoseOfTheReference()
    {
        var options = new KMedoidsOptions<double>();
        Assert.Equal(KMedoidsAlgorithm.FasterPAM, options.Algorithm);
        Assert.Equal(KMedoidsInit.Random, options.Init);
        Assert.Equal(1, options.NumInitializations);
        Assert.Equal(300, options.MaxIterations);
    }

    [Fact(Timeout = 120000)]
    public async Task PrecomputedDistances_GiveTheSameClusters()
    {
        await Task.Yield();
        var reference = Case("medoids.cases", "pam-manhattan");
        Matrix<double> data = Matrix<double>(reference, "data"), other = Matrix<double>(reference, "other");
        var options = Options<double>(reference);
        options.PrecomputedDistances = true;
        options.DistanceMetric = null;
        var model = new KMedoids<double>(options);
        model.Train(new ManhattanDistance<double>().ComputePairwise(data));
        Assert.Equal(Integers(reference, "medoids"), model.MedoidIndices);
        Assert.Equal(Integers(reference, "otherLabels"), Labels(model.Predict(new ManhattanDistance<double>().ComputePairwise(other, data))));
    }

    [Fact(Timeout = 120000)]
    public async Task PlusPlus_DrawsInProportionToTheSquaredDistance()
    {
        await Task.Yield();
        // Rows at 0, 1, 3 and 6. MaxIterations = 0 leaves the starting medoids.
        double[] positions = { 0, 1, 3, 6 };
        var data = new Matrix<double>(4, 1);
        for (int i = 0; i < 4; i++) data[i, 0] = positions[i];
        const int Draws = 8000;
        var counts = new int[4, 4];
        for (int seed = 0; seed < Draws; seed++)
        {
            var model = new KMedoids<double>(new KMedoidsOptions<double>
            {
                NumClusters = 2, Init = KMedoidsInit.KMedoidsPlusPlus, MaxIterations = 0, Seed = seed
            });
            model.Train(data);
            var medoids = model.MedoidIndices ?? throw new InvalidOperationException("no medoids");
            counts[medoids[0], medoids[1]]++;
        }

        double statistic = 0;
        for (int first = 0; first < 4; first++)
        {
            double total = positions.Sum(position => Math.Pow(position - positions[first], 2));
            for (int second = 0; second < 4; second++)
            {
                double expected = Draws / 4.0 * Math.Pow(positions[second] - positions[first], 2) / total;
                if (first == second) Assert.Equal(0, counts[first, second]);
                else statistic += Math.Pow(counts[first, second] - expected, 2) / expected;
            }
        }

        // Chi-square with 11 degrees of freedom: 31.26 is exceeded once in 1000 times.
        Assert.True(statistic < 31.26, $"Chi-square {statistic:F2}.");
    }

    [Fact(Timeout = 120000)]
    public async Task MoreStarts_KeepTheBestOne_AndTheSeedRepeatsIt()
    {
        await Task.Yield();
        var data = Matrix<double>(At("medoids"), "data");
        KMedoids<double> Fit(int starts, int? seed)
        {
            var model = new KMedoids<double>(new KMedoidsOptions<double>
            {
                NumClusters = 8, Algorithm = KMedoidsAlgorithm.Alternate, NumInitializations = starts, Seed = seed
            });
            model.Train(data);
            return model;
        }

        for (int seed = 0; seed < 10; seed++) Assert.True(Fit(10, seed).Inertia <= Fit(1, seed).Inertia);
        var first = Fit(3, null);
        Assert.Equal(first.MedoidIndices, Fit(3, first.UsedSeed).MedoidIndices);
    }

    [Fact(Timeout = 120000)]
    public async Task StoppedEarly_IsReported()
    {
        await Task.Yield();
        Assert.Contains("Increase MaxIterations", Assert.Single(Fit<double>(Case("medoids.cases", "pam-two-iterations")) is ITrainingNoticeSource stopped
            ? stopped.TrainingNotices : Array.Empty<string>()));
        Assert.Empty(((ITrainingNoticeSource)Fit<double>(Case("medoids.cases", "pam"))).TrainingNotices);
    }

    [Fact(Timeout = 120000)]
    public async Task Clarans_HasTheLossDistributionOfThePaper()
    {
        await Task.Yield();
        var data = Matrix<double>(At("medoids"), "data");
        var expected = Numbers(At("medoids"), "clarans");
        var actual = Enumerable.Range(0, 300).Select(seed => Clarans(data, 1, seed).BestCost).ToArray();
        double distance = expected.Concat(actual).Select(value => Math.Round(value, 6)).Distinct().Max(value =>
            Math.Abs(expected.Count(e => Math.Round(e, 6) <= value) / (double)expected.Length
                - actual.Count(a => Math.Round(a, 6) <= value) / (double)actual.Length));
        double critical = 1.95 * Math.Sqrt((expected.Length + actual.Length) / ((double)expected.Length * actual.Length));
        Assert.True(distance <= critical, $"Kolmogorov-Smirnov distance {distance:F4} exceeds {critical:F4}.");
    }

    [Fact(Timeout = 120000)]
    public async Task Clarans_CostIsThatOfItsMedoids_WithEveryMetric()
    {
        await Task.Yield();
        var data = Matrix<double>(At("medoids"), "data");
        foreach (var metric in new IDistanceMetric<double>[] { new EuclideanDistance<double>(), new ManhattanDistance<double>(), new CosineDistance<double>() })
        {
            var model = Clarans(data, 2, 5, metric);
            var medoids = model.MedoidIndices ?? throw new InvalidOperationException("no medoids");
            double cost = Enumerable.Range(0, data.Rows).Sum(row => medoids.Min(medoid => metric.Compute(data.GetRow(row), data.GetRow(medoid))));
            Assert.Equal(cost, model.BestCost, 9);
            Assert.Equal(Labels(model.Labels), Labels(model.Predict(data)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task SavedLoadedAndCloned_PredictTheSame()
    {
        await Task.Yield();
        var reference = Case("medoids.cases", "fasterpam-manhattan");
        Matrix<double> data = Matrix<double>(reference, "data"), other = Matrix<double>(reference, "other");
        var medoids = Fit<double>(reference);
        var loadedMedoids = new KMedoids<double>();
        loadedMedoids.Deserialize(medoids.Serialize());
        Assert.Equal(medoids.Predict(other).ToArray(), loadedMedoids.Predict(other).ToArray());
        Assert.Equal(medoids.Predict(other).ToArray(), Assert.IsType<KMedoids<double>>(medoids.DeepCopy()).Predict(other).ToArray());

        var clarans = Clarans(data, 2, 1, new ManhattanDistance<double>());
        var loadedClarans = new CLARANS<double>();
        loadedClarans.Deserialize(clarans.Serialize());
        Assert.Equal(clarans.Predict(other).ToArray(), loadedClarans.Predict(other).ToArray());
        Assert.Equal(clarans.BestCost, loadedClarans.BestCost);
        Assert.Equal(clarans.Predict(other).ToArray(), Assert.IsType<CLARANS<double>>(clarans.DeepCopy()).Predict(other).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task BuiltSavedAndLoaded_PredictsTheSame()
    {
        await Task.Yield();
        var reference = Case("medoids.cases", "fasterpam");
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new KMedoids<double>(Options<double>(reference))).Build(Matrix<double>(reference, "data"));
        var loaded = new AiModelResult<double, Matrix<double>, Vector<double>>();
        loaded.Deserialize(result.Serialize());
        var other = Matrix<double>(reference, "other");
        Assert.Equal(Integers(reference, "otherLabels"), Labels(result.Predict(other)));
        Assert.Equal(result.Predict(other).ToArray(), loaded.Predict(other).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task InvalidSettingsAndData_AreRejected()
    {
        await Task.Yield();
        var data = Matrix<double>(At("medoids"), "data");
        var withNaN = data.Clone();
        withNaN[3, 1] = double.NaN;
        void Rejects(KMedoidsOptions<double> options, Matrix<double> x)
            => Assert.ThrowsAny<ArgumentException>(() => new KMedoids<double>(options).Train(x));
        void RejectsClarans(CLARANSOptions<double> options, Matrix<double> x)
            => Assert.ThrowsAny<ArgumentException>(() => new CLARANS<double>(options).Train(x));

        Rejects(new() { NumClusters = 0 }, data);
        Rejects(new() { NumClusters = data.Rows + 1 }, data);
        Rejects(new() { MaxIterations = -1 }, data);
        Rejects(new() { NumInitializations = 0 }, data);
        Rejects(new() { NumClusters = 2, InitialMedoids = new[] { 1, 1 } }, data);
        Rejects(new() { NumClusters = 2, InitialMedoids = new[] { 1, data.Rows } }, data);
        Rejects(new() { NumClusters = 2, InitialMedoids = new[] { 1 } }, data);
        Rejects(new() { PrecomputedDistances = true }, data);
        Rejects(new(), withNaN);
        RejectsClarans(new() { NumClusters = 0 }, data);
        RejectsClarans(new() { NumClusters = data.Rows }, data);
        RejectsClarans(new() { NumLocal = 0 }, data);
        RejectsClarans(new() { MaxNeighbor = 0 }, data);
        RejectsClarans(new(), withNaN);
    }

    private static CLARANS<double> Clarans(Matrix<double> data, int searches, int seed, IDistanceMetric<double>? metric = null)
    {
        var model = new CLARANS<double>(new CLARANSOptions<double>
        {
            NumClusters = Integer(At("medoids"), "clusters"), MaxNeighbor = Integer(At("medoids"), "neighbors"),
            NumLocal = searches, Seed = seed, DistanceMetric = metric
        });
        model.Train(data);
        return model;
    }

    private static void AssertMatches<T>(string name, double tolerance)
    {
        var reference = Case("medoids.cases", name);
        var model = Fit<T>(reference);
        Assert.Equal(Integers(reference, "medoids"), model.MedoidIndices);
        Assert.Equal(Integers(reference, "labels"), Labels(model.Labels));
        Assert.Equal(Integer(reference, "iterations"), model.NumIterations);
        Assert.InRange(Convert.ToDouble(model.Inertia) - Number(reference, "loss"), -tolerance, tolerance);
        Assert.Equal(Integers(reference, "otherLabels"), Labels(model.Predict(Matrix<T>(reference, "other"))));
    }

    private static KMedoids<T> Fit<T>(JToken reference)
    {
        var model = new KMedoids<T>(Options<T>(reference));
        model.Train(Matrix<T>(reference, "data"));
        return model;
    }

    private static KMedoidsOptions<T> Options<T>(JToken reference) => new()
    {
        NumClusters = Integer(reference, "clusters"),
        MaxIterations = Integer(reference, "maxIterations"),
        Init = KMedoidsInit.Build,
        InitialMedoids = reference["start"] is JArray ? Integers(reference, "start") : null,
        DistanceMetric = Field(reference, "metric").Value<string>() == "cityblock" ? new ManhattanDistance<T>() : null,
        Algorithm = Field(reference, "method").Value<string>() switch
        {
            "fasterpam" => KMedoidsAlgorithm.FasterPAM,
            "fastpam1" => KMedoidsAlgorithm.FastPAM,
            "pam" => KMedoidsAlgorithm.PAM,
            "alternate" => KMedoidsAlgorithm.Alternate,
            var other => throw new ArgumentException($"Unknown method {other}.")
        }
    };
}
