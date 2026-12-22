using System.IO;
using System.Threading.Tasks;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;
using static AiDotNet.Tests.IntegrationTests.Clustering.ClassicalUnsupervisedReference;

namespace AiDotNet.Tests.IntegrationTests.Clustering;

/// <summary>MiniBatchKMeans against scikit-learn 1.10.0, its streaming, and its behaviour on hard inputs.</summary>
public class MiniBatchKMeansScikitLearnTests
{
    public static IEnumerable<object[]> Streams => Names("miniBatchKMeans.streams");

    public static IEnumerable<object[]> SeedCases => Names("miniBatchKMeans.seeds");

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Streams))]
    public async Task PartialFits_MatchScikitLearn_Double(string name)
    {
        await Task.Yield();
        AssertStreamMatches<double>(name, 1e-9);
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Streams))]
    public async Task PartialFits_MatchScikitLearn_Float(string name)
    {
        await Task.Yield();
        AssertStreamMatches<float>(name, 1e-5);
    }

    private static void AssertStreamMatches<T>(string name, double tolerance)
    {
        var reference = Case("miniBatchKMeans.streams", name);
        var initial = Matrix<T>(reference, "init");
        var model = new MiniBatchKMeans<T>(new MiniBatchKMeansOptions<T>
        {
            NumClusters = initial.Rows, InitialCenters = initial, ReassignmentRatio = 0, Seed = 1,
        });
        var ops = MathHelper.GetNumericOperations<T>();
        foreach (var step in Field(reference, "steps"))
        {
            if (Has(step, "weights")) model.PartialFit(Matrix<T>(step, "data"), Vector<T>(step, "weights"));
            else model.PartialFit(Matrix<T>(step, "data"));

            AssertClose(Matrix<double>(step, "centers"), model.ClusterCenters, tolerance, "centers");
            Assert.Equal(Integers(step, "labels"), Labels(model.Labels));
            AssertClose(new[] { Number(step, "inertia") }, new Vector<double>(new[] { ops.ToDouble(model.Inertia) }), tolerance, "inertia");
        }

        var data = Matrix<T>(reference, "data");
        Assert.True(model.IsTrained);
        Assert.Equal(data.Columns, model.NumFeatures);
        Assert.Equal(Integers(reference, "predicted"), Labels(model.Predict(data)));
        AssertClose(Matrix<double>(reference, "distances"), model.Transform(data), tolerance, "distances");
    }

    /// <summary>
    /// The batches are random, so the inertias and pass counts of 200 seeds are compared with those of 1000 scikit-learn
    /// seeds by the two-sample Kolmogorov-Smirnov statistic at the 0.1% level.
    /// </summary>
    [Theory(Timeout = 300000)]
    [MemberData(nameof(SeedCases))]
    public async Task SeededFits_HaveScikitLearnsDistribution(string name)
    {
        await Task.Yield();
        var data = Matrix<double>(At("miniBatchKMeans"), "seedData");
        var reference = Case("miniBatchKMeans.seeds", name);
        var weights = Field(reference, "weighted").Value<bool>()
            ? Vector<double>(At("miniBatchKMeans"), "seedWeights")
            : null;
        var inertias = new double[200];
        var iterations = new double[200];
        for (int seed = 0; seed < 200; seed++)
        {
            var model = new MiniBatchKMeans<double>(SeedOptions(name, seed));
            if (weights is null) model.Train(data, new Vector<double>(data.Rows));
            else model.Train(data, new Vector<double>(data.Rows), weights);
            inertias[seed] = model.Inertia;
            iterations[seed] = model.NumIterations;
        }

        AssertSameDistribution(Numbers(reference, "inertias"), inertias, "inertia");
        AssertSameDistribution(Numbers(reference, "iterations"), iterations, "iterations");
    }

    private static MiniBatchKMeansOptions<double> SeedOptions(string name, int seed) => name switch
    {
        "defaults" => new() { Seed = seed },
        "random-starts" => new() { Seed = seed, InitMethod = KMeansInitMethod.Random },
        "small-batches" or "weighted-small-batches" => new() { Seed = seed, BatchSize = 32 },
        "tolerance" => new() { Seed = seed, BatchSize = 32, Tolerance = 0.01, MaxNoImprovement = 0, MaxIterations = 20 },
        "one-pass-small-init" => new() { Seed = seed, BatchSize = 32, MaxIterations = 1, InitSize = 24, NumInitializations = 2 },
        "strong-reassignment" => new() { Seed = seed, BatchSize = 32, ReassignmentRatio = 0.4, MaxNoImprovement = 3 },
        _ => throw new ArgumentException($"No options for the reference case {name}."),
    };

    private static void AssertSameDistribution(double[] expected, double[] actual, string what)
    {
        double distance = expected.Concat(actual).Select(value => Math.Round(value, 6)).Distinct().Max(value =>
            Math.Abs(expected.Count(e => Math.Round(e, 6) <= value) / (double)expected.Length
                - actual.Count(a => Math.Round(a, 6) <= value) / (double)actual.Length));
        double critical = 1.95 * Math.Sqrt((expected.Length + actual.Length) / ((double)expected.Length * actual.Length));
        Assert.True(distance <= critical, $"{what}: Kolmogorov-Smirnov distance {distance:F4} exceeds {critical:F4}.");
    }

    [Fact(Timeout = 120000)]
    public async Task Defaults_AreScikitLearns()
    {
        await Task.Yield();
        var options = new MiniBatchKMeansOptions<double>();
        Assert.Equal(8, options.NumClusters);
        Assert.Equal(KMeansInitMethod.KMeansPlusPlus, options.InitMethod);
        Assert.Equal(1024, options.BatchSize);
        Assert.Equal(100, options.MaxIterations);
        Assert.Equal(0.0, options.Tolerance);
        Assert.Equal(10, options.MaxNoImprovement);
        Assert.Equal(0.01, options.ReassignmentRatio);
        Assert.False(options.ReassignEmptyClusters);
        Assert.Null(options.InitSize);
        Assert.Null(options.NumInitializations);
        Assert.Null(options.Seed);
    }

    [Theory(Timeout = 120000)]
    [InlineData(KMeansInitMethod.KMeansPlusPlus, 1)]
    [InlineData(KMeansInitMethod.Random, 3)]
    public async Task UnsetInitializations_FollowScikitLearnsAutoRule(KMeansInitMethod init, int runs)
    {
        await Task.Yield();
        var data = SeedData();
        for (int seed = 0; seed < 5; seed++)
        {
            var automatic = Fit(data, new() { InitMethod = init, Seed = seed });
            var stated = Fit(data, new() { InitMethod = init, Seed = seed, NumInitializations = runs });
            AssertSameModel(stated, automatic, data);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task UsedSeed_RepeatsAnUnseededFit()
    {
        await Task.Yield();
        var data = SeedData();
        var unseeded = new MiniBatchKMeans<double>();
        Assert.Null(unseeded.UsedSeed);

        var seen = new HashSet<int>();
        for (int fit = 0; fit < 4; fit++)
        {
            unseeded.Train(data, new Vector<double>(data.Rows));
            Assert.NotNull(unseeded.UsedSeed);
            seen.Add(unseeded.UsedSeed ?? 0);
        }

        Assert.True(seen.Count > 1, "Every unseeded fit used the same seed.");
        AssertSameModel(unseeded, Fit(data, new() { Seed = unseeded.UsedSeed }), data);

        var streamed = new MiniBatchKMeans<double>();
        streamed.PartialFit(data);
        Assert.NotNull(streamed.UsedSeed);
        var repeated = new MiniBatchKMeans<double>(new() { Seed = streamed.UsedSeed });
        repeated.PartialFit(data);
        AssertSameModel(streamed, repeated, data);
    }

    [Fact(Timeout = 120000)]
    public async Task Refit_StartsOver()
    {
        await Task.Yield();
        var data = SeedData();
        var model = Fit(data, new() { BatchSize = 32, Seed = 4 });
        var first = Fit(data, new() { BatchSize = 32, Seed = 4 });
        model.Train(data, new Vector<double>(data.Rows));
        AssertSameModel(first, model, data);
    }

    [Theory(Timeout = 120000)]
    [InlineData(0.0, false, false)]
    [InlineData(0.0, true, true)]
    [InlineData(0.01, false, true)]
    [InlineData(0.01, true, true)]
    public async Task UnusedCenter_IsMovedOnlyWhenAsked(double ratio, bool reassignEmpty, bool moves)
    {
        await Task.Yield();
        var data = new Matrix<double>(new double[,] { { 0 }, { 1 }, { 2 }, { 10 }, { 11 }, { 12 } });
        var model = new MiniBatchKMeans<double>(new()
        {
            NumClusters = 3, InitialCenters = new Matrix<double>(new double[,] { { 1 }, { 11 }, { 1000 } }),
            ReassignmentRatio = ratio, ReassignEmptyClusters = reassignEmpty, Seed = 1,
        });
        model.PartialFit(data);

        double center = Centers(model)[2, 0];
        if (moves) Assert.Contains(center, data.ToArray());
        else Assert.Equal(1000.0, center);
        Assert.Equal(1.0, Centers(model)[0, 0], 12);
        Assert.Equal(11.0, Centers(model)[1, 0], 12);
    }

    public static IEnumerable<object[]> Metrics => new IDistanceMetric<double>[]
    {
        new EuclideanDistance<double>(), new ManhattanDistance<double>(), new ChebyshevDistance<double>(),
        new CosineDistance<double>(), new MinkowskiDistance<double>(3), new DoubledManhattan(),
    }.Select(metric => new object[] { metric });

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Metrics))]
    public async Task EveryMetric_DecidesTheClusters(IDistanceMetric<double> metric)
    {
        await Task.Yield();
        var data = SeedData();
        var model = Fit(data, new() { NumClusters = 5, BatchSize = 32, DistanceMetric = metric, Seed = 2 });

        var centers = Centers(model);
        var expected = new int[data.Rows];
        double inertia = 0.0;
        for (int i = 0; i < data.Rows; i++)
        {
            var distances = Enumerable.Range(0, 5).Select(c => metric.Compute(data.GetRow(i), centers.GetRow(c))).ToArray();
            expected[i] = Array.IndexOf(distances, distances.Min());
            inertia += distances.Min() * distances.Min();
        }

        Assert.Equal(expected, Labels(model.Labels));
        Assert.Equal(expected, Labels(model.Predict(data)));
        AssertClose(new[] { inertia }, new Vector<double>(new[] { model.Inertia }), 1e-9, "inertia");
    }

    [Theory(Timeout = 120000)]
    [InlineData(false, 0)]
    [InlineData(true, 1)]
    public async Task Metric_IsUsedWhileTraining(bool manhattan, int moved)
    {
        await Task.Yield();

        // (3, 3) is nearer to (0, 0) by the Euclidean distance (4.24 against 5) and to (3, 8) by Manhattan (5 against 6).
        var starts = new Matrix<double>(new double[,] { { 0, 0 }, { 3, 8 } });
        IDistanceMetric<double> metric = manhattan ? new ManhattanDistance<double>() : new EuclideanDistance<double>();
        var model = new MiniBatchKMeans<double>(new()
        {
            NumClusters = 2, InitialCenters = starts, ReassignmentRatio = 0, DistanceMetric = metric, Seed = 1,
        });
        model.PartialFit(new Matrix<double>(new double[,] { { 3, 3 }, { 3, 3 } }));

        var centers = Centers(model);
        Assert.Equal(new[] { 3.0, 3.0 }, centers.GetRow(moved).ToArray());
        Assert.Equal(starts.GetRow(1 - moved).ToArray(), centers.GetRow(1 - moved).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task SavedLoadedAndCloned_GiveTheSameModel()
    {
        await Task.Yield();
        var data = SeedData();
        var model = Fit(data, new() { NumClusters = 5, DistanceMetric = new ManhattanDistance<double>() });
        foreach (var copy in Copies(model))
        {
            AssertSameModel(model, copy, data);
            Assert.Equal(model.UsedSeed, copy.UsedSeed);
            Assert.Equal(model.NumIterations, copy.NumIterations);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task SavedLoadedAndCloned_ContinueTheSameStream()
    {
        await Task.Yield();
        var data = SeedData();

        // A high ratio moves centers often, so the copies need the center weights, the schedule and the random stream.
        var model = new MiniBatchKMeans<double>(new() { ReassignmentRatio = 0.8, Seed = 6 });
        for (int batch = 0; batch < 5; batch++) model.PartialFit(Batch(batch));
        var before = Centers(model).ToArray();
        var copies = Copies(model);
        for (int batch = 5; batch < 15; batch++)
        {
            model.PartialFit(Batch(batch));
            foreach (var copy in copies) copy.PartialFit(Batch(batch));
        }

        Assert.NotEqual(before, Centers(model).ToArray());
        foreach (var copy in copies) AssertSameModel(model, copy, data);

        Matrix<double> Batch(int number)
        {
            var rows = new Matrix<double>(32, data.Columns);
            for (int i = 0; i < 32; i++)
            {
                for (int j = 0; j < data.Columns; j++) rows[i, j] = data[(number * 32 + i) * 7 % data.Rows, j];
            }

            return rows;
        }
    }

    [Fact(Timeout = 120000)]
    public async Task BuiltSavedAndLoaded_PredictsTheSame()
    {
        await Task.Yield();
        var data = SeedData();
        var built = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new MiniBatchKMeans<double>(new() { NumClusters = 5, Seed = 3 })).Build(data);
        var direct = Fit(data, new() { NumClusters = 5, Seed = 3 });
        Assert.Equal(Labels(direct.Predict(data)), Labels(built.Predict(data)));

        string path = Path.GetTempFileName();
        try
        {
            built.SaveModel(path);
            var loaded = AiModelResult<double, Matrix<double>, Vector<double>>.LoadModel(path, _ => new MiniBatchKMeans<double>());
            Assert.Equal(Labels(built.Predict(data)), Labels(loaded.Predict(data)));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData(KMeansInitMethod.KMeansPlusPlus)]
    [InlineData(KMeansInitMethod.Random)]
    public async Task RowsWithoutWeight_AreNeverUsed(KMeansInitMethod init)
    {
        await Task.Yield();
        var data = new Matrix<double>(new double[,] { { 0 }, { 1 }, { 500 }, { 20 }, { 21 }, { -500 } });
        var weights = new Vector<double>(new double[] { 1, 2, 0, 1, 3, 0 });
        for (int seed = 0; seed < 10; seed++)
        {
            var model = new MiniBatchKMeans<double>(new()
            {
                NumClusters = 2, InitMethod = init, InitSize = 2, NumInitializations = 5, ReassignmentRatio = 0, Seed = seed,
            });
            model.Train(data, new Vector<double>(6), weights);
            Assert.All(Centers(model).ToArray(), center => Assert.InRange(center, 0.0, 21.0));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task InvalidWeights_AreRejected()
    {
        await Task.Yield();
        var data = new Matrix<double>(new double[,] { { 0 }, { 1 }, { 5 }, { 6 } });
        MiniBatchKMeans<double> Model() => new(new() { NumClusters = 2, Seed = 1 });

        Assert.True(Model().SupportsSampleWeights);
        foreach (var values in new[]
        {
            new double[] { 1, 1, 1 }, new double[] { 1, -1, 1, 1 }, new double[] { 1, double.NaN, 1, 1 },
            new double[] { 0, 0, 0, 0 }, new double[] { 0, 0, 1, 0 },
        })
        {
            var weights = new Vector<double>(values);
            Assert.Throws<ArgumentException>(() => Model().Train(data, new Vector<double>(4), weights));
            Assert.Throws<ArgumentException>(() => Model().PartialFit(data, weights));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task InvalidOptionsAndData_AreRejected()
    {
        await Task.Yield();
        var data = new Matrix<double>(new double[,] { { 0, 1 }, { 1, 1 }, { 5, 2 }, { 6, 3 } });
        var broken = new Matrix<double>(new double[,] { { 0, 1 }, { double.NaN, 1 }, { 5, 2 }, { 6, 3 } });
        foreach (var options in new MiniBatchKMeansOptions<double>[]
        {
            new() { NumClusters = 0 }, new() { NumClusters = 5 }, new() { NumClusters = 2, BatchSize = 0 },
            new() { NumClusters = 2, NumInitializations = 0 }, new() { NumClusters = 2, MaxIterations = 0 },
            new() { NumClusters = 2, InitSize = 0 }, new() { NumClusters = 2, MaxNoImprovement = -1 },
            new() { NumClusters = 2, Tolerance = -1 }, new() { NumClusters = 2, ReassignmentRatio = -0.1 },
            new() { NumClusters = 2, ReassignmentRatio = double.NaN },
            new() { NumClusters = 2, InitMethod = KMeansInitMethod.Custom },
            new() { NumClusters = 2, InitialCenters = new Matrix<double>(3, 2) },
            new() { NumClusters = 2, InitialCenters = new Matrix<double>(2, 1) },
        })
        {
            Assert.Throws<ArgumentException>(() => Fit(data, options));
            Assert.Throws<ArgumentException>(() => new MiniBatchKMeans<double>(options).PartialFit(data));
        }

        Assert.Throws<ArgumentException>(() => Fit(broken, new() { NumClusters = 2, Seed = 1 }));
        Assert.Throws<InvalidOperationException>(() => new MiniBatchKMeans<double>().Predict(data));
        var model = Fit(data, new() { NumClusters = 2, Seed = 1 });
        Assert.Throws<ArgumentException>(() => model.Predict(broken));
        Assert.Throws<ArgumentException>(() => model.PartialFit(broken));
        Assert.Throws<ArgumentException>(() => model.PartialFit(new Matrix<double>(4, 3)));
        Assert.Throws<ArgumentException>(() => model.Transform(new Matrix<double>(4, 3)));
    }

    [Fact(Timeout = 120000)]
    public async Task ConstantAndWideData_Fit()
    {
        await Task.Yield();
        var wide = new Matrix<double>(6, 200);
        for (int i = 0; i < 6; i++)
        {
            for (int j = 1; j < 200; j++) wide[i, j] = i < 3 ? 1 + 0.01 * i : 9 + 0.01 * i;
        }

        var labels = Labels(Fit(wide, new() { NumClusters = 2, Seed = 1 }).Labels);
        Assert.Single(labels.Take(3).Distinct());
        Assert.Single(labels.Skip(3).Distinct());
        Assert.NotEqual(labels[0], labels[3]);

        Assert.Equal(0.0, Fit(new Matrix<double>(5, 2), new() { NumClusters = 3, Seed = 1 }).Inertia);
    }

    private static Matrix<double> SeedData() => Matrix<double>(At("miniBatchKMeans"), "seedData");

    private static MiniBatchKMeans<double> Fit(Matrix<double> data, MiniBatchKMeansOptions<double> options)
    {
        var model = new MiniBatchKMeans<double>(options);
        model.Train(data, new Vector<double>(data.Rows));
        return model;
    }

    private static Matrix<double> Centers(MiniBatchKMeans<double> model)
        => model.ClusterCenters ?? throw new InvalidOperationException("The model has no centers.");

    private static MiniBatchKMeans<double>[] Copies(MiniBatchKMeans<double> model)
    {
        var loaded = new MiniBatchKMeans<double>();
        loaded.Deserialize(model.Serialize());
        return new[]
        {
            loaded, Assert.IsType<MiniBatchKMeans<double>>(model.DeepCopy()), Assert.IsType<MiniBatchKMeans<double>>(model.Clone()),
        };
    }

    private static void AssertSameModel(MiniBatchKMeans<double> expected, MiniBatchKMeans<double> actual, Matrix<double> data)
    {
        Assert.Equal(expected.Inertia, actual.Inertia);
        Assert.Equal(Labels(expected.Predict(data)), Labels(actual.Predict(data)));
        Assert.Equal(expected.Transform(data).ToArray(), actual.Transform(data).ToArray());
    }

    /// <summary>A caller's own metric, which has no built-in row form.</summary>
    private sealed class DoubledManhattan : DistanceMetricBase<double>
    {
        public override string Name => "DoubledManhattan";

        public override double Compute(Vector<double> a, Vector<double> b)
        {
            double sum = 0.0;
            for (int i = 0; i < a.Length; i++) sum += Math.Abs(a[i] - b[i]);
            return 2.0 * sum;
        }
    }
}
