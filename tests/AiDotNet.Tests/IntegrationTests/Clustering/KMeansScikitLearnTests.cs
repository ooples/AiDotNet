using System.IO;
using System.Threading.Tasks;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;
using static AiDotNet.Tests.IntegrationTests.Clustering.ClassicalUnsupervisedReference;

namespace AiDotNet.Tests.IntegrationTests.Clustering;

/// <summary>KMeans against scikit-learn 1.10.0, option by option, and its behaviour on hard inputs.</summary>
public class KMeansScikitLearnTests
{
    public static IEnumerable<object[]> Cases => Names("kmeans.cases");

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task GivenCenters_MatchesScikitLearn_Double(string name)
    {
        await Task.Yield();
        AssertMatches<double>(name, 1e-9);
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task GivenCenters_MatchesScikitLearn_Float(string name)
    {
        await Task.Yield();
        AssertMatches<float>(name, 1e-5);
    }

    private static void AssertMatches<T>(string name, double tolerance)
    {
        var reference = Case("kmeans.cases", name);
        var initial = Matrix<T>(reference, "init");
        var data = Matrix<T>(reference, "data");
        var model = new KMeans<T>(new KMeansOptions<T>
        {
            NumClusters = initial.Rows,
            InitialCenters = initial,
            Algorithm = Text(reference, "algorithm") == "elkan" ? KMeansAlgorithm.Elkan : KMeansAlgorithm.Lloyd,
            MaxIterations = Integer(reference, "maxIterations"),
            Tolerance = Number(reference, "tolerance"),
            Seed = 1,
        });
        if (Has(reference, "weights")) model.Train(data, new Vector<T>(data.Rows), Vector<T>(reference, "weights"));
        else model.Train(data, new Vector<T>(data.Rows));

        var ops = MathHelper.GetNumericOperations<T>();
        var newRows = Matrix<T>(reference, "newRows");
        Assert.Equal(Integers(reference, "labels"), Labels(model.Labels));
        Assert.Equal(Integer(reference, "iterations"), model.NumIterations);
        AssertClose(Matrix<double>(reference, "centers"), model.ClusterCenters, tolerance, "centers");
        AssertClose(new[] { Number(reference, "inertia") }, new Vector<double>(new[] { ops.ToDouble(model.Inertia) }), tolerance, "inertia");
        Assert.Equal(Integers(reference, "predicted"), Labels(model.Predict(newRows)));
        AssertClose(Matrix<double>(reference, "distances"), model.Transform(newRows), tolerance, "distances");
        AssertClose(new[] { Number(reference, "score") }, new Vector<double>(new[] { ops.ToDouble(model.Score(newRows)) }), tolerance, "score");
    }

    /// <summary>
    /// Random starts cannot match scikit-learn's seed for seed, so the inertias of 200 seeds are compared with those of
    /// 1000 scikit-learn seeds by the two-sample Kolmogorov-Smirnov statistic at the 0.1% level.
    /// </summary>
    [Theory(Timeout = 300000)]
    [InlineData(KMeansInitMethod.KMeansPlusPlus, "kMeansPlusPlus", KMeansAlgorithm.Lloyd)]
    [InlineData(KMeansInitMethod.Random, "random", KMeansAlgorithm.Lloyd)]
    [InlineData(KMeansInitMethod.KMeansPlusPlus, "kMeansPlusPlus", KMeansAlgorithm.Elkan)]
    public async Task SeededStarts_HaveScikitLearnsInertiaDistribution(
        KMeansInitMethod init, string key, KMeansAlgorithm algorithm)
    {
        await Task.Yield();
        var data = Matrix<double>(At("kmeans.seeds"), "data");
        var expected = Numbers(At("kmeans.seeds.inertias"), key);
        var actual = Enumerable.Range(0, 200).Select(seed =>
        {
            var model = new KMeans<double>(new KMeansOptions<double>
            {
                NumClusters = 8, InitMethod = init, Algorithm = algorithm, NumInitializations = 1, Seed = seed,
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

    [Fact(Timeout = 120000)]
    public async Task Defaults_AreScikitLearns()
    {
        await Task.Yield();
        var options = new KMeansOptions<double>();
        Assert.Equal(8, options.NumClusters);
        Assert.Equal(KMeansInitMethod.KMeansPlusPlus, options.InitMethod);
        Assert.Null(options.NumInitializations);
        Assert.Equal(300, options.MaxIterations);
        Assert.Equal(1e-4, options.Tolerance);
        Assert.Null(options.Seed);
        Assert.Equal(KMeansAlgorithm.Lloyd, options.Algorithm);
    }

    [Theory(Timeout = 120000)]
    [InlineData(KMeansInitMethod.KMeansPlusPlus, 1)]
    [InlineData(KMeansInitMethod.Random, 10)]
    public async Task UnsetInitializations_FollowScikitLearnsAutoRule(KMeansInitMethod init, int runs)
    {
        await Task.Yield();
        var data = Matrix<double>(At("kmeans.seeds"), "data");
        for (int seed = 0; seed < 5; seed++)
        {
            var automatic = Fit(data, new KMeansOptions<double> { InitMethod = init, Seed = seed });
            var stated = Fit(data, new KMeansOptions<double> { InitMethod = init, Seed = seed, NumInitializations = runs });
            Assert.Equal(stated.Inertia, automatic.Inertia);
            Assert.Equal(Labels(stated.Labels), Labels(automatic.Labels));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task UsedSeed_RepeatsAnUnseededFit()
    {
        await Task.Yield();
        var data = Matrix<double>(At("kmeans.seeds"), "data");
        var unseeded = new KMeans<double>(new KMeansOptions<double>());
        Assert.Null(unseeded.UsedSeed);

        var seen = new HashSet<int>();
        for (int fit = 0; fit < 4; fit++)
        {
            unseeded.Train(data, new Vector<double>(data.Rows));
            Assert.NotNull(unseeded.UsedSeed);
            seen.Add(unseeded.UsedSeed ?? 0);
        }

        Assert.True(seen.Count > 1, "Every unseeded fit used the same seed.");
        var repeated = Fit(data, new KMeansOptions<double> { Seed = unseeded.UsedSeed });
        Assert.Equal(unseeded.UsedSeed, repeated.UsedSeed);
        AssertSameModel(unseeded, repeated, data);
    }

    [Fact(Timeout = 120000)]
    public async Task SavedLoadedAndCloned_GiveTheSameModel()
    {
        await Task.Yield();
        var data = Matrix<double>(At("kmeans.seeds"), "data");
        var model = Fit(data, new KMeansOptions<double> { NumClusters = 5, DistanceMetric = new ManhattanDistance<double>() });

        var loaded = new KMeans<double>();
        loaded.Deserialize(model.Serialize());
        AssertSameModel(model, loaded, data);
        Assert.Equal(model.UsedSeed, loaded.UsedSeed);
        AssertSameModel(model, Assert.IsType<KMeans<double>>(model.DeepCopy()), data);
        AssertSameModel(model, Assert.IsType<KMeans<double>>(model.Clone()), data);
    }

    [Fact(Timeout = 120000)]
    public async Task BuiltSavedAndLoaded_PredictsTheSame()
    {
        await Task.Yield();
        var data = Matrix<double>(At("kmeans.seeds"), "data");
        var options = new KMeansOptions<double> { NumClusters = 5, Seed = 3 };
        var built = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new KMeans<double>(options)).Build(data);
        var direct = Fit(data, new KMeansOptions<double> { NumClusters = 5, Seed = 3 });
        Assert.Equal(Labels(direct.Predict(data)), Labels(built.Predict(data)));

        string path = Path.GetTempFileName();
        try
        {
            built.SaveModel(path);
            var loaded = AiModelResult<double, Matrix<double>, Vector<double>>.LoadModel(path, _ => new KMeans<double>());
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
    public async Task WholeWeights_ActAsRepeatedRows(KMeansInitMethod init)
    {
        await Task.Yield();

        // Two far groups with one optimum, so every start ends in it.
        var data = new Matrix<double>(new double[,] { { 0, 0 }, { 1, 0 }, { 0, 2 }, { 50, 50 }, { 51, 50 }, { 50, 53 } });
        var weights = new Vector<double>(new double[] { 1, 3, 2, 2, 0, 1 });
        var repeated = new Matrix<double>(new double[,]
        {
            { 0, 0 }, { 1, 0 }, { 1, 0 }, { 1, 0 }, { 0, 2 }, { 0, 2 }, { 50, 50 }, { 50, 50 }, { 50, 53 },
        });
        for (int seed = 0; seed < 10; seed++)
        {
            var options = new KMeansOptions<double> { NumClusters = 2, InitMethod = init, NumInitializations = 5, Seed = seed };
            var weighted = new KMeans<double>(options);
            weighted.Train(data, new Vector<double>(data.Rows), weights);
            var expanded = Fit(repeated, new KMeansOptions<double>
            {
                NumClusters = 2, InitMethod = init, NumInitializations = 5, Seed = seed,
            });
            Assert.Equal(expanded.Inertia, weighted.Inertia, 9);
            Assert.Equal(expanded.Transform(data).ToArray().Min(), weighted.Transform(data).ToArray().Min(), 9);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task InvalidWeights_AreRejected()
    {
        await Task.Yield();
        var data = new Matrix<double>(new double[,] { { 0 }, { 1 }, { 5 }, { 6 } });
        var targets = new Vector<double>(4);
        KMeans<double> Model() => new(new KMeansOptions<double> { NumClusters = 2, Seed = 1 });

        Assert.True(Model().SupportsSampleWeights);
        foreach (var weights in new[]
        {
            new double[] { 1, 1, 1 }, new double[] { 1, -1, 1, 1 }, new double[] { 1, double.NaN, 1, 1 },
            new double[] { 0, 0, 0, 0 }, new double[] { 0, 0, 1, 0 },
        })
        {
            Assert.Throws<ArgumentException>(() => Model().Train(data, targets, new Vector<double>(weights)));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task InvalidOptionsAndData_AreRejected()
    {
        await Task.Yield();
        var data = new Matrix<double>(new double[,] { { 0, 1 }, { 1, 1 }, { 5, 2 }, { 6, 3 } });
        var broken = new Matrix<double>(new double[,] { { 0, 1 }, { double.NaN, 1 }, { 5, 2 }, { 6, 3 } });
        foreach (var options in new[]
        {
            new KMeansOptions<double> { NumClusters = 0 }, new KMeansOptions<double> { NumClusters = 5 },
            new KMeansOptions<double> { NumClusters = 2, NumInitializations = 0 },
            new KMeansOptions<double> { NumClusters = 2, MaxIterations = 0 },
            new KMeansOptions<double> { NumClusters = 2, Tolerance = -1 },
            new KMeansOptions<double> { NumClusters = 2, InitMethod = KMeansInitMethod.Custom },
            new KMeansOptions<double> { NumClusters = 2, InitialCenters = new Matrix<double>(3, 2) },
            new KMeansOptions<double> { NumClusters = 2, InitialCenters = new Matrix<double>(2, 1) },
            new KMeansOptions<double>
            {
                NumClusters = 2, Algorithm = KMeansAlgorithm.Elkan, DistanceMetric = new ManhattanDistance<double>(),
            },
        })
        {
            Assert.Throws<ArgumentException>(() => Fit(data, options));
        }

        Assert.Throws<ArgumentException>(() => Fit(broken, new KMeansOptions<double> { NumClusters = 2, Seed = 1 }));
        var model = Fit(data, new KMeansOptions<double> { NumClusters = 2, Seed = 1 });
        Assert.Throws<ArgumentException>(() => model.Predict(broken));
        Assert.Throws<ArgumentException>(() => model.Score(new Matrix<double>(2, 3)));
    }

    [Theory(Timeout = 120000)]
    [InlineData(KMeansAlgorithm.Lloyd)]
    [InlineData(KMeansAlgorithm.Elkan)]
    public async Task ConstantAndWideData_Fit(KMeansAlgorithm algorithm)
    {
        await Task.Yield();
        var wide = new Matrix<double>(6, 200);
        for (int i = 0; i < 6; i++)
        {
            for (int j = 1; j < 200; j++) wide[i, j] = i < 3 ? 1 + 0.01 * i : 9 + 0.01 * i;
        }

        var labels = Labels(Fit(wide, new KMeansOptions<double> { NumClusters = 2, Algorithm = algorithm, Seed = 1 }).Labels);
        Assert.Single(labels.Take(3).Distinct());
        Assert.Single(labels.Skip(3).Distinct());
        Assert.NotEqual(labels[0], labels[3]);

        var constant = Fit(new Matrix<double>(5, 2), new KMeansOptions<double> { NumClusters = 3, Algorithm = algorithm, Seed = 1 });
        Assert.Equal(0.0, constant.Inertia);
    }

    private static KMeans<double> Fit(Matrix<double> data, KMeansOptions<double> options)
    {
        var model = new KMeans<double>(options);
        model.Train(data, new Vector<double>(data.Rows));
        return model;
    }

    private static void AssertSameModel(KMeans<double> expected, KMeans<double> actual, Matrix<double> data)
    {
        Assert.Equal(expected.Inertia, actual.Inertia);
        Assert.Equal(Labels(expected.Predict(data)), Labels(actual.Predict(data)));
        Assert.Equal(expected.Transform(data).ToArray(), actual.Transform(data).ToArray());
    }
}
