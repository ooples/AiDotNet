using System.IO;
using System.Threading.Tasks;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Probabilistic;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;
using static AiDotNet.Tests.IntegrationTests.Clustering.ClassicalUnsupervisedReference;

namespace AiDotNet.Tests.IntegrationTests.Clustering;

/// <summary>GaussianMixtureModel against scikit-learn 1.10.0 for every covariance type and option.</summary>
public class GaussianMixtureScikitLearnTests
{
    public static IEnumerable<object[]> Cases => Names("gaussianMixture.cases");

    public static IEnumerable<object[]> SeedCases => Names("gaussianMixture.seeds");

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task GivenStart_MatchesScikitLearn_Double(string name)
    {
        await Task.Yield();
        AssertMatches<double>(name, 1e-8);
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task GivenStart_MatchesScikitLearn_Float(string name)
    {
        await Task.Yield();
        AssertMatches<float>(name, 2e-4);
    }

    private static void AssertMatches<T>(string name, double tolerance)
    {
        var reference = Case("gaussianMixture.cases", name);
        var ops = MathHelper.GetNumericOperations<T>();
        var data = Matrix<T>(reference, "data");
        var rows = Matrix<T>(reference, "new");
        var model = new GaussianMixtureModel<T>(Options<T>(reference));
        model.Train(data);

        void Close(string field, Vector<T>? actual) => AssertClose(Numbers(reference, field), actual, tolerance, field);
        void CloseNumber(string field, double actual)
            => AssertClose(new[] { Number(reference, field) }, new Vector<double>(new[] { actual }), tolerance, field);

        Close("weights", model.Weights);
        AssertClose(Matrix<double>(reference, "means"), model.Means, tolerance, "means");
        AssertClose(Matrix<double>(reference, "means"), model.ClusterCenters, tolerance, "centers");
        Close("covariances", Flat(model.Covariances));
        Close("precisions", Flat(model.Precisions));
        CloseNumber("lowerBound", ops.ToDouble(model.LowerBound));
        Assert.Equal(Integers(reference, "labels"), Labels(model.Labels));
        Assert.Equal(Integers(reference, "labels"), Labels(model.Predict(data)));
        Assert.Equal(Integers(reference, "predicted"), Labels(model.Predict(rows)));
        AssertClose(Matrix<double>(reference, "probabilities"), model.PredictProba(rows), tolerance, "probabilities");
        Close("scoreSamples", model.ScoreSamples(rows));
        CloseNumber("score", ops.ToDouble(model.Score(data)));
        CloseNumber("bic", model.Bic(data));
        CloseNumber("aic", model.Aic(data));
    }

    private static GMMOptions<T> Options<T>(JToken reference)
    {
        var means = Matrix<T>(reference, "initialMeans");
        return new GMMOptions<T>
        {
            NumComponents = means.Rows,
            CovarianceType = Text(reference, "covariance") switch
            {
                "full" => CovarianceType.Full,
                "tied" => CovarianceType.Tied,
                "diag" => CovarianceType.Diagonal,
                "spherical" => CovarianceType.Spherical,
                var other => throw new InvalidOperationException($"No covariance type for {other}."),
            },
            InitialWeights = Vector<T>(reference, "initialWeights"),
            InitialMeans = means,
            InitialPrecisions = new Tensor<T>(
                Vector<T>(reference, "initialPrecisions").ToArray(), Integers(reference, "initialPrecisionsShape")),
            MaxIterations = Integer(reference, "maxIterations"),
            Tolerance = Number(reference, "tolerance"),
            RegularizationCovariance = Number(reference, "regularization"),
        };
    }

    private static Vector<T>? Flat<T>(Tensor<T>? tensor) => tensor is null ? null : new Vector<T>(tensor.ToArray());

    [Fact(Timeout = 120000)]
    public async Task Defaults_AreScikitLearns()
    {
        await Task.Yield();
        var options = new GMMOptions<double>();
        Assert.Equal(1, options.NumComponents);
        Assert.Equal(CovarianceType.Full, options.CovarianceType);
        Assert.Equal(1e-3, options.Tolerance);
        Assert.Equal(1e-6, options.RegularizationCovariance);
        Assert.Equal(100, options.MaxIterations);
        Assert.Equal(1, options.NumInitializations);
        Assert.Equal(GMMInitMethod.KMeans, options.InitMethod);
        Assert.False(options.WarmStart);
        Assert.Null(options.Seed);

        var reference = At("gaussianMixture.defaults");
        var model = Fit(Matrix<double>(At("gaussianMixture.apart"), "data"), options);
        AssertClose(Matrix<double>(reference, "means"), model.Means, 1e-9, "means");
        AssertClose(Numbers(reference, "covariances"), Flat(model.Covariances), 1e-9, "covariances");
        AssertClose(new[] { Number(reference, "lowerBound") }, new Vector<double>(new[] { model.LowerBound }), 1e-9, "bound");
    }

    [Fact(Timeout = 120000)]
    public async Task GroupsFarApart_AreFoundFromEverySeed()
    {
        await Task.Yield();
        var reference = At("gaussianMixture.apart");
        var data = Matrix<double>(reference, "data");
        var expected = Matrix<double>(reference, "means");
        for (int seed = 0; seed < 10; seed++)
        {
            var model = Fit(data, new GMMOptions<double> { NumComponents = 3, Tolerance = 1e-8, Seed = seed });
            var means = model.Means ?? throw new InvalidOperationException("No means.");
            var weights = model.Weights ?? throw new InvalidOperationException("No weights.");
            // The components come in any order: each expected one must be there once.
            var order = Enumerable.Range(0, 3).Select(i => Enumerable.Range(0, 3)
                .OrderBy(c => Math.Abs(means[c, 0] - expected[i, 0]) + Math.Abs(means[c, 1] - expected[i, 1])).First()).ToArray();
            Assert.Equal(3, order.Distinct().Count());
            for (int i = 0; i < 3; i++)
            {
                Assert.Equal(expected[i, 0], means[order[i], 0], 6);
                Assert.Equal(expected[i, 1], means[order[i], 1], 6);
                Assert.Equal(Numbers(reference, "weights")[i], weights[order[i]], 6);
            }
        }
    }

    /// <summary>
    /// Drawn starts cannot match scikit-learn's seed for seed, so the bounds of 200 seeds are compared with those of 1000
    /// scikit-learn seeds by the two-sample Kolmogorov-Smirnov statistic at the 0.1% level.
    /// </summary>
    [Theory(Timeout = 300000)]
    [MemberData(nameof(SeedCases))]
    public async Task SeededStarts_HaveScikitLearnsDistribution(string name)
    {
        await Task.Yield();
        var data = SeedData();
        double[] expected = Numbers(Case("gaussianMixture.seeds", name), "bounds");
        double[] actual = Enumerable.Range(0, 200).Select(seed => Fit(data, new GMMOptions<double>
        {
            NumComponents = 5,
            CovarianceType = CovarianceType.Diagonal,
            RegularizationCovariance = 1e-2,
            MaxIterations = 300,
            Seed = seed,
            NumInitializations = name == "three-runs" ? 3 : 1,
            InitMethod = name switch
            {
                "kmeans" => GMMInitMethod.KMeans,
                "random" => GMMInitMethod.Random,
                "random_from_data" => GMMInitMethod.RandomFromData,
                _ => GMMInitMethod.KMeansPlusPlus,
            },
        }).LowerBound).ToArray();

        // Rounded, because the same optimum differs in its last digits between the two libraries.
        double distance = expected.Concat(actual).Select(value => Math.Round(value, 6)).Distinct().Max(value =>
            Math.Abs(expected.Count(e => Math.Round(e, 6) <= value) / (double)expected.Length
                - actual.Count(a => Math.Round(a, 6) <= value) / (double)actual.Length));
        double critical = 1.95 * Math.Sqrt((expected.Length + actual.Length) / ((double)expected.Length * actual.Length));
        Assert.True(distance <= critical, $"{name}: Kolmogorov-Smirnov distance {distance:F4} exceeds {critical:F4}.");
    }

    [Fact(Timeout = 120000)]
    public async Task UsedSeed_RepeatsAnUnseededFit()
    {
        await Task.Yield();
        var data = SeedData();
        var unseeded = new GaussianMixtureModel<double>(Hard(null));
        Assert.Null(unseeded.UsedSeed);
        var seen = new HashSet<int>();
        for (int fit = 0; fit < 4; fit++)
        {
            unseeded.Train(data);
            seen.Add(unseeded.UsedSeed ?? throw new InvalidOperationException("No seed was recorded."));
        }

        Assert.True(seen.Count > 1, "Every unseeded fit used the same seed.");
        AssertSameModel(unseeded, Fit(data, Hard(unseeded.UsedSeed)), data);
    }

    [Theory(Timeout = 120000)]
    [InlineData(CovarianceType.Full)]
    [InlineData(CovarianceType.Tied)]
    [InlineData(CovarianceType.Diagonal)]
    [InlineData(CovarianceType.Spherical)]
    public async Task SavedLoadedAndCloned_GiveTheSameModel(CovarianceType type)
    {
        await Task.Yield();
        var data = SeedData();
        var options = Hard(null);
        options.CovarianceType = type;
        var model = Fit(data, options);
        var loaded = new GaussianMixtureModel<double>();
        loaded.Deserialize(model.Serialize());
        var copy = Assert.IsType<GaussianMixtureModel<double>>(model.DeepCopy());
        var clone = Assert.IsType<GaussianMixtureModel<double>>(model.Clone());
        AssertSameModel(model, loaded, data);
        AssertSameModel(Fit(data, WithSeed(options, model.UsedSeed)), copy, data);
        AssertSameModel(Fit(data, WithSeed(options, model.UsedSeed)), clone, data);
    }

    private static GMMOptions<double> WithSeed(GMMOptions<double> options, int? seed)
    {
        var seeded = Hard(seed);
        seeded.CovarianceType = options.CovarianceType;
        return seeded;
    }

    [Fact(Timeout = 120000)]
    public async Task BuiltSavedAndLoaded_PredictsTheSame()
    {
        await Task.Yield();
        var data = SeedData();
        var built = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new GaussianMixtureModel<double>(Hard(3))).Build(data);
        Assert.Equal(Labels(Fit(data, Hard(3)).Predict(data)), Labels(built.Predict(data)));

        string path = Path.GetTempFileName();
        try
        {
            built.SaveModel(path);
            var loaded = AiModelResult<double, Matrix<double>, Vector<double>>.LoadModel(
                path, _ => new GaussianMixtureModel<double>());
            Assert.Equal(Labels(built.Predict(data)), Labels(loaded.Predict(data)));
        }
        finally
        {
            File.Delete(path);
        }
    }

    /// <summary>
    /// Files written by 0.236.1. Release 0.236.1 kept its own bound, a sum over the rows, and named the mixture's fields
    /// after this class; they now belong to its base class.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData("Full")]
    [InlineData("Tied")]
    [InlineData("Diagonal")]
    [InlineData("Spherical")]
    public async Task FilesOfAnOlderRelease_StillLoad(string type)
    {
        await Task.Yield();
        var document = JObject.Parse(File.ReadAllText(Path.Combine(
            AppContext.BaseDirectory, "IntegrationTests", "Clustering", "ReferenceData", "gaussian_mixture_0.236.1.json")));
        var data = Matrix<double>(document, "data");
        var saved = Field(document, "cases").Single(entry => Text(entry, "name") == type);

        var loaded = new GaussianMixtureModel<double>();
        loaded.Deserialize(Convert.FromBase64String(Text(saved, "file")));

        Assert.Equal(type, ((GMMOptions<double>)loaded.GetOptions()).CovarianceType.ToString());
        Assert.Equal(Numbers(saved, "weights"), loaded.Weights?.ToArray());
        Assert.Equal(Numbers(saved, "firstMean"), loaded.Means?.GetRow(0).ToArray());
        Assert.Equal(Number(saved, "lowerBound"), loaded.LowerBound);
        Assert.Equal(Integers(saved, "labels"), Labels(loaded.Predict(data)));
        Assert.Equal(2, loaded.PredictProba(data).Columns);

        // Saving it again writes the new names.
        var again = new GaussianMixtureModel<double>();
        again.Deserialize(loaded.Serialize());
        Assert.Equal(loaded.ScoreSamples(data).ToArray(), again.ScoreSamples(data).ToArray());
    }

    /// <summary>Fits of one iteration that each go on from the last one are one fit of as many iterations.</summary>
    [Fact(Timeout = 120000)]
    public async Task WarmStart_GoesOnFromTheLastFit()
    {
        await Task.Yield();
        var reference = Case("gaussianMixture.cases", "full");
        var data = Matrix<double>(reference, "data");
        GMMOptions<double> Limited(int iterations, bool warm)
        {
            var options = Options<double>(reference);
            options.MaxIterations = iterations;
            options.Tolerance = 0.0;
            options.WarmStart = warm;
            return options;
        }

        var steps = new GaussianMixtureModel<double>(Limited(1, warm: true));
        for (int i = 0; i < 6; i++) steps.Train(data);
        var whole = Fit(data, Limited(6, warm: false));
        var cold = new GaussianMixtureModel<double>(Limited(1, warm: false));
        for (int i = 0; i < 6; i++) cold.Train(data);

        AssertClose(ToArray(whole.Means), Flat(steps.Means), 1e-10, "means");
        Assert.True(cold.LowerBound < whole.LowerBound, "Without WarmStart, a fit must start over.");
    }

    [Fact(Timeout = 120000)]
    public async Task OwnStartingValues_CanBeGivenOneByOne()
    {
        await Task.Yield();
        var reference = Case("gaussianMixture.cases", "full-converged");
        var data = Matrix<double>(reference, "data");
        var given = Options<double>(reference);
        var onlyMeans = Fit(data, new GMMOptions<double>
        {
            NumComponents = 3, InitialMeans = given.InitialMeans, Tolerance = 1e-9, MaxIterations = 2000, Seed = 1,
        });
        // The groups are clear enough that the remaining, drawn starting values don't change the optimum.
        AssertClose(Matrix<double>(reference, "means"), onlyMeans.Means, 1e-3, "means");
    }

    [Theory(Timeout = 120000)]
    [InlineData(CovarianceType.Full)]
    [InlineData(CovarianceType.Tied)]
    [InlineData(CovarianceType.Diagonal)]
    [InlineData(CovarianceType.Spherical)]
    public async Task Samples_FollowTheFittedMixture(CovarianceType type)
    {
        await Task.Yield();
        var options = Hard(5);
        options.CovarianceType = type;
        var model = Fit(SeedData(), options);
        var weights = model.Weights ?? throw new InvalidOperationException("No weights.");
        var means = model.Means ?? throw new InvalidOperationException("No means.");
        var covariances = model.Covariances ?? throw new InvalidOperationException("No covariances.");
        const int count = 40000;
        var samples = model.Sample(count);
        Assert.Equal((count, 2), (samples.Rows, samples.Columns));

        var mean = new double[2];
        for (int c = 0; c < weights.Length; c++)
        {
            for (int j = 0; j < 2; j++) mean[j] += weights[c] * means[c, j];
        }

        for (int a = 0; a < 2; a++)
        {
            for (int b = 0; b <= a; b++)
            {
                double expected = 0.0;
                for (int c = 0; c < weights.Length; c++)
                {
                    expected += weights[c] * (covariances[c, a, b] + (means[c, a] - mean[a]) * (means[c, b] - mean[b]));
                }

                double[] products = Enumerable.Range(0, count)
                    .Select(i => (samples[i, a] - mean[a]) * (samples[i, b] - mean[b])).ToArray();
                double average = products.Average();
                double error = Math.Sqrt(products.Average(p => (p - average) * (p - average)) / count);
                Assert.True(Math.Abs(average - expected) < 4.5 * error, $"covariance[{a}, {b}]: {average} for {expected}.");
            }

            double drawn = Enumerable.Range(0, count).Average(i => samples[i, a]);
            Assert.True(Math.Abs(drawn - mean[a]) < 4.5 * 4.0 / Math.Sqrt(count), $"mean[{a}]: {drawn} for {mean[a]}.");
        }

        // The draws go on: a second call must not repeat the first.
        Assert.NotEqual(samples[0, 0], model.Sample(1)[0, 0]);
    }

    [Fact(Timeout = 120000)]
    public async Task InvalidOptionsAndData_AreRejected()
    {
        await Task.Yield();
        var data = SeedData();
        foreach (var change in new Action<GMMOptions<double>>[]
        {
            o => o.NumComponents = 0, o => o.NumComponents = data.Rows + 1, o => o.MaxIterations = 0,
            o => o.NumInitializations = 0, o => o.Tolerance = -1.0, o => o.Tolerance = double.NaN,
            o => o.RegularizationCovariance = -1.0, o => o.RegularizationCovariance = double.NaN,
            o => o.InitMethod = (GMMInitMethod)99,
            o => o.InitialWeights = new Vector<double>(new[] { 0.5, 0.5 }),
            o => o.InitialWeights = new Vector<double>(new[] { 0.5, 0.5, 0.5, 0.5, 0.5 }),
            o => o.InitialWeights = new Vector<double>(new[] { -0.5, 0.5, 0.5, 0.25, 0.25 }),
            o => o.InitialMeans = new Matrix<double>(5, 3), o => o.InitialMeans = new Matrix<double>(4, 2),
            o => o.InitialPrecisions = new Tensor<double>(new double[10], new[] { 5, 2 }),
            o => o.InitialPrecisions = new Tensor<double>(new double[] { 1, 1, 1, 1, 1 }, new[] { 5 }),
        })
        {
            var options = Hard(1);
            change(options);
            Assert.ThrowsAny<ArgumentException>(() => Fit(data, options));
        }

        foreach (double bad in new[] { double.NaN, double.PositiveInfinity, double.NegativeInfinity })
        {
            var broken = data.Clone();
            broken[3, 1] = bad;
            Assert.ThrowsAny<ArgumentException>(() => Fit(broken, Hard(1)));
            var model = Fit(data, Hard(1));
            Assert.ThrowsAny<ArgumentException>(() => model.Predict(broken));
        }

        var fitted = Fit(data, Hard(1));
        Assert.ThrowsAny<ArgumentException>(() => fitted.Predict(new Matrix<double>(2, 3)));
        Assert.ThrowsAny<ArgumentException>(() => fitted.Score(new Matrix<double>(0, 2)));
        Assert.ThrowsAny<ArgumentException>(() => fitted.Sample(0));
        Assert.Throws<InvalidOperationException>(() => new GaussianMixtureModel<double>().Sample(3));
        Assert.Throws<InvalidOperationException>(() => new GaussianMixtureModel<double>().Predict(data));
    }

    /// <summary>scikit-learn refuses these fits too, because the covariance of copies of one row has no inverse.</summary>
    [Fact(Timeout = 120000)]
    public async Task ASingularCovariance_IsReported()
    {
        await Task.Yield();
        var copies = new Matrix<double>(12, 2);
        for (int i = 0; i < copies.Rows; i++) copies[i, 0] = copies[i, 1] = 2.0;
        var refused = Assert.Throws<InvalidOperationException>(
            () => Fit(copies, new GMMOptions<double> { RegularizationCovariance = 0.0 }));
        Assert.Contains("RegularizationCovariance", refused.Message);
        Assert.Equal(1e-6, Fit(copies, new GMMOptions<double>()).Covariances?[0, 0, 0] ?? 0.0, 12);
    }

    private static Matrix<double> SeedData() => Matrix<double>(At("gaussianMixture"), "seedData");

    private static GMMOptions<double> Hard(int? seed) => new()
    {
        NumComponents = 5, RegularizationCovariance = 1e-2, InitMethod = GMMInitMethod.KMeansPlusPlus, Seed = seed,
    };

    private static GaussianMixtureModel<double> Fit(Matrix<double> data, GMMOptions<double> options)
    {
        var model = new GaussianMixtureModel<double>(options);
        model.Train(data);
        return model;
    }

    private static double[] ToArray(Matrix<double>? matrix) => Flat(matrix)?.ToArray() ?? Array.Empty<double>();

    private static Vector<double>? Flat(Matrix<double>? matrix) => matrix is null ? null : new Vector<double>(
        Enumerable.Range(0, matrix.Rows * matrix.Columns).Select(i => matrix[i / matrix.Columns, i % matrix.Columns]).ToArray());

    private static void AssertSameModel(
        GaussianMixtureModel<double> expected, GaussianMixtureModel<double> actual, Matrix<double> data)
    {
        Assert.Equal(expected.UsedSeed, actual.UsedSeed);
        Assert.Equal(expected.LowerBound, actual.LowerBound);
        Assert.Equal(expected.Weights?.ToArray(), actual.Weights?.ToArray());
        Assert.Equal(ToArray(expected.Means), ToArray(actual.Means));
        Assert.Equal(expected.Covariances?.ToArray(), actual.Covariances?.ToArray());
        Assert.Equal(Labels(expected.Predict(data)), Labels(actual.Predict(data)));
        Assert.Equal(expected.ScoreSamples(data).ToArray(), actual.ScoreSamples(data).ToArray());
        Assert.Equal(ToArray(expected.Sample(7)), ToArray(actual.Sample(7)));
    }
}
