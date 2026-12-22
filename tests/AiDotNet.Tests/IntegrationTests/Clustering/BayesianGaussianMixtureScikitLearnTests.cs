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

/// <summary>
/// BayesianGaussianMixtureModel against scikit-learn 1.10.0 for both priors, every covariance type and every option.
/// </summary>
public class BayesianGaussianMixtureScikitLearnTests
{
    public static IEnumerable<object[]> Cases => Names("bayesianMixture.cases");

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task EveryCase_MatchesScikitLearn_Double(string name)
    {
        await Task.Yield();
        AssertMatches<double>(name, 1e-8);
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task EveryCase_MatchesScikitLearn_Float(string name)
    {
        await Task.Yield();
        AssertMatches<float>(name, 2e-4);
    }

    /// <summary>
    /// k-means finds the same groups from every seed, but in any order, and the reference has the result of one order. Its
    /// first fit in that order must match in everything.
    /// </summary>
    private static void AssertMatches<T>(string name, double tolerance)
    {
        var reference = Case("bayesianMixture.cases", name);
        var ops = MathHelper.GetNumericOperations<T>();
        var data = Matrix<T>(reference, "data");
        var rows = Matrix<T>(reference, "new");
        var means = Matrix<double>(reference, "means");
        var model = Enumerable.Range(0, 200).Select(seed =>
        {
            var candidate = new BayesianGaussianMixtureModel<T>(Options<T>(reference, seed));
            candidate.Train(data);
            return candidate;
        }).FirstOrDefault(candidate => candidate.Means is { } found && Enumerable.Range(0, means.Rows * means.Columns).All(i =>
            Math.Abs(ops.ToDouble(found[i / means.Columns, i % means.Columns]) - means[i / means.Columns, i % means.Columns]) < 0.05));
        Assert.NotNull(model);
        if (model is null) return;

        void Close(string field, Vector<T>? actual) => AssertClose(Numbers(reference, field), actual, tolerance, field);
        void CloseNumber(string field, double actual)
            => AssertClose(new[] { Number(reference, field) }, new Vector<double>(new[] { actual }), tolerance, field);

        Close("weights", model.Weights);
        AssertClose(means, model.Means, tolerance, "means");
        Close("covariances", model.Covariances is { } covariances ? new Vector<T>(covariances.ToArray()) : null);
        Close("precisions", model.Precisions is { } precisions ? new Vector<T>(precisions.ToArray()) : null);
        AssertClose(Matrix<double>(reference, "concentration"), model.WeightConcentration, tolerance, "concentration");
        Close("meanPrecision", model.MeanPrecision);
        Close("freedom", model.DegreesOfFreedom);
        CloseNumber("lowerBound", ops.ToDouble(model.LowerBound));
        Assert.Equal(Integers(reference, "labels"), Labels(model.Labels));
        Assert.Equal(Integers(reference, "labels"), Labels(model.Predict(data)));
        Assert.Equal(Integers(reference, "predicted"), Labels(model.Predict(rows)));
        AssertClose(Matrix<double>(reference, "probabilities"), model.PredictProba(rows), tolerance, "probabilities");
        Close("scoreSamples", model.ScoreSamples(rows));
        CloseNumber("score", ops.ToDouble(model.Score(data)));
        Close("predictive", model.PredictiveLogDensity(rows));
    }

    private static BayesianGMMOptions<T> Options<T>(JToken reference, int seed)
    {
        double? Optional(string field) => Has(reference, field) ? Number(reference, field) : null;
        return new BayesianGMMOptions<T>
        {
            Seed = seed,
            NumComponents = Integer(reference, "components"),
            CovarianceType = Text(reference, "covariance") switch
            {
                "full" => CovarianceType.Full,
                "tied" => CovarianceType.Tied,
                "diag" => CovarianceType.Diagonal,
                "spherical" => CovarianceType.Spherical,
                var other => throw new InvalidOperationException($"No covariance type for {other}."),
            },
            WeightConcentrationPriorType = Field(reference, "process").Value<bool>()
                ? WeightConcentrationPriorType.DirichletProcess
                : WeightConcentrationPriorType.DirichletDistribution,
            WeightConcentrationPrior = Optional("concentrationPrior"),
            MeanPrecisionPrior = Optional("meanPrecisionPrior"),
            DegreesOfFreedomPrior = Optional("freedomPrior"),
            MeanPrior = Has(reference, "meanPrior") ? Vector<T>(reference, "meanPrior") : null,
            CovariancePrior = Has(reference, "covariancePrior")
                ? new Tensor<T>(Vector<T>(reference, "covariancePrior").ToArray(), Integers(reference, "covariancePriorShape"))
                : null,
            MaxIterations = Integer(reference, "maxIterations"),
            Tolerance = Number(reference, "tolerance"),
            RegularizationCovariance = Number(reference, "regularization"),
        };
    }

    [Fact(Timeout = 120000)]
    public async Task Defaults_AreScikitLearns()
    {
        await Task.Yield();
        var options = new BayesianGMMOptions<double>();
        Assert.Equal(1, options.NumComponents);
        Assert.Equal(CovarianceType.Full, options.CovarianceType);
        Assert.Equal(1e-3, options.Tolerance);
        Assert.Equal(1e-6, options.RegularizationCovariance);
        Assert.Equal(100, options.MaxIterations);
        Assert.Equal(1, options.NumInitializations);
        Assert.Equal(GMMInitMethod.KMeans, options.InitMethod);
        Assert.Equal(WeightConcentrationPriorType.DirichletProcess, options.WeightConcentrationPriorType);
        Assert.Null(options.WeightConcentrationPrior);
        Assert.Null(options.MeanPrecisionPrior);
        Assert.Null(options.MeanPrior);
        Assert.Null(options.DegreesOfFreedomPrior);
        Assert.Null(options.CovariancePrior);
        Assert.False(options.WarmStart);
        Assert.Equal(0.0, options.MinimumWeight);
        Assert.Null(options.Seed);
    }

    /// <summary>
    /// The lower bounds, and the numbers of components in use, of 200 seeds against those of 1000 scikit-learn seeds, by the
    /// two-sample Kolmogorov-Smirnov statistic at the 0.1% level.
    /// </summary>
    [Theory(Timeout = 300000)]
    [InlineData("process", GMMInitMethod.KMeans, WeightConcentrationPriorType.DirichletProcess)]
    [InlineData("process-random", GMMInitMethod.Random, WeightConcentrationPriorType.DirichletProcess)]
    [InlineData("distribution", GMMInitMethod.KMeans, WeightConcentrationPriorType.DirichletDistribution)]
    public async Task SeededStarts_HaveScikitLearnsDistribution(string name, GMMInitMethod init, WeightConcentrationPriorType type)
    {
        await Task.Yield();
        var data = Matrix<double>(At("gaussianMixture"), "seedData");
        var reference = Case("bayesianMixture.seeds", name);
        var models = Enumerable.Range(0, 200).Select(seed => Fit(data, new BayesianGMMOptions<double>
        {
            NumComponents = 7, CovarianceType = CovarianceType.Diagonal, RegularizationCovariance = 1e-2, MaxIterations = 300,
            Seed = seed, InitMethod = init, WeightConcentrationPriorType = type,
        })).ToArray();
        AssertSameDistribution(Numbers(reference, "bounds"), models.Select(model => model.LowerBound).ToArray(), "bounds");
        AssertSameDistribution(
            Numbers(reference, "used"), models.Select(model => (double)(model.Weights?.Count(w => w > 0.02) ?? 0)).ToArray(), "used");
    }

    private static void AssertSameDistribution(double[] expected, double[] actual, string what)
    {
        // Rounded, because the same optimum differs in its last digits between the two libraries.
        double distance = expected.Concat(actual).Select(value => Math.Round(value, 5)).Distinct().Max(value =>
            Math.Abs(expected.Count(e => Math.Round(e, 5) <= value) / (double)expected.Length
                - actual.Count(a => Math.Round(a, 5) <= value) / (double)actual.Length));
        double critical = 1.95 * Math.Sqrt((expected.Length + actual.Length) / ((double)expected.Length * actual.Length));
        Assert.True(distance <= critical, $"{what}: Kolmogorov-Smirnov distance {distance:F4} exceeds {critical:F4}.");
    }

    [Theory(Timeout = 120000)]
    [InlineData(CovarianceType.Full)]
    [InlineData(CovarianceType.Tied)]
    [InlineData(CovarianceType.Diagonal)]
    [InlineData(CovarianceType.Spherical)]
    public async Task MinimumWeight_LeavesTheGroupsInTheData(CovarianceType type)
    {
        await Task.Yield();
        var data = Matrix<double>(At("gaussianMixture.apart"), "data");
        BayesianGMMOptions<double> Limited(double minimum) => new()
        {
            NumComponents = 8, CovarianceType = type, Seed = 2, MaxIterations = 1000, MinimumWeight = minimum,
        };
        var all = Fit(data, Limited(0.0));
        var reduced = Fit(data, Limited(0.02));

        Assert.Equal(8, all.NumClusters);
        Assert.Equal(8, all.Weights?.Length);
        double[] kept = (all.Weights ?? throw new InvalidOperationException("No weights.")).Where(w => w >= 0.02).ToArray();
        Assert.InRange(kept.Length, 3, 7);
        Assert.Equal(kept.Length, reduced.NumClusters);
        Assert.Equal((kept.Length, 2), (reduced.Means?.Rows ?? 0, reduced.Means?.Columns ?? 0));
        Assert.Equal(kept.Length, reduced.ClusterCenters?.Rows);
        Assert.Equal(1.0, reduced.Weights?.Sum() ?? 0.0, 12);
        Assert.Equal(kept.Length, reduced.PredictProba(data).Columns);
        Assert.Equal(kept.Length, Labels(reduced.Labels).Distinct().Count());
        // What is left describes the data as before.
        AssertClose(all.ScoreSamples(data).ToArray(), reduced.ScoreSamples(data), 0.02, "scores");
        AssertSameModel(reduced, Copy(reduced), data);

        // The heaviest component stays, whatever the limit.
        Assert.Equal(1, Fit(data, Limited(0.999)).NumClusters);
    }

    /// <summary>
    /// The predictive density must be a density: over a wide grid it sums to one, which point estimates with a wrong scale or
    /// wrong degrees of freedom would miss.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(CovarianceType.Full)]
    [InlineData(CovarianceType.Tied)]
    [InlineData(CovarianceType.Diagonal)]
    [InlineData(CovarianceType.Spherical)]
    public async Task PredictiveLogDensity_IntegratesToOne(CovarianceType type)
    {
        await Task.Yield();
        var data = Matrix<double>(At("gaussianMixture"), "seedData");
        var model = Fit(data, new BayesianGMMOptions<double> { NumComponents = 3, CovarianceType = type, Seed = 1 });
        const int steps = 400;
        const double width = 0.4;
        var grid = new Matrix<double>(steps * steps, 2);
        for (int i = 0; i < grid.Rows; i++)
        {
            grid[i, 0] = 3.5 + (i / steps - steps / 2) * width;
            grid[i, 1] = 3.5 + (i % steps - steps / 2) * width;
        }

        Assert.Equal(1.0, model.PredictiveLogDensity(grid).Sum(value => Math.Exp(value)) * width * width, 3);
    }

    [Theory(Timeout = 120000)]
    [InlineData(WeightConcentrationPriorType.DirichletProcess)]
    [InlineData(WeightConcentrationPriorType.DirichletDistribution)]
    public async Task SavedLoadedAndCloned_GiveTheSameModel(WeightConcentrationPriorType type)
    {
        await Task.Yield();
        var data = Matrix<double>(At("gaussianMixture"), "seedData");
        var model = new BayesianGaussianMixtureModel<double>(
            new BayesianGMMOptions<double> { NumComponents = 6, WeightConcentrationPriorType = type });
        Assert.Null(model.UsedSeed);
        model.Train(data);
        Assert.NotNull(model.UsedSeed);

        // Each comparison samples, and a copy starts sampling where a fresh fit does, so each gets its own fit.
        BayesianGaussianMixtureModel<double> Repeated() => Fit(data, new BayesianGMMOptions<double>
        {
            NumComponents = 6, WeightConcentrationPriorType = type, Seed = model.UsedSeed,
        });
        var loaded = Copy(model);
        var copy = Assert.IsType<BayesianGaussianMixtureModel<double>>(model.DeepCopy());
        var clone = Assert.IsType<BayesianGaussianMixtureModel<double>>(model.Clone());
        AssertSameModel(model, Repeated(), data);
        AssertSameModel(Repeated(), loaded, data);
        AssertSameModel(Repeated(), copy, data);
        AssertSameModel(Repeated(), clone, data);
    }

    [Fact(Timeout = 120000)]
    public async Task BuiltSavedAndLoaded_PredictsTheSame()
    {
        await Task.Yield();
        var data = Matrix<double>(At("gaussianMixture"), "seedData");
        BayesianGMMOptions<double> Options() => new() { NumComponents = 6, Seed = 3, MinimumWeight = 0.02 };
        var built = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new BayesianGaussianMixtureModel<double>(Options())).Build(data);
        Assert.Equal(Labels(Fit(data, Options()).Predict(data)), Labels(built.Predict(data)));

        string path = Path.GetTempFileName();
        try
        {
            built.SaveModel(path);
            var loaded = AiModelResult<double, Matrix<double>, Vector<double>>.LoadModel(
                path, _ => new BayesianGaussianMixtureModel<double>());
            Assert.Equal(Labels(built.Predict(data)), Labels(loaded.Predict(data)));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task WarmStart_GoesOnFromTheLastFit()
    {
        await Task.Yield();
        var data = Matrix<double>(At("gaussianMixture"), "seedData");
        BayesianGMMOptions<double> Limited(int iterations, bool warm) => new()
        {
            NumComponents = 4, Seed = 5, Tolerance = 0.0, MaxIterations = iterations, WarmStart = warm,
        };
        var steps = new BayesianGaussianMixtureModel<double>(Limited(1, warm: true));
        for (int i = 0; i < 6; i++) steps.Train(data);
        var whole = Fit(data, Limited(6, warm: false));
        Assert.Equal(whole.LowerBound, steps.LowerBound, 8);
        AssertClose((whole.Weights ?? throw new InvalidOperationException("No weights.")).ToArray(), steps.Weights, 1e-10, "weights");
        Assert.True(Fit(data, Limited(1, warm: false)).LowerBound < whole.LowerBound);
    }

    [Fact(Timeout = 120000)]
    public async Task InvalidOptionsAndData_AreRejected()
    {
        await Task.Yield();
        var data = Matrix<double>(At("gaussianMixture"), "seedData");
        foreach (var change in new Action<BayesianGMMOptions<double>>[]
        {
            o => o.NumComponents = 0, o => o.WeightConcentrationPrior = 0.0, o => o.WeightConcentrationPrior = double.NaN,
            o => o.MeanPrecisionPrior = -1.0, o => o.DegreesOfFreedomPrior = 1.0, o => o.DegreesOfFreedomPrior = double.NaN,
            o => o.MinimumWeight = -0.1, o => o.MinimumWeight = 1.0, o => o.MinimumWeight = double.NaN,
            o => o.WeightConcentrationPriorType = (WeightConcentrationPriorType)9,
            o => o.MeanPrior = new Vector<double>(3),
            o => o.MeanPrior = new Vector<double>(new[] { 1.0, double.NaN }),
            o => o.CovariancePrior = new Tensor<double>(new double[] { 1, 1 }, new[] { 2 }),
            o => o.CovariancePrior = new Tensor<double>(new double[] { 1, 2, 0, 1 }, new[] { 2, 2 }),
            o => o.CovariancePrior = new Tensor<double>(new double[] { 1, 2, 2, 1 }, new[] { 2, 2 }),
        })
        {
            var options = new BayesianGMMOptions<double> { NumComponents = 3, Seed = 1 };
            change(options);
            Assert.ThrowsAny<ArgumentException>(() => Fit(data, options));
        }

        var broken = data.Clone();
        broken[2, 0] = double.NaN;
        Assert.ThrowsAny<ArgumentException>(() => Fit(broken, new BayesianGMMOptions<double>()));
        var fitted = Fit(data, new BayesianGMMOptions<double>());
        Assert.ThrowsAny<ArgumentException>(() => fitted.PredictiveLogDensity(broken));
        Assert.ThrowsAny<ArgumentException>(() => fitted.PredictiveLogDensity(new Matrix<double>(2, 3)));
        Assert.Throws<InvalidOperationException>(() => new BayesianGaussianMixtureModel<double>().PredictiveLogDensity(data));
    }

    private static BayesianGaussianMixtureModel<double> Fit(Matrix<double> data, BayesianGMMOptions<double> options)
    {
        var model = new BayesianGaussianMixtureModel<double>(options);
        model.Train(data);
        return model;
    }

    private static BayesianGaussianMixtureModel<double> Copy(BayesianGaussianMixtureModel<double> model)
    {
        var loaded = new BayesianGaussianMixtureModel<double>();
        loaded.Deserialize(model.Serialize());
        return loaded;
    }

    private static void AssertSameModel(
        BayesianGaussianMixtureModel<double> expected, BayesianGaussianMixtureModel<double> actual, Matrix<double> data)
    {
        Assert.Equal(expected.UsedSeed, actual.UsedSeed);
        Assert.Equal(expected.NumClusters, actual.NumClusters);
        Assert.Equal(expected.LowerBound, actual.LowerBound);
        Assert.Equal(expected.Weights?.ToArray(), actual.Weights?.ToArray());
        Assert.Equal(expected.MeanPrecision?.ToArray(), actual.MeanPrecision?.ToArray());
        Assert.Equal(expected.DegreesOfFreedom?.ToArray(), actual.DegreesOfFreedom?.ToArray());
        Assert.Equal(Labels(expected.Predict(data)), Labels(actual.Predict(data)));
        Assert.Equal(expected.ScoreSamples(data).ToArray(), actual.ScoreSamples(data).ToArray());
        Assert.Equal(expected.PredictiveLogDensity(data).ToArray(), actual.PredictiveLogDensity(data).ToArray());
        Assert.Equal(expected.Sample(5).GetRow(4).ToArray(), actual.Sample(5).GetRow(4).ToArray());
    }
}
