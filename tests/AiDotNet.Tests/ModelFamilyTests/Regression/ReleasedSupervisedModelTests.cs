using AiDotNet.Classification.Ordinal;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

/// <summary>
/// Files saved by the published release 0.236.1 load and predict as that release did, although several models are fitted
/// or predict differently now. The mixed-effects model is the exception: that release gave rows without groups made-up
/// ones by their position, so its file is compared with the population part of that release's predictions. Files and predictions: ReferenceData/released_supervised.json, written by that release
/// (scripts/reference-fixtures/released_supervised).
/// </summary>
public class ReleasedSupervisedModelTests
{
    private const int Rows = 40;

    private static readonly Lazy<JObject> Fixture = new(() => JObject.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "ModelFamilyTests", "Regression", "ReferenceData", "released_supervised.json"))));

    private static IFullModel<T, Matrix<T>, Vector<T>> New<T>(string model) => model switch
    {
        nameof(GammaRegression<T>) => new GammaRegression<T>(new GammaRegressionOptions<T> { LegacyLinearPrediction = true }),
        nameof(InverseGaussianRegression<T>) => new InverseGaussianRegression<T>(
            new InverseGaussianRegressionOptions<T> { LegacyLinearPrediction = true }),
        nameof(PoissonRegression<T>) => new PoissonRegression<T>(),
        nameof(TweedieRegression<T>) => new TweedieRegression<T>(),
        nameof(NegativeBinomialRegression<T>) => new NegativeBinomialRegression<T>(
            new NegativeBinomialRegressionOptions<T> { LegacyLinearPrediction = true }),
        nameof(GeneralizedAdditiveModel<T>) => new GeneralizedAdditiveModel<T>(),
        nameof(BayesianRegression<T>) => new BayesianRegression<T>(),
        nameof(IsotonicRegression<T>) => new IsotonicRegression<T>(),
        nameof(BetaRegression<T>) => new BetaRegression<T>(),
        nameof(RidgeRegression<T>) => new RidgeRegression<T>(),
        nameof(LassoRegression<T>) => new LassoRegression<T>(),
        nameof(ElasticNetRegression<T>) => new ElasticNetRegression<T>(),
        nameof(PolynomialRegression<T>) => new PolynomialRegression<T>(),
        nameof(RobustRegression<T>) => new RobustRegression<T>(),
        nameof(MixedEffectsModel<T>) => new MixedEffectsModel<T>(),
        nameof(LocallyWeightedRegression<T>) => new LocallyWeightedRegression<T>(),
        nameof(GeneticAlgorithmRegression<T>) => new GeneticAlgorithmRegression<T>(new RegressionOptions<T> { Seed = 3 }),
        nameof(SymbolicRegression<T>) => new SymbolicRegression<T>(
            new SymbolicRegressionOptions { Seed = 3, PopulationSize = 50, MaxGenerations = 5 }),
        nameof(OrdinalLogisticRegression<T>) => new OrdinalLogisticRegression<T>(),
        _ => throw new ArgumentOutOfRangeException(nameof(model), model, "No such model."),
    };

    [Theory(Timeout = 120000)]
    [InlineData("GammaRegression")]
    [InlineData("InverseGaussianRegression")]
    [InlineData("PoissonRegression")]
    [InlineData("TweedieRegression")]
    [InlineData("NegativeBinomialRegression")]
    [InlineData("GeneralizedAdditiveModel")]
    [InlineData("BayesianRegression")]
    [InlineData("IsotonicRegression")]
    [InlineData("BetaRegression")]
    [InlineData("RidgeRegression")]
    [InlineData("LassoRegression")]
    [InlineData("ElasticNetRegression")]
    [InlineData("PolynomialRegression")]
    [InlineData("RobustRegression")]
    [InlineData("MixedEffectsModel")]
    [InlineData("LocallyWeightedRegression")]
    [InlineData("GeneticAlgorithmRegression")]
    [InlineData("SymbolicRegression")]
    [InlineData("OrdinalLogisticRegression")]
    public async Task AReleasedFile_PredictsAsTheReleaseDid(string name)
    {
        await Task.Yield();
        Verify<double>(name, "models", 1e-12);
    }

    [Fact(Timeout = 120000)]
    public async Task AReleasedFileInSinglePrecision_PredictsAsTheReleaseDid()
    {
        await Task.Yield();
        Verify<float>("OrdinalLogisticRegression", "single", 1e-6);
    }

    [Theory(Timeout = 120000)]
    [InlineData("GammaRegression")]
    [InlineData("InverseGaussianRegression")]
    [InlineData("NegativeBinomialRegression")]
    public async Task AReleasedFileThatDoesNotSayWhatItPredicts_AsksForTheSetting(string name)
    {
        await Task.Yield();
        IFullModel<double, Matrix<double>, Vector<double>> model = name switch
        {
            "GammaRegression" => new GammaRegression<double>(),
            "InverseGaussianRegression" => new InverseGaussianRegression<double>(),
            _ => new NegativeBinomialRegression<double>(),
        };
        byte[] file = Convert.FromBase64String(Fixture.Value["models"]?[name]?.Value<string>("file") ?? string.Empty);
        Assert.Contains("LegacyLinearPrediction", Assert.Throws<InvalidDataException>(() => model.Deserialize(file)).Message);
    }

    [Fact(Timeout = 120000)]
    public async Task AReleasedNegativeBinomialModel_SaysThatItPredictsLogarithms()
    {
        await Task.Yield();
        var model = New<double>("NegativeBinomialRegression");
        var source = Assert.IsAssignableFrom<ITrainingNoticeSource>(model);
        Assert.Empty(source.TrainingNotices);

        model.Deserialize(Convert.FromBase64String(
            Fixture.Value["models"]?["NegativeBinomialRegression"]?.Value<string>("file") ?? string.Empty));
        Assert.Contains("logarithm", Assert.Single(source.TrainingNotices));

        var x = new Matrix<double>(Rows, 2);
        var y = new Vector<double>(Rows);
        for (int i = 0; i < Rows; i++)
        {
            x[i, 0] = Math.Sin(i);
            x[i, 1] = Math.Cos(2 * i);
            y[i] = 20 + i % 7;
        }

        model.Train(x, y);
        Assert.Empty(source.TrainingNotices);
        Assert.All(model.Predict(x).ToArray(), count => Assert.InRange(count, 15, 30));
    }

    private static void Verify<T>(string name, string group, double tolerance)
    {
        var saved = Fixture.Value[group]?[name];
        Assert.NotNull(saved);
        int features = saved.Value<int>("features");
        double[] expected = saved["predictions"]?.Values<double>().ToArray() ?? Array.Empty<double>();
        byte[] file = Convert.FromBase64String(saved.Value<string>("file") ?? string.Empty);
        var x = new Matrix<T>(Rows, features);
        var y = new Vector<T>(Rows);
        for (int i = 0; i < Rows; i++)
        {
            for (int j = 0; j < features; j++)
            {
                x[i, j] = (T)Convert.ChangeType(4 + 3 * j + Math.Sin(0.37 * i + 1.3 * j) + 0.02 * i, typeof(T));
            }

            // Shares for beta regression, positive counts for the others.
            y[i] = (T)Convert.ChangeType(name == "BetaRegression" ? 0.2 + 0.1 * (i % 7) : 1 + i % 7, typeof(T));
        }

        // An instance that was fitted before must keep nothing of its own fit.
        var used = New<T>(name);
        used.Train(x, y);
        foreach (var model in new[] { New<T>(name), used })
        {
            model.Deserialize(file);
            AssertClose(expected, model.Predict(x), tolerance, "loaded");

            var again = New<T>(name);
            again.Deserialize(model.Serialize());
            AssertClose(expected, again.Predict(x), tolerance, "saved again");
            AssertClose(expected, model.Clone().Predict(x), tolerance, "cloned");
        }

        // A new fit replaces the old way to predict.
        used.Train(x, y);
        var fresh = New<T>(name);
        fresh.Train(x, y);
        AssertClose(fresh.Predict(x).ToArray().Select(v => Convert.ToDouble(v)).ToArray(), used.Predict(x), tolerance, "trained again");
    }

    private static void AssertClose<T>(double[] expected, Vector<T> actual, double tolerance, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            double value = Convert.ToDouble(actual[i]);
            Assert.True(Math.Abs(expected[i] - value) <= tolerance * Math.Max(1.0, Math.Abs(expected[i])),
                $"Row {i} ({what}): {value:R} instead of {expected[i]:R}.");
        }
    }
}
