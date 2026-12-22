using System;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Finance.Forecasting;
using AiDotNet.Finance.Forecasting.Neural;
using AiDotNet.Finance.Forecasting.Transformers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// The quantile forecasts of DeepState, TFT, TSMixer, WaveNet and PatchTST against hand-computed or SciPy values, their coverage
/// after training on data whose distribution is known, and their save and load.
/// </summary>
public class ForecasterQuantileTests
{
    private const BindingFlags Private = BindingFlags.Instance | BindingFlags.NonPublic;
    private static readonly double[] Levels = { 0.1, 0.5, 0.9 };

    private static NeuralNetworkArchitecture<double> Arch(int features) =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: features, outputSize: 0);

    private static Tensor<double> T(int[] shape, params double[] values) => new(values, shape);

    private static object? Call(object owner, string name, params object?[] args)
    {
        var method = owner.GetType().GetMethod(name, Private);
        Assert.NotNull(method);
        return method?.Invoke(owner, args);
    }

    private static double Objective(object model, Tensor<double> input, Tensor<double> target) =>
        Assert.IsAssignableFrom<ITrainingObjectiveProvider<double>>(model).EvaluateTrainingObjective(input, target);

    private static double Gaussian(Random random) =>
        Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());

    /// <summary>Independent draws: windows [batch, window, 1] and the values that follow them [batch, horizon, 1].</summary>
    private static (Tensor<double> X, Tensor<double> Y) Draws(Func<double> draw, int batch, int window, int horizon)
    {
        double[] Fill(int count) => Enumerable.Range(0, count).Select(_ => draw()).ToArray();
        return (T(new[] { batch, window, 1 }, Fill(batch * window)), T(new[] { batch, horizon, 1 }, Fill(batch * horizon)));
    }

    /// <summary>
    /// Trains on independent draws and checks that about 80% of new values fall between the 0.1 and 0.9 quantiles. The
    /// standard error over 600 values is under 0.02; the rest of the margin is for the short training.
    /// </summary>
    private static void AssertCoverage(ForecastingModelBase<double> model, Func<double> draw, int window, int horizon, int steps)
    {
        for (int step = 0; step < steps; step++)
        {
            var (x, y) = Draws(draw, 32, window, horizon);
            model.Train(x, y);
        }

        var (testX, testY) = Draws(draw, 600 / horizon, window, horizon);
        var quantiles = model.Forecast(testX, new[] { 0.1, 0.9 }).ToArray();
        var actual = testY.ToArray();
        double inside = actual.Where((v, i) => v >= quantiles[2 * i] && v <= quantiles[2 * i + 1]).Count() / (double)actual.Length;
        Assert.InRange(inside, 0.68, 0.92);
    }

    private static void AssertNonDecreasing(double[] values, int levels)
    {
        for (int i = 0; i < values.Length; i++)
            if (i % levels > 0)
                Assert.True(values[i] >= values[i - 1], $"The quantile at {i} is below the previous level: {values[i]} < {values[i - 1]}.");
    }

    private static void AssertRoundTrip(ForecastingModelBase<double> model, ForecastingModelBase<double> fresh, Tensor<double> x, double[] levels)
    {
        fresh.Deserialize(model.Serialize());
        Assert.Equal(model.Forecast(x, levels).ToArray(), fresh.Forecast(x, levels).ToArray());
        Assert.Equal(model.Forecast(x, null).ToArray(), fresh.Forecast(x, null).ToArray());
    }

    private static async Task AssertBuilds(ForecastingModelBase<double> model, Tensor<double> x, Tensor<double> y, int[] shape)
    {
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureDataLoader(new InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(x, y))
            .BuildAsync();

        var forecast = result.Predict(x);
        Assert.Equal(shape, forecast.Shape.ToArray());
        Assert.All(forecast.ToArray(), v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
    }

    // ---------- DeepState ----------

    private static DeepState<double> SmallDeepState(double learningRate = 0.001, bool structure = true) => new(
        Arch(1),
        new DeepStateOptions<double>
        {
            LookbackWindow = 8, ForecastHorizon = 3, HiddenDimension = 4, NumRnnLayers = 1, DropoutRate = 0,
            SeasonalPeriods = new[] { 4 }, UseTrend = structure, UseSeasonality = structure, Seed = 42, LearningRate = learningRate,
        });

    private static Tensor<double> Waves() => T(new[] { 2, 8, 1 },
        1.0, 2.0, 1.5, 0.5, 1.2, 2.2, 1.4, 0.6, 3.0, 3.5, 2.8, 2.4, 3.1, 3.6, 2.9, 2.5);

    [Fact]
    public void DeepState_ProjectsTheStateDistribution()
    {
        // Level, trend and one seasonal pair of period 4; NumPy: m <- F m, P <- F P F^T + g g^T, observed with noise 0.5
        // and offset 0.2.
        var model = SmallDeepState();
        var structure = Assert.IsAssignableFrom<ITuple>(Call(model, "StructureMatrices"));
        var covariance = new double[16];
        covariance[0] = 1.0;
        covariance[5] = 0.25;
        covariance[10] = covariance[15] = 0.64;

        var moments = Assert.IsAssignableFrom<ITuple>(Call(model, "Project",
            T(new[] { 1, 4 }, 1.0, 0.1, 0.5, -0.2), T(new[] { 1, 4, 4 }, covariance), T(new[] { 1, 1 }, 0.2),
            T(new[] { 1, 1 }, 0.5), T(new[] { 1, 4 }, 0.3, 0.1, 0.2, -0.15), structure[0], structure[1], true));

        var mean = Assert.IsType<Tensor<double>>(moments[0]).ToArray();
        var variance = Assert.IsType<Tensor<double>>(moments[1]).ToArray();
        Assert.Equal(new[] { 1.8, 1.2, 1.0 }, mean.Select(v => Math.Round(v, 12)).ToArray());
        Assert.Equal(new[] { 2.14, 3.25, 4.6225 }, variance.Select(v => Math.Round(v, 12)).ToArray());
    }

    [Fact]
    public void DeepState_QuantilesAreGaussianAroundThePointForecast()
    {
        var model = SmallDeepState();
        var x = Waves();

        var point = model.Forecast(x, null).ToArray();
        var forecast = model.Forecast(x, new[] { 0.1, 0.5, 0.9, 0.975 });
        var q = forecast.ToArray();

        Assert.Equal(new[] { 2, 3, 4 }, forecast.Shape.ToArray());
        AssertNonDecreasing(q, 4);
        for (int i = 0; i < point.Length; i++)
        {
            Assert.Equal(point[i], q[4 * i + 1], 12);
            Assert.Equal(q[4 * i + 2] - point[i], point[i] - q[4 * i], 9);
            // z(0.975) / z(0.9) = 1.959963984540054 / 1.2815515655446004.
            Assert.Equal(1.959963984540054 / 1.2815515655446004, (q[4 * i + 3] - point[i]) / (q[4 * i + 2] - point[i]), 8);
        }
    }

    [Fact]
    public void DeepState_IntervalsCoverTheDataAfterTraining()
    {
        var random = new Random(5);
        AssertCoverage(SmallDeepState(0.01, structure: false), () => 10 + 2 * Gaussian(random), 8, 3, 300);
    }

    [Fact]
    public void DeepState_SavesAndLoads()
        => AssertRoundTrip(SmallDeepState(), SmallDeepState(), Waves(), Levels);

    // ---------- TFT ----------

    private static TFT<double> SmallTft(double learningRate = 0.001, params double[] levels) => new(
        Arch(1),
        new TemporalFusionTransformerOptions<double>
        {
            LookbackWindow = 8, ForecastHorizon = 3, HiddenSize = 8, NumAttentionHeads = 2, NumLayers = 1, DropoutRate = 0,
            Seed = 42, LearningRate = learningRate, QuantileLevels = levels.Length == 0 ? new[] { 0.1, 0.5, 0.9 } : levels,
        });

    [Fact]
    public void Tft_ReturnsTheTrainedLevels()
    {
        var model = SmallTft();
        var x = Waves();

        var all = model.Forecast(x, Levels);
        var picked = model.Forecast(x, new[] { 0.9, 0.1 }).ToArray();
        var point = model.Forecast(x, null);

        Assert.Equal(new[] { 2, 3, 3 }, all.Shape.ToArray());
        Assert.Equal(new[] { 2, 3, 1 }, point.Shape.ToArray());
        var values = all.ToArray();
        for (int i = 0; i < point.Length; i++)
        {
            Assert.Equal(values[3 * i + 1], point.ToArray()[i], 12);
            Assert.Equal(values[3 * i + 2], picked[2 * i], 12);
            Assert.Equal(values[3 * i], picked[2 * i + 1], 12);
        }

        Assert.Contains("0.1", Assert.Throws<ArgumentException>(() => model.Forecast(x, new[] { 0.3 })).Message);
        Assert.Throws<ArgumentOutOfRangeException>(() => model.Forecast(x, new[] { 0.0 }));
    }

    [Fact]
    public void Tft_ObjectiveIsTheSummedPinballLoss()
    {
        var model = SmallTft();
        var x = Waves();
        var y = T(new[] { 2, 3, 1 }, 1.1, 2.1, 1.6, 3.2, 3.7, 3.0);
        var forecast = model.Forecast(x, Levels).ToArray();
        var target = y.ToArray();

        double expected = 0;
        for (int i = 0; i < target.Length; i++)
            for (int q = 0; q < 3; q++)
            {
                double error = target[i] - forecast[3 * i + q];
                expected += Math.Max(Levels[q] * error, (Levels[q] - 1) * error);
            }

        Assert.Equal(expected / target.Length, Objective(model, x, y), 9);
    }

    [Fact]
    public void Tft_RefusesLevelsItCannotTrain()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => SmallTft(0.001, 0.5, 1.0));
        Assert.Throws<ArgumentException>(() => new TFT<double>(
            Arch(1), new TemporalFusionTransformerOptions<double> { QuantileLevels = Array.Empty<double>() }));
    }

    [Fact]
    public void Tft_IntervalsCoverTheDataAfterTraining()
    {
        var random = new Random(6);
        AssertCoverage(SmallTft(0.01), () => 10 + 2 * Gaussian(random), 8, 3, 300);
    }

    [Fact]
    public void Tft_SavesAndLoads()
        => AssertRoundTrip(SmallTft(), SmallTft(), Waves(), Levels);

    // ---------- TSMixer ----------

    private static TSMixer<double> SmallTsMixer(bool counts, double learningRate = 0.001) => new(
        Arch(1),
        new TSMixerOptions<double>
        {
            SequenceLength = 8, PredictionHorizon = 3, NumFeatures = 1, FeedForwardDimension = 8, NumBlocks = 1, Dropout = 0,
            UseBatchNorm = false,
            Seed = 42, LearningRate = learningRate, UseNegativeBinomialOutput = counts,
        });

    private static Tensor<double> Sales() => T(new[] { 2, 8, 1 },
        3, 0, 5, 2, 4, 7, 1, 2, 40, 35, 52, 38, 41, 60, 33, 45);

    [Theory]
    // SciPy: nbinom.ppf(level, r, 1 / (1 + exp(logit))).
    [InlineData(2.5, 0.4, 0, 3, 8, 14)]
    [InlineData(0.3, 1.7, 0, 0, 5, 16)]
    [InlineData(40.0, -2.0, 2, 5, 9, 12)]
    [InlineData(0.01, 3.0, 0, 0, 0, 5)]
    public void NegativeBinomial_QuantilesMatchSciPy(double totalCount, double logit, double q05, double q50, double q90, double q99)
    {
        var actual = NegativeBinomialForecast<double>.Quantiles(
            T(new[] { 1 }, totalCount), T(new[] { 1 }, logit), new[] { 0.05, 0.5, 0.9, 0.99 });

        Assert.Equal(new[] { 1, 4 }, actual.Shape.ToArray());
        Assert.Equal(new[] { q05, q50, q90, q99 }, actual.ToArray());
    }

    [Fact]
    public void NegativeBinomial_CumulativeMatchesSciPy()
    {
        Assert.Equal(0.5583881310486618, NegativeBinomialForecast<double>.Cumulative(3, 2.5, 0.4), 10);
        Assert.Equal(0.2299552591282814, NegativeBinomialForecast<double>.Cumulative(3, 40.0, -2.0), 10);
    }

    [Fact]
    public void TSMixer_PointModelRefusesQuantilesAndNamesTheOption()
    {
        var error = Assert.Throws<NotSupportedException>(() => SmallTsMixer(counts: false).Forecast(Sales(), Levels));

        Assert.Contains("does not support quantile forecasting", error.Message, StringComparison.Ordinal);
        Assert.Contains("UseNegativeBinomialOutput", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void TSMixer_CountQuantilesAndObjectiveMatchItsDistribution()
    {
        var model = SmallTsMixer(counts: true);
        var x = Sales();
        var y = T(new[] { 2, 3, 1 }, 2, 0, 6, 41, 39, 55);

        var forecast = model.Forecast(x, Levels);
        var q = forecast.ToArray();
        Assert.Equal(new[] { 2, 3, 3 }, forecast.Shape.ToArray());
        AssertNonDecreasing(q, 3);
        Assert.All(q, v => Assert.Equal(Math.Floor(v), v));

        var distribution = Assert.IsAssignableFrom<ITuple>(Call(model, "CountDistribution", x));
        var mean = Assert.IsType<Tensor<double>>(distribution[0]).ToArray();
        var dispersion = Assert.IsType<Tensor<double>>(distribution[1]).ToArray();
        Assert.Equal(mean, model.Forecast(x, null).ToArray());

        // -log of the product form P(k) = prod_{j<k} (r + j) / (j + 1) x (1 - p)^r x p^k, with r = 1 / alpha.
        double loss = 0;
        var target = y.ToArray();
        for (int i = 0; i < target.Length; i++)
        {
            double r = 1 / dispersion[i], p = dispersion[i] * mean[i] / (1 + dispersion[i] * mean[i]);
            loss -= r * Math.Log(1 - p) + target[i] * Math.Log(p);
            for (int j = 0; j < target[i]; j++) loss -= Math.Log((r + j) / (j + 1));
        }

        model.Train(x, y);
        double recorded = Convert.ToDouble(model.GetFinancialMetrics()["LastTrainingLoss"]);
        Assert.Equal(loss / target.Length, recorded, 6);
    }

    [Theory]
    [InlineData(-1.0)]
    [InlineData(2.5)]
    public void TSMixer_CountTrainingRefusesOtherTargets(double value)
    {
        var y = T(new[] { 2, 3, 1 }, 2, 0, 6, 41, 39, value);
        Assert.Contains("counts", Assert.Throws<ArgumentException>(() => SmallTsMixer(counts: true).Train(Sales(), y)).Message);
    }

    [Fact]
    public void TSMixer_IntervalsCoverTheDataAfterTraining()
    {
        // Negative binomial with r = 4 and p = 5/7 (mean 10): geometric draws add up to one.
        var random = new Random(7);
        double Draw() => Enumerable.Range(0, 4).Sum(_ => Math.Floor(Math.Log(1 - random.NextDouble()) / Math.Log(5.0 / 7)));
        AssertCoverage(SmallTsMixer(counts: true, 0.01), Draw, 8, 3, 300);
    }

    [Fact]
    public void TSMixer_SavesAndLoads()
        => AssertRoundTrip(SmallTsMixer(counts: true), SmallTsMixer(counts: true), Sales(), Levels);

    // ---------- WaveNet ----------

    private static WaveNet<double> SmallWaveNet(
        int classes, MuLawScaling scaling, int samples = 100, double learningRate = 0.001, int features = 1) => new(
        Arch(features),
        new WaveNetOptions<double>
        {
            LookbackWindow = 4, ForecastHorizon = 2, ResidualChannels = 4, SkipChannels = 6, DilationDepth = 2, NumStacks = 2,
            DropoutRate = 0, Seed = 42, LearningRate = learningRate, MuLawLevels = classes, MuLawScaling = scaling,
            NumSamples = samples,
        });

    private static readonly double[] ClassProbabilities = { 0.1, 0.2, 0.4, 0.2, 0.1 };

    /// <summary>
    /// Five classes whose probabilities are the same at every step: all weights zero, and the output layer's biases, the
    /// model's last parameters, set to the log probabilities.
    /// </summary>
    private static WaveNet<double> FixedDistribution(int samples)
    {
        var model = SmallWaveNet(5, MuLawScaling.None, samples);
        model.Predict(new Tensor<double>(new[] { 1, 4, 1 }));
        var parameters = new Vector<double>(model.GetParameters().Length);
        for (int k = 0; k < 5; k++)
            parameters[parameters.Length - 5 + k] = Math.Log(ClassProbabilities[k]);
        model.SetParameters(parameters);
        return model;
    }

    [Fact]
    public void WaveNet_QuantilesAreThoseOfTheClassDistribution()
    {
        // With mu = 4 the classes stand for (5^|f| - 1) / 4 at f = -1, -0.5, 0, 0.5, 1. The cumulative probabilities are
        // 0.1, 0.3, 0.7, 0.9, 1, so each level below lies at least 0.05 inside its class.
        double half = (Math.Sqrt(5) - 1) / 4;
        var model = FixedDistribution(samples: 4000);
        var x = T(new[] { 1, 4, 1 }, 0, 0.3, -0.3, 1);

        var forecast = model.Forecast(x, new[] { 0.05, 0.2, 0.5, 0.8, 0.95 });

        Assert.Equal(new[] { 1, 2, 5 }, forecast.Shape.ToArray());
        var expected = new[] { -1, -half, 0, half, 1 };
        var actual = forecast.ToArray();
        for (int i = 0; i < actual.Length; i++)
            Assert.Equal(expected[i % 5], actual[i], 12);
        Assert.All(model.Forecast(x, null).ToArray(), v => Assert.Equal(0.0, v, 12));
    }

    [Fact]
    public void WaveNet_ObjectiveIsTheMeanCrossEntropyOfEveryStep()
    {
        // Classes of 0, 0.3, -0.3, 1 and the targets 0, 0: ln(1 + 4 x 0.3) / ln 5 = 0.4899 rounds to class 3 of 0..4, so
        // they are 2, 3, 1, 4, 2, 2.
        double loss = Objective(FixedDistribution(1), T(new[] { 1, 4, 1 }, 0, 0.3, -0.3, 1), T(new[] { 1, 2, 1 }, 0, 0));

        Assert.Equal(-(3 * Math.Log(0.4) + 2 * Math.Log(0.2) + Math.Log(0.1)) / 6, loss, 10);
    }

    [Fact]
    public void WaveNet_StepByStepRunEqualsTheFullRun()
    {
        var model = SmallWaveNet(16, MuLawScaling.None);
        var random = new Random(3);
        var values = Enumerable.Range(0, 2 * 9).Select(_ => 2 * random.NextDouble() - 1).ToArray();

        var full = Assert.IsType<Tensor<double>>(Call(model, "Logits", T(new[] { 2, 9, 1 }, values), null, null)).ToArray();

        // Kernel 2 and dilations 1, 2, 1, 2: each block keeps that many earlier steps.
        var history = new[] { 1, 2, 1, 2 }.Select(d => new Tensor<double>(new[] { 2, d, 4 })).ToArray();
        for (int t = 0; t < 9; t++)
        {
            var step = Assert.IsType<Tensor<double>>(Call(
                model, "Logits", T(new[] { 2, 1, 1 }, values[t], values[9 + t]), history, null)).ToArray();
            for (int row = 0; row < 2; row++)
                for (int k = 0; k < 16; k++)
                    Assert.Equal(full[(row * 9 + t) * 16 + k], step[row * 16 + k], 10);
        }
    }

    [Theory]
    [InlineData(MuLawScaling.StandardDeviation)]
    [InlineData(MuLawScaling.MaximumAbsolute)]
    public void WaveNet_ForecastFollowsTheUnitsOfTheInput(MuLawScaling scaling)
    {
        var model = SmallWaveNet(64, scaling);
        var window = new[] { 1.0, 2.0, 1.5, 0.5 };

        var small = model.Forecast(T(new[] { 1, 4, 1 }, window), Levels).ToArray();
        var large = model.Forecast(T(new[] { 1, 4, 1 }, window.Select(v => v * 1024).ToArray()), Levels).ToArray();

        for (int i = 0; i < small.Length; i++)
            Assert.Equal(small[i] * 1024, large[i], 6);
        AssertNonDecreasing(small, 3);
    }

    [Fact]
    public void WaveNet_ForecastsEachSeriesOnItsOwn()
    {
        var model = SmallWaveNet(16, MuLawScaling.StandardDeviation, features: 2);
        var first = new[] { 1.0, 2.0, 1.5, 0.5 };
        var second = new[] { 30.0, 10.0, 20.0, 25.0 };
        var both = T(new[] { 1, 4, 2 }, first.Zip(second, (a, b) => new[] { a, b }).SelectMany(v => v).ToArray());
        var swapped = T(new[] { 1, 4, 2 }, second.Zip(first, (a, b) => new[] { a, b }).SelectMany(v => v).ToArray());

        var forecast = model.Forecast(both, Levels);
        Assert.Equal(new[] { 1, 2, 6 }, forecast.Shape.ToArray());
        var q = forecast.ToArray();
        var s = model.Forecast(swapped, Levels).ToArray();
        for (int step = 0; step < 2; step++)
            for (int level = 0; level < 3; level++)
            {
                Assert.Equal(q[step * 6 + level], s[step * 6 + 3 + level], 10);
                Assert.Equal(q[step * 6 + 3 + level], s[step * 6 + level], 10);
            }
    }

    [Fact]
    public void WaveNet_LongForecastStartsWithTheShortOne()
    {
        var model = SmallWaveNet(16, MuLawScaling.StandardDeviation);
        var x = T(new[] { 1, 4, 1 }, 1.0, 2.0, 1.5, 0.5);

        var longer = model.AutoregressiveForecast(x, 5);

        Assert.Equal(new[] { 1, 5, 1 }, longer.Shape.ToArray());
        Assert.Equal(model.Forecast(x, null).ToArray(), longer.ToArray().Take(2).ToArray());
    }

    [Fact]
    public void WaveNet_IntervalsCoverTheDataAfterTraining()
    {
        var random = new Random(8);
        var model = new WaveNet<double>(Arch(1), new WaveNetOptions<double>
        {
            LookbackWindow = 16, ForecastHorizon = 3, ResidualChannels = 8, SkipChannels = 16, DilationDepth = 2, NumStacks = 1,
            DropoutRate = 0, Seed = 42, LearningRate = 0.01, MuLawLevels = 64,
        });
        AssertCoverage(model, () => 10 + 2 * Gaussian(random), 16, 3, 200);
    }

    [Fact]
    public void WaveNet_SavesAndLoads()
        => AssertRoundTrip(
            SmallWaveNet(16, MuLawScaling.StandardDeviation), SmallWaveNet(16, MuLawScaling.StandardDeviation),
            T(new[] { 1, 4, 1 }, 1.0, 2.0, 1.5, 0.5), Levels);

    [Fact]
    public void WaveNet_RefusesInvalidOptions()
    {
        Assert.Throws<ArgumentException>(() => SmallWaveNet(1, MuLawScaling.None));
        Assert.Throws<ArgumentException>(() => SmallWaveNet(16, MuLawScaling.None, samples: 0));
        Assert.Throws<ArgumentException>(() => new WaveNet<double>(Arch(1), new WaveNetOptions<double> { MuLawScalingRange = 0 }));
        Assert.Equal(64, new WaveNetOptions<double>(new WaveNetOptions<double> { MuLawLevels = 64 }).MuLawLevels);
    }

    // ---------- PatchTST ----------

    private static PatchTST<double> SmallPatchTst(
        ForecastDistribution output, ForecastInputScaling scaling = ForecastInputScaling.StandardDeviation, int features = 1,
        bool channelIndependent = true, double learningRate = 0.001) => new(
        Arch(features),
        options: new PatchTSTOptions<double>
        {
            SequenceLength = 8, PredictionHorizon = 3, NumFeatures = features, PatchSize = 4, Stride = 2, NumLayers = 1,
            NumHeads = 2, ModelDimension = 8, FeedForwardDimension = 16, Dropout = 0, Seed = 42, LearningRate = learningRate,
            ChannelIndependent = channelIndependent, DistributionOutput = output, InputScaling = scaling,
        });

    /// <summary>
    /// All parameters zero, so the head outputs zeros. squareplus(0) = 1: a Student-t has 3 degrees of freedom, location 0
    /// and scale 1; a normal has mean 0 and deviation 1; a negative binomial has count 1 and logit 0.
    /// </summary>
    private static PatchTST<double> ZeroPatchTst(
        ForecastDistribution output, ForecastInputScaling scaling, int features = 1, bool channelIndependent = true)
    {
        var model = SmallPatchTst(output, scaling, features, channelIndependent);
        model.SetParameters(new Vector<double>(model.GetParameters().Length));
        return model;
    }

    /// <summary>Mean 4.5, variance 5.25, mean absolute value 4.5.</summary>
    private static Tensor<double> OneToEight() => T(new[] { 1, 8, 1 }, 1, 2, 3, 4, 5, 6, 7, 8);

    private static readonly double WindowDeviation = Math.Sqrt(5.25 + 1e-5);

    [Theory]
    // SciPy: t.ppf(0.975, 3) and norm.ppf(0.975).
    [InlineData(ForecastDistribution.StudentT, 3.1824463052837078)]
    [InlineData(ForecastDistribution.Normal, 1.959963984540054)]
    public void PatchTst_ContinuousQuantilesMatchHuggingFace(ForecastDistribution output, double z)
    {
        var x = OneToEight();
        var levels = new[] { 0.025, 0.5, 0.975 };

        var standard = ZeroPatchTst(output, ForecastInputScaling.StandardDeviation);
        var q = standard.Forecast(x, levels);
        Assert.Equal(new[] { 1, 3, 3 }, q.Shape.ToArray());
        for (int step = 0; step < 3; step++)
        {
            Assert.Equal(4.5 - z * WindowDeviation, q.ToArray()[3 * step], 8);
            Assert.Equal(4.5, q.ToArray()[3 * step + 1], 8);
            Assert.Equal(4.5 + z * WindowDeviation, q.ToArray()[3 * step + 2], 8);
        }

        Assert.All(standard.Forecast(x, null).ToArray(), v => Assert.Equal(4.5, v, 10));
        Assert.Equal(4.5 * z, ZeroPatchTst(output, ForecastInputScaling.MeanAbsolute).Forecast(x, levels).ToArray()[2], 8);
        Assert.Equal(z, ZeroPatchTst(output, ForecastInputScaling.None).Forecast(x, levels).ToArray()[2], 8);
    }

    [Theory]
    // SciPy: t.logpdf(1.5, 3) and norm.logpdf(1.5).
    [InlineData(ForecastDistribution.StudentT, -2.1201204254943553)]
    [InlineData(ForecastDistribution.Normal, -2.0439385332046727)]
    public void PatchTst_LossSumsOverFeaturesLikeHuggingFace(ForecastDistribution output, double logDensity)
    {
        // Two copies of the series; every target sits 1.5 deviations above the mean, and the density of a stretched value
        // is divided by the deviation.
        var x = T(new[] { 1, 8, 2 }, Enumerable.Range(1, 8).SelectMany(v => new double[] { v, v }).ToArray());
        var y = T(new[] { 1, 3, 2 }, Enumerable.Repeat(4.5 + 1.5 * WindowDeviation, 6).ToArray());
        double expected = -2 * (logDensity - Math.Log(WindowDeviation));

        Assert.Equal(expected, Objective(ZeroPatchTst(output, ForecastInputScaling.StandardDeviation, 2), x, y), 8);
        Assert.Equal(expected, Objective(ZeroPatchTst(output, ForecastInputScaling.StandardDeviation, 2, false), x, y), 8);
    }

    [Fact]
    public void PatchTst_NegativeBinomialScalesItsLogits()
    {
        // Count 1 and logit log(4.5): a geometric distribution with mean 4.5 and p = 4.5 / 5.5, so
        // P(X <= k) = 1 - p^(k+1) and the smallest k at 0.9 is ceil(ln 0.1 / ln p) - 1 = 11.
        var model = ZeroPatchTst(ForecastDistribution.NegativeBinomial, ForecastInputScaling.MeanAbsolute);
        var x = OneToEight();

        Assert.All(model.Forecast(x, null).ToArray(), v => Assert.Equal(4.5, v, 9));
        Assert.Equal(new[] { 0.0, 3.0, 11.0 }, model.Forecast(x, Levels).ToArray().Take(3).ToArray());
        double p = 4.5 / 5.5;
        Assert.Equal(
            -(3 * Math.Log(1 - p) + 9 * Math.Log(p)) / 3, Objective(model, x, T(new[] { 1, 3, 1 }, 2, 0, 7)), 9);
        Assert.Throws<ArgumentException>(() => model.Train(x, T(new[] { 1, 3, 1 }, 2, 0.5, 7)));
    }

    [Fact]
    public void PatchTst_PointModelRefusesQuantilesAndNamesTheOption()
    {
        var error = Assert.Throws<NotSupportedException>(
            () => SmallPatchTst(ForecastDistribution.None).Forecast(OneToEight(), Levels));

        Assert.Contains("does not support quantile forecasting", error.Message, StringComparison.Ordinal);
        Assert.Contains("DistributionOutput", error.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(ForecastDistribution.StudentT, ForecastInputScaling.StandardDeviation)]
    [InlineData(ForecastDistribution.Normal, ForecastInputScaling.StandardDeviation)]
    [InlineData(ForecastDistribution.NegativeBinomial, ForecastInputScaling.MeanAbsolute)]
    public void PatchTst_IntervalsCoverTheDataAfterTraining(ForecastDistribution output, ForecastInputScaling scaling)
    {
        // Whole numbers near 40, so the negative binomial's coverage is not dominated by ties.
        var random = new Random(10);
        AssertCoverage(
            SmallPatchTst(output, scaling, learningRate: 0.003),
            () => Math.Max(0, Math.Round(40 + 8 * Gaussian(random))), 8, 3, 400);
    }

    [Theory]
    [InlineData(ForecastDistribution.StudentT)]
    [InlineData(ForecastDistribution.Normal)]
    [InlineData(ForecastDistribution.NegativeBinomial)]
    public void PatchTst_SavesLoadsAndKeepsLevelsInOrder(ForecastDistribution output)
    {
        var model = SmallPatchTst(output, features: 2);
        var x = T(new[] { 2, 8, 2 }, Enumerable.Range(0, 32).Select(i => 20 + 3 * Math.Sin(i)).ToArray());

        AssertRoundTrip(model, SmallPatchTst(output, features: 2), x, Levels);
        AssertNonDecreasing(model.Forecast(x, Levels).ToArray(), 3);
    }

    // ---------- Through the builder ----------

    [Theory(Timeout = 120000)]
    [InlineData("DeepState")]
    [InlineData("TFT")]
    [InlineData("WaveNet")]
    [InlineData("PatchTST")]
    public async Task Builder_TrainsAndPredicts(string name)
    {
        var random = new Random(9);
        ForecastingModelBase<double> model = name switch
        {
            "DeepState" => SmallDeepState(),
            "TFT" => SmallTft(),
            "PatchTST" => SmallPatchTst(ForecastDistribution.StudentT),
            _ => SmallWaveNet(16, MuLawScaling.StandardDeviation),
        };
        int window = name == "WaveNet" ? 4 : 8, horizon = name == "WaveNet" ? 2 : 3;
        var (x, y) = Draws(() => 10 + Gaussian(random), 40, window, horizon);

        await AssertBuilds(model, x, y, new[] { 40, horizon, 1 });
    }
}
