using System;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Data.Loaders;
using AiDotNet.Models.Results;
using AiDotNet.Optimizers;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Finance.Forecasting.Transformers;
using AiDotNet.Finance.Graph;
using AiDotNet.Finance.Probabilistic;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// Regression tests for the remaining forecaster items of #2999, #3004 and #3099: instance normalization that maps the
/// forecast back to the input's scale, conditioning on the latest observations, batched graph forecasters, and exact
/// distribution quantiles.
/// </summary>
[Collection("FusedTrainingSerial")]
public sealed class ForecasterScaleAndBatchRegressionTests
{
    private const double Golden = 0.7548776662466927;

    private static NeuralNetworkArchitecture<double> Arch(int inputs, int outputs) =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, NetworkComplexity.Simple, inputSize: inputs, outputSize: outputs);

    private static double Series(int t) => Math.Sin(0.3 + (Golden * t)) + (0.05 * t);

    private static Tensor<double> Rows(int rows, int length, Func<int, double> value) =>
        new(new[] { rows, length, 1 }, new Vector<double>(Enumerable.Range(0, rows * length).Select(value).ToArray()));

    private static double MaxAbsDiff(double[] a, double[] b) => a.Zip(b, (u, v) => Math.Abs(u - v)).Max();

    private static NeuralNetworkBase<double> Diffusion(string name) => name switch
    {
        "TSDiff" => new TSDiff<double>(Arch(1, 2), new TSDiffOptions<double>
        {
            SequenceLength = 16, ForecastHorizon = 2, HiddenDimension = 8, NumResidualBlocks = 1, NumDiffusionSteps = 4,
            NumSamples = 2, DropoutRate = 0, Seed = 3,
        }),
        "TimeDiff" => new TimeDiff<double>(Arch(1, 2), new TimeDiffOptions<double>
        {
            ContextLength = 16, ForecastHorizon = 2, HiddenDimension = 8, NumLayers = 1, DiffusionSteps = 4,
            DropoutRate = 0, Seed = 3,
        }),
        "CSDI" => new CSDI<double>(Arch(1, 16), new CSDIOptions<double>
        {
            SequenceLength = 16, HiddenDimension = 8, NumResidualLayers = 1, NumDiffusionSteps = 4, NumSamples = 2,
            NumHeads = 2, TimeEmbeddingDim = 8, FeatureEmbeddingDim = 4, DropoutRate = 0, Seed = 3,
        }),
        "MGTSD" => new MGTSD<double>(Arch(16, 2), new MGTSDOptions<double>
        {
            ContextLength = 16, ForecastHorizon = 2, HiddenDimension = 8, NumLayers = 1, NumHeads = 2, DiffusionSteps = 4,
            DropoutRate = 0, NumGranularities = 2, Seed = 3,
        }),
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };

    private static MOIRAI<double> Moirai(bool decoderOnly) => new(Arch(1, 8), new MOIRAIOptions<double>
    {
        ContextLength = 32, ForecastHorizon = 8, PatchSizes = new[] { 8 }, PatchSize = 8, HiddenDimension = 32,
        NumLayers = 2, NumHeads = 2, IntermediateSize = 32, NumMixtures = 3, NumQuantiles = 9, MultiTokenSteps = 2,
        DropoutRate = 0, UseDecoderOnly = decoderOnly, Seed = 3,
    });

    private static LagLlama<double> SmallLagLlama() => new(Arch(1, 8), new LagLlamaOptions<double>
    {
        ContextLength = 32, ForecastHorizon = 8, HiddenDimension = 32, NumLayers = 2, NumHeads = 2, IntermediateSize = 32,
        LagIndices = new[] { 1, 2, 3 }, DropoutRate = 0, Seed = 3,
    });

    [Fact]
    public async Task LagLlama_FittedReadoutSurvivesCloneAndFreshBuilderReload()
    {
        var model = SmallLagLlama();
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>();
        builder.ConfigureModel(model);
        builder.ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(model,
            new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = 0.0001, MaxIterations = 2, BatchSize = 2, Seed = 3
            }));
        var series = Rows(4, 32, Series);
        var targets = new Tensor<double>([4, 8], new Vector<double>(
            Enumerable.Range(0, 32).Select(i => Series(32 * (1 + i / 8) + i % 8)).ToArray()));
        using var result = await builder.ConfigureDataLoader(DataLoaders.FromTensors(series, targets)).BuildAsync();
        var input = Rows(1, 32, i => Series(128 + i));
        var expected = result.Predict(input).ToArray();
        Assert.Equal(8, expected.Length);
        Assert.All(expected, value => Assert.True(!double.IsNaN(value) && !double.IsInfinity(value)));
        using var copy = Assert.IsType<AiModelResult<double, Tensor<double>, Tensor<double>>>(result.Clone());
        Assert.Equal(expected, copy.Predict(input).ToArray());
        var bytes = result.Serialize();
        using var restored = new AiModelBuilder<double, Tensor<double>, Tensor<double>>().DeserializeModel(bytes);
        Assert.Equal(expected, restored.Predict(input).ToArray());
    }

    [Theory]
    [InlineData(32)]
    [InlineData(35)]
    public async Task LagLlama_BatchGradientIsMeanOfIndependentSeries(int length)
    {
        var model = SmallLagLlama();
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>();
        builder.ConfigureModel(model);
        builder.ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(model,
            new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = 0.0001, MaxIterations = 2, BatchSize = 2, Seed = 3
            }));

        double Observation(int row, int t) => row % 2 == 0 ? Series(t + 8 * row) : 6 - 2 * Series(t + 8 * row);
        Tensor<double> History(params int[] rows) =>
            Rows(rows.Length, length, i => Observation(rows[i / length], i % length));
        Tensor<double> Target(params int[] rows) => new(new[] { rows.Length, 8 }, new Vector<double>(
            rows.SelectMany(row => Enumerable.Range(length, 8).Select(t => Observation(row, t))).ToArray()));

        using var result = await builder.BuildAsync(History(0, 1, 2, 3), Target(0, 1, 2, 3), System.Threading.CancellationToken.None);
        var together = result.ComputeGradients(History(4, 5), Target(4, 5)).ToArray();
        var first = result.ComputeGradients(History(4), Target(4)).ToArray();
        var second = result.ComputeGradients(History(5), Target(5)).ToArray();
        var expected = first.Zip(second, (a, b) => (a + b) / 2).ToArray();
        Assert.Equal(expected.Length, together.Length);
        Assert.Contains(expected, value => Math.Abs(value) > 1e-6);
        double error = MaxAbsDiff(expected, together);
        Assert.True(error < 1e-9, $"Independent series gave different gradients in a batch (max error {error:R}).");

        var single = result.Predict(History(4)).ToArray();
        var other = result.Predict(History(5)).ToArray();
        Assert.Equal(single.Concat(other).ToArray(), result.Predict(History(4, 5)).ToArray());
        Assert.Equal(other.Concat(single).ToArray(), result.Predict(History(5, 4)).ToArray());
    }

    [Theory]
    [InlineData(32)]
    [InlineData(35)]
    public async Task LagLlama_OnlyReachableHistorySuppliesTheLagPrefix(int trainingLength)
    {
        var model = SmallLagLlama();
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>();
        builder.ConfigureModel(model);
        builder.ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(model,
            new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = 0.0001, MaxIterations = 2, BatchSize = 2, Seed = 3
            }));
        var targets = new Tensor<double>([4, 8], new Vector<double>(
            Enumerable.Range(0, 32).Select(i => Series(trainingLength * (1 + i / 8) + i % 8)).ToArray()));
        using var result = await builder.BuildAsync(Rows(4, trainingLength, Series), targets, System.Threading.CancellationToken.None);

        // Swap only the two oldest reachable observations. Their sum and second moment are
        // unchanged, so a difference must come from lagged tokens.
        static double History(int t) => t switch { 0 => -2, 1 => 2, _ => Series(140 + t) };
        var window = Rows(1, 35, History);
        var earlier = Rows(1, 37, i => i < 2 ? 10000 + i : History(i - 2));
        var swapped = Rows(1, 35, i => History(i < 2 ? 1 - i : i));
        var expected = result.Predict(window).ToArray();
        Assert.Equal(expected, result.Predict(earlier).ToArray());
        Assert.True(MaxAbsDiff(expected, result.Predict(swapped).ToArray()) > 1e-9);
        using var copy = Assert.IsType<AiModelResult<double, Tensor<double>, Tensor<double>>>(result.Clone());
        Assert.Equal(expected, copy.Predict(earlier).ToArray());
        using var restored = new AiModelBuilder<double, Tensor<double>, Tensor<double>>().DeserializeModel(result.Serialize());
        Assert.Equal(expected, restored.Predict(earlier).ToArray());
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(31)]
    [InlineData(32)]
    [InlineData(33)]
    [InlineData(34)]
    [InlineData(38)]
    public async Task LagLlama_LastTokenUsesTheCorrectObservationForEachSeries(int lag)
    {
        // With five identity layers the six channels pass through unchanged. The
        // two location parameters are channel 0 (current) and channel 3 (the tested lag).
        var layers = Enumerable.Range(0, 5).Select(_ => (ILayer<double>)new ActivationLayer<double>(
            (IActivationFunction<double>)new IdentityActivation<double>())).ToList();
        var architecture = new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, NetworkComplexity.Simple, inputSize: 1, outputSize: 2, layers: layers);
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>();
        builder.ConfigureModel(new LagLlama<double>(architecture, new LagLlamaOptions<double>
        {
            ContextLength = 32, ForecastHorizon = 2, HiddenDimension = 6, NumLayers = 1, NumHeads = 2,
            IntermediateSize = 6, LagIndices = new[] { 1, 2, lag, 3, 4 }, DropoutRate = 0, Seed = 3
        }));
        var target = new Tensor<double>([4, 2], new Vector<double>(
            Enumerable.Range(0, 8).Select(i => Series(32 * (1 + i / 2) - 1 - 3 * (i % 2))).ToArray()));
        using var result = await builder.BuildAsync(Rows(4, 32, Series), target, System.Threading.CancellationToken.None);

        foreach (int width in new[] { 35, 32, 33, 37 })
        {
            var predicted = result.Predict(Rows(2, width, t => Series(160 - width + t))).ToArray();
            Assert.Equal(4, predicted.Length);
            for (int row = 0; row < 2; row++)
            {
                int last = 159 + row * width;
                // A missing normalized lag is zero, which maps back to the series mean.
                double delayed = lag < width ? Series(last - lag) : Enumerable.Range(last - width + 1, width).Select(Series).Average();
                Assert.Equal(Series(last), predicted[2 * row], 12);
                Assert.Equal(delayed, predicted[2 * row + 1], 12);
            }
        }
    }

    // MG-TSD packed the window, the noised target and the diffusion step into a tensor outside the engine, so compiled
    // training repeated the first step's pack.
    [Fact]
    [Trait("category", "unit")]
    public void Mgtsd_compiled_training_sees_the_window_and_draw_of_each_step()
        => Video.VideoClipTrainingTests.AssertCompiledTrainingReadsEveryBatch(() => Diffusion("MGTSD"), Enumerable.Range(0, 4)
            .Select(k => (Rows(1, 16, t => Math.Sin((0.4 + (0.3 * k)) * t)), Rows(1, 2, t => Math.Sin((0.4 + (0.3 * k)) * (16 + t))))).ToArray());

    [Theory]
    [Trait("category", "unit")]
    [InlineData("TSDiff")]
    [InlineData("TimeDiff")]
    [InlineData("CSDI")]
    [InlineData("MGTSD")]
    public void Diffusion_forecast_follows_an_affine_change_of_the_input(string name)
    {
        // #3099: TSDiff, TimeDiff and CSDI normalized the window and returned the sampled future in normalized units,
        // so Predict(100x + 50) was off from 100 Predict(x) + 50 by 100 to 360. With RevIN (Kim et al. 2022) the
        // forecast is mapped back with the window's mean and standard deviation; only the 1e-5 variance floor remains.
        var model = Diffusion(name);
        model.SetTrainingMode(false);
        var y = model.Predict(Rows(1, 16, Series)).ToArray();
        var scaled = model.Predict(Rows(1, 16, t => (100 * Series(t)) + 50)).ToArray();

        double gap = MaxAbsDiff(scaled, y.Select(v => (100 * v) + 50).ToArray());
        Assert.True(gap < 0.05, $"{name}: |P(100x + 50) - (100 P(x) + 50)| = {gap}.");
    }

    [Theory]
    [Trait("category", "unit")]
    [InlineData("TSDiff")]
    [InlineData("CSDI")]
    [InlineData("MGTSD")]
    public void Diffusion_forecast_reads_the_latest_observations(string name)
    {
        // #3099: the conditioning slots took the FIRST HiddenDimension values of the window (8 of 16 here), so swapping
        // the two most recent observations left the forecast unchanged to the last bit.
        var model = Diffusion(name);
        model.SetTrainingMode(false);
        var y = model.Predict(Rows(1, 16, Series)).ToArray();
        var swapped = model.Predict(Rows(1, 16, t => t == 14 ? Series(15) : t == 15 ? Series(14) : Series(t))).ToArray();

        Assert.True(MaxAbsDiff(swapped, y) > 1e-4, $"{name}: swapping the last two observations did not move the forecast.");
    }

    [Fact]
    [Trait("category", "unit")]
    public void TSDiff_trains_each_example_of_a_batch_on_its_own_window()
    {
        // A [2, 16, 1] batch with [2, 2] targets was read as one 32-value series: one mean and std for both rows, and
        // the conditioning tail came from row 1 while the target came from row 0. Each example now conditions its own
        // draws on the latest 8 values of its own window, normalized with that window's statistics.
        var model = new TSDiff<double>(Arch(1, 2), new TSDiffOptions<double>
        {
            SequenceLength = 16, ForecastHorizon = 2, HiddenDimension = 8, NumResidualBlocks = 1, NumDiffusionSteps = 4,
            NumSamples = 2, DropoutRate = 0, Seed = 3, TrainingBatchSize = 3,
            UnconditionalProbability = 0,
        });
        Func<int, double> value = i => i < 16 ? Series(i) : (10 * Series(i - 16)) + 100;
        var input = Rows(2, 16, value);
        var target = new Tensor<double>(new[] { 2, 2 }, new Vector<double>(new[] { 1.0, 2, 3, 4 }));
        var define = typeof(TSDiff<double>).GetMethod("DefineTrainingObjectives", BindingFlags.NonPublic | BindingFlags.Instance)!;
        var objectives = (System.Collections.Generic.IReadOnlyList<AiDotNet.Training.TrainingObjective<double>>)
            define.Invoke(model, new object[] { input, target })!;
        var rows = objectives.Single().Data[0];
        Assert.Equal(2 * 3, rows.Shape[0]);
        Assert.Equal(2 * 3, objectives.Single().Data[1].Shape[0]);

        int width = rows.Shape[1];
        var packed = rows.ToArray();
        for (int e = 0; e < 2; e++)
        {
            var window = Enumerable.Range(0, 16).Select(t => value((e * 16) + t)).ToArray();
            double mean = window.Average();
            double std = Math.Sqrt(window.Select(v => (v - mean) * (v - mean)).Average() + 1e-5);
            for (int r = 0; r < 3; r++)
                for (int i = 0; i < 8; i++)
                    Assert.Equal((window[8 + i] - mean) / std, packed[(((e * 3) + r) * width) + 2 + i], 9);
        }
    }

    [Theory]
    [Trait("category", "unit")]
    [InlineData(true)]
    [InlineData(false)]
    public void Moirai_forecast_is_scale_equivariant_and_its_quantiles_repeat(bool decoderOnly)
    {
        // #3004 item 3: MOIRAI's forecast stayed in normalized units (off by about 135 at scale 100), and the encoder
        // variant drew its mixture quantiles from an unseeded sampler (two calls differed by 0.34). Quantiles of a
        // Gaussian mixture are now the exact roots of sum_k w_k Phi((q - mu_k) / sigma_k) = p.
        var model = Moirai(decoderOnly);
        model.SetTrainingMode(false);
        var x = Rows(1, 32, Series);
        var y = model.Forecast(x).ToArray();
        var scaled = model.Forecast(Rows(1, 32, t => (100 * Series(t)) + 50)).ToArray();
        Assert.True(MaxAbsDiff(scaled, y.Select(v => (100 * v) + 50).ToArray()) < 0.05);

        var levels = new[] { 0.1, 0.5, 0.9 };
        var first = model.Forecast(x, levels).ToArray();
        var second = model.Forecast(x, levels).ToArray();
        Assert.Equal(8 * levels.Length, first.Length);
        Assert.Equal(first, second);
        for (int h = 0; h < first.Length / 3; h++)
            Assert.True(first[h * 3] <= first[(h * 3) + 1] && first[(h * 3) + 1] <= first[(h * 3) + 2]);
    }

    [Fact]
    [Trait("category", "unit")]
    public void Moirai_instance_normalization_is_per_series()
    {
        // #3004 item 3. Reference: numpy 2.2.6, (y - y.mean(1)) / sqrt(y.var(1) + 1e-5) for each row.
        var model = Moirai(true);
        var y = new Tensor<double>(new[] { 2, 4 }, new Vector<double>(new[] { 1.0, 2, 4, 7, 10, 30, 20, 60 }));
        var expected = new[]
        {
            -1.09108841, -0.65465305, 0.21821768, 1.52752378, -1.06904495, 0.0, -0.53452248, 1.60356743,
        };
        var actual = model.ApplyInstanceNormalization(y).ToArray();
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 7);
    }

    [Fact]
    [Trait("category", "unit")]
    public void NonStationaryTransformer_normalizes_each_variable()
    {
        // #2999: the stationarization pooled every variable into one mean and standard deviation. Nonstationary
        // Transformer (Liu et al. 2022) normalizes each variable of each instance on its own. Reference: numpy 2.2.6,
        // (x - x.mean(0)) / sqrt(x.var(0) + 1e-5) over time for each variable.
        var model = new NonStationaryTransformer<double>(Arch(2, 2), new NonStationaryTransformerOptions<double>
        {
            SequenceLength = 4, PredictionHorizon = 2, NumFeatures = 2, LabelLength = 2, ModelDimension = 8,
            FeedForwardDimension = 8, NumHeads = 2, ProjectionDimension = 8, NumEncoderLayers = 1, NumDecoderLayers = 1,
            Dropout = 0,
        });
        var x = new Tensor<double>(new[] { 1, 4, 2 }, new Vector<double>(new[] { 1.0, 10, 2, 30, 4, 20, 7, 60 }));
        var expected = new[]
        {
            -1.09108841, -1.06904495, -0.65465305, 0.0, 0.21821768, -0.53452248, 1.52752378, 1.60356743,
        };
        var actual = model.ApplyInstanceNormalization(x).ToArray();
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 7);
    }

    [Fact]
    [Trait("category", "unit")]
    public void NonStationaryTransformer_custom_chain_normalizes_a_flat_window_as_its_forward_does()
    {
        // A custom layer chain reads a flat [1, 8] window as one series (one mean and std), so the instance
        // normalization the activation walk applies must do the same, not normalize the two variables apart.
        var layers = new System.Collections.Generic.List<AiDotNet.Interfaces.ILayer<double>>();
        foreach (int width in new[] { 4, 4, 2 })
            layers.Add(new AiDotNet.NeuralNetworks.Layers.DenseLayer<double>(width, (AiDotNet.Interfaces.IActivationFunction<double>)new AiDotNet.ActivationFunctions.IdentityActivation<double>()));
        var model = new NonStationaryTransformer<double>(
            new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
                NetworkComplexity.Simple, inputSize: 8, outputSize: 2, layers: layers),
            new NonStationaryTransformerOptions<double>
            {
                SequenceLength = 4, PredictionHorizon = 2, NumFeatures = 2, LabelLength = 2, ModelDimension = 8,
                FeedForwardDimension = 8, NumHeads = 2, ProjectionDimension = 8, NumEncoderLayers = 1,
                NumDecoderLayers = 1, Dropout = 0,
            });
        var values = new[] { 1.0, 10, 2, 30, 4, 20, 7, 60 };
        double mean = values.Average();
        double std = Math.Sqrt(values.Select(v => (v - mean) * (v - mean)).Average()) + 1e-5;
        var actual = model.ApplyInstanceNormalization(new Tensor<double>(new[] { 1, 8 }, new Vector<double>(values))).ToArray();
        for (int i = 0; i < values.Length; i++) Assert.Equal((values[i] - mean) / std, actual[i], 9);
    }

    [Fact]
    [Trait("category", "unit")]
    public void LagLlama_student_t_quantiles_are_exact()
    {
        // #3004 item 1: the Student-t quantile was a normal approximation scaled by sqrt(nu / (nu - 2)), 1.96 for the
        // 0.975 quantile at nu = 1. Reference: scipy 1.16.3, scipy.stats.t.ppf(q, nu).
        var model = SmallLagLlama();
        var sample = typeof(LagLlama<double>).GetMethod("SampleQuantiles", BindingFlags.NonPublic | BindingFlags.Instance,
            binder: null, new[] { typeof(Tensor<double>), typeof(double[]) }, modifiers: null)!;
        foreach (var (nu, q, reference) in new[] { (1.0, 0.975, 12.706204736432095), (2.5, 0.9, 1.7302509288071768), (30.0, 0.975, 2.0422724563012373) })
        {
            var head = new double[24];
            for (int h = 0; h < 8; h++) { head[3 * h] = 0; head[(3 * h) + 1] = 1; head[(3 * h) + 2] = nu; }
            var quantile = ((Tensor<double>)sample.Invoke(model, new object[] { new Tensor<double>(head, new[] { 1, 24 }), new[] { q } })!).ToArray()[0];
            Assert.Equal(reference, quantile, 8);
        }
    }

    [Fact]
    [Trait("category", "unit")]
    public void LagLlama_point_forecast_matches_predict_and_follows_the_input_scale()
    {
        // #3004 item 2: Forecast returned the raw head (location in normalized units) while Predict returned another
        // value (they differed by 0.94), and the location was never mapped back with the window's scale (off by 96 at
        // scale 100). GluonTS's Lag-Llama scales the location and scale back; nu = 2 + softplus keeps the variance finite.
        var model = SmallLagLlama();
        model.SetTrainingMode(false);
        var x = Rows(1, 32, Series);
        var forecast = model.Forecast(x).ToArray();
        Assert.True(MaxAbsDiff(forecast, model.Predict(x).ToArray()) < 1e-12);

        var scaled = model.Forecast(Rows(1, 32, t => (100 * Series(t)) + 50)).ToArray();
        Assert.True(MaxAbsDiff(scaled, forecast.Select(v => (100 * v) + 50).ToArray()) < 0.05);

        var bands = model.Forecast(x, new[] { 0.025, 0.1, 0.5, 0.9, 0.975 }).ToArray();
        Assert.Equal(8 * 5, bands.Length);
        for (int h = 0; h < bands.Length / 5; h++)
            for (int k = 1; k < 5; k++)
                Assert.True(bands[(h * 5) + k] >= bands[(h * 5) + k - 1], $"Quantiles cross at step {h}.");
    }

    [Fact]
    [Trait("category", "unit")]
    public void ScoreGrad_forecasts_each_row_of_a_batch()
    {
        // #2999: a [2, L, 1] batch came back as one [H] forecast.
        var model = new ScoreGrad<double>(Arch(1, 2), new ScoreGradOptions<double>
        {
            SequenceLength = 16, ForecastHorizon = 2, HiddenDimension = 8, NumLayers = 1, NumNoiseScales = 3,
            NumLangevinSteps = 3, NumSamples = 2, DropoutRate = 0, Seed = 3,
        });
        model.SetTrainingMode(false);
        var one = model.Predict(Rows(1, 16, Series)).ToArray();
        var two = model.Predict(Rows(2, 16, Series));

        Assert.Equal(new[] { 2, 2 }, two.Shape.ToArray());
        Assert.Equal(one, two.ToArray().Take(2).ToArray());
    }

    [Fact]
    [Trait("category", "unit")]
    public void Stgnn_batch_rows_are_independent_and_leave_no_state()
    {
        // #3099: two rows were read as one sample's features ([1, 2] out), and the lazily sized first layer was rebuilt
        // when a one-row call followed, so the same two-row call then answered differently (by 0.09).
        var model = new STGNN<double>(Arch(1, 2), new STGNNOptions<double>
        {
            SequenceLength = 16, ForecastHorizon = 2, NumNodes = 1, HiddenDimension = 8, NumSpatialLayers = 1,
            NumTemporalLayers = 1, DropoutRate = 0,
        });
        model.SetTrainingMode(false);
        var batch = model.Predict(Rows(2, 16, Series));
        var first = model.Predict(Rows(1, 16, Series)).ToArray();
        var second = model.Predict(Rows(1, 16, t => Series(t + 16))).ToArray();
        var again = model.Predict(Rows(2, 16, Series)).ToArray();

        Assert.Equal(new[] { 2, 2 }, batch.Shape.ToArray());
        Assert.Equal(batch.ToArray(), again);
        Assert.True(MaxAbsDiff(batch.ToArray(), first.Concat(second).ToArray()) < 1e-12);
    }

    [Fact]
    [Trait("category", "unit")]
    public void Mtgnn_batch_rows_are_independent_and_leave_no_state()
    {
        // #3099: as STGNN; after a one-row call the same two-row call moved by 4.0.
        var model = new MTGNN<double>(Arch(1, 2), new MTGNNOptions<double>
        {
            SequenceLength = 16, ForecastHorizon = 2, NumNodes = 1, HiddenDimension = 8, NodeEmbeddingDim = 4, NumLayers = 1,
            DropoutRate = 0, Seed = 3, NumSamples = 2,
        });
        model.SetTrainingMode(false);
        var batch = model.Predict(Rows(2, 16, Series));
        var first = model.Predict(Rows(1, 16, Series)).ToArray();
        var again = model.Predict(Rows(2, 16, Series)).ToArray();

        Assert.Equal(new[] { 2, 2 }, batch.Shape.ToArray());
        Assert.Equal(batch.ToArray(), again);
        Assert.True(MaxAbsDiff(batch.ToArray().Take(2).ToArray(), first) < 1e-12);
    }
}
