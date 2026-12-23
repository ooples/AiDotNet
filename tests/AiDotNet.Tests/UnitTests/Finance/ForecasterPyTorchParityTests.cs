using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Finance.Forecasting.Neural;
using AiDotNet.Finance.Forecasting.Transformers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Models.Parameters;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// The five forecasting rows of benchmarks/AiDotNet.PyTorchParity against their PyTorch counterparts: with the same weights
/// they give the same forecast and loss, and one training step changes every weight tensor in the same way. The speed
/// comparison means nothing otherwise.
/// </summary>
/// <remarks>
/// The models have the benchmark's sizes (TimeSeriesRows.cs) in double precision, without dropout, whose random numbers
/// differ between the frameworks. export_forecaster_reference.py wrote forecaster_twins.txt and describes its format.
/// </remarks>
public class ForecasterPyTorchParityTests
{
    private const int Batch = 2, Window = 96, Horizon = 24, Channels = 7;

    /// <summary>The exporter's number stream: uniform numbers in [-1, 1] from x = 48271 x mod (2^31 - 1).</summary>
    private sealed class NumberStream
    {
        private long _state = 1;

        public double[] Next(int count)
        {
            var values = new double[count];
            for (int i = 0; i < count; i++)
            {
                _state = _state * 48271 % int.MaxValue;
                values[i] = 2.0 * _state / int.MaxValue - 1.0;
            }

            return values;
        }
    }

    /// <summary>One model's lines of the reference file, by their first word.</summary>
    private static ILookup<string, double[]> Reference(string model)
    {
        string path = Path.Combine(AppContext.BaseDirectory, "UnitTests", "Finance", "ReferenceData", "forecaster_twins.txt");
        return File.ReadLines(path)
            .SkipWhile(line => line != $"model {model}").Skip(1)
            .TakeWhile(line => !line.StartsWith("model ", StringComparison.Ordinal))
            .Select(line => line.Split(' '))
            .ToLookup(parts => parts[0], parts => parts.Skip(1).Select(v => double.Parse(v, CultureInfo.InvariantCulture)).ToArray());
    }

    private static ForecastingModelBase<double> Model(string name, IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>? optimizer)
    {
        var architecture = new NeuralNetworkArchitecture<double>(
            inputType: InputType.TwoDimensional, taskType: NeuralNetworkTaskType.Regression,
            inputHeight: Window, inputWidth: Channels, inputDepth: 1, outputSize: Horizon * Channels);
        return name switch
        {
            "patchtst" => new PatchTST<double>(architecture, optimizer, options: new PatchTSTOptions<double>
            {
                SequenceLength = Window, PredictionHorizon = Horizon, NumFeatures = Channels, PatchSize = 16, Stride = 8, NumLayers = 3,
                NumHeads = 16, ModelDimension = 128, FeedForwardDimension = 256, Dropout = 0, Seed = 1,
            }),
            "tsmixer" => new TSMixer<double>(architecture, new TSMixerOptions<double>
            {
                SequenceLength = Window, PredictionHorizon = Horizon, NumFeatures = Channels, NumBlocks = 2, FeedForwardDimension = 2048,
                Dropout = 0, Seed = 1,
            }, optimizer),
            "wavenet" => new WaveNet<double>(architecture, new WaveNetOptions<double>
            {
                LookbackWindow = Window, ForecastHorizon = Horizon, ResidualChannels = 24, SkipChannels = 32, DilationDepth = 7,
                NumStacks = 1, MuLawLevels = 256, NumSamples = 100, Seed = 7,                       // the exporter's SAMPLING_SEED
            }, optimizer),
            "deepstate" => new DeepState<double>(architecture, new DeepStateOptions<double>
            {
                LookbackWindow = Window, ForecastHorizon = Horizon, HiddenDimension = 40, NumRnnLayers = 2,
                SeasonalPeriods = new[] { 24, 168 }, SeasonalStepSizes = new[] { 1, 24 }, DropoutRate = 0, Seed = 1,
            }, optimizer),
            "tft" => new TFT<double>(architecture, new TemporalFusionTransformerOptions<double>
            {
                LookbackWindow = Window, ForecastHorizon = Horizon, HiddenSize = 128, NumAttentionHeads = 4, NumLayers = 1,
                DropoutRate = 0, QuantileLevels = new[] { 0.1, 0.5, 0.9 }, Seed = 1,
            }, optimizer),
            _ => throw new ArgumentOutOfRangeException(nameof(name), name, "Unknown model."),
        };
    }

    /// <summary>The trainable tensors, in the model's own order.</summary>
    private static List<double[]> Weights(ForecastingModelBase<double> model) => model.GetParameterStateChunks()
        .Where(chunk => chunk.Role == ParameterSlotRole.Trainable && chunk.Tensor.Length > 0)
        .Select(chunk => chunk.Tensor.ToArray()).ToList();

    private static void Fill(ForecastingModelBase<double> model, IReadOnlyList<double[]> weights)
    {
        int next = 0;
        var chunks = model.GetParameterStateChunks().Select(chunk =>
            chunk.Role == ParameterSlotRole.Trainable && chunk.Tensor.Length > 0
                ? new Tensor<double>(weights[next++], chunk.Tensor.Shape.ToArray())
                : chunk.Tensor.Clone()).ToList();
        model.SetParameterChunks(chunks);
    }

    private static void AssertClose(string what, IReadOnlyList<double> expected, IReadOnlyList<double> actual)
    {
        Assert.Equal(expected.Count, actual.Count);
        for (int i = 0; i < expected.Count; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-8, $"{what}[{i}]: PyTorch {expected[i]:R}, AiDotNet {actual[i]:R}");
    }

    /// <summary>
    /// The network never clips on top of the optimizer, and the default optimizer follows each official recipe: 0 is no
    /// clipping, and 10 stands in for GluonTS's bound of 10 on every element.
    /// </summary>
    [Theory]
    [InlineData("patchtst", 0)]
    [InlineData("tsmixer", 0)]
    [InlineData("wavenet", 10)]
    [InlineData("deepstate", 10)]
    [InlineData("tft", 0.01)]
    public void DefaultOptimizer_ClipsAsTheOfficialRecipe(string name, double norm)
    {
        var model = Model(name, null);

        Assert.Equal(0.0, model.MaxGradNormValue);
        var optimizer = Assert.IsAssignableFrom<GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>>>(model.TrainingOptimizer);
        Assert.Equal(norm, optimizer.TapeStepGradientClipNorm);
    }

    [Theory]
    [InlineData("patchtst", "sgd")]
    [InlineData("patchtst", "adamw")]
    [InlineData("tsmixer", "sgd")]
    [InlineData("tsmixer", "adamw")]
    [InlineData("wavenet", "sgd")]
    [InlineData("wavenet", "adamw")]
    [InlineData("deepstate", "sgd")]
    [InlineData("deepstate", "adamw")]
    [InlineData("tft", "sgd")]
    [InlineData("tft", "adamw")]
    public void SameWeights_GiveTheSameForecastLossAndTrainingStep(string name, string step)
    {
        var reference = Reference(name);
        // The rates of TimeSeriesRows.cs. The plain gradient step shows the gradient's size and direction in every tensor;
        // Adam's first step mostly shows its signs.
        double rate = name switch { "patchtst" or "tsmixer" => 1e-4, "wavenet" => 1e-2, _ => 1e-3 };
        IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>> optimizer = step == "sgd"
            ? new StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(null,
                new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
                {
                    InitialLearningRate = 1, EnableGradientClipping = true, MaxGradientNorm = 1,
                })
            : new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(null,
                new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>
                {
                    InitialLearningRate = rate, Beta1 = 0.9, Beta2 = 0.999, Epsilon = 1e-8, WeightDecay = 0,
                    EnableGradientClipping = true, MaxGradientNorm = 1,
                });

        var stream = new NumberStream();
        var weights = reference["tensor"].Select(t => stream.Next((int)t[0]).Select(u => t[1] + t[2] * u).ToArray()).ToList();
        Tensor<double> Series(int steps) => new(
            stream.Next(Batch * steps * Channels).Select(u => 1 + 0.5 * u).ToArray(), new[] { Batch, steps, Channels });
        Tensor<double> x = Series(Window), y = Series(Horizon);

        using var model = Model(name, optimizer);
        model.Predict(x);                                                       // creates the layers that wait for an input
        Assert.Equal(weights.Select(w => w.Length), Weights(model).Select(w => w.Length));
        Fill(model, weights);

        AssertClose("forecast", reference["forecast"].Select(v => v[0]).ToList(), model.Predict(x).ToArray());

        model.Train(x, y);
        AssertClose("loss", reference["loss"].Single(), new[] { model.GetLastLoss() });

        var after = Weights(model);
        var expected = reference[step].ToList();
        Assert.Equal(after.Count, expected.Count);
        var probes = weights.Select(w => stream.Next(w.Length)).ToList();
        for (int i = 0; i < after.Count; i++)
        {
            var change = after[i].Zip(weights[i], (a, b) => a - b).ToArray();
            double norm = Math.Sqrt(change.Sum(v => v * v)), sketch = change.Zip(probes[i], (v, p) => v * p).Sum();
            double tolerance = 1e-6 * expected[i][0] + 1e-10;
            Assert.True(
                Math.Abs(norm - expected[i][0]) <= tolerance && Math.Abs(sketch - expected[i][1]) <= tolerance * Math.Sqrt(change.Length),
                $"Tensor {i} of {change.Length} values changed differently: PyTorch norm {expected[i][0]:R}, sketch {expected[i][1]:R}; "
                + $"AiDotNet norm {norm:R}, sketch {sketch:R}.");
        }

        if (step == "adamw")
            AssertClose("trained forecast", reference["trained"].Select(v => v[0]).ToList(), model.Predict(x).ToArray());
    }
}
