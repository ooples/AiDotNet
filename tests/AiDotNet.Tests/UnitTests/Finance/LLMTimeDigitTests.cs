using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>LLMTime writes numbers as digits, samples their continuation and trains on the next-token cross-entropy.</summary>
[Collection("NonParallelIntegration")]
public class LLMTimeDigitTests
{
    private const int Context = 8;
    private const int Horizon = 2;

    private static LLMTimeOptions<double> Options(int samples = 5, double temperature = 1, int decimals = 1) => new()
    {
        ContextLength = Context, ForecastHorizon = Horizon, HiddenDimension = 16, NumLayers = 1, NumHeads = 2,
        NumDecimalPlaces = decimals, NumSamples = samples, Temperature = temperature, Seed = 3,
    };

    private static LLMTime<double> Model(
        LLMTimeOptions<double>? options = null, List<ILayer<double>>? layers = null, ILossFunction<double>? loss = null)
        => new(
            new NeuralNetworkArchitecture<double>(
                InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: Context, outputSize: Horizon, layers: layers) { RandomSeed = 5 },
            options ?? Options(),
            new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
                null, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.005 }),
            loss);

    /// <summary>The cycle 1, 2, 3, 4, one row per phase.</summary>
    private static (Tensor<double> Input, Tensor<double> Target) Cycle()
    {
        var input = new Tensor<double>(new[] { 4, Context, 1 });
        var target = new Tensor<double>(new[] { 4, Horizon });
        for (int row = 0; row < 4; row++)
        {
            for (int t = 0; t < Context; t++) input[row, t, 0] = 1 + (row + t) % 4;
            for (int t = 0; t < Horizon; t++) target[row, t] = 1 + (row + Context + t) % 4;
        }

        return (input, target);
    }

    [Fact]
    public void Numbers_AreWrittenAsInThePaper()
    {
        // The paper's example: "0.123, 1.23, 12.3, 123.0" becomes "1 2 , 1 2 3 , 1 2 3 0 , 1 2 3 0 0".
        const int s = DigitSerializer.Separator;
        var serializer = new DigitSerializer(2);
        var tokens = new List<int>();
        foreach (double value in new[] { 0.123, 1.23, 12.3, 123.0 }) serializer.Write(value, tokens);
        Assert.Equal(new[] { 1, 2, s, 1, 2, 3, s, 1, 2, 3, 0, s, 1, 2, 3, 0, 0, s }, tokens);

        tokens.Clear();
        foreach (double value in new[] { -0.5, 0.0, double.NaN }) serializer.Write(value, tokens);
        Assert.Equal(new[] { DigitSerializer.Minus, 5, 0, s, 0, s, DigitSerializer.Missing, s }, tokens);

        // Read back as the middle of [1.23, 1.24).
        Assert.Equal(1.235, serializer.Read(123, negative: false), 12);
        Assert.Equal(-1.235, serializer.Read(123, negative: true), 12);
    }

    [Fact]
    public void Scaler_MatchesAHandComputation()
    {
        // 0..4: shift 0 - 0.3 x 4 = -1.2; the 0.95 quantile is 3.8, so the scale is 5.
        var (shift, scale) = DigitSerializer.FitScaler(new[] { 3.0, 0, double.NaN, 4, 1, 2 });
        Assert.Equal(-1.2, shift, 12);
        Assert.Equal(5.0, scale, 12);
    }

    [Fact]
    public void CachedDecoding_MatchesTheFullForward()
    {
        var attention = new GroupedQueryAttentionLayer<double>(16, 8, 2, 2, useCausalMask: true);
        attention.ConfigurePositionalEncoding(PositionalEncodingType.Rotary, maxSequenceLength: 16);
        var block = new PreLNTransformerBlock<double>(8, 12, attention, null, gated: true);
        block.SetTrainingMode(false);
        var random = new Random(1);
        var sequence = new Tensor<double>(new[] { 1, 5, 8 });
        for (int i = 0; i < sequence.Length; i++) sequence.SetFlat(i, random.NextDouble() - 0.5);
        var full = block.Forward(sequence);

        Tensor<double> Part(int from, int count)
        {
            var part = new Tensor<double>(new[] { 1, count, 8 });
            for (int t = 0; t < count; t++)
                for (int d = 0; d < 8; d++) part[0, t, d] = sequence[0, from + t, d];
            return part;
        }

        var state = attention.CreateStepState();
        block.Step(Part(0, 3), state);
        // Two sequences continue the same prompt; both must match.
        var repeated = state.Repeat(2);
        for (int t = 3; t < 5; t++)
        {
            var next = new Tensor<double>(new[] { 2, 1, 8 });
            for (int row = 0; row < 2; row++)
                for (int d = 0; d < 8; d++) next[row, 0, d] = sequence[0, t, d];
            var output = block.Step(next, repeated);
            for (int row = 0; row < 2; row++)
                for (int d = 0; d < 8; d++) Assert.Equal(full[0, t, d], output[row, 0, d], 9);
        }
    }

    [Fact]
    public void Training_LearnsToContinueASeries()
    {
        var model = Model(Options(temperature: 0));
        var (input, target) = Cycle();
        model.Train(input, target);
        double first = model.GetFinancialMetrics()["LastLoss"];
        // An untrained model is close to guessing among the 13 tokens.
        Assert.InRange(first, 1.5, 5);
        for (int step = 0; step < 300; step++) model.Train(input, target);
        Assert.True(model.GetFinancialMetrics()["LastLoss"] < first / 3);

        // One decimal of a scale of 4 is 0.4, so a right digit is within half of that.
        var forecast = model.Predict(input);
        Assert.Equal(new[] { 4, Horizon }, forecast.Shape.ToArray());
        for (int row = 0; row < 4; row++)
            for (int t = 0; t < Horizon; t++) Assert.InRange(Math.Abs(forecast[row, t] - target[row, t]), 0, 0.41);
    }

    [Fact]
    public void Quantiles_AreTheSamplesQuantiles_AndTheMedianIsThePointForecast()
    {
        var model = Model(Options(samples: 9));
        var (input, _) = Cycle();
        var levels = new[] { 0.1, 0.5, 0.9 };
        var quantiles = model.Forecast(input, levels);
        var point = model.Predict(input);
        Assert.Equal(new[] { 4, Horizon, 3 }, quantiles.Shape.ToArray());
        for (int row = 0; row < 4; row++)
            for (int t = 0; t < Horizon; t++)
            {
                Assert.True(quantiles[row, t, 0] <= quantiles[row, t, 1] && quantiles[row, t, 1] <= quantiles[row, t, 2]);
                Assert.Equal(point[row, t], quantiles[row, t, 1], 12);
            }

        // The untrained model's samples differ, so the interval has a width; at temperature 0 they are all equal.
        Assert.Contains(Enumerable.Range(0, 4), row => quantiles[row, 0, 2] > quantiles[row, 0, 0]);
        var greedy = Model(Options(samples: 9, temperature: 0)).Forecast(input, levels);
        Assert.Equal(greedy[0, 0, 0], greedy[0, 0, 2], 12);
    }

    [Fact]
    public void SaveLoadAndClone_KeepTheForecast()
    {
        var model = Model();
        var (input, target) = Cycle();
        model.Train(input, target);
        var levels = new[] { 0.1, 0.9 };
        var expected = model.Forecast(input, levels).ToArray();
        var loaded = Model();
        loaded.Deserialize(model.Serialize());
        Assert.Equal(expected, loaded.Forecast(input, levels).ToArray());
        var clone = Assert.IsType<LLMTime<double>>(model.Clone());
        Assert.Equal(expected, clone.Forecast(input, levels).ToArray());
        clone.Train(input, target);
    }

    [Fact]
    public void AModelOfRawNumbers_IsRejectedOnLoad()
    {
        // The layers of earlier versions.
        var old = Model(layers: new List<ILayer<double>>
        {
            new ReshapeLayer<double>(new[] { Context, 1 }),
            new DenseLayer<double>(16, activationFunction: null),
            new FlattenLayer<double>(),
            new DenseLayer<double>(Horizon, activationFunction: null),
        });
        byte[] saved = old.Serialize();
        var error = Assert.Throws<InvalidOperationException>(() => Model().Deserialize(saved));
        Assert.Contains("train a new one", error.Message);
    }

    [Fact]
    public void AnotherLoss_IsRejected()
    {
        var (input, target) = Cycle();
        var model = Model(loss: new MeanSquaredErrorLoss<double>());
        Assert.Contains("cross-entropy", Assert.Throws<NotSupportedException>(() => model.Train(input, target)).Message);
    }
}
