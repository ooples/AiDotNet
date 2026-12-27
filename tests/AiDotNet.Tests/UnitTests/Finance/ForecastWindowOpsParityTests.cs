using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Finance.Forecasting.Transformers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// Pins <see cref="ForecastWindowOps"/> to the element-by-element copies it replaced in the autoregressive
/// forecasters (Autoformer, Informer, DeepAR, TimesNet, TFT, Crossformer). The expected values, and the expected
/// exception types for out-of-range requests, come from those copies, written out below with plain loops.
/// </summary>
public class ForecastWindowOpsParityTests
{
    private static Tensor<T> Random<T>(int seed, params int[] shape)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var random = RandomHelper.CreateSeededRandom(seed);
        var data = new T[shape.Aggregate(1, (a, b) => a * b)];
        for (int i = 0; i < data.Length; i++) data[i] = ops.FromDouble(random.NextDouble() * 20.0 - 10.0);
        return new Tensor<T>(data, shape);
    }

    private static void AssertSame<T>(Tensor<T> expected, Tensor<T> actual)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        Assert.Equal(expected.ToArray(), actual.ToArray());
    }

    /// <summary>The copy every ShiftInputWithPredictions override ran.</summary>
    private static Tensor<T> ReferenceShift<T>(Tensor<T> input, Tensor<T> predictions, int length, int steps)
    {
        int batch = input.Shape[0], features = input.Shape[2];
        var shifted = new Tensor<T>(new[] { batch, length, features });
        int keep = length - steps;
        for (int b = 0; b < batch; b++)
        {
            for (int t = 0; t < keep; t++)
                for (int f = 0; f < features; f++) shifted[b, t, f] = input[b, t + steps, f];
            for (int t = 0; t < steps; t++)
                for (int f = 0; f < features; f++) shifted[b, keep + t, f] = predictions[b, t, f];
        }

        return shifted;
    }

    /// <summary>The copy every ConcatenatePredictions override ran.</summary>
    private static Tensor<T> ReferenceConcatenate<T>(List<Tensor<T>> predictions, int totalSteps, int features)
    {
        if (predictions.Count == 0)
            return new Tensor<T>(new[] { 1, totalSteps, features });
        int batch = predictions[0].Shape[0];
        var result = new Tensor<T>(new[] { batch, totalSteps, features });
        int step = 0;
        foreach (var prediction in predictions)
        {
            int add = Math.Min(prediction.Shape[1], totalSteps - step);
            for (int b = 0; b < batch; b++)
                for (int t = 0; t < add; t++)
                    for (int f = 0; f < features; f++) result[b, step + t, f] = prediction[b, t, f];
            step += add;
        }

        return result;
    }

    private static void ShiftMatches<T>(int batch, int inputLength, int length, int features, int steps, int[] predictionShape)
    {
        var input = Random<T>(1, batch, inputLength, features);
        var predictions = Random<T>(2, predictionShape);

        AssertSame(
            ReferenceShift(input, predictions, length, steps),
            ForecastWindowOps.ShiftWindow(input, predictions, length, steps));
    }

    [Theory]
    [InlineData(2, 8, 8, 3, 2, new[] { 2, 2, 3 })]   // the usual step
    [InlineData(2, 8, 8, 3, 2, new[] { 4, 5, 6 })]   // predictions larger than needed on every axis
    [InlineData(1, 8, 8, 1, 1, new[] { 1, 1, 1 })]
    [InlineData(3, 6, 6, 2, 6, new[] { 3, 6, 2 })]   // the whole window replaced
    [InlineData(3, 6, 6, 2, 0, new[] { 3, 4, 2 })]   // no movement
    [InlineData(3, 6, 6, 2, 0, new[] { 1, 1, 1 })]   // no movement: the predictions are never read
    [InlineData(2, 9, 6, 2, 2, new[] { 2, 2, 2 })]   // input longer than the window (TimesNet, TFT, Crossformer)
    [InlineData(2, 2, 6, 2, 6, new[] { 2, 6, 2 })]   // input shorter than the window, but none of it is kept
    public void ShiftWindow_MatchesTheElementCopy_Double(int batch, int inputLength, int length, int features, int steps, int[] predictionShape)
        => ShiftMatches<double>(batch, inputLength, length, features, steps, predictionShape);

    [Theory]
    [InlineData(2, 8, 8, 3, 3, new[] { 2, 4, 3 })]
    [InlineData(1, 5, 5, 2, 5, new[] { 1, 5, 2 })]
    public void ShiftWindow_MatchesTheElementCopy_Float(int batch, int inputLength, int length, int features, int steps, int[] predictionShape)
        => ShiftMatches<float>(batch, inputLength, length, features, steps, predictionShape);

    [Theory]
    [InlineData(2, 8, 8, 3, 9, new[] { 2, 9, 3 })]    // further than the window
    [InlineData(2, 8, 8, 3, -1, new[] { 2, 2, 3 })]   // backwards
    [InlineData(2, 4, 8, 3, 2, new[] { 2, 2, 3 })]    // input shorter than the window
    [InlineData(2, 8, 8, 3, 2, new[] { 1, 2, 3 })]    // predictions: too few batches
    [InlineData(2, 8, 8, 3, 2, new[] { 2, 1, 3 })]    // predictions: too few steps
    [InlineData(2, 8, 8, 3, 2, new[] { 2, 2, 2 })]    // predictions: too few features
    [InlineData(2, 8, 8, 3, 2, new[] { 2, 6 })]       // predictions: rank 2
    [InlineData(2, 8, 8, 3, 2, new[] { 2, 2, 3, 1 })] // predictions: rank 4
    public void ShiftWindow_OutOfRange_ThrowsWhatTheElementCopyThrew(int batch, int inputLength, int length, int features, int steps, int[] predictionShape)
    {
        var input = Random<double>(1, batch, inputLength, features);
        var predictions = Random<double>(2, predictionShape);

        var expected = Record.Exception(() => ReferenceShift(input, predictions, length, steps));
        var actual = Record.Exception(() => ForecastWindowOps.ShiftWindow(input, predictions, length, steps));

        var expectedType = Assert.IsAssignableFrom<Exception>(expected).GetType();
        Assert.IsType(expectedType, actual);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(2)]
    [InlineData(6)]
    public void ShiftWindow_ReturnsACopy(int steps)
    {
        // The window is fed back into the model; it must not alias the tensors it was built from
        var input = Random<double>(1, 2, 6, 2);
        var predictions = Random<double>(2, 2, 6, 2);
        double[] inputBefore = input.ToArray(), predictionsBefore = predictions.ToArray();

        var shifted = ForecastWindowOps.ShiftWindow(input, predictions, 6, steps);
        for (int b = 0; b < 2; b++)
            for (int t = 0; t < 6; t++)
                for (int f = 0; f < 2; f++) shifted[b, t, f] = 1234.5;

        Assert.Equal(inputBefore, input.ToArray());
        Assert.Equal(predictionsBefore, predictions.ToArray());
    }

    private static void ConcatenateMatches<T>(int totalSteps, int features, int[][] chunkShapes)
    {
        var chunks = chunkShapes.Select((shape, i) => Random<T>(10 + i, shape)).ToList();

        AssertSame(
            ReferenceConcatenate(chunks, totalSteps, features),
            ForecastWindowOps.ConcatenateLeadingSteps(chunks, totalSteps, features));
    }

    public static IEnumerable<object[]> ConcatenateCases()
    {
        // total steps, features, chunk shapes
        yield return new object[] { 6, 3, new[] { new[] { 2, 2, 3 }, new[] { 2, 2, 3 }, new[] { 2, 2, 3 } } };   // exact fit
        yield return new object[] { 5, 3, new[] { new[] { 2, 2, 3 }, new[] { 2, 2, 3 }, new[] { 2, 2, 3 } } };   // last chunk cut
        yield return new object[] { 3, 3, new[] { new[] { 2, 4, 3 }, new[] { 2, 4, 3 } } };                      // later chunks unused
        yield return new object[] { 9, 3, new[] { new[] { 2, 2, 3 }, new[] { 2, 3, 3 } } };                      // zero padded
        yield return new object[] { 4, 2, new[] { new[] { 2, 4, 2 } } };                                         // one chunk
        yield return new object[] { 4, 2, new[] { new[] { 2, 3, 5 }, new[] { 3, 3, 2 } } };                      // wider and deeper chunks
        yield return new object[] { 4, 2, new[] { new[] { 2, 0, 2 }, new[] { 2, 4, 2 } } };                      // an empty chunk
        yield return new object[] { 4, 2, Array.Empty<int[]>() };                                                // no chunks
        yield return new object[] { 0, 2, new[] { new[] { 2, 3, 2 } } };                                         // nothing requested
        yield return new object[] { 4, 2, new[] { new[] { 2, 4, 2 }, new[] { 1, 4, 1 } } };                      // a bad chunk that is never read
    }

    [Theory]
    [MemberData(nameof(ConcatenateCases))]
    public void ConcatenateLeadingSteps_MatchesTheElementCopy_Double(int totalSteps, int features, int[][] chunkShapes)
        => ConcatenateMatches<double>(totalSteps, features, chunkShapes);

    [Theory]
    [MemberData(nameof(ConcatenateCases))]
    public void ConcatenateLeadingSteps_MatchesTheElementCopy_Float(int totalSteps, int features, int[][] chunkShapes)
        => ConcatenateMatches<float>(totalSteps, features, chunkShapes);

    public static IEnumerable<object[]> BadConcatenateCases()
    {
        yield return new object[] { 6, 3, new[] { new[] { 2, 2, 3 }, new[] { 1, 2, 3 } } };      // too few batches
        yield return new object[] { 6, 3, new[] { new[] { 2, 2, 3 }, new[] { 2, 2, 2 } } };      // too few features
        yield return new object[] { 6, 3, new[] { new[] { 2, 2, 2 } } };                         // first chunk too narrow
        yield return new object[] { 6, 3, new[] { new[] { 2, 2 } } };                            // rank 2
        yield return new object[] { 6, 3, new[] { new[] { 2, 2, 3, 1 } } };                      // rank 4
    }

    [Theory]
    [MemberData(nameof(BadConcatenateCases))]
    public void ConcatenateLeadingSteps_OutOfRange_ThrowsWhatTheElementCopyThrew(int totalSteps, int features, int[][] chunkShapes)
    {
        var chunks = chunkShapes.Select((shape, i) => Random<double>(10 + i, shape)).ToList();

        var expected = Record.Exception(() => ReferenceConcatenate(chunks, totalSteps, features));
        var actual = Record.Exception(() => ForecastWindowOps.ConcatenateLeadingSteps(chunks, totalSteps, features));

        var expectedType = Assert.IsAssignableFrom<Exception>(expected).GetType();
        Assert.IsType(expectedType, actual);
    }

    [Fact]
    public void ConcatenateLeadingSteps_ReturnsACopy()
    {
        var chunk = Random<double>(3, 2, 4, 2);
        double[] before = chunk.ToArray();

        var forecast = ForecastWindowOps.ConcatenateLeadingSteps(new List<Tensor<double>> { chunk }, 4, 2);
        for (int b = 0; b < 2; b++)
            for (int t = 0; t < 4; t++)
                for (int f = 0; f < 2; f++) forecast[b, t, f] = 1234.5;

        Assert.Equal(before, chunk.ToArray());
    }

    [Theory]
    [InlineData(1, new[] { 1, 8 })]
    [InlineData(1, new[] { 8 })]
    [InlineData(1, new[] { 4, 2 })]
    [InlineData(2, new[] { 2, 8 })]
    [InlineData(2, new[] { 2, 4, 2 })]
    public void A_window_moves_on_by_the_newest_steps_of_any_forecast_layout(int batch, int[] shape)
    {
        const int features = 2;
        int perRow = shape.Aggregate(1, (a, b) => a * b) / batch;
        var forecast = new Tensor<double>(Enumerable.Range(100, batch * perRow).Select(v => (double)v).ToArray(), shape);
        foreach (int length in new[] { 3, 4, 6 })
        {
            var window = new Tensor<double>(
                Enumerable.Range(0, batch * length * features).Select(v => (double)v).ToArray(), new[] { batch, length, features });
            int steps = 5;
            var leading = ForecastWindowOps.LeadingSteps(forecast, window, ref steps, features);
            Assert.Equal(4, steps);
            Assert.Equal(new[] { batch, 4, features }, leading.Shape.ToArray());

            double[] moved = ForecastWindowOps.MoveWindow(window, forecast, length, steps, features).ToArray();
            double[] expected = Enumerable.Range(0, batch).SelectMany(row =>
                window.ToArray().Skip(row * length * features).Take(length * features)
                    .Concat(forecast.ToArray().Skip(row * perRow).Take(perRow)).Skip(perRow)).ToArray();
            Assert.Equal(expected, moved);
        }
    }

    /// <summary>
    /// A row of a batch is forecast as if it were alone, with and without instance normalization, and also when the
    /// network forecasts more or fewer steps than the horizon by which the window moves on.
    /// </summary>
    [Theory]
    [InlineData("FEDformer", 3, 4, false)]
    [InlineData("FEDformer", 9, 4, false)]
    [InlineData("FEDformer", 9, 4, true)]
    [InlineData("FEDformer", 9, 6, false)]
    [InlineData("FEDformer", 9, 3, true)]
    [InlineData("ITransformer", 3, 4, false)]
    [InlineData("ITransformer", 9, 4, true)]
    [InlineData("ITransformer", 9, 6, false)]
    [InlineData("ITransformer", 9, 3, true)]
    [InlineData("PatchTST", 9, 4, true)]
    [InlineData("PatchTST", 9, 6, false)]
    [InlineData("PatchTST", 9, 3, true)]
    [InlineData("FEDformer", 9, 6, false, 4, true)]
    [InlineData("FEDformer", 9, 4, false, 4, true)]
    [InlineData("FEDformer", 45, 20, true, 20)]
    [InlineData("ITransformer", 45, 20, true, 20)]
    [InlineData("PatchTST", 45, 20, true, 20)]
    public void Every_row_of_a_batch_is_forecast_further_by_itself(
        string name, int steps, int forecastSteps, bool normalize, int horizon = 4, bool flat = false)
    {
        const int length = 16, features = 2;
        // FEDformer's own network always forecasts the horizon; custom layers need not.
        bool custom = name == "FEDformer" && (flat || forecastSteps != horizon);
        var architecture = new NeuralNetworkArchitecture<double>(InputType.TwoDimensional, NeuralNetworkTaskType.Regression,
            inputHeight: length, inputWidth: features, outputSize: custom ? forecastSteps * features : forecastSteps == horizon ? horizon * features : forecastSteps,
            layers: custom
                ? new List<ILayer<double>>
                {
                    new FlattenLayer<double>(), new DenseLayer<double>(8), new DenseLayer<double>(forecastSteps * features),
                    flat ? new DenseLayer<double>(forecastSteps * features) : new ReshapeLayer<double>(new[] { forecastSteps, features }),
                }
                : null);
        using ForecastingModelBase<double> model = name switch
        {
            "FEDformer" => new FEDformer<double>(architecture, options: new FEDformerOptions<double>
            {
                SequenceLength = length, LabelLength = 8, PredictionHorizon = horizon, NumFeatures = features, ModelDimension = 8, NumHeads = 2,
                NumEncoderLayers = 1, NumDecoderLayers = 1, FeedForwardDimension = 16, NumModes = 4, MovingAverageKernel = 3, Dropout = 0,
                UseInstanceNormalization = normalize, Seed = 3
            }),
            "PatchTST" => new PatchTST<double>(architecture, options: new PatchTSTOptions<double>
            {
                SequenceLength = length, PredictionHorizon = horizon, NumFeatures = features, PatchSize = 4, Stride = 2, ModelDimension = 8,
                NumHeads = 2, NumLayers = 1, FeedForwardDimension = 16, Dropout = 0, UseInstanceNormalization = normalize, Seed = 3
            }),
            _ => new ITransformer<double>(architecture, options: new ITransformerOptions<double>
            {
                SequenceLength = length, PredictionHorizon = horizon, NumFeatures = features, ModelDimension = 8, NumHeads = 2, NumLayers = 1,
                FeedForwardDimension = 16, AttentionDropout = 0, Dropout = 0, UseInstanceNormalization = normalize, Seed = 3
            }),
        };
        var input = Random<double>(5, 2, length, features);
        for (int t = 0; t < length; t++) input[1, t, 0] += 50;
        Tensor<double> Row(Tensor<double> batch, int row) => new(
            batch.ToArray().Skip(row * length * features).Take(length * features).ToArray(), new[] { 1, length, features });

        double[] together = model.AutoregressiveForecast(input, steps).ToArray();
        double[] apart = Enumerable.Range(0, 2).SelectMany(row => model.AutoregressiveForecast(Row(input, row), steps).ToArray()).ToArray();
        Assert.Equal(2 * steps * features, together.Length);
        Assert.Equal(apart.Length, together.Length);
        for (int i = 0; i < apart.Length; i++) Assert.Equal(apart[i], together[i], 9);
        AssertAWindowWithoutABatchIsForecastTheSame(model, Row(input, 0), steps);

        // The steps after the first piece come from the window that the piece has moved on, not from the piece itself.
        int first = Math.Min(steps, Math.Min(horizon, forecastSteps));
        if (first == steps) return;
        double[] window = Row(input, 0).ToArray().Concat(apart.Take(first * features)).Skip(first * features).ToArray();
        double[] next = model.Forecast(new Tensor<double>(window, new[] { 1, length, features })).ToArray();
        for (int i = 0; i < Math.Min(first, steps - first) * features; i++) Assert.Equal(next[i], apart[(first * features) + i], 9);
    }

    [Theory]
    [InlineData("Autoformer", 3, 2)]
    [InlineData("Autoformer", 5, 2)]
    [InlineData("Autoformer", 25, 10)]
    [InlineData("Informer", 3, 2)]
    [InlineData("Informer", 5, 2)]
    [InlineData("Informer", 25, 10)]
    [InlineData("Crossformer", 5, 2)]
    [InlineData("Crossformer", 25, 10)]
    [InlineData("TimesNet", 5, 2)]
    [InlineData("TimesNet", 25, 10)]
    [InlineData("TFT", 5, 2)]
    [InlineData("TFT", 25, 10)]
    public void A_window_without_a_batch_axis_keeps_its_length(string name, int steps, int horizon)
    {
        const int length = 8, features = 3;
        var grid = new NeuralNetworkArchitecture<double>(InputType.TwoDimensional, NeuralNetworkTaskType.Regression,
            inputHeight: length, inputWidth: features, outputSize: name is "Crossformer" or "TimesNet" ? horizon : 0);
        using ForecastingModelBase<double> model = name switch
        {
            "Autoformer" => new Autoformer<double>(grid, new AutoformerOptions<double>
            {
                LookbackWindow = length, LabelLength = 1, ForecastHorizon = horizon, EmbeddingDim = 8, FeedForwardDim = 16, NumEncoderLayers = 1,
                NumDecoderLayers = 1, NumAttentionHeads = 2, MovingAverageKernel = 3, DropoutRate = 0, Seed = 3
            }),
            "Informer" => new Informer<double>(grid, new InformerOptions<double>
            {
                LookbackWindow = length, LabelLength = 1, ForecastHorizon = horizon, EmbeddingDim = 8, FeedForwardDim = 16, NumEncoderLayers = 1,
                NumDecoderLayers = 1, NumAttentionHeads = 2, DropoutRate = 0, Seed = 3
            }),
            "Crossformer" => new Crossformer<double>(grid, new CrossformerOptions<double>
            {
                SequenceLength = length, PredictionHorizon = horizon, NumFeatures = features, SegmentLength = 2, NumLayers = 1, NumHeads = 2,
                ModelDimension = 8, FeedForwardDimension = 16, Dropout = 0, AttentionDropout = 0, Seed = 3
            }),
            "TimesNet" => new TimesNet<double>(grid, new TimesNetOptions<double>
            {
                SequenceLength = length, PredictionHorizon = horizon, NumFeatures = features, ModelDimension = 8, FeedForwardDimension = 8,
                NumLayers = 1, TopK = 2, ConvKernelSize = 3, Dropout = 0, Seed = 3
            }),
            _ => new TFT<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
                inputSize: features, outputSize: features), new TemporalFusionTransformerOptions<double>
            {
                LookbackWindow = length, ForecastHorizon = horizon, HiddenSize = 8, NumAttentionHeads = 2, NumLayers = 1, DropoutRate = 0, Seed = 3
            }),
        };
        AssertAWindowWithoutABatchIsForecastTheSame(model, Random<double>(7, 1, length, features), steps);
    }

    private static void AssertAWindowWithoutABatchIsForecastTheSame(ForecastingModelBase<double> model, Tensor<double> window, int steps)
    {
        double[] expected = model.AutoregressiveForecast(window, steps).ToArray();
        double[] actual = model.AutoregressiveForecast(
            new Tensor<double>(window.ToArray(), new[] { window.Shape[1], window.Shape[2] }), steps).ToArray();
        Assert.Equal(steps * window.Shape[2], expected.Length);
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 9);
    }
}
