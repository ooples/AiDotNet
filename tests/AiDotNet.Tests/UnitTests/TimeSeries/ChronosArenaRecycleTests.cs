using System;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.UnitTests.TimeSeries;

/// <summary>
/// ChronosFoundationModel trains inside the TensorArena that TimeSeriesModelBase.Train opens around TrainCore. Its
/// former tape-less training never reset that arena, so every Engine op took a fresh ring buffer that lived until
/// training ended (74 GB on an Ooples-sized fit). The arena's peak working set must stay bounded as the training set
/// grows, and recycling must not change what the model learns.
/// </summary>
public sealed class ChronosArenaRecycleTests
{
    private static ChronosFoundationModel<double> Train(int rows, int steps = 4)
    {
        var options = ChronosFoundationModelTests.Small(steps);
        options.Seed = 11;
        options.UseEarlyStopping = false;
        var model = new ChronosFoundationModel<double>(options);
        var x = new Matrix<double>(rows, 1);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++) { x[i, 0] = i; y[i] = Math.Sin(i * 0.2) + 0.01 * i; }
        model.Train(x, y);
        return model;
    }

    [Fact]
    [Trait("category", "unit")]
    public void ArenaPeak_DoesNotGrowWithTrainingSetSize()
    {
        // Every step trains on BatchSize windows of at most ContextLength values, however long the series is, so
        // more data must not grow the arena: 4x the rows, same peak.
        Train(240);
        long small = TensorArena.LastDisposedPeakBackingBytes;
        Train(960);
        long large = TensorArena.LastDisposedPeakBackingBytes;
        Assert.True(large <= small * 1.25 + 1_000_000,
            $"arena peak grew with the training set: {small:N0} bytes at 240 rows vs {large:N0} at 960 rows");
    }

    [Fact]
    [Trait("category", "unit")]
    public void Recycling_DoesNotChangeTheTrainedModel()
    {
        // The same seed trained twice in a row must forecast identically; a recycled tensor that something still
        // referenced (an aliased accumulator, a stale cache) would corrupt the second run's updates differently.
        var a = Train(120, steps: 6);
        var b = Train(120, steps: 6);
        var history = new Vector<double>(24);
        for (int i = 0; i < history.Length; i++) history[i] = Math.Sin(i * 0.2);
        var fa = a.Forecast(history, 3);
        var fb = b.Forecast(history, 3);
        for (int i = 0; i < 3; i++) Assert.Equal(fa[i], fb[i]);
        for (int i = 0; i < 3; i++) Assert.False(double.IsNaN(fa[i]) || double.IsInfinity(fa[i]));
    }

    private static long SamplingArenaPeak(int samples)
    {
        var configuration = new ChronosConfiguration(ContextLength: 12, PredictionLength: 8, NumTokens: 64, LowLimit: -15,
            HighLimit: 15, ModelDim: 16, FeedForwardDim: 32, KeyValueDim: 8, Heads: 2, Layers: 2, Dropout: 0,
            RelativeBuckets: 8, RelativeMaxDistance: 16, NumSamples: samples, Temperature: 1, TopK: 50, TopP: 1);
        var core = new ChronosT5<double>(AiDotNet.Tensors.Engines.AiDotNetEngine.Current,
            new System.Collections.Generic.List<AiDotNet.NeuralNetworks.Layers.LayerBase<double>>(), configuration);
        core.InitializeLikeReference(new Random(5));
        var context = new double[12];
        for (int i = 0; i < context.Length; i++) context[i] = Math.Sin(i * 0.4);

        // Inside an arena, as NeuralNetworkBase.Predict runs every forecast.
        using (TensorArena.Create())
        {
            var paths = core.SamplePaths(context, 8, new Random(3));
            Assert.Equal(samples, paths.Length);
        }
        return TensorArena.LastDisposedPeakBackingBytes;
    }

    [Fact]
    [Trait("category", "unit")]
    public void SamplingInsideAPredictArena_DoesNotGrowWithTheNumberOfSamples()
    {
        // Predict wraps the forecast in one arena that keeps every buffer until it returns, and sampling runs
        // NumSamples x PredictionLength decoder passes. Their tensors all stayed live: 3.4 GB for one forecast of the
        // default-sized model, which got the forecasting sweep's test host killed on shared CI runners. Four times
        // the samples must not grow the arena.
        long few = SamplingArenaPeak(2);
        long many = SamplingArenaPeak(8);
        Assert.True(many <= few * 1.25 + 1_000_000,
            $"the sampling arena grew with the samples: {few:N0} bytes for 2 vs {many:N0} for 8");
    }
}
