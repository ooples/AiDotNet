using System;
using AiDotNet.Models.Options;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.TimeSeries;

/// <summary>
/// NHiTSModel.Predict runs full-lookback rows (a shorter row is rejected, as PredictSingle rejects it: issue #2915)
/// as batched forwards in chunks. It must return exactly what PredictSingle returns row by row, including rows longer
/// than the lookback (per-row path) and a row count that spans more than one chunk.
/// </summary>
public sealed class NHiTSBatchedPredictTests
{
    [Theory]
    [InlineData(12, 17)]
    [InlineData(15, 17)]
    [InlineData(12, 1100)]
    [Trait("category", "unit")]
    public void BatchedPredict_MatchesPerRowPredictSingle(int windowLength, int rows)
    {
        var model = TrainedModel();

        var input = RandomWindows(windowLength + rows, rows, windowLength);

        var batched = model.Predict(input);
        Assert.Equal(input.Rows, batched.Length);
        for (int i = 0; i < input.Rows; i++)
        {
            double single = model.PredictSingle(input.GetRow(i));
            Assert.True(Math.Abs(single - batched[i]) <= 1e-12 * Math.Max(1, Math.Abs(single)),
                $"row {i}: batched {batched[i]:R} vs per-row {single:R}");
        }
    }

    // Rows shorter than the lookback (7 < 12) used to be replaced, every one, by the training-series tail and batched;
    // both paths now reject them (issue #2915) rather than answer for a window the caller did not pass.
    [Fact]
    [Trait("category", "unit")]
    public void ShortRows_AreRejected_ByBatchedAndPerRowPaths()
    {
        var model = TrainedModel();
        var input = RandomWindows(24, 17, 7);

        Assert.Throws<ArgumentException>(() => model.Predict(input));
        Assert.Throws<ArgumentException>(() => model.PredictSingle(input.GetRow(0)));
    }

    private static Matrix<double> RandomWindows(int seed, int rows, int windowLength)
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var input = new Matrix<double>(rows, windowLength);
        for (int i = 0; i < input.Rows; i++)
            for (int j = 0; j < windowLength; j++) input[i, j] = rng.NextDouble() * 2 - 1;
        return input;
    }

    private static NHiTSModel<double> TrainedModel()
    {
        var options = new NHiTSOptions<double>
        {
            LookbackWindow = 12, ForecastHorizon = 1, HiddenLayerSize = 32, Epochs = 3, BatchSize = 8, Seed = 3,
            PoolingKernelSizes = new[] { 5, 2, 1 },
        };
        var model = new NHiTSModel<double>(options);
        int n = 80;
        var trainX = new Matrix<double>(n, options.LookbackWindow);
        var trainY = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < options.LookbackWindow; j++) trainX[i, j] = Math.Sin((i + j) * 0.3);
            trainY[i] = Math.Sin((i + options.LookbackWindow) * 0.3) + 0.05 * Math.Cos(i);
        }
        model.Train(trainX, trainY);
        return model;
    }
}
