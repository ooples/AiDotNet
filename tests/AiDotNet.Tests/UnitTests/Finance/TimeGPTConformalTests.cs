using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>TimeGPT's quantiles are its forecast plus or minus a calibration error of the same forecast step.</summary>
[Collection("NonParallelIntegration")]
public class TimeGPTConformalTests
{
    private const int Context = 16;
    private const int Horizon = 2;

    private static TimeGPT<double> Model(bool useConformal = true, double? confidence = null)
        => new(
            new NeuralNetworkArchitecture<double>(
                InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: Context, outputSize: Horizon) { RandomSeed = 5 },
            new TimeGPTOptions<double>
            {
                ContextLength = Context, ForecastHorizon = Horizon, HiddenDimension = 8, NumLayers = 1, NumHeads = 2,
                DropoutRate = 0, Seed = 3, UseConformalPrediction = useConformal,
                ConfidenceLevel = confidence ?? new TimeGPTOptions<double>().ConfidenceLevel,
            });

    private static Tensor<double> Window(Random random)
    {
        var window = new Tensor<double>(new[] { 1, Context, 1 });
        for (int t = 0; t < Context; t++) window[0, t, 0] = 2 * random.NextDouble() - 1;
        return window;
    }

    /// <summary>Calibrates with actual values that miss the forecast by the given error at each step.</summary>
    private static void Calibrate(TimeGPT<double> model, Random random, IEnumerable<(double First, double Second)> errors)
    {
        var contexts = new List<Tensor<double>>();
        var actuals = new List<Tensor<double>>();
        foreach (var (first, second) in errors)
        {
            var context = Window(random);
            var forecast = model.Predict(context).ToArray();
            contexts.Add(context);
            actuals.Add(new Tensor<double>(new[] { Horizon }, new Vector<double>(new[] { forecast[0] + first, forecast[1] + second })));
        }

        model.CalibrateConformalPrediction(contexts, actuals);
    }

    [Fact]
    public void Quantiles_UseTheConformalRankOfEachStep()
    {
        var model = Model();
        var random = new Random(3);
        // Nine windows: absolute errors 1..9 at the first step, ten times that at the second, with mixed signs and order.
        Calibrate(model, random, new[] { -5.0, 1, -9, 3, 7, -2, 8, 4, -6 }.Select(e => (e, 10 * e)));

        var context = Window(random);
        var center = model.Predict(context).ToArray();
        var quantiles = model.Forecast(context, new[] { 0.1, 0.25, 0.5, 0.9 });
        Assert.Equal(new[] { 1, Horizon, 4 }, quantiles.Shape.ToArray());
        for (int t = 0; t < Horizon; t++)
        {
            double unit = t == 0 ? 1 : 10;
            // Coverage 0.8: ceil(10 x 0.8) = the 8th error. Coverage 0.5: the 5th.
            Assert.Equal(center[t] - 8 * unit, quantiles[0, t, 0], 8);
            Assert.Equal(center[t] - 5 * unit, quantiles[0, t, 1], 8);
            Assert.Equal(center[t], quantiles[0, t, 2], 8);
            Assert.Equal(center[t] + 8 * unit, quantiles[0, t, 3], 8);
        }

        // Coverage 0.98 would need the 10th of nine errors.
        Assert.Throws<ArgumentException>(() => model.Forecast(context, new[] { 0.99 }));
    }

    [Fact]
    public void Quantiles_CoverNewErrorsOfTheSameDistribution()
    {
        var model = Model();
        var random = new Random(9);
        double Error() => 2 * random.NextDouble() - 1;
        Calibrate(model, random, Enumerable.Range(0, 300).Select(_ => (Error(), 3 * Error())).ToList());
        var context = Window(random);
        var center = model.Predict(context).ToArray();
        var quantiles = model.Forecast(context, new[] { 0.1, 0.9 });
        for (int t = 0; t < Horizon; t++)
        {
            int inside = 0;
            for (int i = 0; i < 4000; i++)
            {
                double actual = center[t] + (t == 0 ? 1 : 3) * Error();
                if (actual >= quantiles[0, t, 0] && actual <= quantiles[0, t, 1]) inside++;
            }

            Assert.InRange(inside / 4000.0, 0.72, 0.88);
        }
    }

    [Fact]
    public void WithoutCalibration_QuantilesAreRejected()
    {
        var context = Window(new Random(3));
        Assert.Contains("CalibrateConformalPrediction",
            Assert.Throws<NotSupportedException>(() => Model().Forecast(context, new[] { 0.9 })).Message);
        Assert.Throws<NotSupportedException>(() => Model(useConformal: false).Forecast(context, new[] { 0.9 }));
    }

    [Fact]
    public void Intervals_UseTheConfiguredLevelUnlessTheCallNamesOne()
    {
        var random = new Random(3);
        var model = Model();
        Assert.Equal(0.95, model.ConfidenceLevel);
        Calibrate(model, random, Enumerable.Range(1, 19).Select(e => ((double)e, 10.0 * e)));
        var context = Window(random);
        var center = model.Predict(context).ToArray();

        // 19 windows: ceil(20 x 0.95) = the 19th error by default, ceil(20 x 0.8) = the 16th on request.
        AssertInterval(model.ForecastWithIntervals(context), 19);
        AssertInterval(model.ForecastWithIntervals(context, 0.8), 16);

        var configured = Model(confidence: 0.5);
        Calibrate(configured, new Random(3), Enumerable.Range(1, 19).Select(e => ((double)e, 10.0 * e)));
        AssertInterval(configured.ForecastWithIntervals(context), 10);

        void AssertInterval((Tensor<double> Forecast, Tensor<double> Lower, Tensor<double> Upper) interval, double error)
        {
            Assert.Equal(new[] { 1, Horizon }, interval.Lower.Shape.ToArray());
            for (int t = 0; t < Horizon; t++)
            {
                double unit = t == 0 ? 1 : 10;
                Assert.Equal(center[t], interval.Forecast[0, t], 8);
                Assert.Equal(center[t] - error * unit, interval.Lower[0, t], 8);
                Assert.Equal(center[t] + error * unit, interval.Upper[0, t], 8);
            }
        }
    }

    [Fact]
    public void Intervals_NameTheWindowsTheyNeed()
    {
        var model = Model();
        var random = new Random(3);
        Calibrate(model, random, Enumerable.Range(1, 18).Select(e => ((double)e, 2.0 * e)));
        Assert.Contains("at least 19 calibration windows; 18 were given",
            Assert.Throws<ArgumentException>(() => model.ForecastWithIntervals(Window(random))).Message);
        Assert.Throws<ArgumentOutOfRangeException>(() => model.ForecastWithIntervals(Window(random), 1.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => Model(confidence: 95));
        Assert.Throws<NotSupportedException>(() => Model().ForecastWithIntervals(Window(random)));
    }

    [Fact]
    public void SaveLoadAndClone_KeepTheConfidenceLevel()
    {
        var model = Model(confidence: 0.9);
        var loaded = Model();
        loaded.Deserialize(model.Serialize());
        Assert.Equal(0.9, loaded.ConfidenceLevel);
        Assert.Equal(0.9, Assert.IsType<TimeGPT<double>>(model.Clone()).ConfidenceLevel);
    }

    [Fact]
    public void LoadingAFileWithoutALevel_GivesTheDefaultOfItsTime()
    {
        // A payload ends with its declared state, [block][block length][marker]; without it, no level is stored.
        byte[] payload = Model(confidence: 0.8).Serialize();
        Assert.Equal(unchecked((int)0xA1D057A7), BitConverter.ToInt32(payload, payload.Length - 4));
        int block = BitConverter.ToInt32(payload, payload.Length - 8);
        var loaded = Model();
        loaded.Deserialize(payload.Take(payload.Length - 8 - block).ToArray());
        Assert.Equal(0.9, loaded.ConfidenceLevel);
    }

    [Fact]
    public void SaveLoadAndClone_KeepTheCalibration()
    {
        var levels = new[] { 0.2, 0.5, 0.8 };
        var model = Model();
        var random = new Random(3);
        Calibrate(model, random, Enumerable.Range(1, 9).Select(e => ((double)e, 2.0 * e)));
        var context = Window(random);
        var expected = model.Forecast(context, levels).ToArray();
        var loaded = Model();
        loaded.Deserialize(model.Serialize());
        Assert.Equal(expected, loaded.Forecast(context, levels).ToArray());
        Assert.Equal(expected, Assert.IsType<TimeGPT<double>>(model.Clone()).Forecast(context, levels).ToArray());
    }
}
