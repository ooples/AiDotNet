using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using Xunit;

namespace AiDotNetTests.UnitTests.Finance;

/// <summary>
/// Quantile forecasts past a model's horizon, on processes whose true quantiles are known. The model is a stand-in with
/// exact quantiles, so these test the sampling and not the training.
/// </summary>
public class ForecastPathSamplerTests
{
    private const int Horizon = 3;
    private static readonly double[] Levels = { 0.1, 0.5, 0.9 };
    private static readonly double[] FiveLevels = { 0.05, 0.25, 0.5, 0.75, 0.95 };
    private static readonly double[] SevenLevels = { 0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98 };

    private static double Z(double level) => StatisticalSpecialFunctions.InverseNormal(level);

    // x[t] = phi * x[t-1] + noise from x = last: the standard deviation after `steps` steps.
    private static double Deviation(double phi, int steps)
        => Math.Sqrt(Enumerable.Range(0, steps).Sum(j => Math.Pow(phi, 2 * j)));

    private static double[][] Forecast(double phi, double last, int steps, ForecastSamplingOptions options)
    {
        double[][] own = Enumerable.Range(1, Horizon)
            .Select(h => Levels.Select(level => Math.Pow(phi, h) * last + Deviation(phi, h) * Z(level)).ToArray()).ToArray();
        return ForecastPathSampler.Forecast(own, Levels, new[] { 0, 1, 2 }, steps, options,
            (paths, drawn) => paths.Select(path => Levels.Select(level => phi * path[drawn - 1] + Z(level)).ToArray()).ToArray());
    }

    [Theory]
    [InlineData(1.0)] // a random walk: the range grows with the square root of the step
    [InlineData(0.7)] // AR(1): it levels off
    public void TheRangeWidensAsTheProcessDoes(double phi)
    {
        const double last = 2;
        const int steps = 12;
        double[][] forecast = Forecast(phi, last, steps, new ForecastSamplingOptions { Samples = 20000, Seed = 4 });

        Assert.Equal(steps, forecast.Length);
        for (int step = Horizon + 1; step <= steps; step++)
        {
            double deviation = Deviation(phi, step), mean = Math.Pow(phi, step) * last;
            for (int q = 0; q < Levels.Length; q++)
            {
                double expected = mean + deviation * Z(Levels[q]);
                Assert.InRange(forecast[step - 1][q], expected - 0.06 * deviation, expected + 0.06 * deviation);
            }
        }
    }

    [Fact]
    public void UpToTheHorizonTheModelsOwnQuantilesAreReturned_AndTheModelIsNotRun()
    {
        double[][] own = { new[] { 1.0, 2, 3 }, new[] { 4.0, 5, 6 } };
        double[][] forecast = ForecastPathSampler.Forecast(own, Levels, new[] { 2, 0 }, 2, new ForecastSamplingOptions(),
            (_, _) => throw new InvalidOperationException("not needed"));
        Assert.Equal(new[] { 3.0, 1.0 }, forecast[0]);
        Assert.Equal(new[] { 6.0, 4.0 }, forecast[1]);
    }

    [Fact]
    public void TheSeedRepeatsAForecast_AndTheBatchSizeDoesNotChangeIt()
    {
        ForecastSamplingOptions Options(int? seed, int batch) => new() { Samples = 100, Seed = seed, MaxPathsPerBatch = batch };
        double[][] first = Forecast(1, 0, 6, Options(9, 256));
        Assert.Equal(first, Forecast(1, 0, 6, Options(9, 7)));
        Assert.NotEqual(first[5], Forecast(1, 0, 6, Options(10, 256))[5]);
        Assert.NotEqual(Forecast(1, 0, 6, Options(null, 256))[5], Forecast(1, 0, 6, Options(null, 256))[5]);
    }

    [Fact]
    public void EachPathIsStoredOnce_AndGrowsByOneValuePerStep()
    {
        const int steps = 9;
        double[][] own = Enumerable.Range(1, Horizon).Select(h => Levels.Select(level => h + Z(level)).ToArray()).ToArray();
        double[][]? first = null;
        var lengths = new List<int>();
        var before = new double[4][];
        ForecastPathSampler.Forecast(own, Levels, new[] { 1 }, steps, new ForecastSamplingOptions { Samples = 4, Seed = 2 }, (paths, drawn) =>
        {
            first ??= paths;
            for (int i = 0; i < 4; i++)
            {
                Assert.Same(first[i], paths[i]);
                if (before[i] is { } earlier) Assert.Equal(earlier, paths[i].Take(drawn - 1));
                before[i] = paths[i].Take(drawn).ToArray();
            }

            lengths.Add(drawn);
            return paths.Select(path => Levels.Select(level => path[drawn - 1] + Z(level)).ToArray()).ToArray();
        });

        Assert.Equal(Enumerable.Range(1, steps - 1), lengths);
    }

    private static double[] Read(double[] levels, double[] values, ForecastSamplingOptions options, params double[] at)
        => new ForecastQuantileFunction(levels, options).Values(values, at);

    [Fact]
    public void NormalQuantiles_AreReproducedEverywhere()
    {
        double[] at = { 0.001, 0.03, 0.2, 0.5, 0.63, 0.97, 0.9999 };
        double[] values = Read(Levels, Array.ConvertAll(Levels, p => 5 + 2 * Z(p)), new ForecastSamplingOptions(), at);
        for (int i = 0; i < at.Length; i++) Assert.Equal(5 + 2 * Z(at[i]), values[i], 9);
    }

    [Theory]
    [InlineData(null)]
    [InlineData(4.0)]
    public void StudentTails_FollowTheModelsQuantiles(double? degrees)
    {
        double T(double level) => StatisticalSpecialFunctions.InverseStudentT(level, 4);
        var options = new ForecastSamplingOptions
        {
            LowerTail = new ForecastTailOptions { Kind = ForecastTailKind.StudentT, DegreesOfFreedom = degrees },
            UpperTail = new ForecastTailOptions { Kind = ForecastTailKind.StudentT, DegreesOfFreedom = degrees },
        };
        double[] values = Read(FiveLevels, Array.ConvertAll(FiveLevels, p => 1 + 3 * T(p)), options, 0.001, 0.999);
        Assert.Equal(1 + 3 * T(0.001), values[0], 3);
        Assert.Equal(1 + 3 * T(0.999), values[1], 3);
    }

    [Fact]
    public void TheParetoShape_IsRecoveredFromTheModelsQuantiles()
    {
        // The upper quantiles of a Pareto distribution with shape 0.4; the lower ones do not matter to the upper tail.
        double Pareto(double level) => (Math.Pow(1 - level, -0.4) - 1) / 0.4;
        double[] levels = { 0.1, 0.5, 0.7, 0.8, 0.9 };
        double[] forecast = Array.ConvertAll(levels, Pareto);
        ForecastSamplingOptions Options(double? shape) => new()
        {
            UpperTail = new ForecastTailOptions { Kind = ForecastTailKind.GeneralizedPareto, Shape = shape },
        };
        double[] at = { 0.95, 0.99, 0.999 };
        double[] estimated = Read(levels, forecast, Options(null), at), given = Read(levels, forecast, Options(0.4), at);
        for (int i = 0; i < at.Length; i++) Assert.Equal(given[i], estimated[i], 6);
        // The tail grows as that distribution does: ratios of excesses depend on the shape alone.
        Assert.Equal(
            (Pareto(0.999) - Pareto(0.9)) / (Pareto(0.99) - Pareto(0.9)),
            (given[2] - forecast[4]) / (given[1] - forecast[4]), 9);
    }

    [Fact]
    public void EachSideHasItsOwnTail_AndLinearInterpolationIsAChoice()
    {
        var options = new ForecastSamplingOptions
        {
            LowerTail = new ForecastTailOptions { Kind = ForecastTailKind.Flat },
            UpperTail = new ForecastTailOptions { Kind = ForecastTailKind.Error },
            Interpolation = ForecastQuantileInterpolation.Linear,
        };
        double[] forecast = { 3, 1, 2 }; // crossed levels are sorted
        double[] values = Read(Levels, forecast, options, 0.01, 0.3, 0.7);
        Assert.Equal(1, values[0]);
        Assert.Equal(1.5, values[1], 12);
        Assert.Equal(2.5, values[2], 12);
        Assert.Contains("UpperTail", Assert.Throws<InvalidOperationException>(() => Read(Levels, forecast, options, 0.95)).Message);
    }

    private sealed class Offset(double by) : IForecastTail
    {
        public double Quantile(double level, IReadOnlyList<double> levels, IReadOnlyList<double> values)
            => level < levels[0] ? values[0] - by : values[values.Count - 1] + by;
    }

    [Fact]
    public void ACustomTail_IsUsedOnBothSidesAndItsResultsAreChecked()
    {
        ForecastSamplingOptions Options(double by) => new()
        {
            LowerTail = new ForecastTailOptions { Kind = ForecastTailKind.Custom, CustomTail = new Offset(by) },
            UpperTail = new ForecastTailOptions { Kind = ForecastTailKind.Custom, CustomTail = new Offset(by) },
        };
        double[] forecast = { 1, 2, 3 };
        Assert.Equal(new[] { -4.0, 8.0 }, Read(Levels, forecast, Options(5), 0.01, 0.99));
        Assert.Contains("Offset", Assert.Throws<InvalidOperationException>(() => Read(Levels, forecast, Options(-1), 0.01)).Message);
        Assert.Throws<InvalidOperationException>(() => Read(Levels, forecast, Options(double.NaN), 0.99));
        Assert.Throws<InvalidOperationException>(() => Read(Levels, forecast, Options(double.PositiveInfinity), 0.99));
    }

    [Fact]
    public void TooFewLevels_AreRefusedWithWhatToSet()
    {
        Assert.Throws<NotSupportedException>(() => new ForecastQuantileFunction(new[] { 0.5 }, new ForecastSamplingOptions()));
        Assert.Contains("DegreesOfFreedom", Assert.Throws<NotSupportedException>(() => new ForecastQuantileFunction(Levels,
            new ForecastSamplingOptions { UpperTail = new ForecastTailOptions { Kind = ForecastTailKind.StudentT } })).Message);
        var pareto = new ForecastSamplingOptions { LowerTail = new ForecastTailOptions { Kind = ForecastTailKind.GeneralizedPareto } };
        Assert.Contains("Shape", Assert.Throws<NotSupportedException>(() => new ForecastQuantileFunction(FiveLevels, pareto)).Message);
        Assert.NotNull(new ForecastQuantileFunction(SevenLevels, pareto));
    }

    [Fact]
    public void Validate_RefusesBadAndMisplacedSettings()
    {
        void Invalid<TException>(ForecastTailOptions tail) where TException : Exception
            => Assert.Throws<TException>(() => new ForecastSamplingOptions { UpperTail = tail }.Validate());
        Invalid<InvalidOperationException>(new ForecastTailOptions { DegreesOfFreedom = 4 });
        Invalid<InvalidOperationException>(new ForecastTailOptions { Shape = 0.1 });
        Invalid<InvalidOperationException>(new ForecastTailOptions { CustomTail = new Offset(1) });
        Invalid<InvalidOperationException>(new ForecastTailOptions { Kind = ForecastTailKind.Custom });
        Invalid<ArgumentOutOfRangeException>(new ForecastTailOptions { Kind = ForecastTailKind.StudentT, DegreesOfFreedom = 0 });
        Invalid<ArgumentOutOfRangeException>(new ForecastTailOptions { Kind = ForecastTailKind.GeneralizedPareto, Shape = double.NaN });
        Invalid<ArgumentOutOfRangeException>(new ForecastTailOptions { Kind = (ForecastTailKind)99 });
        Assert.Throws<ArgumentOutOfRangeException>(() => new ForecastSamplingOptions { Samples = 0 }.Validate());
        Assert.Throws<ArgumentOutOfRangeException>(() => new ForecastSamplingOptions { MaxPathsPerBatch = 0 }.Validate());
        Assert.Throws<ArgumentOutOfRangeException>(
            () => new ForecastSamplingOptions { Interpolation = (ForecastQuantileInterpolation)9 }.Validate());
    }

    [Fact]
    public void ACopy_KeepsEverySettingAndOwnsItsTails()
    {
        var tail = new Offset(1);
        var original = new ForecastSamplingOptions
        {
            Samples = 7,
            Seed = 3,
            MaxPathsPerBatch = 2,
            Interpolation = ForecastQuantileInterpolation.Linear,
            LowerTail = new ForecastTailOptions { Kind = ForecastTailKind.StudentT, DegreesOfFreedom = 5 },
            UpperTail = new ForecastTailOptions { Kind = ForecastTailKind.Custom, CustomTail = tail },
        };
        var copy = new ForecastSamplingOptions(original);
        original.LowerTail.DegreesOfFreedom = 9;

        Assert.Equal((7, 3, 2, ForecastQuantileInterpolation.Linear), (copy.Samples, copy.Seed, copy.MaxPathsPerBatch, copy.Interpolation));
        Assert.Equal(5, copy.LowerTail?.DegreesOfFreedom);
        Assert.Same(tail, copy.UpperTail?.CustomTail);
    }
}
