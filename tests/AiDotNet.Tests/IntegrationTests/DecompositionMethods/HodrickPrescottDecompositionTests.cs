using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.DecompositionMethods.TimeSeriesDecomposition;
using AiDotNet.Enums;
using AiDotNet.Enums.AlgorithmTypes;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.DecompositionMethods;

/// <summary>
/// The Hodrick-Prescott filter against statsmodels (scripts/reference-fixtures/hodrick_prescott.py).
/// </summary>
public class HodrickPrescottDecompositionTests
{
    [Fact]
    public void Subnormal_lambda_keeps_a_resolvable_two_sided_cycle()
    {
        var fit = new HodrickPrescottDecomposition<double>(new Vector<double>(new[] { 1e308, 0.0, 0.0 }),
            new HodrickPrescottDecompositionOptions<double> { Lambda = 1e-309, Algorithm = HodrickPrescottAlgorithmType.TwoSided });
        Assert.True(Gap(new[] { 0.1, -0.2, 0.1 }, Part(fit, DecompositionComponentType.Cycle)) < 1e-14);
        Assert.True(Gap(new[] { 1e308, 0.2, -0.1 }, Part(fit, DecompositionComponentType.Trend)) < 1e-14);
    }

    [Theory]
    [InlineData(HodrickPrescottAlgorithmType.TwoSided)]
    [InlineData(HodrickPrescottAlgorithmType.OneSided)]
    public void Large_finite_observations_match_the_same_series_in_ordinary_units(HodrickPrescottAlgorithmType algorithm)
    {
        var level = new[] { 1e308, 1e308, 1e308 };
        Assert.Equal(level, Trend(level, 1600.0, algorithm));
        var y = new[] { 1.0, 1.1, 1.0, 1.2, 1.1, 1.3 };
        foreach (double lambda in new[] { 0.25, 1600.0 })
        {
            var large = Trend(y.Select(v => v * 1e308).ToArray(), lambda, algorithm);
            Assert.True(Gap(Trend(y, lambda, algorithm), large.Select(v => v / 1e308).ToArray()) < 1e-12);
        }
    }

    [Fact]
    public void Smallest_lambda_yields_a_finite_one_sided_trend()
    {
        var series = new[] { 1.0, 2, 4, 3 };
        var fit = new HodrickPrescottDecomposition<double>(new Vector<double>(series),
            new HodrickPrescottDecompositionOptions<double> { Lambda = double.Epsilon, Algorithm = HodrickPrescottAlgorithmType.OneSided });
        Assert.Equal(series, Part(fit, DecompositionComponentType.Trend));
        Assert.True(Gap(new double[4], Part(fit, DecompositionComponentType.Cycle)) < 1e-300);
    }

    private static readonly Lazy<JsonElement> Cases = new(() => JsonDocument.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "IntegrationTests", "DecompositionMethods", "ReferenceData", "hodrick_prescott.json"))).RootElement.GetProperty("cases"));

    private static double[] Numbers(JsonElement values) => values.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static double Gap(double[] a, double[] b)
    {
        Assert.Equal(a.Length, b.Length);
        double[] errors = a.Zip(b, (x, y) => Math.Abs(x - y)).ToArray();
        Assert.All(errors, error => Assert.True(!double.IsNaN(error) && !double.IsInfinity(error)));
        return errors.Max();
    }

    private static double[] Part<T>(HodrickPrescottDecomposition<T> decomposition, DecompositionComponentType type)
        => decomposition.GetComponentAsVector(type).ToArray().Select(v => Convert.ToDouble(v)).ToArray();

    private static double[] Trend(double[] y, double lambda, HodrickPrescottAlgorithmType algorithm)
        => Part(new HodrickPrescottDecomposition<double>(new Vector<double>(y),
            new HodrickPrescottDecompositionOptions<double> { Lambda = lambda, Algorithm = algorithm }), DecompositionComponentType.Trend);

    [Theory]
    [InlineData(HodrickPrescottAlgorithmType.TwoSided)]
    [InlineData(HodrickPrescottAlgorithmType.OneSided)]
    public void The_trend_is_that_of_the_reference(HodrickPrescottAlgorithmType algorithm)
    {
        foreach (JsonElement test in Cases.Value.EnumerateArray())
        {
            double[] y = Numbers(test.GetProperty("series")), expected = Numbers(test.GetProperty(algorithm.ToString()));
            double lambda = test.GetProperty("lambda").GetDouble(), size = y.Max(Math.Abs);
            var exact = new HodrickPrescottDecomposition<double>(new Vector<double>(y),
                new HodrickPrescottDecompositionOptions<double> { Lambda = lambda, Algorithm = algorithm });
            var single = new HodrickPrescottDecomposition<float>(new Vector<float>(y.Select(v => (float)v).ToArray()),
                new HodrickPrescottDecompositionOptions<float> { Lambda = lambda, Algorithm = algorithm });

            double[] trend = Part(exact, DecompositionComponentType.Trend), cycle = Part(exact, DecompositionComponentType.Cycle);
            Assert.True(Gap(expected, trend) < 1e-10 * size, $"{y.Length} values, lambda {lambda}");
            Assert.True(Gap(expected, Part(single, DecompositionComponentType.Trend)) < 1e-6 * size, $"{y.Length} values, lambda {lambda}, float");
            Assert.True(Gap(y, trend.Zip(cycle, (a, b) => a + b).ToArray()) < 1e-13 * size);
            Assert.Equal(y, exact.TimeSeries.ToArray());
        }
    }

    [Fact]
    public void The_defaults_are_those_of_the_reference()
    {
        JsonElement test = Cases.Value.EnumerateArray().Last(c => c.GetProperty("lambda").GetDouble() == 1600.0);
        double[] y = Numbers(test.GetProperty("series"));
        var decomposition = new HodrickPrescottDecomposition<double>(new Vector<double>(y));
        Assert.True(Gap(Numbers(test.GetProperty("TwoSided")), Part(decomposition, DecompositionComponentType.Trend)) < 1e-10 * y.Max());
    }

    [Theory]
    [InlineData(1e-9)]
    [InlineData(1600.0)]
    [InlineData(1e14)]
    public void A_straight_line_is_its_own_trend(double lambda)
    {
        double[] y = Enumerable.Range(0, 200).Select(t => 3.0 - 0.5 * t).ToArray();
        Assert.Equal(y, Trend(y, lambda, HodrickPrescottAlgorithmType.TwoSided));
        Assert.True(Gap(y, Trend(y, lambda, HodrickPrescottAlgorithmType.OneSided)) < 1e-11);
    }

    [Fact]
    public void A_huge_lambda_gives_the_least_squares_line()
    {
        double[] y = Enumerable.Range(0, 40).Select(t => 0.2 * t + Math.Sin(t)).ToArray();
        double middle = y.Average(), slope = y.Select((v, t) => (t - 19.5) * v).Sum() / y.Select((_, t) => (t - 19.5) * (t - 19.5)).Sum();
        Assert.True(Gap(y.Select((_, t) => middle + slope * (t - 19.5)).ToArray(), Trend(y, 1e11, HodrickPrescottAlgorithmType.TwoSided)) < 1e-6);
    }

    [Fact]
    public void The_one_sided_trend_never_looks_ahead()
    {
        double[] y = Enumerable.Range(0, 60).Select(t => t + 5 * Math.Sin(t / 4.0)).ToArray();
        double[] all = Trend(y, 1600.0, HodrickPrescottAlgorithmType.OneSided);
        double[] changed = Trend(y.Select((v, t) => t < 40 ? v : -v).ToArray(), 1600.0, HodrickPrescottAlgorithmType.OneSided);
        Assert.Equal(all.Take(40), changed.Take(40));
        Assert.NotEqual(all[40], changed[40]);
        var tiny = new[] { 0.0, 1e-300, 0.0 };
        var prefix = Trend(tiny, 1600.0, HodrickPrescottAlgorithmType.OneSided);
        Assert.NotEqual(0.0, prefix[2]);
        Assert.Equal(prefix, Trend(tiny.Concat(new[] { 1e308 }).ToArray(), 1600.0, HodrickPrescottAlgorithmType.OneSided).Take(3));
    }

    [Fact]
    public void What_cannot_be_filtered_is_refused()
    {
        void Refuse<TException>(double[] y, double lambda = 1600.0, int algorithm = 0)
            where TException : Exception
            => Assert.Throws<TException>(() => Trend(y, lambda, (HodrickPrescottAlgorithmType)algorithm));

        double[] fine = { 1.0, 3.0, 2.0, 4.0 };
        Refuse<ArgumentException>(new[] { 1.0, 2.0 });
        Refuse<ArgumentException>(new[] { 1.0, double.NaN, 2.0, 4.0 });
        Refuse<ArgumentException>(new[] { 1.0, double.PositiveInfinity, 2.0, 4.0 });
        Refuse<ArgumentOutOfRangeException>(fine, 0.0);
        Refuse<ArgumentOutOfRangeException>(fine, double.NaN);
        Refuse<ArgumentOutOfRangeException>(fine, double.PositiveInfinity);
        Refuse<ArgumentOutOfRangeException>(fine, 1600.0, 7);
    }
}
