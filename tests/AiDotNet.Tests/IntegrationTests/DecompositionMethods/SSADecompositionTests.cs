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
/// Singular spectrum analysis against pyts and, for the Toeplitz variant, NumPy (scripts/reference-fixtures/ssa.py).
/// </summary>
public class SSADecompositionTests
{
    [Fact]
    public void Toeplitz_can_reconstruct_with_more_basis_vectors_than_columns()
    {
        double[] series = { 1, 2, 3, 4 };
        var fit = new SSADecomposition<double>(new Vector<double>(series), new SSADecompositionOptions<double>
            { Algorithm = SSAAlgorithmType.Toeplitz, WindowSize = 3, NumberOfComponents = 3 });
        Assert.True(Gap(series, fit.Reconstruct(0, 1, 2).ToArray()) < 1e-11);
    }

    [Fact]
    public void Two_strengths_do_not_hide_a_constant_level()
    {
        double[] series = { 1, 1, 1, 1, 1 };
        var fit = new SSADecomposition<double>(new Vector<double>(series));
        Assert.True(Gap(series, Part(fit, DecompositionComponentType.Trend)) < 1e-12);
    }

    [Fact]
    public void Unknown_algorithms_are_rejected_before_decomposition()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new SSADecompositionOptions<double> { Algorithm = (SSAAlgorithmType)999 }.Validate());
        Assert.Throws<ArgumentOutOfRangeException>(() => new WaveletDecompositionOptions<double> { Algorithm = (WaveletAlgorithmType)999 }.Validate());
    }

    private static readonly Lazy<JsonElement> Cases = new(() => JsonDocument.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "IntegrationTests", "DecompositionMethods", "ReferenceData", "ssa.json"))).RootElement.GetProperty("cases"));

    private static double[] Numbers(JsonElement values) => values.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static double Gap(double[] a, double[] b)
    {
        Assert.Equal(a.Length, b.Length);
        double[] errors = a.Zip(b, (x, y) => Math.Abs(x - y)).ToArray();
        Assert.All(errors, error => Assert.True(!double.IsNaN(error) && !double.IsInfinity(error)));
        return errors.Max();
    }

    private static double[] Part<T>(TimeSeriesDecompositionBase<T> decomposition, DecompositionComponentType type)
        => decomposition.GetComponentAsVector(type).ToArray().Select(v => Convert.ToDouble(v)).ToArray();

    private static double[] Make(int n, Func<int, double> value) => Enumerable.Range(0, n).Select(value).ToArray();

    [Theory]
    [InlineData(0, SSAAlgorithmType.Basic, "basic")]
    [InlineData(1, SSAAlgorithmType.Basic, "basic")]
    [InlineData(2, SSAAlgorithmType.Basic, "basic")]
    [InlineData(0, SSAAlgorithmType.Toeplitz, "toeplitz")]
    [InlineData(1, SSAAlgorithmType.Toeplitz, "toeplitz")]
    [InlineData(2, SSAAlgorithmType.Toeplitz, "toeplitz")]
    public void The_components_are_those_of_the_reference(int index, SSAAlgorithmType algorithm, string name)
    {
        JsonElement test = Cases.Value[index], expected = test.GetProperty(name);
        double[] y = Numbers(test.GetProperty("series"));
        double size = y.Max(Math.Abs);
        double[][] components = expected.GetProperty("components").EnumerateArray().Select(Numbers).ToArray();
        int window = test.GetProperty("window").GetInt32();

        var exact = new SSADecomposition<double>(new Vector<double>(y), new SSADecompositionOptions<double>
            { WindowSize = window, NumberOfComponents = components.Length, Algorithm = algorithm });
        var single = new SSADecomposition<float>(new Vector<float>(y.Select(v => (float)v).ToArray()), new SSADecompositionOptions<float>
            { WindowSize = window, NumberOfComponents = components.Length, Algorithm = algorithm });

        double[] values = Numbers(expected.GetProperty("values"));
        Assert.True(Gap(values, exact.SingularValues.ToArray()) < 1e-11 * values[0]);
        Assert.True(Gap(values, single.SingularValues.ToArray().Select(v => (double)v).ToArray()) < 1e-6 * values[0]);
        for (int k = 0; k < components.Length; k++)
        {
            Assert.True(Gap(components[k], exact.Reconstruct(k).ToArray()) < 1e-10 * size, $"component {k}");
            Assert.True(Gap(components[k], single.Reconstruct(k).ToArray().Select(v => (double)v).ToArray()) < 1e-5 * size, $"component {k} in float");
        }
    }

    [Theory]
    [InlineData(SSAAlgorithmType.Basic)]
    [InlineData(SSAAlgorithmType.Toeplitz)]
    public void All_components_together_are_the_series(SSAAlgorithmType algorithm)
    {
        double[] y = Numbers(Cases.Value[0].GetProperty("series"));
        foreach (int window in new[] { 2, 24, 48, 80 })
        {
            int all = algorithm == SSAAlgorithmType.Toeplitz ? window : Math.Min(window, y.Length - window + 1);
            all = Math.Min(all, y.Length - window + 1);
            if (algorithm == SSAAlgorithmType.Toeplitz && all < window) continue;
            var decomposition = new SSADecomposition<double>(new Vector<double>(y),
                new SSADecompositionOptions<double> { WindowSize = window, NumberOfComponents = all, Algorithm = algorithm });

            Assert.True(Gap(y, decomposition.Reconstruct(Enumerable.Range(0, all).ToArray()).ToArray()) < 1e-10 * y.Max(), $"window {window}");
        }
    }

    [Theory]
    [InlineData(SSAAlgorithmType.Basic, null)]
    [InlineData(SSAAlgorithmType.Sequential, null)]
    [InlineData(SSAAlgorithmType.Sequential, 12)]
    public void Trend_and_season_are_found_by_themselves(SSAAlgorithmType algorithm, int? window)
    {
        double Trend(int t) => 100 + 0.8 * t;
        double Season(int t) => 12 * Math.Sin(2 * Math.PI * t / 12) + 5 * Math.Cos(2 * Math.PI * t / 4);
        var random = new Random(5);
        double[] y = Make(96, t => Trend(t) + Season(t) + 0.2 * (random.NextDouble() - 0.5));

        var decomposition = new SSADecomposition<double>(new Vector<double>(y), new SSADecompositionOptions<double> { Algorithm = algorithm, WindowSize = window });

        double[] trend = Part(decomposition, DecompositionComponentType.Trend), seasonal = Part(decomposition, DecompositionComponentType.Seasonal);
        double[] residual = Part(decomposition, DecompositionComponentType.Residual);
        // The method separates a line from a wave only approximately in 96 observations: with the right components, pyts is
        // off by 0.62 from this trend without any noise (window 48).
        double tolerance = algorithm == SSAAlgorithmType.Basic ? 0.7 : 2.0;
        Assert.True(Gap(trend, Make(96, Trend)) < tolerance, $"trend off by {Gap(trend, Make(96, Trend))}");
        Assert.True(Gap(seasonal, Make(96, Season)) < tolerance, $"season off by {Gap(seasonal, Make(96, Season))}");
        Assert.True(Gap(y, Make(96, t => trend[t] + seasonal[t] + residual[t])) < 1e-12 * y.Max());
    }

    [Fact]
    public void Noise_alone_has_no_season()
    {
        var random = new Random(11);
        int found = 0;
        for (int run = 0; run < 50; run++)
        {
            double[] y = Make(80, _ => Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble()));
            var decomposition = new SSADecomposition<double>(new Vector<double>(y));
            if (Part(decomposition, DecompositionComponentType.Seasonal).Any(v => v != 0)) found++;
        }

        Assert.True(found <= 5, $"{found} of 50 series of noise were given a seasonal part.");
    }

    [Fact]
    public void Listed_components_make_up_the_parts()
    {
        double[] y = Numbers(Cases.Value[0].GetProperty("series"));
        var options = new SSADecompositionOptions<double> { WindowSize = 24, TrendComponents = new[] { 0 }, SeasonalComponents = new[] { 1, 2 } };

        var decomposition = new SSADecomposition<double>(new Vector<double>(y), options);
        options.TrendComponents[0] = 3;

        Assert.Equal(decomposition.Reconstruct(0).ToArray(), Part(decomposition, DecompositionComponentType.Trend));
        Assert.Equal(decomposition.Reconstruct(1, 2).ToArray(), Part(decomposition, DecompositionComponentType.Seasonal));
        Assert.All(decomposition.Reconstruct().ToArray(), v => Assert.Equal(0.0, v));
        var claimed = new SSADecomposition<double>(new Vector<double>(y), new SSADecompositionOptions<double> { WindowSize = 24, SeasonalComponents = new[] { 0 } });
        Assert.Equal(claimed.Reconstruct(0).ToArray(), Part(claimed, DecompositionComponentType.Seasonal));
        Assert.True(Part(claimed, DecompositionComponentType.Trend).Max() < 0.5 * y.Max());
    }

    [Fact]
    public void Settings_that_cannot_work_say_why()
    {
        string Message(Action<SSADecompositionOptions<double>> set, int n = 20)
        {
            var options = new SSADecompositionOptions<double>();
            set(options);
            return Assert.ThrowsAny<ArgumentException>(() => new SSADecomposition<double>(new Vector<double>(Make(n, t => t % 4)), options)).Message;
        }

        Assert.Contains("at least 2", Message(o => o.WindowSize = 1));
        Assert.Contains("shorter than the series", Message(o => o.WindowSize = 20));
        Assert.Contains("At least 1", Message(o => o.NumberOfComponents = 0));
        Assert.Contains("gives 5 components, not 6", Message(o => { o.WindowSize = 5; o.NumberOfComponents = 6; }));
        Assert.Contains("both the trend and the seasonal", Message(o => { o.TrendComponents = new[] { 0, 1 }; o.SeasonalComponents = new[] { 1 }; }));
        Assert.Contains("index twice", Message(o => o.TrendComponents = new[] { 1, 1 }));
        Assert.Contains("indexes 0 to 2", Message(o => { o.NumberOfComponents = 3; o.SeasonalComponents = new[] { 3 }; }));
        Assert.Contains("at least 3", Message(_ => { }, 2));
        var fine = new SSADecomposition<double>(new Vector<double>(Make(20, t => t % 4)));
        Assert.Throws<ArgumentException>(() => fine.Reconstruct(0, 0));
        Assert.Throws<ArgumentException>(() => fine.Reconstruct(-1));
    }
}
