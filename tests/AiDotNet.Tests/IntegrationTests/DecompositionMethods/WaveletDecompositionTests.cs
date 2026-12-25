using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.DecompositionMethods.TimeSeriesDecomposition;
using AiDotNet.Enums;
using AiDotNet.Enums.AlgorithmTypes;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.WaveletFunctions;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.DecompositionMethods;

/// <summary>
/// The wavelet decomposition against PyWavelets (scripts/reference-fixtures/wavelets.py).
/// </summary>
public class WaveletDecompositionTests
{
    private static readonly Lazy<JsonElement> Cases = new(() => JsonDocument.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "IntegrationTests", "DecompositionMethods", "ReferenceData", "wavelets.json"))).RootElement.GetProperty("cases"));

    private static double[] Numbers(JsonElement values) => values.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static double[] Wide<T>(Vector<T> values) => values.ToArray().Select(v => Convert.ToDouble(v)).ToArray();

    private static double Gap(double[] a, double[] b)
    {
        Assert.Equal(a.Length, b.Length);
        return a.Zip(b, (x, y) => Math.Abs(x - y)).Max();
    }

    private static IWaveletFunction<T> Wavelet<T>(string? name) => name switch
    {
        "haar" => new HaarWavelet<T>(),
        "db4" => new DaubechiesWavelet<T>(8),
        "sym6" => new SymletWavelet<T>(6),
        "bior3.5" => new BiorthogonalWavelet<T>(5, 3),
        _ => throw new ArgumentException(name),
    };

    private static double[] Wave(int n) => Enumerable.Range(0, n).Select(t => 5 + 0.1 * t + Math.Sin(t) + (t % 7 == 0 ? 2 : 0)).ToArray();

    public static IEnumerable<object[]> All()
        => from index in Enumerable.Range(0, 8)
           from algorithm in new[] { WaveletAlgorithmType.DWT, WaveletAlgorithmType.MODWT, WaveletAlgorithmType.SWT }
           where index < 4 || algorithm != WaveletAlgorithmType.SWT
           select new object[] { index, algorithm };

    [Theory]
    [MemberData(nameof(All))]
    public void Coefficients_and_parts_are_those_of_the_reference(int index, WaveletAlgorithmType algorithm)
    {
        Check<double>(index, algorithm, v => v, 1e-12);
        Check<float>(index, algorithm, v => (float)v, 1e-6);
    }

    private static void Check<T>(int index, WaveletAlgorithmType algorithm, Func<double, T> convert, double tolerance)
    {
        JsonElement test = Cases.Value[index], expected = test.GetProperty(algorithm.ToString());
        double[] y = Numbers(test.GetProperty("series"));
        tolerance *= 10 * y.Max();

        var decomposition = new WaveletDecomposition<T>(new Vector<T>(y.Select(convert).ToArray()),
            new WaveletDecompositionOptions<T> { Wavelet = Wavelet<T>(test.GetProperty("wavelet").GetString()), Algorithm = algorithm });

        Assert.True(Gap(Numbers(expected.GetProperty("approximation")), Wide(decomposition.ApproximationCoefficients)) < tolerance, "approximation");
        JsonElement[] details = expected.GetProperty("details").EnumerateArray().ToArray();
        Assert.Equal(details.Length, decomposition.DetailCoefficients.Count);
        for (int level = 0; level < details.Length; level++)
        {
            Assert.True(Gap(Numbers(details[level]), Wide(decomposition.DetailCoefficients[level])) < tolerance, $"detail {level + 1}");
        }

        Assert.True(Gap(y, Wide(decomposition.Reconstruct())) < tolerance, "the way back");
        double[][] parts = new[] { DecompositionComponentType.Trend, DecompositionComponentType.Seasonal, DecompositionComponentType.Residual }
            .Select(type => Wide(decomposition.GetComponentAsVector(type))).ToArray();
        Assert.True(Gap(y, y.Select((_, t) => parts[0][t] + parts[1][t] + parts[2][t]).ToArray()) < tolerance, "the sum of the parts");
        if (!expected.TryGetProperty("trend", out _)) return;
        Assert.True(Gap(Numbers(expected.GetProperty("trend")), parts[0]) < tolerance, "trend");
        Assert.True(Gap(Numbers(expected.GetProperty("seasonal")), parts[1]) < tolerance, "seasonal");
        Assert.True(Gap(Numbers(expected.GetProperty("residual")), parts[2]) < tolerance, "residual");
    }

    [Theory]
    [InlineData(7, 2)]
    [InlineData(2, 1)]
    [InlineData(33, 5)]
    public void Short_series_with_a_long_wavelet_come_back(int n, int levels)
    {
        // The filter has 20 values, so it goes around the series several times.
        foreach (var algorithm in new[] { WaveletAlgorithmType.DWT, WaveletAlgorithmType.MODWT })
        {
            var decomposition = new WaveletDecomposition<double>(new Vector<double>(Wave(n)),
                new WaveletDecompositionOptions<double> { Wavelet = new DaubechiesWavelet<double>(20), Levels = levels, Algorithm = algorithm });

            Assert.True(Gap(Wave(n), Wide(decomposition.Reconstruct())) < 1e-10);
        }
    }

    [Fact]
    public void Changed_coefficients_change_the_series_that_comes_back()
    {
        var decomposition = new WaveletDecomposition<double>(new Vector<double>(Wave(64)), new WaveletDecompositionOptions<double> { Levels = 2 });
        foreach (Vector<double> detail in decomposition.DetailCoefficients)
        {
            for (int i = 0; i < detail.Length; i++) detail[i] = 0.0;
        }

        Assert.True(Gap(Wide(decomposition.GetComponentAsVector(DecompositionComponentType.Trend)), Wide(decomposition.Reconstruct())) < 1e-12);
    }

    [Fact]
    public void The_minimum_length_stops_only_the_DWT()
    {
        var options = new WaveletDecompositionOptions<double> { Levels = 5, MinimumDecompositionLength = 16 };
        Assert.Equal(2, new WaveletDecomposition<double>(new Vector<double>(Wave(64)), options).DetailCoefficients.Count);
        options.Algorithm = WaveletAlgorithmType.MODWT;
        Assert.Equal(5, new WaveletDecomposition<double>(new Vector<double>(Wave(64)), options).DetailCoefficients.Count);
    }

    [Fact]
    public void Settings_that_cannot_work_say_why()
    {
        string Message(Action<WaveletDecompositionOptions<double>> set, int n = 20)
        {
            var options = new WaveletDecompositionOptions<double>();
            set(options);
            return Assert.ThrowsAny<ArgumentException>(() => new WaveletDecomposition<double>(new Vector<double>(Wave(n)), options)).Message;
        }

        Assert.Contains("At least 1 level", Message(o => o.Levels = 0));
        Assert.Contains("must be positive", Message(o => o.MinimumDecompositionLength = 0));
        Assert.Contains("multiple of 2^3, not 20", Message(o => o.Algorithm = WaveletAlgorithmType.SWT));
        Assert.Contains("at most 4 levels, not 5", Message(o => { o.Algorithm = WaveletAlgorithmType.MODWT; o.Levels = 5; }));
        Assert.Contains("at least 2 observations", Message(_ => { }, 1));
        Assert.Contains("MorletWavelet has no discrete transform", Message(o => o.Wavelet = new MorletWavelet<double>()));
    }
}
