using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.DecompositionMethods.TimeSeriesDecomposition;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.WaveletFunctions;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.WaveletFunctions;

/// <summary>
/// The wavelet functions against PyWavelets and SciPy (scripts/reference-fixtures/wavelet_functions.py).
/// </summary>
public class WaveletFunctionReferenceTests
{
    private static readonly Lazy<JsonElement> Data = new(() => JsonDocument.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "IntegrationTests", "WaveletFunctions", "ReferenceData", "wavelet_functions.json"))).RootElement);

    private static double[] Numbers(JsonElement values) => values.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static double[] Wide<T>(Vector<T> values) => values.ToArray().Select(v => Convert.ToDouble(v)).ToArray();

    private static double Gap(double[] a, double[] b)
    {
        Assert.Equal(a.Length, b.Length);
        return a.Zip(b, (x, y) => Math.Abs(x - y)).Max();
    }

    private static WaveletType Type(string pair) => (WaveletType)Enum.Parse(typeof(WaveletType), "ReverseBior" + pair.Replace(".", ""));

    private static IWaveletFunction<T> Wavelet<T>(string name)
    {
        if (name.StartsWith("db")) return new DaubechiesWavelet<T>(2 * int.Parse(name.Substring(2)));
        if (name.StartsWith("sym")) return new SymletWavelet<T>(int.Parse(name.Substring(3)));
        if (name.StartsWith("coif")) return new CoifletWavelet<T>(int.Parse(name.Substring(4)));
        if (name.StartsWith("rbio")) return new ReverseBiorthogonalWavelet<T>(Type(name.Substring(4)));
        return new BiorthogonalWavelet<T>(name[6] - '0', name[4] - '0');
    }

    public static IEnumerable<object[]> Names()
        => new[] { "1", "2", "3", "4", "5", "6", "7", "8", "9", "10" }.Select(n => "db" + n)
            .Concat(new[] { "sym2", "sym4", "sym6", "sym8", "coif1", "coif2", "coif3", "coif4", "coif5" })
            .Concat(new[] { "bior", "rbio" }.SelectMany(_ => Pairs, (kind, pair) => kind + pair))
            .Where(name => name != "rbio1.5")
            .Select(name => new object[] { name });

    private static readonly string[] Pairs = { "1.1", "1.3", "1.5", "2.2", "2.4", "2.6", "2.8", "3.1", "3.3", "3.5", "3.7", "3.9", "4.4", "5.5", "6.8" };

    [Theory]
    [MemberData(nameof(Names))]
    public void Filters_and_values_are_those_of_the_reference(string name)
    {
        Check<double>(name, v => v, 1e-13, 1e-9);
        Check<float>(name, v => (float)v, 1e-7, 2e-4);
    }

    private static void Check<T>(string name, Func<double, T> convert, double filterTolerance, double valueTolerance)
    {
        JsonElement expected = Data.Value.GetProperty("wavelets").EnumerateArray().Single(w => w.GetProperty("name").GetString() == name);
        IWaveletFunction<T> wavelet = Wavelet<T>(name);

        Assert.True(Gap(Numbers(expected.GetProperty("low")), Wide(wavelet.GetScalingCoefficients())) < filterTolerance, "low-pass filter");
        Assert.True(Gap(Numbers(expected.GetProperty("high")), Wide(wavelet.GetWaveletCoefficients())) < filterTolerance, "high-pass filter");
        double[][] points = expected.GetProperty("values").EnumerateArray().Select(Numbers).ToArray();
        double size = Math.Max(1.0, points.Max(p => Math.Abs(p[1])));
        foreach (double[] point in points)
        {
            double value = Convert.ToDouble(wavelet.Calculate(convert(point[0])));
            Assert.True(Math.Abs(value - point[1]) < valueTolerance * size, $"psi({point[0]}) is {value}, not {point[1]}");
        }

        Assert.Equal(0.0, Convert.ToDouble(wavelet.Calculate(convert(-0.01))));
        Assert.Equal(0.0, Convert.ToDouble(wavelet.Calculate(convert(1000.0))));
        Assert.Equal(0.0, Convert.ToDouble(wavelet.Calculate(convert(1e30))));
    }

    public static IEnumerable<object[]> Transforms()
        => from pair in Pairs
           where pair != "1.5"
           from boundary in new[] { BoundaryHandlingMethod.Periodic, BoundaryHandlingMethod.Symmetric, BoundaryHandlingMethod.ZeroPadding }
           select new object[] { pair, boundary };

    [Theory]
    [MemberData(nameof(Transforms))]
    public void Reverse_biorthogonal_transforms_are_those_of_the_reference(string pair, BoundaryHandlingMethod boundary)
    {
        CheckTransforms<double>(pair, boundary, v => v, 1e-11);
        CheckTransforms<float>(pair, boundary, v => (float)v, 1e-4);
    }

    private static void CheckTransforms<T>(string pair, BoundaryHandlingMethod boundary, Func<double, T> convert, double tolerance)
    {
        double[][] signals = Data.Value.GetProperty("signals").EnumerateArray().Select(Numbers).ToArray();
        JsonElement[] cases = Data.Value.GetProperty("transforms").EnumerateArray()
            .Where(c => c.GetProperty("name").GetString() == "rbio" + pair && c.GetProperty("boundary").GetString() == boundary.ToString()).ToArray();
        Assert.Equal(signals.Length, cases.Length);
        foreach (JsonElement expected in cases)
        {
            double[] signal = signals[expected.GetProperty("signal").GetInt32()];
            foreach (int chunk in new[] { 1024, 7, 1 })
            {
                var wavelet = new ReverseBiorthogonalWavelet<T>(Type(pair), boundary, chunk);
                var input = new Vector<T>(signal.Select(convert).ToArray());
                var (approximation, detail) = wavelet.Decompose(input);
                Assert.True(Gap(Numbers(expected.GetProperty("approximation")), Wide(approximation)) < tolerance, "approximation");
                Assert.True(Gap(Numbers(expected.GetProperty("detail")), Wide(detail)) < tolerance, "detail");
                Assert.Equal(signal.Select(convert), input.ToArray());

                double[] back = Wide(wavelet.Reconstruct(approximation, detail));
                Assert.Equal(signal.Length + signal.Length % 2, back.Length);
                Assert.True(Gap(signal, back.Take(signal.Length).ToArray()) < tolerance, "the way back");
            }
        }
    }

    [Theory]
    [InlineData(WaveletType.ReverseBior46, 6, 4)]
    [InlineData(WaveletType.ReverseBior48, 8, 4)]
    public void Cubic_spline_pairs_have_their_vanishing_moments_and_an_inverse(WaveletType type, int decomposition, int reconstruction)
    {
        double[] signal = Enumerable.Range(0, 40).Select(t => Math.Sin(t * t) + 0.1 * t).ToArray();
        var wavelet = new ReverseBiorthogonalWavelet<double>(type);
        var (approximation, detail) = wavelet.Decompose(new Vector<double>(signal));
        Assert.True(Gap(signal, Wide(wavelet.Reconstruct(approximation, detail))) < 1e-12);

        // The high-pass filters are blind to polynomials: the one that rebuilds up to degree Nr - 1, and the one that takes
        // the signal apart up to degree Nd - 1, as the low-pass filter that rebuilds has Nd zeros at the highest frequency.
        double[] high = Wide(wavelet.GetWaveletCoefficients()), low = Wide(wavelet.GetScalingCoefficients());
        double Moment(IEnumerable<double> filter, int power) => filter.Select((v, k) => v * Math.Pow((k - 8) / 8.0, power)).Sum();
        double[] alternating = low.Select((v, k) => k % 2 == 0 ? v : -v).ToArray();
        for (int power = 0; power < decomposition; power++) Assert.Equal(0.0, Moment(alternating, power), 1e-12);
        for (int power = 0; power < reconstruction; power++) Assert.Equal(0.0, Moment(high, power), 1e-12);
        Assert.True(Math.Abs(Moment(alternating, decomposition)) > 1e-5);
        Assert.True(Math.Abs(Moment(high, reconstruction)) > 1e-5);
        Assert.Equal(Math.Sqrt(2.0), low.Sum(), 1e-12);
    }

    [Theory]
    [InlineData(BoundaryHandlingMethod.Periodic)]
    [InlineData(BoundaryHandlingMethod.Symmetric)]
    [InlineData(BoundaryHandlingMethod.ZeroPadding)]
    public void Reverse_biorthogonal_levels_rebuild_the_signal(BoundaryHandlingMethod boundary)
    {
        foreach (WaveletType type in Enum.GetValues(typeof(WaveletType)))
        {
            foreach (int length in new[] { 1, 2, 3, 16, 37 })
            {
                double[] signal = Enumerable.Range(0, length).Select(t => Math.Cos(3 * t) + 0.2 * t).ToArray();
                var wavelet = new ReverseBiorthogonalWavelet<double>(type, boundary);
                var (approximation, details) = wavelet.DecomposeMultiLevel(new Vector<double>(signal), 4);
                Assert.Equal(4, details.Count);
                double[] back = Wide(wavelet.ReconstructMultiLevel(approximation, details));
                Assert.True(Gap(signal, back.Take(length).ToArray()) < 1e-10, $"{type}, {length} values");
            }
        }
    }

    [Fact]
    public void Reverse_biorthogonal_refuses_what_it_cannot_do()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new ReverseBiorthogonalWavelet<double>((WaveletType)99));
        Assert.Throws<ArgumentOutOfRangeException>(() => new ReverseBiorthogonalWavelet<double>(boundaryMethod: (BoundaryHandlingMethod)9));
        Assert.Throws<ArgumentOutOfRangeException>(() => new ReverseBiorthogonalWavelet<double>(chunkSize: 0));
        var wavelet = new ReverseBiorthogonalWavelet<double>(boundaryMethod: BoundaryHandlingMethod.ZeroPadding);
        Assert.Throws<ArgumentException>(() => wavelet.Decompose(new Vector<double>(0)));
        Assert.Throws<ArgumentException>(() => wavelet.Reconstruct(new Vector<double>(4), new Vector<double>(5)));
        Assert.Throws<ArgumentException>(() => wavelet.Reconstruct(new Vector<double>(1), new Vector<double>(1)));
        Assert.Throws<ArgumentOutOfRangeException>(() => wavelet.DecomposeMultiLevel(new Vector<double>(4), -1));

        wavelet.GetScalingCoefficients()[0] = 100.0;
        Assert.NotEqual(100.0, wavelet.GetScalingCoefficients()[0]);
    }

    [Fact]
    public void Meyer_wavelet_and_filter_are_the_integrals_of_their_spectra()
    {
        JsonElement expected = Data.Value.GetProperty("meyer");
        var wavelet = new MeyerWavelet<double>();
        foreach (double[] point in expected.GetProperty("values").EnumerateArray().Select(Numbers))
        {
            Assert.Equal(point[1], wavelet.Calculate(point[0]), 1e-12);
            Assert.Equal(point[1], new MeyerWavelet<float>().Calculate((float)point[0]), 1e-6);
        }

        double[] low = Wide(wavelet.GetScalingCoefficients()), half = Numbers(expected.GetProperty("filter"));
        Assert.Equal(256, low.Length);
        for (int k = 0; k < half.Length; k++)
        {
            Assert.Equal(half[k], low[127 + k], 1e-12);
            Assert.Equal(half[k], low[127 - k], 1e-12);
        }

        // PyWavelets' dmey approximates the same filter with the indices -30 to 31.
        Assert.True(Gap(Numbers(expected.GetProperty("dmey")), low.Skip(97).Take(62).ToArray()) < 1e-3);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(6)]
    [InlineData(33)]
    [InlineData(256)]
    [InlineData(600)]
    public void Meyer_transform_is_orthogonal_and_applies_the_filter(int length)
    {
        double[] signal = Enumerable.Range(0, length).Select(t => Math.Sin(0.7 * t) + (t % 5 == 0 ? 1.5 : 0.0)).ToArray();
        var wavelet = new MeyerWavelet<double>();
        var (approximation, detail) = wavelet.Decompose(new Vector<double>(signal));
        double[] a = Wide(approximation), d = Wide(detail), back = Wide(wavelet.Reconstruct(approximation, detail));
        double[] even = length % 2 == 0 ? signal : signal.Append(signal[length - 1]).ToArray();

        Assert.True(Gap(even, back) < 1e-12, "the way back");
        Assert.Equal(even.Sum(v => v * v), a.Sum(v => v * v) + d.Sum(v => v * v), 1e-9);
        double[] low = Wide(wavelet.GetScalingCoefficients()), high = Wide(wavelet.GetWaveletCoefficients());
        for (int i = 0; i < a.Length; i++)
        {
            double Correlate(double[] filter) => filter.Select((v, j) => v * even[((2 * i + j - 127) % even.Length + even.Length) % even.Length]).Sum();
            Assert.Equal(Correlate(low), a[i], 1e-5);
            Assert.Equal(Correlate(high), d[i], 1e-5);
        }

        var single = new MeyerWavelet<float>();
        var parts = single.Decompose(new Vector<float>(signal.Select(v => (float)v).ToArray()));
        Assert.True(Gap(even, Wide(single.Reconstruct(parts.approximation, parts.detail))) < 1e-5);
    }

    [Theory]
    [InlineData("rbio2.2")]
    [InlineData("rbio6.8")]
    [InlineData("coif3")]
    [InlineData("meyer")]
    public void Corrected_wavelets_work_in_the_time_series_decomposition(string name)
    {
        double[] y = Enumerable.Range(0, 64).Select(t => 5 + 0.1 * t + Math.Sin(t)).ToArray();
        var decomposition = new WaveletDecomposition<double>(new Vector<double>(y), new WaveletDecompositionOptions<double>
        {
            Wavelet = name == "meyer" ? new MeyerWavelet<double>() : Wavelet<double>(name),
        });
        Assert.True(Gap(y, Wide(decomposition.Reconstruct())) < (name == "meyer" ? 1e-5 : 1e-11));
    }
}
