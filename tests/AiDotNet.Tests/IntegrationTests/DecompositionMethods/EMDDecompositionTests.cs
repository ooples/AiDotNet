using System;
using System.Collections.Generic;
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
/// Empirical mode decomposition against PyEMD (scripts/reference-fixtures/emd.py).
/// </summary>
public class EMDDecompositionTests
{
    [Fact]
    public void Ensemble_keeps_the_remainder_out_of_the_modes_and_uses_the_inherited_seed()
    {
        var options = new EMDDecompositionOptions<double>
            { Algorithm = EMDAlgorithmType.Ensemble, EnsembleSize = 3, NoiseWidth = 0, MaxImf = 1 };
        ((ModelOptions)options).Seed = 3;
        Assert.Equal(3, new EMDDecompositionOptions<double>(options).Seed);
        var y = new Vector<double>(new[] { 5.0, 7, 5, 7, 5, 7, 5 });
        var decomposition = new EMDDecomposition<double>(y, options);
        Assert.Single(decomposition.IntrinsicModeFunctions);
        Assert.All(Part(decomposition, DecompositionComponentType.Trend), value => Assert.Equal(6.0, value, 12));
    }

    [Theory]
    [InlineData(1e200)]
    [InlineData(1e-200)]
    public void Normalization_preserves_extreme_finite_scales(double scale)
    {
        var y = new Vector<double>(new[] { 0.0, 2, 0, 2, 0, 2, 0 }.Select(x => x * scale).ToArray());
        var decomposition = new EMDDecomposition<double>(y);
        Assert.Single(decomposition.IntrinsicModeFunctions);
        Assert.All(Part(decomposition, DecompositionComponentType.Trend), value => Assert.Equal(1.0, value / scale, 12));
    }

    private static readonly Lazy<JsonElement> Cases = new(() => JsonDocument.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "IntegrationTests", "DecompositionMethods", "ReferenceData", "emd.json"))).RootElement.GetProperty("cases"));

    private static double[] Numbers(JsonElement values) => values.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static double Gap(double[] a, double[] b)
    {
        Assert.Equal(a.Length, b.Length);
        double[] gaps = a.Zip(b, (x, y) => Math.Abs(x - y)).ToArray();
        // Max leaves NaN out.
        Assert.DoesNotContain(gaps, gap => double.IsNaN(gap));
        return gaps.Max();
    }

    private static double[] Part<T>(TimeSeriesDecompositionBase<T> decomposition, DecompositionComponentType type)
        => decomposition.GetComponentAsVector(type).ToArray().Select(v => Convert.ToDouble(v)).ToArray();

    private static void Matches(JsonElement expected, EMDDecomposition<double> actual, double scale)
    {
        double[][] modes = expected.GetProperty("modes").EnumerateArray().Select(Numbers).ToArray();
        Assert.Equal(modes.Length, actual.IntrinsicModeFunctions.Count);
        for (int k = 0; k < modes.Length; k++)
        {
            double gap = Gap(modes[k].Select(v => v * scale).ToArray(), actual.IntrinsicModeFunctions[k].ToArray());
            Assert.True(gap < 1e-9 * scale, $"oscillation {k + 1} is off by {gap}");
        }

        Assert.True(Gap(Numbers(expected.GetProperty("trend")).Select(v => v * scale).ToArray(), Part(actual, DecompositionComponentType.Trend)) < 1e-9 * scale, "trend");
    }

    public static IEnumerable<object[]> All()
        => from index in Enumerable.Range(0, 4)
           from setting in new[] { "Cubic", "Akima", "Pchip", "CubicHermite", "Linear", "Quadratic", "one", "strict", "few", "ensemble", "complete" }
           // PyEMD itself finds 5 or 6 oscillations here when the series is multiplied by 1.1 and by 1 / 1.1 first: straight lines
           // through whole numbers have ties that rounding decides.
           where !(index == 2 && setting == "Linear")
           select new object[] { index, setting };

    [Theory]
    [MemberData(nameof(All))]
    public void The_oscillations_are_those_of_PyEMD(int index, string setting)
    {
        JsonElement test = Cases.Value[index];
        var options = new EMDDecompositionOptions<double>();
        double[][]? noise = null;
        JsonElement expected;
        if (Enum.TryParse(setting, out EMDEnvelopeType envelope))
        {
            options.Envelope = envelope;
            expected = test.GetProperty("standard").GetProperty(setting == "CubicHermite" ? "cubic_hermite" : setting.ToLowerInvariant());
        }
        else
        {
            expected = test.GetProperty(setting);
            if (setting == "one") options.MaxImf = 1;
            if (setting == "few") options.MaxSiftingIterations = 3;
            if (setting == "strict")
            {
                (options.EnergyRatioThreshold, options.StandardDeviationThreshold, options.ScaledVarianceThreshold) = (0.0, 0.0, 0.0001);
                (options.RangeThreshold, options.TotalPowerThreshold) = (0.5, 0.0);
            }

            if (setting is "ensemble" or "complete")
            {
                options.Algorithm = setting == "ensemble" ? EMDAlgorithmType.Ensemble : EMDAlgorithmType.CompleteEnsemble;
                noise = test.GetProperty("noise").EnumerateArray().Select(Numbers).ToArray();
            }
        }

        // The unit of the series must not matter: PyEMD had it with standard deviation 1.
        foreach (double scale in new[] { 1.0, 1e-4, 2500.0 })
        {
            var y = new Vector<double>(Numbers(test.GetProperty("series")).Select(v => v * scale).ToArray());
            Matches(expected, new EMDDecomposition<double>(y, options, noise), scale);
        }
    }

    [Theory]
    [InlineData(EMDAlgorithmType.Standard)]
    [InlineData(EMDAlgorithmType.Ensemble)]
    [InlineData(EMDAlgorithmType.CompleteEnsemble)]
    [InlineData(EMDAlgorithmType.Multivariate)]
    public void The_parts_and_the_oscillations_add_up(EMDAlgorithmType algorithm)
    {
        double[] y = Numbers(Cases.Value[1].GetProperty("series")).Select(v => 40 + 3 * v).ToArray();
        var options = new EMDDecompositionOptions<double> { Algorithm = algorithm, EnsembleSize = 5, Seed = 3 };
        if (algorithm == EMDAlgorithmType.Multivariate) options.MultivariateSeries = Matrix<double>.FromColumns(y.Select(v => v * v).ToArray());

        var decomposition = new EMDDecomposition<double>(new Vector<double>(y), options);

        double[] trend = Part(decomposition, DecompositionComponentType.Trend), seasonal = Part(decomposition, DecompositionComponentType.Seasonal);
        double[] residual = Part(decomposition, DecompositionComponentType.Residual);
        Assert.True(decomposition.IntrinsicModeFunctions.Count >= 2);
        Assert.True(Gap(y, y.Select((_, t) => trend[t] + seasonal[t] + residual[t]).ToArray()) < 1e-11);
        Assert.True(Gap(y, y.Select((_, t) => trend[t] + decomposition.IntrinsicModeFunctions.Sum(mode => mode[t])).ToArray()) < 1e-11);
        Assert.True(residual.Max(Math.Abs) > 0 && seasonal.Max(Math.Abs) > 0);
    }

    [Fact]
    public void Float_and_a_seed_give_the_same_oscillations()
    {
        double[] y = Numbers(Cases.Value[0].GetProperty("series"));
        var single = new EMDDecomposition<float>(new Vector<float>(y.Select(v => (float)v).ToArray()));
        double[][] modes = Cases.Value[0].GetProperty("standard").GetProperty("cubic").GetProperty("modes").EnumerateArray().Select(Numbers).ToArray();
        Assert.Equal(modes.Length, single.IntrinsicModeFunctions.Count);
        Assert.True(Gap(modes[0], single.IntrinsicModeFunctions[0].ToArray().Select(v => (double)v).ToArray()) < 1e-5);

        double[] Run(int seed) => new EMDDecomposition<double>(new Vector<double>(y), new EMDDecompositionOptions<double>
            { Algorithm = EMDAlgorithmType.Ensemble, EnsembleSize = 8, Seed = seed }).IntrinsicModeFunctions[0].ToArray();
        Assert.Equal(Run(1), Run(1));
        Assert.NotEqual(Run(1), Run(2));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void Several_series_share_their_oscillations(int others)
    {
        // The slow wave is in all series with different strength, the fast one only in the first.
        double Slow(int t) => Math.Sin(2 * Math.PI * t / 40);
        double Fast(int t) => Math.Sin(2 * Math.PI * t / 8);
        int n = 200;
        double[] y = Enumerable.Range(0, n).Select(t => Fast(t) + 2 * Slow(t)).ToArray();
        double[][] rest = Enumerable.Range(0, others).Select(c => Enumerable.Range(0, n).Select(t => 100.0 * (c + 1) * Slow(t)).ToArray()).ToArray();

        var decomposition = new EMDDecomposition<double>(new Vector<double>(y), new EMDDecompositionOptions<double>
            { Algorithm = EMDAlgorithmType.Multivariate, MultivariateSeries = Matrix<double>.FromColumns(rest) });

        IReadOnlyList<Matrix<double>> modes = decomposition.MultivariateIntrinsicModeFunctions;
        Assert.Equal(decomposition.IntrinsicModeFunctions.Count, modes.Count);
        Assert.All(modes, mode => Assert.Equal((n, others + 1), (mode.Rows, mode.Columns)));
        double Off(double[] got, Func<int, double> want) => Enumerable.Range(20, n - 40).Max(t => Math.Abs(got[t] - want(t)));
        Assert.True(Off(modes[0].GetColumn(0).ToArray(), Fast) < 0.2, $"fast wave off by {Off(modes[0].GetColumn(0).ToArray(), Fast)}");
        Assert.True(Off(modes[1].GetColumn(0).ToArray(), t => 2 * Slow(t)) < 0.3, $"slow wave off by {Off(modes[1].GetColumn(0).ToArray(), t => 2 * Slow(t))}");
        Assert.True(Off(modes[1].GetColumn(1).ToArray(), t => 100 * Slow(t)) < 20, $"slow wave of the second series off by {Off(modes[1].GetColumn(1).ToArray(), t => 100 * Slow(t))}");
        Assert.Equal(modes[0].GetColumn(0).ToArray(), decomposition.IntrinsicModeFunctions[0].ToArray());
    }

    [Fact]
    public void A_series_without_oscillations_is_its_own_trend()
    {
        foreach (double[] y in new[] { Enumerable.Range(0, 30).Select(t => 0.5 * t).ToArray(), Enumerable.Repeat(4.0, 30).ToArray() })
        {
            foreach (var algorithm in new[] { EMDAlgorithmType.Standard, EMDAlgorithmType.Ensemble, EMDAlgorithmType.CompleteEnsemble })
            {
                var decomposition = new EMDDecomposition<double>(new Vector<double>(y),
                    new EMDDecompositionOptions<double> { Algorithm = algorithm, EnsembleSize = 3, NoiseWidth = 0.0 });
                Assert.Empty(decomposition.IntrinsicModeFunctions);
                Assert.True(Gap(y, Part(decomposition, DecompositionComponentType.Trend)) < 1e-12);
            }
        }
    }

    [Theory]
    [InlineData(null)]
    [InlineData(0.0)]
    public void The_complete_ensemble_finds_no_oscillation_in_a_steep_line(double? noiseWidth)
    {
        foreach (double[] y in new[] { Enumerable.Range(0, 30).Select(t => 0.5 * t), Enumerable.Range(0, 300).Select(t => (double)t) }.Select(v => v.ToArray()))
        {
            var decomposition = new EMDDecomposition<double>(new Vector<double>(y),
                new EMDDecompositionOptions<double> { Algorithm = EMDAlgorithmType.CompleteEnsemble, NoiseWidth = noiseWidth, Seed = 1 });
            Assert.Empty(decomposition.IntrinsicModeFunctions);
            Assert.True(Gap(y, Part(decomposition, DecompositionComponentType.Trend)) < 1e-12 * y.Max());
        }
    }

    [Theory]
    [InlineData(1e200, 0.0)]
    [InlineData(1e6, 1.0)]
    public void The_level_of_another_series_hides_nothing(double level, double swing)
    {
        double[] y = Enumerable.Range(0, 41).Select(t => 5.0 + 2 * (t % 2)).ToArray();
        EMDDecomposition<double> With(double offset) => new(new Vector<double>(y), new EMDDecompositionOptions<double>
        {
            Algorithm = EMDAlgorithmType.Multivariate,
            MaxImf = 1,
            MultivariateSeries = Matrix<double>.FromColumns(y.Select((_, t) => offset + swing * Math.Cos(2.0 * t)).ToArray()),
        });

        EMDDecomposition<double> near = With(0.0), far = With(level);
        double[] mode = Assert.Single(far.IntrinsicModeFunctions).ToArray();
        Assert.True(Gap(Assert.Single(near.IntrinsicModeFunctions).ToArray(), mode) < 1e-6);
        double[] trend = Part(far, DecompositionComponentType.Trend);
        Assert.InRange(trend.Average(), 5.5, 6.5);
        Assert.True(Gap(y, trend.Zip(mode, (slow, fast) => slow + fast).ToArray()) < 1e-12);
    }

    /// <remarks>
    /// Averaging an oscillation only over the copies that have it gives errors of 0.20 to 0.27, 0.78 to 1.22 and 0.16 to 0.22: one
    /// found in few copies then counts in full and is missing from the trend.
    /// </remarks>
    [Theory]
    [InlineData("curve", 0.14)]
    [InlineData("half wave", 0.60)]
    [InlineData("line", 0.13)]
    public void An_oscillation_of_few_copies_hardly_counts(string shape, double limit)
    {
        double[] time = Enumerable.Range(0, 300).Select(t => t / 299.0).ToArray();
        double[] trend = time.Select(t => shape == "curve" ? 3 * t + 1.5 * t * t : shape == "line" ? 4 * t : 2 * Math.Sin(Math.PI * t)).ToArray();
        var y = new Vector<double>(time.Zip(trend, (t, level) => level + Math.Sin(40 * Math.PI * t) + 0.5 * Math.Sin(14 * Math.PI * t)).ToArray());
        double off = new[] { 1, 2, 3 }.Average(seed =>
        {
            var options = new EMDDecompositionOptions<double> { Algorithm = EMDAlgorithmType.Ensemble, EnsembleSize = 100, NoiseWidth = 0.05, Seed = seed };
            double[] found = Part(new EMDDecomposition<double>(y, options), DecompositionComponentType.Trend);
            return Math.Sqrt(found.Zip(trend, (a, b) => (a - b) * (a - b)).Average());
        });
        Assert.True(off < limit, $"the trend is off by {off}");
    }

    [Fact]
    public void What_the_copies_leave_stays_in_the_trend()
    {
        double[] y = { 5, 7, 5, 7, 5, 7, 5 };
        var one = new EMDDecomposition<double>(new Vector<double>(y),
            new EMDDecompositionOptions<double> { Algorithm = EMDAlgorithmType.Ensemble, MaxImf = 1, NoiseWidth = 0.0, EnsembleSize = 3 });
        Assert.Single(one.IntrinsicModeFunctions);
        Assert.All(Part(one, DecompositionComponentType.Trend), level => Assert.InRange(level, 5.5, 6.5));

        double[] line = Enumerable.Range(0, 200).Select(t => 0.03 * t).ToArray();
        double[] waves = line.Select((level, t) => level + Math.Sin(2 * Math.PI * t / 8) + 1.5 * Math.Sin(2 * Math.PI * t / 37)).ToArray();
        var many = new EMDDecomposition<double>(new Vector<double>(waves),
            new EMDDecompositionOptions<double> { Algorithm = EMDAlgorithmType.Ensemble, EnsembleSize = 50, Seed = 1 });
        double[] trend = Part(many, DecompositionComponentType.Trend);
        double off = Math.Sqrt(Enumerable.Range(10, 180).Average(t => Math.Pow(trend[t] - line[t], 2)));
        Assert.True(off < 0.4, $"the trend is off by {off}");
    }

    [Theory]
    [InlineData(1e200)]
    [InlineData(1e-200)]
    public void Huge_and_tiny_units_change_only_the_unit(double unit)
    {
        double[] y = Numbers(Cases.Value[0].GetProperty("series"));
        double[][] Modes(EMDAlgorithmType algorithm, double scale)
        {
            Vector<double> Scaled(Func<double, double> value) => new(y.Select(v => value(v) * scale).ToArray());
            var options = new EMDDecompositionOptions<double> { Algorithm = algorithm };
            if (algorithm == EMDAlgorithmType.Multivariate) options.MultivariateSeries = Matrix<double>.FromColumns(Scaled(v => v * v));
            return new EMDDecomposition<double>(Scaled(v => v), options).IntrinsicModeFunctions.Select(mode => mode.ToArray().Select(v => v / scale).ToArray()).ToArray();
        }

        foreach (var algorithm in new[] { EMDAlgorithmType.Standard, EMDAlgorithmType.Multivariate })
        {
            double[][] expected = Modes(algorithm, 1.0), actual = Modes(algorithm, unit);
            Assert.Equal(expected.Length, actual.Length);
            for (int k = 0; k < expected.Length; k++) Assert.True(Gap(expected[k], actual[k]) < 1e-9, $"{algorithm}, oscillation {k + 1}");
        }
    }

    [Fact]
    public void The_seed_of_the_base_class_is_the_seed()
    {
        double[] y = Numbers(Cases.Value[0].GetProperty("series"));
        double[] Run()
        {
            var options = new EMDDecompositionOptions<double> { Algorithm = EMDAlgorithmType.Ensemble, EnsembleSize = 2 };
            ((ModelOptions)options).Seed = 3;
            return new EMDDecomposition<double>(new Vector<double>(y), options).IntrinsicModeFunctions[0].ToArray();
        }

        Assert.Equal(Run(), Run());
    }

    [Fact]
    public void Settings_that_cannot_work_say_why()
    {
        string Message(Action<EMDDecompositionOptions<double>> set, int n = 20)
        {
            var options = new EMDDecompositionOptions<double>();
            set(options);
            return Assert.ThrowsAny<ArgumentException>(() => new EMDDecomposition<double>(new Vector<double>(Enumerable.Range(0, n).Select(t => Math.Sin(t)).ToArray()), options)).Message;
        }

        // A constant series needs no envelope, so only the check of the settings can notice an unknown one.
        var constant = new Vector<double>(new[] { 4.0, 4.0, 4.0 });
        Assert.Throws<ArgumentOutOfRangeException>(() => new EMDDecomposition<double>(constant, new EMDDecompositionOptions<double> { Algorithm = (EMDAlgorithmType)99 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => new EMDDecomposition<double>(constant, new EMDDecompositionOptions<double> { Envelope = (EMDEnvelopeType)99 }));
        Assert.Contains("At least 1 oscillation", Message(o => o.MaxImf = 0));
        Assert.Contains("At least 2 rounds", Message(o => o.MaxSiftingIterations = 1));
        Assert.Contains("At least 1 copy", Message(o => o.EnsembleSize = 0));
        Assert.Contains("not negative", Message(o => o.NoiseWidth = -1));
        Assert.Contains("not negative", Message(o => o.EnergyRatioThreshold = double.NaN));
        Assert.Contains("needs MultivariateSeries", Message(o => o.Algorithm = EMDAlgorithmType.Multivariate));
        Assert.Contains("only used by the multivariate", Message(o => o.MultivariateSeries = new Matrix<double>(20, 1)));
        Assert.Contains("one row for each of the 20", Message(o => { o.Algorithm = EMDAlgorithmType.Multivariate; o.MultivariateSeries = new Matrix<double>(19, 1); }));
        Assert.Contains("at least 3", Message(_ => { }, 2));
    }
}
