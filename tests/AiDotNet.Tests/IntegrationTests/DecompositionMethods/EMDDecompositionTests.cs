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

    [Fact]
    public void Multivariate_trend_preserves_small_observations_across_a_large_range()
    {
        double[] observations = [0, 1, 1e17];
        var fit = new EMDDecomposition<double>(new Vector<double>(observations), new EMDDecompositionOptions<double>
        {
            Algorithm = EMDAlgorithmType.Multivariate,
            MultivariateSeries = new Matrix<double>(observations.Length, 1)
        });

        Assert.Empty(fit.IntrinsicModeFunctions);
        Assert.Equal(observations, Part(fit, DecompositionComponentType.Trend));
    }

    [Fact]
    public void A_large_constant_companion_cannot_hide_an_oscillation_or_change_its_level()
    {
        var y = new[] { 0.0, 2, 0, 2, 0, 2, 0 };
        var fit = new EMDDecomposition<double>(new Vector<double>(y), new EMDDecompositionOptions<double>
        {
            Algorithm = EMDAlgorithmType.Multivariate,
            MultivariateSeries = Matrix<double>.FromColumns(Enumerable.Repeat(1e200, y.Length).ToArray())
        });
        var mode = Assert.Single(fit.MultivariateIntrinsicModeFunctions);
        Assert.All(mode.GetColumn(1).ToArray(), v => Assert.Equal(0.0, v));
        Assert.True(Gap(y.Select(v => v - 1.0).ToArray(), mode.GetColumn(0).ToArray()) < 1e-12);
        Assert.All(Part(fit, DecompositionComponentType.Trend), v => Assert.Equal(1.0, v, 12));
    }

    [Fact]
    public void Rounding_in_a_constant_companion_changes_nothing()
    {
        double[] y = Enumerable.Range(0, 41).Select(t => 5.0 + 2 * (t % 2)).ToArray();
        double[][] Modes(Func<int, double> companion) => new EMDDecomposition<double>(new Vector<double>(y), new EMDDecompositionOptions<double>
        {
            Algorithm = EMDAlgorithmType.Multivariate,
            MultivariateSeries = Matrix<double>.FromColumns(Enumerable.Range(0, y.Length).Select(companion).ToArray()),
        }).IntrinsicModeFunctions.Select(mode => mode.ToArray()).ToArray();

        // 0.1 + 0.2 is one rounding step above 0.3.
        Assert.Equal(Modes(_ => 0.3), Modes(t => t % 3 == 0 ? 0.1 + 0.2 : 0.3));
    }

    [Fact]
    public void Complete_ensemble_extracts_only_genuine_first_modes()
    {
        var options = new EMDDecompositionOptions<double>
            { Algorithm = EMDAlgorithmType.CompleteEnsemble, NoiseWidth = 0.0, EnsembleSize = 1, Seed = 7 };
        var ramp = Enumerable.Range(0, 7).Select(t => (double)t).ToArray();
        var smooth = new EMDDecomposition<double>(new Vector<double>(ramp), options);
        Assert.Empty(smooth.IntrinsicModeFunctions);
        Assert.True(Gap(ramp, Part(smooth, DecompositionComponentType.Trend)) < 1e-12);
        var wave = new[] { 0.0, 2, 0, 2, 0, 2, 0 };
        var oscillating = new EMDDecomposition<double>(new Vector<double>(wave), options);
        var mode = Assert.Single(oscillating.IntrinsicModeFunctions);
        Assert.True(Gap(wave.Select(v => v - 1.0).ToArray(), mode.ToArray()) < 1e-12);
    }

    [Fact]
    public void A_trial_without_a_mode_does_not_dilute_another_trials_first_mode()
    {
        var method = new EmpiricalModes { MaxSifting = 100, Envelope = EMDEnvelopeType.Cubic, EnergyRatio = 0.2 };
        var series = Enumerable.Range(0, 7).Select(t => (double)t).ToArray();
        double[] noise = { -1, 1, -1, 1, -1, 1, -1 };
        double[] First(params double[][] trials) =>
            Assert.Single(method.CompleteEnsemble(series, trials, 2.0, 0.01, 0.05, 1).Modes);
        Assert.Equal(First(noise), First(new double[series.Length], noise));
    }

    [Fact]
    public void With_all_copies_a_mode_counts_by_its_share_and_the_parts_add_up()
    {
        double[] line = Enumerable.Range(0, 7).Select(t => (double)t).ToArray();
        double[][] noise = { new double[line.Length], new double[] { -1, 1, -1, 1, -1, 1, -1 } };
        Assert.Equal(EnsembleModeAverage.CopiesWithMode, new EMDDecompositionOptions<double>().ModeAverage);
        Assert.Throws<ArgumentOutOfRangeException>(() => new EMDDecompositionOptions<double> { ModeAverage = (EnsembleModeAverage)9 }.Validate());

        foreach (var algorithm in new[] { EMDAlgorithmType.Ensemble, EMDAlgorithmType.CompleteEnsemble })
        {
            // Only the second copy has an oscillation.
            EMDDecomposition<double> With(EnsembleModeAverage average) => new(new Vector<double>(line), new EMDDecompositionOptions<double>(
                new EMDDecompositionOptions<double> { Algorithm = algorithm, NoiseWidth = 2.0, MaxImf = 1, ModeAverage = average }), noise);
            EMDDecomposition<double> having = With(EnsembleModeAverage.CopiesWithMode), all = With(EnsembleModeAverage.AllCopies);
            double[] full = Assert.Single(having.IntrinsicModeFunctions).ToArray(), share = Assert.Single(all.IntrinsicModeFunctions).ToArray();
            Assert.True(full.Max(Math.Abs) > 0.1);
            Assert.True(Gap(full.Select(v => 0.5 * v).ToArray(), share) < 1e-12);
            foreach (var decomposition in new[] { having, all })
            {
                double[] trend = Part(decomposition, DecompositionComponentType.Trend), mode = decomposition.IntrinsicModeFunctions[0].ToArray();
                Assert.True(Gap(line, trend.Zip(mode, (slow, fast) => slow + fast).ToArray()) < 1e-12);
            }
        }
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
        return a.Zip(b, (x, y) => Math.Abs(x - y)).Max();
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
           from setting in new[] { "Cubic", "Akima", "Pchip", "CubicHermite", "Linear", "Quadratic", "one", "strict", "few", "ensemble", "ensemble_all", "complete" }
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

            if (setting is "ensemble" or "ensemble_all" or "complete")
            {
                options.Algorithm = setting == "complete" ? EMDAlgorithmType.CompleteEnsemble : EMDAlgorithmType.Ensemble;
                if (setting == "ensemble_all") options.ModeAverage = EnsembleModeAverage.AllCopies;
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
            foreach (var algorithm in new[] { EMDAlgorithmType.Standard, EMDAlgorithmType.CompleteEnsemble })
            {
                if (algorithm == EMDAlgorithmType.CompleteEnsemble && y[1] != y[0]) continue;
                var decomposition = new EMDDecomposition<double>(new Vector<double>(y), new EMDDecompositionOptions<double> { Algorithm = algorithm });
                Assert.Empty(decomposition.IntrinsicModeFunctions);
                Assert.True(Gap(y, Part(decomposition, DecompositionComponentType.Trend)) < 1e-12);
            }
        }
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
