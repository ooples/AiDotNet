using System;
using System.Linq;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Regression.MixedEffects;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Regression;

/// <summary>
/// Reference values from <c>scripts/reference-fixtures/mixed_effects_robust_errors.py</c> (statsmodels 0.15).
/// </summary>
public class MixedEffectsRobustErrorTests
{
    private static (Matrix<double> X, Vector<double> Y, int[] Groups) Data()
    {
        const int n = 60, groups = 12;
        var x = new Matrix<double>(n, 2);
        var y = new Vector<double>(n);
        var group = new int[n];
        for (int i = 0; i < n; i++)
        {
            int g = group[i] = ((i * i) + (i / 7)) % groups;
            x[i, 0] = Math.Sin(1.7 * i) * 2.0;
            x[i, 1] = Math.Cos((0.9 * i) + 0.4);
            double noise = Math.Sin((12.9898 * i) + 0.3) * (0.3 + (0.4 * Math.Abs(x[i, 0])));
            y[i] = 1.5 + (0.8 * x[i, 0]) - (0.5 * x[i, 1]) + (1.1 * Math.Cos((2.3 * g * g) + 0.2)) + noise;
        }

        return (x, y, group);
    }

    private static MixedEffectsModel<double> Model(bool robust, bool center) => new(new MixedEffectsModelOptions
    {
        UseRobustStandardErrors = robust, CenterFeatures = center, MinObservationsPerGroup = 1, MaxIterations = 20000, Tolerance = 1e-13,
    });

    private static void Close(double[] expected, Vector<double> actual, double tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.InRange(actual[i], expected[i] - tolerance, expected[i] + tolerance);
    }

    [Theory]
    [Trait("category", "unit")]
    [InlineData(1e-12f)]
    [InlineData(1e12f)]
    public void InSinglePrecision_VerySmallAndVeryLargeErrors_GiveTheirOwnScale(float error)
    {
        // Four rows of a constant with errors of +-e around zero: the sandwich is e^2 / 4.
        var groups = Enumerable.Range(0, 4).Select(i => new MixedModelGroup<float>(
            new Matrix<float>(new[,] { { 1f } }), new Matrix<float>(1, 1),
            new Vector<float>(new[] { i % 2 == 0 ? error : -error }), hasRandomEffects: false)).ToArray();
        float variance = error * error;
        var fit = new MixedModelFit<float>(
            new Vector<float>(1), new Matrix<float>(new[,] { { variance / 4f } }), new Matrix<float>(0, 0), variance,
            Array.Empty<Vector<float>>(), 0f, 1, true);

        Assert.Equal(1.0, LinearMixedModelEm<float>.RobustCovariance(groups, fit)[0, 0] / (variance / 4f), 5);
    }

    [Theory]
    [Trait("category", "unit")]
    [InlineData(true)]
    [InlineData(false)]
    public void WithoutGroups_MatchesTheHeteroscedasticityRobustErrorsOfStatsmodels(bool center)
    {
        var (x, y, _) = Data();
        var model = Model(robust: true, center);
        model.Train(x, y);
        Close(new[] { 0.117096335817252, 0.0833980507337769, 0.167469772353876 }, model.GetFixedEffectStandardErrors(), 1e-9);
    }

    [Theory]
    [Trait("category", "unit")]
    [InlineData(true, true, 0.206875649750093, 0.0543717318925978, 0.0889448077271574)]
    [InlineData(true, false, 0.206875649750093, 0.0543717318925978, 0.0889448077271574)]
    [InlineData(false, true, 0.21562256372966, 0.0637153477174396, 0.149182766957074)]
    public void WithGroups_MatchesTheSandwichOverGroups(bool robust, bool center, double intercept, double slope1, double slope2)
    {
        var (x, y, groups) = Data();
        var model = Model(robust, center);
        model.Train(x, y, groups);
        Close(new[] { intercept, slope1, slope2 }, model.GetFixedEffectStandardErrors(), 1e-4);
    }
}
