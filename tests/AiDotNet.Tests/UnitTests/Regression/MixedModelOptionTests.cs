using System;
using System.Linq;
using AiDotNet.Models.Options;
using AiDotNet.Regression.MixedEffects;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Regression;

/// <summary>
/// Options of the linear and generalized linear mixed models that nothing read. Reference values from
/// <c>scripts/reference-fixtures/mixed_effects_penalties.py</c> (statsmodels 0.15 and SciPy 1.18).
/// </summary>
public class MixedModelOptionTests
{
    private static readonly double[] FixedEffects = { 1.40707853956062, 0.7495535339916605, -0.5306676055809627 };

    /// <summary>The columns x1, x2 and the group; optionally a copy of x1 as another column.</summary>
    private static (Matrix<double> X, Vector<double> Y) Data(bool collinear = false)
    {
        const int n = 60, groups = 12;
        var x = new Matrix<double>(n, collinear ? 4 : 3);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            int g = ((i * i) + (i / 7)) % groups;
            x[i, 0] = Math.Sin(1.7 * i) * 2.0;
            x[i, 1] = Math.Cos((0.9 * i) + 0.4);
            x[i, 2] = g;
            if (collinear) x[i, 3] = x[i, 0];
            double noise = Math.Sin((12.9898 * i) + 0.3) * (0.3 + (0.4 * Math.Abs(x[i, 0])));
            y[i] = 1.5 + (0.8 * x[i, 0]) - (0.5 * x[i, 1]) + (1.1 * Math.Cos((2.3 * g * g) + 0.2)) + noise;
        }

        return (x, y);
    }

    private static LinearMixedModel<double> Train(LinearMixedModelOptions<double> options, bool collinear = false)
    {
        var (x, y) = Data(collinear);
        var model = new LinearMixedModel<double>(options).AddRandomIntercept("group", 2);
        model.Train(x, y);
        return model;
    }

    private static void Close(double expected, double actual, double tolerance)
        => Assert.InRange(actual, expected - tolerance, expected + tolerance);

    private static void Close(double[] expected, Vector<double> actual, double tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Close(expected[i], actual[i], tolerance);
    }

    [Theory]
    [Trait("category", "unit")]
    [InlineData(MixedEffectsOptimizer.NewtonRaphson)]
    [InlineData(MixedEffectsOptimizer.FisherScoring)]
    [InlineData(MixedEffectsOptimizer.EM)]
    public void EveryOptimizer_ReachesTheReference(MixedEffectsOptimizer optimizer)
    {
        // EM needs its limits raised; the other two reach the maximum with the library's defaults.
        var options = optimizer == MixedEffectsOptimizer.EM
            ? new LinearMixedModelOptions<double> { Optimizer = optimizer, MaxIterations = 20000, Tolerance = 1e-13 }
            : new LinearMixedModelOptions<double> { Optimizer = optimizer };
        var model = Train(options);

        Close(FixedEffects, model.FixedEffects, 1e-4);
        Close(new[] { 0.21562256372966, 0.0637153477174396, 0.149182766957074 }, model.FixedEffectStandardErrors, 1e-4);
        Close(0.41267340034917055, model.VarianceComponents.ResidualVariance.Variance, 1e-3);
        Close(0.46802393392683606, model.VarianceComponents.RandomEffectVariances[0].Variance, 1e-3);
        var (lower, upper) = model.FixedEffectConfidenceIntervals;
        Close(1.40707853956062 - (1.959963984540054 * 0.21562256372966), lower[0], 1e-3);
        Close(1.40707853956062 + (1.959963984540054 * 0.21562256372966), upper[0], 1e-3);
    }

    [Fact]
    [Trait("category", "unit")]
    public void VarianceIntervals_MatchTheSecondDerivativesOfTheLikelihood()
    {
        var components = Train(new LinearMixedModelOptions<double>()).VarianceComponents;
        var group = components.RandomEffectVariances[0];
        Close(0.08564002862361582, components.ResidualVariance.StandardError, 1e-3);
        Close(0.2747646863202595, components.ResidualVariance.ConfidenceIntervalLower, 2e-3);
        Close(0.6198006652035689, components.ResidualVariance.ConfidenceIntervalUpper, 2e-3);
        Close(0.23599353086680946, group.StandardError, 1e-3);
        Close(0.17420611422983978, group.ConfidenceIntervalLower, 2e-3);
        Close(1.2573979030342834, group.ConfidenceIntervalUpper, 2e-3);

        var narrower = Train(new LinearMixedModelOptions<double> { ConfidenceLevel = 0.5 }).VarianceComponents.RandomEffectVariances[0];
        Assert.True(narrower.ConfidenceIntervalLower > group.ConfidenceIntervalLower);
        Assert.True(narrower.ConfidenceIntervalUpper < group.ConfidenceIntervalUpper);

        var none = Train(new LinearMixedModelOptions<double> { ComputeVarianceCI = false }).VarianceComponents;
        Assert.Equal(0.0, none.RandomEffectVariances[0].StandardError);
        Assert.Equal(0.0, none.ResidualVariance.ConfidenceIntervalUpper);
    }

    /// <summary>
    /// Six groups of four with the same spread inside each group and almost the same mean: the between-group variance of the
    /// analysis of variance is negative.
    /// </summary>
    private static (Matrix<double> X, Vector<double> Y, double Within, double Between) SpreadInsideGroups()
    {
        const int groups = 6, size = 4;
        var x = new Matrix<double>(groups * size, 1);
        var y = new Vector<double>(groups * size);
        double[] inside = { -3.0, -1.0, 1.0, 3.0 };
        for (int i = 0; i < y.Length; i++)
        {
            x[i, 0] = i / size;
            y[i] = 10.0 + (0.1 * (i / size)) + inside[i % size];
        }

        // Restricted maximum likelihood gives the estimates of the analysis of variance for balanced groups.
        double within = groups * inside.Sum(v => v * v) / (groups * (size - 1));
        double mean = Enumerable.Range(0, groups).Average(g => 0.1 * g);
        double between = size * Enumerable.Range(0, groups).Sum(g => Math.Pow((0.1 * g) - mean, 2)) / (groups - 1);
        return (x, y, within, (between - within) / size);
    }

    [Theory]
    [Trait("category", "unit")]
    [InlineData(MixedEffectsOptimizer.NewtonRaphson)]
    [InlineData(MixedEffectsOptimizer.FisherScoring)]
    public void WithoutTheBound_AVarianceCanBeNegative(MixedEffectsOptimizer optimizer)
    {
        var (x, y, within, between) = SpreadInsideGroups();
        Assert.True(between < 0.0);
        var free = new LinearMixedModel<double>(new LinearMixedModelOptions<double>
        {
            Optimizer = optimizer, BoundVarianceComponents = false, Tolerance = 1e-10,
        }).AddRandomIntercept("group", 0);
        free.Train(x, y);
        var bounded = new LinearMixedModel<double>(new LinearMixedModelOptions<double> { Optimizer = optimizer })
            .AddRandomIntercept("group", 0);
        bounded.Train(x, y);

        var component = free.VarianceComponents.RandomEffectVariances[0];
        Close(between, component.Variance, 1e-4);
        Close(within, free.VarianceComponents.ResidualVariance.Variance, 1e-4);
        Assert.True(component.ConfidenceIntervalLower < between && component.ConfidenceIntervalUpper > between);
        Close(0.0, bounded.VarianceComponents.RandomEffectVariances[0].Variance, 1e-3);
        Assert.True(double.IsNaN(bounded.VarianceComponents.RandomEffectVariances[0].StandardError));
    }

    [Fact]
    [Trait("category", "unit")]
    public void WithoutTheBound_EmAndLaplaceAreRefused()
    {
        Assert.Contains("NewtonRaphson", Assert.Throws<NotSupportedException>(() => Train(new LinearMixedModelOptions<double>
        {
            Optimizer = MixedEffectsOptimizer.EM, BoundVarianceComponents = false,
        })).Message);
        Assert.Contains("PQL", Assert.Throws<NotSupportedException>(
            () => TrainCounts(options =>
            {
                options.EstimationMethod = GLMMEstimationMethod.Laplace;
                options.BoundVarianceComponents = false;
            })).Message);
    }

    [Fact]
    [Trait("category", "unit")]
    public void WithoutBlups_PredictionsUseTheFixedEffectsAlone()
    {
        var (x, _) = Data();
        var with = Train(new LinearMixedModelOptions<double>());
        var without = Train(new LinearMixedModelOptions<double> { ComputeBLUPs = false });
        var beta = without.FixedEffects;
        var predicted = without.Predict(x);

        Assert.Equal(0, without.RandomEffects[0].NumberOfGroups);
        Assert.Equal(12, with.RandomEffects[0].NumberOfGroups);
        Assert.Equal(with.ConditionalRSquared, without.ConditionalRSquared, 10);
        for (int i = 0; i < x.Rows; i++) Close(beta[0] + (beta[1] * x[i, 0]) + (beta[2] * x[i, 1]), predicted[i], 1e-10);
    }

    [Fact]
    [Trait("category", "unit")]
    public void Cholesky_GivesTheSameFit_AndRefusesCollinearColumns()
    {
        var model = Train(new LinearMixedModelOptions<double> { UseSVD = false });
        Close(Train(new LinearMixedModelOptions<double>()).FixedEffects.ToArray(), model.FixedEffects, 1e-8);

        Assert.Contains("UseSVD", Assert.Throws<InvalidOperationException>(
            () => Train(new LinearMixedModelOptions<double> { UseSVD = false }, collinear: true)).Message);
        var fitted = Train(new LinearMixedModelOptions<double>(), collinear: true).FixedEffects;
        Close(FixedEffects[1], fitted[1] + fitted[3], 1e-4);
    }

    private static GeneralizedLinearMixedModel<double> TrainCounts(Action<GLMMOptions<double>> change)
    {
        var (x, y) = Data();
        var options = new GLMMOptions<double>
        {
            NegBinomialTheta = 1.0, Family = GLMMFamily.Poisson, LinkFunction = GLMMLinkFunction.Log, MaxIterations = 500,
            Tolerance = 1e-14,
        };
        change(options);
        var model = new GeneralizedLinearMixedModel<double>(options).AddRandomIntercept("group", 2);
        model.Train(x, new Vector<double>(y.Select(value => Math.Round(Math.Exp(0.6 * value))).ToArray()));
        return model;
    }

    [Theory]
    [Trait("category", "unit")]
    [InlineData(1, 0.9191539918914522, 0.43995972501526903, -0.29888941276134984, 0.33564986594595003)]
    [InlineData(25, 0.918977454426158, 0.43997392425488485, -0.298989417767596, 0.33656921355714153)]
    public void Quadrature_MatchesTheReference(int points, double intercept, double slope1, double slope2, double deviation)
    {
        // One point is the Laplace approximation; the reference for 25 points used 60.
        var model = TrainCounts(options =>
        {
            options.EstimationMethod = GLMMEstimationMethod.AdaptiveGaussHermite;
            options.QuadraturePoints = points;
        });

        Close(new[] { slope1, slope2, intercept }, model.FixedEffects, 1e-5);
        Close(deviation * deviation, model.VarianceComponents.RandomEffectVariances[0].Variance, 1e-5);
        Assert.Throws<ArgumentOutOfRangeException>(() => new GLMMOptions<double> { QuadraturePoints = 0 });
    }

    [Fact]
    [Trait("category", "unit")]
    public void GeneralizedModel_ReportsIntervalsOfItsFixedEffects()
    {
        // The intercept is the last fixed effect of this model.
        var model = TrainCounts(options =>
        {
            options.EstimationMethod = GLMMEstimationMethod.Laplace;
            options.ConfidenceLevel = 0.9;
        });
        var errors = new[] { 0.06042047534855782, 0.12334642226435356, 0.13161724335548583 };
        Close(new[] { 0.43995972501526903, -0.29888941276134984, 0.9191539918914522 }, model.FixedEffects, 1e-5);
        Close(errors, model.FixedEffectStandardErrors, 1e-5);
        var (lower, upper) = model.FixedEffectConfidenceIntervals;
        for (int j = 0; j < 3; j++) Close(2.0 * 1.6448536269514722 * errors[j], upper[j] - lower[j], 5e-3);

        Assert.Throws<InvalidOperationException>(
            () => TrainCounts(options => options.ComputeConfidenceIntervals = false).FixedEffectStandardErrors);
        Assert.Throws<ArgumentOutOfRangeException>(() => TrainCounts(options => options.ConfidenceLevel = 1.0));
    }
}
