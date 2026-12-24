using System;
using System.Linq;
using AiDotNet.Models.Options;
using AiDotNet.Regression.MixedEffects;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Regression;

/// <summary>
/// The generalized linear mixed model against independent fits of the same likelihood
/// (scripts/reference-fixtures/mixed_effects_penalties.py).
/// </summary>
public class GeneralizedLinearMixedModelPaperTests
{
    internal static GeneralizedLinearMixedModel<double> TrainCounts(Action<GLMMOptions<double>> change)
    {
        var (x, y) = LinearMixedModelPaperTests.Data();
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

        LinearMixedModelPaperTests.Close(new[] { slope1, slope2, intercept }, model.FixedEffects, 1e-5);
        LinearMixedModelPaperTests.Close(deviation * deviation, model.VarianceComponents.RandomEffectVariances[0].Variance, 1e-5);
        Assert.Throws<ArgumentOutOfRangeException>(() => new GLMMOptions<double> { QuadraturePoints = 0 });
    }

    [Fact]
    [Trait("category", "unit")]
    public void ReportsIntervalsOfItsFixedEffects()
    {
        // The intercept is the last fixed effect of this model.
        var model = TrainCounts(options =>
        {
            options.EstimationMethod = GLMMEstimationMethod.Laplace;
            options.ConfidenceLevel = 0.9;
        });
        var errors = new[] { 0.06042047534855782, 0.12334642226435356, 0.13161724335548583 };
        LinearMixedModelPaperTests.Close(new[] { 0.43995972501526903, -0.29888941276134984, 0.9191539918914522 }, model.FixedEffects, 1e-5);
        LinearMixedModelPaperTests.Close(errors, model.FixedEffectStandardErrors, 1e-5);
        var (lower, upper) = model.FixedEffectConfidenceIntervals;
        for (int j = 0; j < 3; j++) LinearMixedModelPaperTests.Close(2.0 * 1.6448536269514722 * errors[j], upper[j] - lower[j], 5e-3);

        Assert.Throws<InvalidOperationException>(
            () => TrainCounts(options => options.ComputeConfidenceIntervals = false).FixedEffectStandardErrors);
        Assert.Throws<ArgumentOutOfRangeException>(() => TrainCounts(options => options.ConfidenceLevel = 1.0));
    }
}
