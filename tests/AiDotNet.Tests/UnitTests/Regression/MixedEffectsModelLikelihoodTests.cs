using System;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Regression;

/// <summary>
/// Issue #2970 bug 6: GetLogLikelihood returned the conditional density p(y | BLUPs), not the marginal (restricted)
/// likelihood REML / ML maximize, and GetFixedEffects reported the intercept of the centered features. The references
/// are statsmodels 0.15's MixedLM(y, [1, x1, x2], groups).fit(reml=...) llf and fe_params on the data below.
/// </summary>
public class MixedEffectsModelLikelihoodTests
{
    // 15 groups of 20 rows: u_g ~ 0.8 N(0, 1), y = 1 + 2 x1 - x2 + u_g + N(0, 1).
    private static (Matrix<double> X, Vector<double> Y, int[] Groups) Data()
    {
        var rng = new ReferenceLcg(55);
        var x = new Matrix<double>(300, 2);
        var y = new Vector<double>(300);
        var groups = new int[300];
        int row = 0;
        for (int g = 0; g < 15; g++)
        {
            double u = 0.8 * rng.Normal();
            for (int r = 0; r < 20; r++, row++)
            {
                x[row, 0] = rng.Normal();
                x[row, 1] = rng.Normal();
                y[row] = 1 + 2 * x[row, 0] - x[row, 1] + u + rng.Normal();
                groups[row] = g;
            }
        }

        return (x, y, groups);
    }

    [Theory]
    [Trait("category", "unit")]
    [InlineData(MixedEffectsOptimization.REML, -455.9928094270207, 0.7872669768588686, 2.0124939677606655, -0.9834476488530965)]
    [InlineData(MixedEffectsOptimization.ML, -451.60832781498686, 0.7872510553060172, 2.0124378068690607, -0.9836568562233746)]
    public void LogLikelihoodAndIntercept_MatchStatsmodels(
        MixedEffectsOptimization method, double llf, double intercept, double slope1, double slope2)
    {
        var (x, y, groups) = Data();
        var model = new MixedEffectsModel<double>(new MixedEffectsModelOptions
        {
            OptimizationMethod = method,
            MaxIterations = 5000,
            Tolerance = 1e-12
        });
        model.Train(x, y, groups);

        // The conditional log-likelihood given the BLUPs is -426.04 on this data (REML).
        Assert.Equal(llf, model.GetLogLikelihood(x, y, groups), 2);

        var fixedEffects = model.GetFixedEffects();
        Assert.Equal(intercept, fixedEffects[0], 3);
        Assert.Equal(slope1, fixedEffects[1], 3);
        Assert.Equal(slope2, fixedEffects[2], 3);
    }

    /// <summary>
    /// The reported intercept is the caller-scale b0 - sum_j b_j mean_j, so its standard error is sqrt(a' C a), not the
    /// centered intercept's: statsmodels MixedLM (REML) bse_fe on the same data.
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void InterceptStandardError_MatchesTheReportedIntercept()
    {
        var (x, y, groups) = Data();
        var model = new MixedEffectsModel<double>(new MixedEffectsModelOptions { MaxIterations = 5000, Tolerance = 1e-12 });
        model.Train(x, y, groups);

        var standardErrors = model.GetFixedEffectStandardErrors();
        Assert.Equal(0.21261623218593564, standardErrors[0], 3);
        Assert.Equal(0.060612791796482185, standardErrors[1], 3);
        Assert.Equal(0.06281148674369999, standardErrors[2], 3);
    }

    /// <summary>
    /// Evaluating one row of each fitted group keeps that group's random intercept: the marginal density of a single row
    /// is N(x b, sigma^2 + tau^2). Reference: statsmodels ML parameters, -26.689 (it is -28.496 if the random effect is
    /// dropped because the evaluated group has fewer than MinObservationsPerGroup rows).
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void LogLikelihoodOfASubset_KeepsTheFittedRandomEffects()
    {
        var (x, y, groups) = Data();
        var model = new MixedEffectsModel<double>(new MixedEffectsModelOptions
        {
            OptimizationMethod = MixedEffectsOptimization.ML,
            MaxIterations = 5000,
            Tolerance = 1e-12
        });
        model.Train(x, y, groups);

        var rows = new int[15];
        for (int g = 0; g < 15; g++) rows[g] = 20 * g;
        var subsetX = x.GetRows(rows);
        var subsetY = new Vector<double>(15);
        var subsetGroups = new int[15];
        for (int g = 0; g < 15; g++)
        {
            subsetY[g] = y[rows[g]];
            subsetGroups[g] = groups[rows[g]];
        }

        Assert.Equal(-26.688986635137077, model.GetLogLikelihood(subsetX, subsetY, subsetGroups), 1);
    }
}
