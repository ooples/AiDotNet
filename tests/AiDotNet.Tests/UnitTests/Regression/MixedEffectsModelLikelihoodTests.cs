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
}
