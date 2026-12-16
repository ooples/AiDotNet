using System;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Regression;

/// <summary>
/// Issue #2970 bug 3: the line search accepted a step only when its mean natural-gradient norm was below 5, an absolute
/// bound in target units (ngboost 0.5; removed in ngboost 0.6), so the fit depended on the units of y (diabetes test
/// R^2 0.25 in raw units, 0.46 after y / 100). Without the cap every step of the Normal NGBoost scales with the target:
/// the trees see gradients scaled uniformly, and the log-likelihood changes by a constant.
/// </summary>
public class NGBoostTargetUnitsTests
{
    [Fact]
    [Trait("category", "unit")]
    public void Predictions_FollowTheUnitsOfTheTarget()
    {
        var rng = new ReferenceLcg(321);
        var x = new Matrix<double>(200, 3);
        var y = new Vector<double>(200);
        var yScaled = new Vector<double>(200);
        for (int i = 0; i < 200; i++)
        {
            for (int j = 0; j < 3; j++) x[i, j] = rng.Normal();
            y[i] = 150 + 40 * x[i, 0] - 25 * x[i, 1] * x[i, 2] + 30 * rng.Normal();
            yScaled[i] = y[i] / 100;
        }

        NGBoostRegression<double> Fit(Vector<double> target)
        {
            var model = new NGBoostRegression<double>(new NGBoostRegressionOptions<double>
            {
                NumberOfIterations = 100,
                LearningRate = 0.05,
                MaxDepth = 3,
                SubsampleRatio = 1.0,
                Seed = 1
            });
            model.Train(x, target);
            return model;
        }

        var raw = Fit(y).Predict(x);
        var scaled = Fit(yScaled).Predict(x);

        double maxDifference = 0;
        for (int i = 0; i < 200; i++) maxDifference = Math.Max(maxDifference, Math.Abs(raw[i] - 100 * scaled[i]));
        Assert.True(maxDifference < 1e-6 * 150,
            $"predictions trained on y and on y / 100 (times 100) differ by up to {maxDifference:G6}");
    }
}
