using System;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Regression;

/// <summary>
/// Issue #2970 bug 3: the line search accepted a step only when its mean natural-gradient norm was below 5, an absolute
/// bound in target units (ngboost 0.5; removed in ngboost 0.6), so the fit depended on the units of y (diabetes test
/// R^2 0.25 in raw units, 0.46 after y / 100; ngboost 0.6.1 gives 0.46 in both). Without the cap every step of the
/// Normal NGBoost scales with the target: the trees see gradients scaled uniformly, and the log-likelihood changes by
/// a constant. Only a near-tie between two splits can resolve differently after rounding (ngboost 0.6.1 itself moves
/// its diabetes predictions by up to 3.4 of a target SD of 77 under y / 100), so the check is on the RMS difference.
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
                Seed = 1
            });
            model.Train(x, target);
            return model;
        }

        var raw = Fit(y).Predict(x);
        var scaled = Fit(yScaled).Predict(x);

        // With the cap, each location step was held to about 5 target units: the raw fit stayed near the mean.
        double sumSquares = 0;
        for (int i = 0; i < 200; i++) sumSquares += (raw[i] - 100 * scaled[i]) * (raw[i] - 100 * scaled[i]);
        double rms = Math.Sqrt(sumSquares / 200);
        Assert.True(rms < 0.01 * 50,
            $"predictions trained on y and on y / 100 (times 100) differ by {rms:G6} RMS; the target SD is about 50");
    }

    /// <summary>
    /// The defaults are ngboost's: 500 rounds at learning rate 0.01, the whole training set each round
    /// (minibatch_frac = 1.0) and depth-3 trees (default_tree_learner). AiDotNet used depth 10 and half the rows.
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void Defaults_MatchNgboost()
    {
        var options = new NGBoostRegressionOptions<double>();
        Assert.Equal(500, options.NumberOfIterations);
        Assert.Equal(0.01, options.LearningRate);
        Assert.Equal(1.0, options.SubsampleRatio);
        Assert.Equal(3, options.MaxDepth);
        Assert.Equal(1, options.MinSamplesLeaf);
        Assert.Equal(2, options.MinSamplesSplit);
    }
}
