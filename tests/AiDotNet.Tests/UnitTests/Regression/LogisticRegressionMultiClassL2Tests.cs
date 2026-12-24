using System;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Regression;

/// <summary>
/// Issue #2970 bug 1: the L2 penalty scaled the gradient and the Hessian by the same factor, which leaves the Newton
/// step H^-1 g unchanged, so the penalty never reached the coefficients. The reference is scikit-learn 1.10's
/// LogisticRegression(C = 1 / (n lambda), solver="newton-cg", tol=1e-12), whose objective is mean cross-entropy +
/// lambda / 2 ||W||^2 over the non-intercept weights of all classes, on the data below (lambda = 0.1).
/// </summary>
public class LogisticRegressionMultiClassL2Tests
{
    [Theory]
    [InlineData(0.5)]
    [InlineData(0.6)]
    public void PredictionsAndGradientsPreserveAdjacentWideLabels(double threshold)
    {
        const decimal lower = 9007199254740992m, upper = lower + 1;
        var x = new Matrix<decimal>(new decimal[,] { { -3 }, { -2 }, { -1 }, { 1 }, { 2 }, { 3 } });
        var y = new Vector<decimal>(new[] { lower, lower, lower, upper, upper, upper });
        var options = new LogisticRegressionOptions<decimal> { DecisionThreshold = threshold };
        var model = new LogisticRegression<decimal>(options);
        model.Train(x, y);
        Assert.Equal(new[] { lower, upper }, model.ClassLabels);
        Assert.Equal(y.ToArray(), model.Predict(x).ToArray());

        var normalized = new Vector<decimal>(new decimal[] { 0, 0, 0, 1, 1, 1 });
        var reference = new LogisticRegression<decimal>(options);
        reference.Train(x, normalized);
        Assert.Equal(reference.ComputeGradients(x, normalized).ToArray(), model.ComputeGradients(x, y).ToArray());

        var custom = new LogisticRegression<decimal>(new LogisticRegressionOptions<decimal>
        {
            ClassWeightMode = AiDotNet.Enums.ClassWeightMode.Custom,
            ClassWeights = new System.Collections.Generic.Dictionary<double, double> { [(double)lower] = 2.0 },
        });
        Assert.Throws<ArgumentException>("y", () => custom.Train(x, y));

        y[0] = lower + 0.25m;
        Assert.Throws<ArgumentException>("target", () => model.ComputeGradients(x, y));
        Assert.Throws<ArgumentException>("y", () => model.Train(x, y));
    }

    [Fact]
    public void LongLabelsBeyondDoublePrecisionRemainDistinct()
    {
        const long lower = 9007199254740992L, upper = lower + 1;
        var x = new Matrix<long>(new long[,] { { -3 }, { -2 }, { -1 }, { 1 }, { 2 }, { 3 } });
        var y = new Vector<long>(new[] { lower, lower, lower, upper, upper, upper });
        var model = new LogisticRegression<long>();
        model.Train(x, y);
        Assert.Equal(y.ToArray(), model.Predict(x).ToArray());
    }

    [Fact]
    [Trait("category", "unit")]
    public void L2Penalty_ShrinksTheFitToTheRegularizedOptimum()
    {
        // 150 rows, class c = i mod 3, x = (c + N(0, 1), c / 2 + N(0, 1)).
        var rng = new ReferenceLcg(777);
        var x = new Matrix<double>(150, 2);
        var y = new Vector<double>(150);
        for (int i = 0; i < 150; i++)
        {
            int c = i % 3;
            x[i, 0] = c + rng.Normal();
            x[i, 1] = 0.5 * c + rng.Normal();
            y[i] = c;
        }

        // scikit-learn's alpha for a penalty of 0.1 on the mean loss: 0.1 * 150 rows.
        var model = new LogisticRegression<double>(
            new LogisticRegressionOptions<double> { Alpha = 15.0, MaxIterations = 200, Tolerance = 1e-12 });
        model.Train(x, y);

        // Without the penalty row 0 is [0.0207, 0.3626, 0.6167]; the penalized optimum moves it toward uniform.
        var expected = new[]
        {
            new[] { 0.06868418051168307, 0.3709190334151563, 0.5603967860731607 },
            new[] { 0.6567759762116773, 0.2522270714852598, 0.09099695230306287 },
            new[] { 0.1918104441097266, 0.41707023742947397, 0.39111931846079934 },
            new[] { 0.2679311232157762, 0.4087172984672091, 0.3233515783170148 },
            new[] { 0.07514877989235468, 0.3922746711939979, 0.5325765489136474 }
        };
        var probabilities = model.PredictProbabilities(x);
        for (int i = 0; i < expected.Length; i++)
        {
            for (int c = 0; c < 3; c++)
            {
                Assert.Equal(expected[i][c], probabilities[i, c], 6);
            }
        }
    }
}
