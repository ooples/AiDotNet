using System;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Regression;

/// <summary>
/// Checks the exact linear-programming fit of <see cref="QuantileRegression{T}"/>: the bounded-variable dual simplex
/// must reach the true minimum of the pinball loss, which for one feature and an intercept is attained by a line
/// through two of the observations, so an exhaustive search over every pair gives the exact answer.
/// </summary>
public class QuantileRegressionDualSimplexTests
{
    private static double PinballLoss(double[] x, double[] y, double intercept, double slope, double tau)
    {
        double loss = 0.0;
        for (int i = 0; i < x.Length; i++)
        {
            double residual = y[i] - (intercept + slope * x[i]);
            loss += residual >= 0 ? tau * residual : (tau - 1.0) * residual;
        }

        return loss;
    }

    [Theory]
    [InlineData(0.5)]
    [InlineData(0.1)]
    [InlineData(0.3)]
    [InlineData(0.9)]
    public void Fit_ReachesTheExhaustiveMinimumOfThePinballLoss(double tau)
    {
        var rng = new Random(7);
        int n = 40;
        var xs = new double[n];
        var ys = new double[n];
        for (int i = 0; i < n; i++)
        {
            xs[i] = rng.NextDouble() * 10.0;
            ys[i] = 1.5 + 0.8 * xs[i] + (rng.NextDouble() - 0.5) * 4.0 + (i % 9 == 0 ? 12.0 : 0.0);
        }

        double best = double.PositiveInfinity;
        for (int i = 0; i < n; i++)
        {
            for (int j = i + 1; j < n; j++)
            {
                double slope = (ys[j] - ys[i]) / (xs[j] - xs[i]);
                best = Math.Min(best, PinballLoss(xs, ys, ys[i] - slope * xs[i], slope, tau));
            }
        }

        var model = new QuantileRegression<double>(new QuantileRegressionOptions<double> { Quantile = tau });
        var matrix = new Matrix<double>(n, 1);
        for (int i = 0; i < n; i++)
        {
            matrix[i, 0] = xs[i];
        }

        model.Train(matrix, new Vector<double>(ys));

        double fitted = PinballLoss(xs, ys, model.Intercept, model.Coefficients[0], tau);
        Assert.Equal(best, fitted, 9);
    }

    [Fact]
    public void Fit_OnTwoHundredRowsAndFiveFeatures_RecoversTheGeneratingCoefficients()
    {
        // The model-family suites fit 200 rows; the general simplex with one row per variable bound took over a minute.
        var rng = new Random(11);
        int n = 200, p = 5;
        var x = new Matrix<double>(n, p);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            double sum = 0.0;
            for (int j = 0; j < p; j++)
            {
                x[i, j] = rng.NextDouble() * 2.0 - 1.0;
                sum += (j + 1) * x[i, j];
            }

            y[i] = sum + 0.5 * (rng.NextDouble() - 0.5);
        }

        var model = new QuantileRegression<double>();
        model.Train(x, y);

        for (int j = 0; j < p; j++)
        {
            Assert.InRange(model.Coefficients[j], j + 1 - 0.2, j + 1 + 0.2);
        }
    }
}
