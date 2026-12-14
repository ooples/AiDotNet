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

    private static QuantileRegression<double> NoIntercept(SimplexSolverOptions? solver = null)
    {
        var options = new QuantileRegressionOptions<double> { Quantile = 0.5, UseIntercept = false };
        if (solver is not null)
        {
            options.SolverOptions = solver;
        }

        return new QuantileRegression<double>(options);
    }

    private static Matrix<double> ConstantColumn(int rows, double value)
    {
        var x = new Matrix<double>(rows, 1);
        for (int i = 0; i < rows; i++)
        {
            x[i, 0] = value;
        }

        return x;
    }

    [Theory]
    [InlineData(4)]
    [InlineData(2)]
    public void Train_WithATargetCountDifferentFromTheRowCount_Throws(int targets)
    {
        var model = new QuantileRegression<double>();
        var x = ConstantColumn(3, 1.0);

        var exception = Assert.Throws<ArgumentException>(() => model.Train(x, new Vector<double>(new double[targets])));

        Assert.Equal("y", exception.ParamName);
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    [InlineData(double.NegativeInfinity)]
    public void Train_WithANonFiniteTarget_Throws(double bad)
    {
        var model = NoIntercept();

        var exception = Assert.Throws<ArgumentException>(
            () => model.Train(ConstantColumn(3, 1.0), new Vector<double>(new[] { 3.0, bad, 1.0 })));

        Assert.Equal("y", exception.ParamName);
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Train_WithANonFiniteFeature_Throws(double bad)
    {
        var model = new QuantileRegression<double>();
        var x = ConstantColumn(3, 1.0);
        x[1, 0] = bad;

        var exception = Assert.Throws<ArgumentException>(
            () => model.Train(x, new Vector<double>(new[] { 3.0, 2.0, 1.0 })));

        Assert.Equal("x", exception.ParamName);
    }

    [Fact]
    public void Train_ChecksTheDenseBudgetAgainstTheAllocatedTableau()
    {
        // One row with 10,000 features: the design has 10,000 entries but the k-by-(n + k) tableau 100,010,000,
        // which is above the default 50,000,000-entry budget and must be refused before it is allocated.
        var model = new QuantileRegression<double>(new QuantileRegressionOptions<double> { UseIntercept = false });
        var x = new Matrix<double>(1, 10_000);

        var exception = Assert.Throws<InvalidOperationException>(() => model.Train(x, new Vector<double>(1)));

        Assert.Contains("100,010,000", exception.Message, StringComparison.Ordinal);
        Assert.Contains("exceeds the configured budget", exception.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Train_OnARankDeficientDesign_InterpolatesTheBasicRowsWithoutRidgeBias()
    {
        // 101 identical rows [1e-6, 1e-6] with target 3: a zero-loss fit exists, and the old 1e-12 ridge on the
        // normal equations shrank it to predict 2.
        int n = 101;
        var x = new Matrix<double>(n, 2);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            x[i, 0] = 1e-6;
            x[i, 1] = 1e-6;
            y[i] = 3.0;
        }

        var model = NoIntercept();
        model.Train(x, y);

        var prediction = model.Predict(x);
        for (int i = 0; i < n; i++)
        {
            Assert.Equal(3.0, prediction[i], 9);
        }
    }

    [Fact]
    public void Train_InFloatOnDuplicateColumns_StillFitsTheMedian()
    {
        var x = new Matrix<float>(5, 2);
        var y = new Vector<float>(new[] { 1f, 4f, 2f, 5f, 3f });
        for (int i = 0; i < 5; i++)
        {
            x[i, 0] = 1f;
            x[i, 1] = 1f;
        }

        var model = new QuantileRegression<float>(
            new QuantileRegressionOptions<float> { Quantile = 0.5, UseIntercept = false });
        model.Train(x, y);

        Assert.Equal(3f, model.Predict(x)[0], 4);
    }

    [Theory]
    [InlineData(1e-10, new[] { 3.0, 2.0, 1.0 })]
    [InlineData(1.0, new[] { 3.0, 2.0, 1.0 })]
    [InlineData(1e10, new[] { 2.0, 1.0, 3.0 })]
    [InlineData(1e12, new[] { 3.0, 1.0, 2.0 })]
    public void Train_OnAConstantFeatureOfAnyScale_PredictsTheMedian(double scale, double[] targets)
    {
        // Without an intercept the fit on a constant feature is the median of the targets. Tolerances derived from
        // the raw feature scale used to stop phase one early at 1e-10 and discard improving columns or skip the
        // limiting ratio-test row at 1e10 and 1e12.
        var model = NoIntercept();
        var x = ConstantColumn(3, scale);

        model.Train(x, new Vector<double>(targets));

        Assert.Equal(2.0, model.Predict(x)[0], 9);
    }

    [Fact]
    public void Train_WithATinyToleranceOnHugeFeatures_StaysFeasible()
    {
        var model = NoIntercept(new SimplexSolverOptions { Tolerance = 1e-16 });
        var x = ConstantColumn(3, 1e12);

        model.Train(x, new Vector<double>(new[] { 3.0, 1.0, 2.0 }));

        Assert.Equal(2.0, model.Predict(x)[0], 9);
    }

    [Theory]
    [InlineData(1e-8)]
    [InlineData(1e8)]
    public void Fit_IsInvariantToTheFeatureUnits(double scale)
    {
        var rng = new Random(5);
        int n = 60;
        var unit = new Matrix<double>(n, 2);
        var scaled = new Matrix<double>(n, 2);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < 2; j++)
            {
                unit[i, j] = rng.NextDouble() * 4.0 - 2.0;
                scaled[i, j] = unit[i, j] * scale;
            }

            y[i] = 1.0 + 2.0 * unit[i, 0] - unit[i, 1] + (rng.NextDouble() - 0.5) * 3.0;
        }

        var reference = new QuantileRegression<double>(new QuantileRegressionOptions<double> { Quantile = 0.3 });
        reference.Train(unit, y);
        var model = new QuantileRegression<double>(new QuantileRegressionOptions<double> { Quantile = 0.3 });
        model.Train(scaled, y);

        var expected = reference.Predict(unit);
        var actual = model.Predict(scaled);
        for (int i = 0; i < n; i++)
        {
            Assert.Equal(expected[i], actual[i], 6);
        }
    }

    [Fact]
    public void Train_SharesTheIterationBudgetAcrossBothPhases()
    {
        // Phase one and phase two each need steps on this problem; a budget that covers either phase alone but not
        // both must be reported as exhausted rather than granted twice.
        var x = ConstantColumn(3, 1.0);
        var y = new Vector<double>(new[] { 2.0, 1.0, 3.0 });

        var exception = Assert.Throws<InvalidOperationException>(
            () => NoIntercept(new SimplexSolverOptions { MaxIterations = 3 }).Train(x, y));
        Assert.Contains("iteration budget", exception.Message, StringComparison.Ordinal);

        var model = NoIntercept(new SimplexSolverOptions { MaxIterations = 4 });
        model.Train(x, y);
        Assert.Equal(2.0, model.Predict(x)[0], 9);
    }
}
