using System;
using AiDotNet.CausalDiscovery;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.CausalDiscovery;

/// <summary>The partial-correlation test on the columns of a table; exact cases worked out by hand.</summary>
public class PartialCorrelationTestTests
{
    [Theory]
    [InlineData(0.0)]
    [InlineData(1.0)]
    public void OrthogonalConditionWithTinySpread_PreservesIdenticalResiduals(double offset)
    {
        const double delta = 1.0 / 140737488355328.0; // 2^-47
        var rows = new double[8 * 3];
        for (int i = 0; i < 8; i++)
        {
            rows[3 * i] = rows[3 * i + 1] = i % 4 < 2 ? -1 : 1;
            rows[3 * i + 2] = offset + (i % 2 == 0 ? delta : -delta);
        }
        var test = new PartialCorrelationTest(rows, 8, 3);
        Assert.Equal((1.0, 0.0), test.Test(0, 1, new[] { 2 }));
        // Conditioning on the duplicate itself leaves exactly zero residual for the first variable.
        Assert.Equal((0.0, 1.0), test.Test(0, 2, new[] { 1 }));
    }

    [Fact]
    public void Regression_ZeroSlopeStaysZeroWhenTheScaleRatioOverflows()
    {
        var rows = new double[] { -2e-200, 4e200, -1e-200, 1e200, 1e-200, 1e200, 2e-200, 4e200 };
        var statistics = new GaussianStatistics(rows, 4, 2);
        Assert.Equal(0.0, statistics.RegressionCoefficients(1, new[] { 0 })[0]);
    }

    [Fact]
    public void Regression_FiniteNonzeroSlopeSurvivesOverflowingScaleRatio()
    {
        // The two rows at x = 0 enlarge the response spread without changing the slope.
        var rows = new double[] { -1e-155, -1e125, 1e-155, 1e125, 0, -1e155, 0, 1e155 };
        var statistics = new GaussianStatistics(rows, 4, 2);
        double slope = statistics.RegressionCoefficients(1, new[] { 0 })[0];
        Assert.Equal(1.0, slope / 1e280, 12);
    }

    [Fact]
    public void Regression_NonzeroSlopesSurviveUnderflowingScaleRatios()
    {
        // y = (x2 - x1) * 1e-322. Each ratio of standard deviations rounds to zero
        // but the fitted slopes are still about twenty times the smallest double.
        var rows = new double[] { -1e163, -1e163, 0, 1e163, 1e163, 0, 0, -1e159, -1e-163, 0, 1e159, 1e-163 };
        var statistics = new GaussianStatistics(rows, 4, 3);
        var slopes = statistics.RegressionCoefficients(2, new[] { 0, 1 });
        Assert.Equal(-1e-322, slopes[0]);
        Assert.Equal(1e-322, slopes[1]);
    }

    [Fact]
    public void Regression_RejectsUnrepresentableSlope()
    {
        var rows = new double[] { -1e-200, -1e200, 1e-200, 1e200, -1e-200, -1e200, 1e-200, 1e200 };
        var statistics = new GaussianStatistics(rows, 4, 2);
        Assert.Throws<InvalidOperationException>(() => statistics.RegressionCoefficients(1, new[] { 0 }));
    }

    [Fact]
    public void Regression_LargeInterceptDoesNotHideTheSlope()
    {
        var rows = new double[10];
        for (int i = 0; i < 5; i++)
        {
            rows[2 * i] = i - 2;
            rows[2 * i + 1] = 1e14 + (2 * (i - 2));
        }
        var statistics = new GaussianStatistics(rows, 5, 2);
        Assert.False(statistics.IsConstant(1));
        Assert.Equal(2.0, statistics.RegressionCoefficients(1, new[] { 0 })[0], 12);
    }

    private static void AssertClose(double statistic, double pValue, (double Statistic, double PValue) actual)
    {
        Assert.Equal(statistic, actual.Statistic, 12);
        Assert.Equal(pValue, actual.PValue, 12);
    }

    [Fact]
    public void Test_WithoutConditions_ByHand()
    {
        // Deviations (-1.5, -0.5, 0.5, 1.5) and (-1.5, 0.5, -0.5, 1.5): r = 4 / 5. With 2 degrees of freedom
        // the two-sided p-value of a correlation is 1 - |r|.
        var test = new PartialCorrelationTest(new double[] { 1, 1, 2, 3, 3, 2, 4, 4 }, 4, 2);
        AssertClose(0.8, 0.2, test.Test(0, 1, Array.Empty<int>()));
        Assert.Equal(test.Test(0, 1, Array.Empty<int>()), test.Test(1, 0, Array.Empty<int>()));
    }

    /// <summary>
    /// With the orthogonal z = (1, 1, -1, -1), u = (1, -1, 1, -1) and w = (1, -1, -1, 1), the columns are
    /// x = z + u, y = z + u + w, z, the constant 0.1 and 3 z + 1.
    /// </summary>
    private static PartialCorrelationTest OrthogonalTable() => new(
        new double[]
        {
            2, 3, 1, 0.1, 4,
            0, -1, 1, 0.1, 4,
            0, -1, -1, 0.1, -2,
            -2, -1, -1, 0.1, -2
        }, 4, 5);

    [Fact]
    public void Test_WithConditions_ByHand()
    {
        // Given z, u and u + w remain: r = 1 / sqrt(2), so t = 1 with 1 degree of freedom (Cauchy), p = 1 / 2.
        // Constant and collinear conditions neither change r nor cost a degree of freedom.
        var test = OrthogonalTable();
        foreach (int[] given in new[] { new[] { 2 }, new[] { 2, 3 }, new[] { 4, 2 }, new[] { 3, 4, 2 } })
            AssertClose(Math.Sqrt(0.5), 0.5, test.Test(0, 1, given));
    }

    [Fact]
    public void Test_ConstantOrDeterminedVariable_ShowsNoDependence()
    {
        var test = OrthogonalTable();
        Assert.Equal((0.0, 1.0), test.Test(0, 3, Array.Empty<int>()));
        Assert.Equal((0.0, 1.0), test.Test(0, 4, new[] { 2 }));
        Assert.Equal((0.0, 1.0), test.Test(4, 0, new[] { 2 }));
    }

    [Fact]
    public void PValue_ByHand()
    {
        Assert.Equal(0.2, PartialCorrelationTest.PValue(-0.8, 2), 12);
        Assert.Equal(0.5, PartialCorrelationTest.PValue(Math.Sqrt(0.5), 1), 12);
        Assert.Equal(1.0, PartialCorrelationTest.PValue(0.0, 7), 12);
        Assert.Equal(0.0, PartialCorrelationTest.PValue(1.0, 3));
        Assert.Equal(1.0, PartialCorrelationTest.PValue(0.9, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => PartialCorrelationTest.PValue(1.1, 5));
        Assert.Throws<ArgumentOutOfRangeException>(() => PartialCorrelationTest.PValue(double.NaN, 5));
    }

    [Fact]
    public void InvalidInput_IsRejected()
    {
        Assert.Throws<ArgumentException>(() => new PartialCorrelationTest(new double[5], 3, 2));
        Assert.Throws<ArgumentException>(() => new PartialCorrelationTest(new[] { 1.0, double.NaN }, 2, 1));
        var test = OrthogonalTable();
        Assert.Throws<ArgumentException>(() => test.Test(1, 1, Array.Empty<int>()));
        Assert.Throws<ArgumentException>(() => test.Test(0, 1, new[] { 1 }));
        Assert.Throws<ArgumentException>(() => test.Test(0, 1, new[] { 2, 2 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => test.Test(0, 5, Array.Empty<int>()));
    }
}
