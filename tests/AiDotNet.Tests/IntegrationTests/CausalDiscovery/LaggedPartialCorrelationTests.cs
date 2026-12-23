using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.CausalDiscovery.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.CausalDiscovery;

/// <summary>
/// The samples of lagged variables and the partial-correlation test on them. Reference values: residuals of
/// numpy.linalg.lstsq with scipy.stats.t (SciPy 1.18.1), confirmed by the t-test of statsmodels 0.15.0's OLS;
/// the nearly collinear case with mpmath at 60 digits.
/// </summary>
public class LaggedPartialCorrelationTests
{
    private const int Rows = 60;

    /// <summary>Integers in [-500, 500], the same in C# and in the reference script.</summary>
    private static double[] Integers(int count, long seed)
    {
        var values = new double[count];
        long state = seed;
        for (int i = 0; i < count; i++)
        {
            state = (state * 1103515245 + 12345) % 2147483648;
            values[i] = (state >> 16) % 1001 - 500;
        }

        return values;
    }

    /// <summary>X0 drives X1 one step later, X1 drives X2 one step later, X0 drives X2 at once.</summary>
    private static double[] Process()
    {
        double[] x = Integers(3 * Rows, 12345);
        for (int t = 0; t < Rows; t++)
        {
            if (t == 0) continue;
            x[3 * t] += Math.Floor(x[3 * t - 3] / 2);
            x[3 * t + 1] += Math.Floor(x[3 * t - 3] * 3 / 4);
            x[3 * t + 2] += Math.Floor(x[3 * t - 2] / 2) + Math.Floor(x[3 * t] / 4);
        }

        return x;
    }

    private static LaggedPartialCorrelation TestOn(double[] values, int variables, int history, int[]? lengths = null)
        => new(new LaggedSamples(values, values.Length / variables, variables, history, lengths));

    private static (int, int)[] Nodes(params int[] flat)
        => Enumerable.Range(0, flat.Length / 2).Select(i => (flat[2 * i], flat[2 * i + 1])).ToArray();

    private static void AssertClose(double statistic, double pValue, (double Statistic, double PValue) actual,
        double relative = 1e-10)
    {
        Assert.InRange(actual.Statistic, statistic - relative, statistic + relative);
        Assert.InRange(actual.PValue, pValue * (1 - relative), pValue * (1 + relative));
    }

    [Theory]
    [InlineData(0, 1, 1, 0, new int[0], 0.5279771959217783, 2.434720063039998e-05)]
    [InlineData(0, 1, 1, 0, new[] { 0, 2, 1, 1 }, 0.5085269452416404, 7.370797575550162e-05)]
    [InlineData(0, 2, 2, 0, new int[0], 0.3842054435809624, 0.0031717681909333552)]
    [InlineData(0, 2, 2, 0, new[] { 1, 1, 0, 0, 2, 1 }, -0.10106972984331836, 0.4671068067048496)]
    [InlineData(1, 0, 2, 0, new[] { 0, 1, 1, 1, 2, 1, 0, 0 }, -0.2028705206206698, 0.1451438573599826)]
    public void Test_MatchesSciPyAndStatsmodels(int xVariable, int xLag, int yVariable, int yLag, int[] given,
        double statistic, double pValue)
    {
        var test = TestOn(Process(), 3, 3);
        AssertClose(statistic, pValue, test.Test((xVariable, xLag), (yVariable, yLag), Nodes(given)));
    }

    [Fact]
    public void Test_TwoRecordings_MatchesSciPy()
    {
        var samples = new LaggedSamples(Process(), Rows, 3, 3, new[] { 25, 35 });
        Assert.Equal(54, samples.Count);
        AssertClose(0.42208543461869175, 0.0016434454508022045,
            new LaggedPartialCorrelation(samples).Test((0, 1), (1, 0), Nodes(0, 2)));
    }

    [Fact]
    public void Test_MissingValue_MatchesSciPy()
    {
        double[] x = Process();
        x[3 * 30 + 2] = double.NaN;
        var samples = new LaggedSamples(x, Rows, 3, 3, null);
        Assert.Equal(53, samples.Count);
        AssertClose(0.4380053931946933, 0.0011642566346200278,
            new LaggedPartialCorrelation(samples).Test((0, 1), (1, 0), Nodes(0, 2)));
    }

    [Fact]
    public void Test_ByHand()
    {
        // Deviations (-1.5, -0.5, 0.5, 1.5) and (-1.5, 0.5, -0.5, 1.5): r = 4 / 5. With 2 degrees of freedom
        // the two-sided p-value of a correlation is 1 - |r|.
        AssertClose(0.8, 0.2, TestOn(new double[] { 1, 1, 2, 3, 3, 2, 4, 4 }, 2, 0).Test((0, 0), (1, 0), Nodes()));

        // z = (1, 1, -1, -1), u = (1, -1, 1, -1) and w = (1, -1, -1, 1) are orthogonal; x = z + u and
        // y = z + u + w leave u and u + w: r = 1 / sqrt(2), t = 1 with 1 degree of freedom (Cauchy), p = 1 / 2.
        double[] table = { 2, 3, 1, 0, -1, 1, 0, -1, -1, -2, -1, -1 };
        AssertClose(Math.Sqrt(0.5), 0.5, TestOn(table, 3, 0).Test((0, 0), (1, 0), Nodes(2, 0)));
    }

    [Fact]
    public void Test_IsBitIdenticalForEveryOrder()
    {
        var test = TestOn(Process(), 3, 3);
        var expected = test.Test((0, 1), (2, 0), Nodes(1, 1, 0, 2, 2, 1));
        foreach (var given in new[] { Nodes(0, 2, 1, 1, 2, 1), Nodes(2, 1, 0, 2, 1, 1), Nodes(2, 1, 1, 1, 0, 2) })
        {
            Assert.Equal(expected, test.Test((0, 1), (2, 0), given));
            Assert.Equal(expected, test.Test((2, 0), (0, 1), given));
        }
    }

    [Fact]
    public void Test_NearlyCollinearConditions_MatchesHighPrecision()
    {
        // The second condition is 2^20 times the first plus noise of the first's size; so are x and y.
        const int n = 200;
        const double big = 1048576;
        double[] e = Integers(4 * n, 77);
        var table = new double[4 * n];
        for (int i = 0; i < n; i++)
        {
            double a = e[4 * i], b = e[4 * i + 1], c = e[4 * i + 2], d = e[4 * i + 3];
            table[4 * i] = a;
            table[4 * i + 1] = a * big + b;
            table[4 * i + 2] = 3 * a * big + c;
            table[4 * i + 3] = 5 * a * big + c + d;
        }

        AssertClose(0.717809875313704622, 1.19637026776975221e-32,
            TestOn(table, 4, 0).Test((2, 0), (3, 0), Nodes(0, 0, 1, 0)), 1e-6);
    }

    /// <summary>The process with a constant X3 and X4 = 2 X0 - X1 + 7.</summary>
    private static LaggedPartialCorrelation WithDegenerateColumns()
    {
        double[] x = Process();
        var table = new double[5 * Rows];
        for (int t = 0; t < Rows; t++)
        {
            Array.Copy(x, 3 * t, table, 5 * t, 3);
            table[5 * t + 3] = 0.1;
            table[5 * t + 4] = 2 * x[3 * t] - x[3 * t + 1] + 7;
        }

        return TestOn(table, 5, 3);
    }

    [Fact]
    public void Test_RedundantConditions_ChangeNothing()
    {
        var test = WithDegenerateColumns();
        var expected = test.Test((1, 0), (2, 0), Nodes(0, 1, 1, 1));
        Assert.Equal(expected, test.Test((1, 0), (2, 0), Nodes(0, 1, 1, 1, 3, 2)));

        var collinear = test.Test((1, 0), (2, 0), Nodes(0, 1, 1, 1, 4, 1, 3, 0));
        AssertClose(expected.Statistic, expected.PValue, collinear);
    }

    [Fact]
    public void Test_ConstantOrDeterminedVariable_ShowsNoDependence()
    {
        var test = WithDegenerateColumns();
        Assert.Equal((0.0, 1.0), test.Test((3, 1), (0, 0), Nodes()));
        Assert.Equal((0.0, 1.0), test.Test((2, 0), (3, 0), Nodes(0, 1)));
        Assert.Equal((0.0, 1.0), test.Test((4, 0), (2, 0), Nodes(0, 0, 1, 0)));
        Assert.Equal((0.0, 1.0), test.Test((2, 0), (4, 0), Nodes(0, 0, 1, 0)));
    }

    [Fact]
    public void Test_VariablesThatDetermineEachOther_AreFullyDependent()
    {
        var test = WithDegenerateColumns();
        var positive = test.Test((4, 0), (0, 0), Nodes(1, 0));
        Assert.Equal(1.0, positive.Statistic, 12);
        Assert.InRange(positive.PValue, 0.0, 1e-100);
        var negative = test.Test((4, 0), (1, 0), Nodes(0, 0));
        Assert.Equal(-1.0, negative.Statistic, 12);
        Assert.InRange(negative.PValue, 0.0, 1e-100);
    }

    [Fact]
    public void Test_TooFewSamples_ShowsNothing()
    {
        // Four samples: two conditions leave no degree of freedom, one leaves one.
        double[] table = { 2, 3, 1, 5, 0, -1, 1, 2, 0, -1, -1, 9, -2, -1, -1, 4 };
        var test = TestOn(table, 4, 0);
        Assert.Equal((0.0, 1.0), test.Test((0, 0), (1, 0), Nodes(2, 0, 3, 0)));
        Assert.InRange(test.Test((0, 0), (1, 0), Nodes(2, 0)).PValue, 0.01, 0.99);
    }

    [Fact]
    public void Test_RejectsInvalidNodes()
    {
        var test = TestOn(Process(), 3, 3);
        Assert.Throws<ArgumentException>(() => test.Test((0, 1), (0, 1), Nodes()));
        Assert.Throws<ArgumentException>(() => test.Test((0, 1), (1, 0), Nodes(0, 1)));
        Assert.Throws<ArgumentException>(() => test.Test((0, 1), (1, 0), Nodes(2, 0, 2, 0)));
        Assert.Throws<ArgumentOutOfRangeException>(() => test.Test((3, 0), (1, 0), Nodes()));
        Assert.Throws<ArgumentOutOfRangeException>(() => test.Test((0, 4), (1, 0), Nodes()));
    }

    [Fact]
    public void Samples_StayInsideRecordings()
    {
        // One variable whose value is its row; recordings are rows 0-3, 4-6 and 7-11.
        double[] rows = Enumerable.Range(0, 12).Select(t => (double)t).ToArray();
        var samples = new LaggedSamples(rows, 12, 1, 2, new[] { 4, 3, 5 });

        Assert.Equal(new[] { 2, 3, 6, 9, 10, 11 }, samples.Times);
        Assert.Equal(new double[] { 2, 3, 6, 9, 10, 11 }, samples.Column(0, 0));
        Assert.Equal(new double[] { 0, 1, 4, 7, 8, 9 }, samples.Column(0, 2));
        Assert.Equal(10, new LaggedSamples(rows, 12, 1, 2, null).Count);
    }

    [Fact]
    public void Samples_MissingValue_RemovesEveryWindowThatContainsIt()
    {
        double[] table = Enumerable.Range(0, 20).Select(i => (double)i).ToArray();
        table[2 * 4 + 1] = double.NaN;
        var samples = new LaggedSamples(table, 10, 2, 2, null);

        Assert.Equal(new[] { 2, 3, 7, 8, 9 }, samples.Times);
        Assert.Equal(new double[] { 0, 2, 10, 12, 14 }, samples.Column(0, 2));
    }

    [Fact]
    public void Samples_RejectUnusableData()
    {
        var table = new double[10];
        var lengths = Assert.Throws<ArgumentException>(() => new LaggedSamples(table, 10, 1, 2, new[] { 4, 4 }));
        Assert.Contains("SeriesLengths", lengths.Message);
        var tooShort = Assert.Throws<ArgumentException>(() => new LaggedSamples(table, 10, 1, 2, new[] { 8, 2 }));
        Assert.Contains("SeriesLengths", tooShort.Message);
        Assert.Throws<ArgumentException>(() => new LaggedSamples(table, 10, 1, 2, new[] { 13, -3 }));
        Assert.Throws<ArgumentException>(() => new LaggedSamples(table, 9, 1, 2, null));

        var none = Assert.Throws<ArgumentException>(() => new LaggedSamples(table, 10, 1, 10, null));
        Assert.Contains("11 consecutive rows", none.Message);

        table[3] = double.PositiveInfinity;
        Assert.Throws<ArgumentException>(() => new LaggedSamples(table, 10, 1, 2, null));
    }
}
