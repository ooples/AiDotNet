using System.Threading.Tasks;
using System;
using System.Linq;
using AiDotNet.Preprocessing.ImbalancedLearning;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Preprocessing;

/// <summary>
/// Issue #2927: the cleaning and under-sampling resamplers follow imbalanced-learn's sampling_strategy="auto"
/// (every class except the minority), keep every class, never throw on balanced input, and SMOTEENN cleans all
/// classes. Expected counts come from the imbalanced-learn algorithm (EditedNearestNeighbours kind_sel="all",
/// TomekLinks is_tomek) run on the same data.
/// </summary>
public class ImbalancedLearningMulticlassTests
{
    private static (Matrix<double> X, Vector<double> Y) ThreeClassData()
    {
        int[] counts = { 30, 8, 14 };
        double[,] centers = { { 0, 0 }, { 2.0, 0.5 }, { 1.0, 2.0 } };
        int n = counts.Sum();
        var x = new Matrix<double>(n, 2);
        var y = new Vector<double>(n);
        int idx = 0;
        for (int c = 0; c < counts.Length; c++)
        {
            for (int j = 0; j < counts[c]; j++)
            {
                x[idx, 0] = centers[c, 0] + 1.2 * Math.Sin(1.7 * idx + 0.3);
                x[idx, 1] = centers[c, 1] + 1.2 * Math.Cos(2.3 * idx + 0.1);
                y[idx] = c;
                idx++;
            }
        }

        return (x, y);
    }

    private static int[] Counts(Vector<double> y, int classes) =>
        Enumerable.Range(0, classes).Select(c => y.Count(v => v == c)).ToArray();

    [Fact(Timeout = 60000)]
    public async Task EditedNearestNeighbors_ThreeClasses_CleansEveryNonMinorityClass()
    {
        await Task.Yield();
        var (x, y) = ThreeClassData();
        var (_, ry) = new EditedNearestNeighbors<double>(3).Resample(x, y);
        Assert.Equal(new[] { 22, 8, 8 }, Counts(ry, 3));
    }

    [Fact(Timeout = 60000)]
    public async Task TomekLinks_ThreeClasses_CleansEveryNonMinorityClass()
    {
        await Task.Yield();
        var (x, y) = ThreeClassData();
        var (_, ry) = new TomekLinks<double>().Resample(x, y);
        Assert.Equal(new[] { 29, 8, 13 }, Counts(ry, 3));
    }

    [Fact(Timeout = 60000)]
    public async Task RandomUnderSampler_ThreeClasses_KeepsEveryClass()
    {
        await Task.Yield();
        var x = new Matrix<double>(9, 1);
        for (int i = 0; i < 9; i++) x[i, 0] = i;
        var y = new Vector<double>(new double[] { 0, 0, 0, 0, 0, 1, 1, 2, 2 });

        var (_, ry) = new RandomUnderSampler<double>(1.0, false, 0).Resample(x, y);
        Assert.Equal(new[] { 2, 2, 2 }, Counts(ry, 3));

        var (_, ry2) = new RandomUnderSampler<double>(1.0, false, 0).Resample(ThreeClassData().X, ThreeClassData().Y);
        Assert.Equal(new[] { 8, 8, 8 }, Counts(ry2, 3));
    }

    [Fact(Timeout = 60000)]
    public async Task BalancedInput_DoesNotThrow()
    {
        await Task.Yield();
        var x = new Matrix<double>(8, 1);
        double[] positions = { 0, 0.1, 5, 5.1, 10, 10.1, 20, 30 };
        for (int i = 0; i < 8; i++) x[i, 0] = positions[i];
        var y = new Vector<double>(new double[] { 0, 1, 0, 1, 0, 1, 0, 1 });

        // RandomUnderSampler returns balanced data unchanged
        var (ux, uy) = new RandomUnderSampler<double>(1.0, false, 0).Resample(x, y);
        Assert.Equal(8, ux.Rows);
        Assert.Equal(y.ToArray(), uy.ToArray());

        // TomekLinks: the class-1 member of each of the three links is removed (class 0 is the minority on a tie)
        var (tx, _) = new TomekLinks<double>().Resample(x, y);
        Assert.Equal(new[] { 0.0, 5.0, 10.0, 20.0, 30.0 }, Enumerable.Range(0, tx.Rows).Select(i => tx[i, 0]).ToArray());

        // ENN: every class-1 point has a class-0 point among its 3 nearest neighbours
        var (ex, ey) = new EditedNearestNeighbors<double>(3).Resample(x, y);
        Assert.Equal(new[] { 4, 0 }, Counts(ey, 2));
        Assert.Equal(4, ex.Rows);
    }

    [Fact(Timeout = 60000)]
    public async Task SMOTEENN_DefaultSamplingStrategy_DoesNotThrowAndCleansAllClasses()
    {
        await Task.Yield();
        var (x3, y3) = ThreeClassData();
        // binary: classes 0 (30) and 1 (8)
        var rows = Enumerable.Range(0, y3.Length).Where(i => y3[i] != 2).ToArray();
        var x = new Matrix<double>(rows.Length, 2);
        var y = new Vector<double>(rows.Length);
        for (int i = 0; i < rows.Length; i++)
        {
            x[i, 0] = x3[rows[i], 0];
            x[i, 1] = x3[rows[i], 1];
            y[i] = y3[rows[i]];
        }

        var smoteenn = new SMOTEENN<double>(1.0, 5, 3, 42);
        var (_, ry) = smoteenn.Resample(x, y);
        var counts = Counts(ry, 2);

        // SMOTE balances to 30 / 30; ENN with sampling_strategy="all" then removes noisy points of both classes
        Assert.InRange(counts[0], 1, 29);
        Assert.InRange(counts[1], 1, 29);
    }

    /// <summary>imbalanced-learn is_tomek over every row (lowest index wins distance ties), the reference.</summary>
    private static int[] BruteForceTomekKept(Matrix<double> x, Vector<double> y, double minority, bool cleanAll)
    {
        int n = x.Rows;
        var nearest = new int[n];
        for (int i = 0; i < n; i++)
        {
            double best = double.PositiveInfinity;
            nearest[i] = -1;
            for (int j = 0; j < n; j++)
            {
                if (j == i) continue;
                double d = 0;
                for (int f = 0; f < x.Columns; f++) d += (x[i, f] - x[j, f]) * (x[i, f] - x[j, f]);
                if (d < best) { best = d; nearest[i] = j; }
            }
        }

        return Enumerable.Range(0, n)
            .Where(i => !((cleanAll || y[i] != minority) && y[nearest[i]] != y[i] && nearest[nearest[i]] == i))
            .ToArray();
    }

    [Theory(Timeout = 60000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task TomekLinks_TwoClasses_MatchesTheAllRowsRule(bool cleanAll)
    {
        await Task.Yield();
        // Class 0 (majority, 8 rows) and class 2 (minority, 4 rows) on a line. 3.0 and 3.4 are each other's nearest
        // neighbours across the classes, and so are 11.0 and 11.3; the minority pair 20/21 links within its class.
        double[] position = { 0, 1, 2, 3, 10, 11, 12, 30, 3.4, 11.3, 20, 21 };
        double[] label = { 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2 };
        var x = new Matrix<double>(position.Length, 1);
        var y = new Vector<double>(label);
        for (int r = 0; r < position.Length; r++) x[r, 0] = position[r];
        int rowCount = position.Length;

        var kept = BruteForceTomekKept(x, y, minority: 2, cleanAll);
        var tomek = new TomekLinks<double> { CleanAllClasses = cleanAll };
        var (_, ry) = tomek.Resample(x, y);

        Assert.Equal(cleanAll ? rowCount - 4 : rowCount - 2, kept.Length);
        Assert.Equal(kept.Select(i => y[i]).ToArray(), ry.ToArray());
        var stats = tomek.GetStatistics();
        Assert.Equal(kept.Count(i => y[i] == 0), stats.ResampledClassCounts[0.0]);
        Assert.Equal(kept.Count(i => y[i] == 2), stats.ResampledClassCounts[2.0]);
    }

    [Fact(Timeout = 60000)]
    public async Task TomekLinks_SingleSample_ReportsItsClass()
    {
        await Task.Yield();
        var tomek = new TomekLinks<double>();
        var (rx, _) = tomek.Resample(new Matrix<double>(new double[,] { { 1.0 } }), new Vector<double>(new[] { 0.0 }));

        Assert.Equal(1, rx.Rows);
        var stats = tomek.GetStatistics();
        Assert.Equal(1, stats.ResampledClassCounts[0.0]);
        Assert.Equal(0, stats.SamplesRemovedPerClass[0.0]);
        Assert.Equal(0, stats.SamplesAddedPerClass[0.0]);
    }

    [Fact(Timeout = 60000)]
    public async Task Resamplers_RejectFeatureAndLabelLengthMismatch()
    {
        await Task.Yield();
        var x = new Matrix<double>(new double[,] { { 1.0 }, { 2.0 } });
        var y = new Vector<double>(0);

        Assert.Throws<ArgumentException>(() => new TomekLinks<double>().Resample(x, y));
        Assert.Throws<ArgumentException>(() => new EditedNearestNeighbors<double>(3).Resample(x, y));
        Assert.Throws<ArgumentException>(() => new RandomUnderSampler<double>().Resample(x, y));
    }
}
