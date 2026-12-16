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
}
