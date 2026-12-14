using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries.AnomalyDetection;
using Xunit;

namespace AiDotNet.Tests.UnitTests.TimeSeries;

/// <summary>
/// Hand-computed answers for the isolation-forest score s(x) = 2^(-E[h(x)] / c(psi)) (Liu, Ting and Zhou 2008), with
/// c(n) = 2 H(n-1) - 2(n-1)/n, H(i) ~ ln i + gamma (the paper's and sklearn's approximation), c(2) = 1, c(1) = 0, and
/// a leaf of size s at depth d contributing h = d + c(s).
/// </summary>
/// <remarks>
/// The random split draws cannot be reproduced by another implementation, so the cases are chosen so that the trees'
/// randomness does not change the answer, or changes it only through a count that the test recovers and checks for
/// integrality. Tolerance 1e-12: a few logarithms and a power of values of order 1.
/// </remarks>
public class TimeSeriesIsolationForestExactAnswerTests
{
    private const double EulerGamma = 0.5772156649;
    private const double Tolerance = 1e-12;

    private static double C(int n)
    {
        if (n <= 1) return 0.0;
        if (n == 2) return 1.0;
        return 2.0 * (Math.Log(n - 1) + EulerGamma) - 2.0 * (n - 1) / n;
    }

    private static TimeSeriesIsolationForest<double> Train(double[] series, int? sampleSize, int numTrees)
    {
        var model = new TimeSeriesIsolationForest<double>(new TimeSeriesIsolationForestOptions<double>
        {
            LagFeatures = 1,
            RollingWindowSize = 2,
            UseTrendFeatures = true,
            UseSeasonalDecomposition = false,
            SeasonalPeriod = 0,
            SampleSize = sampleSize,
            NumTrees = numTrees,
            Seed = 42,
        });
        var x = new Matrix<double>(series.Length, 1);
        var y = new Vector<double>(series.Length);
        for (int i = 0; i < series.Length; i++)
        {
            x[i, 0] = series[i];
            y[i] = series[i];
        }

        model.Train(x, y);
        return model;
    }

    [Fact]
    public void ConstantSeries_DefaultSampleSizeLargerThanSeries_ScoresAreExactlyOneHalf()
    {
        // A constant series gives 4 identical feature rows (positions 2..5), so every tree is a single leaf holding
        // the whole subsample: h = 0 + c(4) for every point. The subsample is all 4 rows (SampleSize 256 > 4 is
        // clamped, as in the paper and sklearn), so s = 2^(-c(4)/c(4)) = 0.5. Normalising by c(256) instead gave
        // 2^(-c(4)/c(256)) ~ 0.88, flagging every point as anomalous.
        var model = Train(new[] { 2.0, 2.0, 2.0, 2.0, 2.0, 2.0 }, sampleSize: 256, numTrees: 10);

        var scores = model.DetectAnomalies(new Vector<double>(new[] { 2.0, 2.0, 2.0, 2.0, 2.0, 2.0 }));
        Assert.Equal(6, scores.Length);
        for (int i = 0; i < scores.Length; i++) Assert.Equal(0.5, scores[i], Tolerance);

        // Any other query also lands in the root leaf: h = c(4) again.
        Assert.Equal(0.5, model.PredictSingle(new Vector<double>(new[] { 1.0, 7.0, -3.0, 4.0 })), Tolerance);
        Assert.True(Math.Abs(Math.Pow(2.0, -C(4) / C(256)) - 0.5) > 0.3);
    }

    [Fact]
    public void PairAndOutlier_ScoresFollowPathLengthsAndC3()
    {
        // Series 1,1,1,1,3 with one lag, a window of 2 and trend features gives three feature rows
        // (value, lag, mean, std, min, max, d1, d2):
        //   positions 2 and 3: (1, 1, 1, 0, 1, 1, 0, 0)  -- an identical pair
        //   position 4:        (3, 1, 2, 1, 1, 3, 2, 2)  -- the outlier
        // Lag and min are equal in all three rows; every other feature separates the outlier from the pair.
        // The subsample is all three rows (psi = 3, max depth ceil(log2 3) = 2). Each tree either
        //   picks lag or min at the root: one leaf of 3, h = c(3) for every point; or
        //   splits the outlier off: the outlier is a leaf of 1 at depth 1 (h = 1 + c(1) = 1) and the pair a leaf of
        //   2 at depth 1 (identical rows cannot split; h = 1 + c(2) = 2).
        // With j root-leaf trees out of K: E[h_pair] = (j c3 + 2(K - j)) / K and E[h_out] = (j c3 + (K - j)) / K.
        const int K = 50;
        double[] series = { 1.0, 1.0, 1.0, 1.0, 3.0 };
        var model = Train(series, sampleSize: 3, numTrees: K);

        var scores = model.DetectAnomalies(new Vector<double>(series));
        Assert.Equal(0.5, scores[0], Tolerance);
        Assert.Equal(0.5, scores[1], Tolerance);
        Assert.Equal(scores[2], scores[3], Tolerance);

        double c3 = C(3);
        Assert.Equal(2.0 * (Math.Log(2.0) + EulerGamma) - 4.0 / 3.0, c3, 15);

        // Recover j from the pair's score; it must be a whole number of trees.
        double hPair = -c3 * Math.Log(scores[2]) / Math.Log(2.0);
        double j = K * (2.0 - hPair) / (2.0 - c3);
        double whole = Math.Round(j);
        Assert.True(Math.Abs(j - whole) < 1e-9, $"root-leaf tree count {j} is not an integer");
        Assert.InRange(whole, 0.0, K);

        // The outlier's score then follows exactly from the same j.
        double hOutlier = (whole * c3 + (K - whole)) / K;
        Assert.Equal(Math.Pow(2.0, -hOutlier / c3), scores[4], Tolerance);

        // And the pair's from the integer j (closes the loop on c(2) = 1 and the depth-1 leaf).
        Assert.Equal(Math.Pow(2.0, -((whole * c3 + 2.0 * (K - whole)) / K) / c3), scores[2], Tolerance);
    }

    [Fact]
    public void ThreeObservations_OneRowSubsample_ScoresAreTheNeutralOneHalf()
    {
        // Three observations with one lag and a window of 2 give a single feature row, so the subsample is one row
        // (SampleSize 256 clamped to 1): every tree is a leaf of size 1 (h = 0 + c(1) = 0) and the normaliser c(1) is
        // 0. The score 2^(-0/0) was NaN, which also became the training threshold; a forest that cannot tell any
        // point apart scores every point 0.5, as sklearn does when its normaliser is 0.
        var model = Train(new[] { 1.0, 4.0, 2.0 }, sampleSize: 256, numTrees: 10);

        var scores = model.DetectAnomalies(new Vector<double>(new[] { 1.0, 4.0, 2.0 }));
        Assert.Equal(3, scores.Length);
        for (int i = 0; i < scores.Length; i++) Assert.Equal(0.5, scores[i], Tolerance);

        Assert.Equal(0.5, (double)model.GetModelMetadata().AdditionalInfo["AnomalyThreshold"], Tolerance);
        Assert.Equal(new[] { false, false, false }, model.GetAnomalyLabels(new Vector<double>(new[] { 1.0, 4.0, 2.0 })));
    }
}
