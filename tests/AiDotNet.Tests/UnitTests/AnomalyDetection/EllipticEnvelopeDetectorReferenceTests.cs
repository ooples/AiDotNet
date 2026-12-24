using AiDotNet.AnomalyDetection.Linear;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.ScikitLearnParity;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>
/// Issue #2973 section 6: scikit-learn's EllipticEnvelope is MinCovDet (FastMCD raw estimate, consistency
/// correction, reweighting) with offset_ = percentile(-d^2, 100 contamination). EllipticEnvelopeDetector ran a single
/// C-step chain from the coordinate-wise median and kept the raw h-subset estimate (divisor h - 1), so on UCI Seeds
/// its distances were up to 37% off sqrt(MinCovDet(support_fraction=0.5).mahalanobis(X)). It now uses
/// the FastMCD estimate that matches MinCovDet to 5e-12.
/// </summary>
public class EllipticEnvelopeDetectorReferenceTests
{
    private static readonly double[] Query = { 17.0, 15.5, 0.87, 6.0, 3.6, 8.0, 5.5 };

    /// <summary>
    /// Use the same 30 FastMCD starts on both sides. Subset t contains the first 105 entries of
    /// i -> (a_t i + t) mod 210, where a_t is the t-th smallest integer coprime to 210.
    /// The expected threshold is sqrt(-offset_) with offset_ = np.percentile(-ee.mahalanobis(X), 10).
    /// Oracle (scikit-learn 1.10):
    /// <code>
    /// A = [a for a in range(1,210) if np.gcd(a,210)==1][:30]
    /// perms = [np.array([(a * i + t) % 210 for i in range(210)]) for t, a in enumerate(A)]
    /// class Starts(np.random.RandomState):
    ///     def __init__(self): super().__init__(0); self.calls = 0
    ///     def permutation(self, x): p = perms[self.calls]; self.calls += 1; return p
    /// ee = EllipticEnvelope(support_fraction=0.5, contamination=0.1, random_state=Starts()).fit(X)
    /// dist = np.sqrt(ee.mahalanobis(X)); threshold = np.sqrt(-ee.offset_)   # 16.003192730046333, 21 outliers
    /// </code>
    /// The old detector gave 2.6325 for row 0 (scikit-learn: 2.2642).
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task Seeds_SameStarts_MatchesScikitLearnEllipticEnvelope()
    {
        await Task.Yield();
        var x = ScikitLearnDefaultsParityTests.ReferenceDataset.Load("seeds.csv").TrainX;
        var detector = new EllipticEnvelopeDetector<double>(supportFraction: 0.5);
        detector.FitFromStarts(x, SeedsStarts());

        int[] rows = { 0, 7, 50, 100, 112, 150, 203, 209 };
        double[] expected =
        {
            2.2641599761523916, 2.0932952397484335, 1.9785886748738235, 6.276966457748638,
            16.214257482345207, 1.9021693881116253, 4.357455508729956, 1.8372751899587938,
        };
        var scores = detector.ScoreAnomalies(x);
        AssertRelative(expected, rows, scores, 1e-9, "EllipticEnvelope distance");
        AssertRelative(new[] { 14.385651964706241 }, new[] { 0 }, detector.ScoreAnomalies(QueryMatrix()), 1e-9, "EllipticEnvelope query distance");

        // scikit-learn's threshold: np.sqrt(-EllipticEnvelope(support_fraction=0.5, random_state=Starts()).fit(X).offset_)
        AssertRelative(new[] { 16.003192730046333 }, new[] { 0 }, new Vector<double>(new[] { detector.Threshold }), 1e-9, "EllipticEnvelope threshold");

        // The same threshold recomputed from this detector's squared distances with numpy's linear percentile
        double expectedThreshold = Math.Sqrt(-NumpyPercentile(scores.ToArray().Select(s => -s * s).ToArray(), 10.0));
        Assert.True(Math.Abs(detector.Threshold - expectedThreshold) <= 1e-12 * expectedThreshold,
            $"threshold {detector.Threshold:R}, scikit-learn {expectedThreshold:R}");

        // EllipticEnvelope.predict: -1 where -d^2 < offset_, i.e. Predict's score > Threshold
        var labels = detector.Predict(x);
        int outliers = 0;
        for (int i = 0; i < x.Rows; i++)
        {
            double expectedLabel = scores[i] > expectedThreshold ? -1.0 : 1.0;
            Assert.Equal(expectedLabel, labels[i]);
            outliers += labels[i] < 0 ? 1 : 0;
        }

        // 210 rows, contamination 0.1: numpy's percentile sits between order statistics 188 and 189 (0-based),
        // so scikit-learn flags 21 rows
        Assert.Equal(21, outliers);
    }

    [Theory(Timeout = 120000)]
    [InlineData(0.0)]
    [InlineData(2.0)]
    public async Task AssumeCentered_KeepsTheOffsetOfAnAffineSubspace(double slope)
    {
        await Task.Yield();
        var x = new Matrix<double>(5, 2);
        for (int i = 0; i < 5; i++)
        {
            x[i, 0] = i - 2;
            x[i, 1] = 1.0 + slope * (i - 2);
        }

        var detector = new EllipticEnvelopeDetector<double>(supportFraction: 1.0, assumeCentered: true);
        detector.Fit(x);
        var scores = detector.ScoreAnomalies(new Matrix<double>(new[,]
        {
            { 0.0, 0.0 }, { 0.0, 1.0 }, { 0.0, 100.0 }, { 1.0, 1.0 + slope }
        }));

        // In coordinates (x, y - slope*x) the raw second moment is diag(2, 1). All five rows
        // survive reweighting. The squared distances scale by CDF_4(quantile_2(.975)) / .975.
        double scale = Math.Sqrt((1 - 0.025 * (1 - Math.Log(0.025))) / 0.975);
        Assert.Equal(0.0, scores[0]);
        AssertRelative(new[] { scale, 100 * scale, Math.Sqrt(1.5) * scale }, new[] { 1, 2, 3 }, scores, 1e-9,
            "zero-location envelope distance");
    }

    private static int[][] SeedsStarts()
    {
        int[] a = { 1, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 121, 127, 131 };
        Assert.Equal(MinimumCovarianceDeterminant.CandidateCount, a.Length);
        var starts = new int[a.Length][];
        for (int t = 0; t < a.Length; t++)
        {
            starts[t] = new int[105];
            for (int i = 0; i < 105; i++)
            {
                starts[t][i] = (a[t] * i + t) % 210;
            }
        }

        return starts;
    }

    // numpy.percentile(values, q) with the default linear interpolation
    private static double NumpyPercentile(double[] values, double q)
    {
        var sorted = values.OrderBy(v => v).ToArray();
        double position = q / 100.0 * (sorted.Length - 1);
        int lower = (int)Math.Floor(position);
        int upper = Math.Min(lower + 1, sorted.Length - 1);
        double fraction = position - lower;
        return sorted[lower] + (sorted[upper] - sorted[lower]) * fraction;
    }

    private static Matrix<double> QueryMatrix()
        => new(new[,] { { Query[0], Query[1], Query[2], Query[3], Query[4], Query[5], Query[6] } });

    private static void AssertRelative(double[] expected, int[] rows, Vector<double> actual, double tolerance, string what)
    {
        for (int i = 0; i < expected.Length; i++)
        {
            double got = actual[rows[i]];
            double rel = Math.Abs(got - expected[i]) / Math.Abs(expected[i]);
            Assert.True(rel <= tolerance, $"{what} row {rows[i]}: expected {expected[i]:R}, got {got:R} (relative error {rel:E2})");
        }
    }
}
