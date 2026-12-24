using AiDotNet.AnomalyDetection.DistanceBased;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.ScikitLearnParity;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>
/// Issue #2836: LOCIDetector counted at r and sampled at alpha * r (the paper does the reverse), scored |MDEF|
/// (so points denser than their neighbourhood scored high), left the point out of its own sampling neighbourhood,
/// ignored n_min (KMax) and took its radius range from 100 random pairs. On UCI Seeds it had Spearman 0.40 with
/// the paper's LOCI (Papadimitriou et al. 2003).
/// </summary>
/// <remarks>
/// Expected values from NumPy / SciPy on ReferenceData/seeds.csv, alpha = 0.5, n_min = 20, by the function loci in
/// scripts/reference-fixtures/anomaly_detectors.py, which evaluates the definition at every critical radius of a point:
/// <code>
/// for r in np.union1d(d[p], d[d &gt; 0] / alpha):
///     a = alpha * r
///     within = d[p] &lt;= r                                 # sampling neighbourhood N(p, r), p included
///     if within.sum() &lt; 20: continue
///     c = (d[within] &lt;= a).sum(1)                        # n(q, alpha r), q itself included
///     best = max(best, (c.mean() - (d[p] &lt;= a).sum()) / c.std() if c.std() else 0.0)
/// </code>
/// A query that is not a training row joins the training rows as one more point.
/// </remarks>
public class LOCIReferenceTests
{
    [Fact]
    public void CountingRadiusChangesBetweenNeighbors_AreNotSkipped()
    {
        // At r=6 the pair (2, 5) enters the count, giving [2, 3, 2] around the point at zero.
        // No sampling distance from zero, or twice such a distance, equals six.
        var detector = new LOCIDetector<double>(alpha: 0.5, minNeighbors: 3);
        detector.Fit(new Matrix<double>(new double[,] { { 0 }, { 2 }, { 5 } }));
        Assert.Equal(1 / Math.Sqrt(2), detector.TrainingScores![0], 12);

        // A fourth point adds another critical radius at 196. Counts [3, 4, 4, 3] give a larger score of 1.
        detector.Fit(new Matrix<double>(new double[,] { { 0 }, { 2 }, { 5 }, { 100 } }));
        Assert.Equal(1.0, detector.TrainingScores![0]);
        detector.Fit(new Matrix<double>(new double[,] { { 2 }, { 5 }, { 100 } }));
        Assert.Equal(1.0, detector.ScoreAnomalies(new Matrix<double>(new double[,] { { 0 } }))[0]);
    }

    [Fact(Timeout = 120000)]
    public async Task LOCI_Seeds_MatchesPapadimitriou2003()
    {
        await Task.Yield();
        var x = ScikitLearnDefaultsParityTests.ReferenceDataset.Load("seeds.csv").TrainX;
        var detector = new LOCIDetector<double>(alpha: 0.5, minNeighbors: 20, contamination: 0.1);
        detector.Fit(x);

        int[] rows = { 0, 7, 50, 100, 113, 150, 203, 209 };
        double[] expected =
        {
            0.33343397745800996, 0.0, 1.0345566214572854, 0.8979815030753385,
            2.676658363133921, 0.5368348114776563, 3.606106540298309, 1.2052712181409575,
        };
        var scores = detector.ScoreAnomalies(x);
        for (int i = 0; i < rows.Length; i++)
        {
            Assert.True(Math.Abs(scores[rows[i]] - expected[i]) <= 1e-12 * Math.Max(1.0, Math.Abs(expected[i])),
                $"LOCI row {rows[i]}: expected {expected[i]:R}, got {scores[rows[i]]:R}");
        }

        // The paper's rule MDEF > 3 sigma_MDEF flags these fifteen rows
        var flagged = new System.Collections.Generic.List<int>();
        for (int i = 0; i < scores.Length; i++)
        {
            if (scores[i] > 3.0)
            {
                flagged.Add(i);
            }
        }

        Assert.Equal(new[] { 23, 39, 61, 77, 88, 89, 90, 114, 120, 128, 177, 188, 189, 203, 207 }, flagged.ToArray());
        Assert.True(Math.Abs(detector.Threshold - 2.6423031497092553) <= 1e-12 * 2.33, $"threshold {detector.Threshold:R}");

        var own = new LOCIDetector<double>();
        own.Fit(x);
        Assert.Equal(3.0, own.Threshold);
        Assert.Equal(15, own.Predict(x).ToArray().Count(label => label == -1.0));

        var query = detector.ScoreAnomalies(new Matrix<double>(new[,] { { 17.0, 15.5, 0.87, 6.0, 3.6, 8.0, 5.5 } }));
        Assert.True(Math.Abs(query[0] - 3.075886946841771) <= 1e-12 * 3.07, $"query {query[0]:R}");

        // A query far beyond the training rows
        var far = detector.ScoreAnomalies(new Matrix<double>(new[,] { { 30.0, 25.0, 0.9, 8.0, 5.0, 12.0, 8.0 } }));
        Assert.True(Math.Abs(far[0] - 14.491376746189438) <= 1e-12 * 14.5, $"far query {far[0]:R}");
    }
}
