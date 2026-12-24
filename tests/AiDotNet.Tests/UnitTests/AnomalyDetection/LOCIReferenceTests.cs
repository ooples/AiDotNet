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
/// the paper's LOCI (Papadimitriou et al. 2003), which flags 2 points with MDEF &gt; 3 sigma_MDEF.
/// </summary>
/// <remarks>
/// Expected values from NumPy / SciPy on ReferenceData/seeds.csv, alpha = 0.5, n_min = 20, by the function loci in
/// scripts/reference-fixtures/anomaly_detectors.py, which evaluates the definition at every critical radius of a point:
/// <code>
/// for r, a in [(v, alpha * v) for v in own] + [(v / alpha, v) for v in own]:   # own: the distances from p
///     within = d[p] &lt;= r                                 # sampling neighbourhood N(p, r), p included
///     if within.sum() &lt; 20: continue
///     c = (d[within] &lt;= a).sum(1)                        # n(q, alpha r), q itself included
///     best = max(best, (c.mean() - (d[p] &lt;= a).sum()) / c.std())
/// </code>
/// A query that is not a training row joins the training rows as one more point.
/// </remarks>
public class LOCIReferenceTests
{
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
            0.27988108040517784, -0.5132833712592725, 0.9896056613357731, 0.8816070471271089,
            2.6331649826077625, 0.5013484619725326, 3.590333007822225, 1.2052712181409573,
        };
        var scores = detector.ScoreAnomalies(x);
        for (int i = 0; i < rows.Length; i++)
        {
            Assert.True(Math.Abs(scores[rows[i]] - expected[i]) <= 1e-12 * Math.Max(1.0, Math.Abs(expected[i])),
                $"LOCI row {rows[i]}: expected {expected[i]:R}, got {scores[rows[i]]:R}");
        }

        // The paper's rule MDEF > 3 sigma_MDEF flags these ten rows
        var flagged = new System.Collections.Generic.List<int>();
        for (int i = 0; i < scores.Length; i++)
        {
            if (scores[i] > 3.0)
            {
                flagged.Add(i);
            }
        }

        Assert.Equal(new[] { 77, 88, 89, 90, 114, 120, 128, 189, 203, 207 }, flagged.ToArray());
        Assert.True(Math.Abs(detector.Threshold - 2.5291092003738713) <= 1e-12 * 2.33, $"threshold {detector.Threshold:R}");

        var own = new LOCIDetector<double>();
        own.Fit(x);
        Assert.Equal(3.0, own.Threshold);
        Assert.Equal(10, own.Predict(x).ToArray().Count(label => label == -1.0));

        var query = detector.ScoreAnomalies(new Matrix<double>(new[,] { { 17.0, 15.5, 0.87, 6.0, 3.6, 8.0, 5.5 } }));
        Assert.True(Math.Abs(query[0] - 3.068337340522709) <= 1e-12 * 3.07, $"query {query[0]:R}");

        // A query far beyond the training rows
        var far = detector.ScoreAnomalies(new Matrix<double>(new[,] { { 30.0, 25.0, 0.9, 8.0, 5.0, 12.0, 8.0 } }));
        Assert.True(Math.Abs(far[0] - 14.491376746189438) <= 1e-12 * 14.5, $"far query {far[0]:R}");
    }
}
