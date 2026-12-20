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
/// Expected values from NumPy / SciPy on ReferenceData/seeds.csv, alpha = 0.5, n_min = 20, radii
/// r = maxDistance * i / 60 (i = 1..60):
/// <code>
/// D = cdist(Z, Z); radii = rmax * np.arange(1, 61) / 60
/// for r in radii:
///     cnt = (D &lt;= alpha * r).sum(1)                      # n(q, alpha r), q itself included
///     for p in range(len(Z)):
///         N = D[p] &lt;= r                                  # sampling neighbourhood N(p, r), p included
///         if N.sum() &lt; 20: continue
///         c = cnt[N]; mdef = 1 - cnt[p] / c.mean(); sig = c.std() / c.mean()
///         best[p] = max(best[p], mdef / sig if sig &gt; 0 else 0)
/// </code>
/// with Z = X and rmax = cdist(X, X).max() for the training rows, and Z = X plus the query and rmax = cdist(Z, Z).max()
/// for a query that is not a training row.
/// </remarks>
public class LOCIReferenceTests
{
    [Fact(Timeout = 120000)]
    public async Task LOCI_Seeds_MatchesPapadimitriou2003()
    {
        await Task.Yield();
        var x = ScikitLearnDefaultsParityTests.ReferenceDataset.Load("seeds.csv").TrainX;
        var detector = new LOCIDetector<double>(alpha: 0.5, kMax: 20);
        detector.Fit(x);

        int[] rows = { 0, 7, 50, 100, 113, 150, 203, 209 };
        double[] expected =
        {
            0.1687187688284885, -0.6134712996890274, 0.9787323407859201, 0.8480288128037475,
            2.5749527869155435, 0.2798930891350614, 3.60084916804946, 0.9621898504323955,
        };
        var scores = detector.ScoreAnomalies(x);
        for (int i = 0; i < rows.Length; i++)
        {
            Assert.True(Math.Abs(scores[rows[i]] - expected[i]) <= 1e-12 * Math.Max(1.0, Math.Abs(expected[i])),
                $"LOCI row {rows[i]}: expected {expected[i]:R}, got {scores[rows[i]]:R}");
        }

        // The paper's rule MDEF > 3 sigma_MDEF flags rows 203 and 207 only
        var flagged = new System.Collections.Generic.List<int>();
        for (int i = 0; i < scores.Length; i++)
        {
            if (scores[i] > 3.0)
            {
                flagged.Add(i);
            }
        }

        Assert.Equal(new[] { 203, 207 }, flagged.ToArray());
        Assert.True(Math.Abs(detector.Threshold - 2.3149960944225154) <= 1e-12 * 2.33, $"threshold {detector.Threshold:R}");

        var query = detector.ScoreAnomalies(new Matrix<double>(new[,] { { 17.0, 15.5, 0.87, 6.0, 3.6, 8.0, 5.5 } }));
        Assert.True(Math.Abs(query[0] - 3.0621000272350813) <= 1e-12 * 3.07, $"query {query[0]:R}");

        // A query beyond the training extent (11.93) widens it to its own largest distance, 24.9998:
        // Z = X plus the query and rmax = cdist(Z, Z).max()
        var far = detector.ScoreAnomalies(new Matrix<double>(new[,] { { 30.0, 25.0, 0.9, 8.0, 5.0, 12.0, 8.0 } }));
        Assert.True(Math.Abs(far[0] - 14.491376746189438) <= 1e-12 * 14.5, $"far query {far[0]:R}");
    }
}
