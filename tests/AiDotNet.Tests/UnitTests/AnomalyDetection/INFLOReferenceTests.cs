using AiDotNet.AnomalyDetection.DistanceBased;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.ScikitLearnParity;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>
/// Issue #2834: INFLODetector took the density as 1 / (mean neighbour distance) and, when scoring, a two-hop
/// influence space (kNN(q) plus the influence spaces of its neighbours); on UCI Seeds its scores had Spearman 0.82
/// with Jin et al. (2006). Paper INFLO: den(p) = 1 / k-distance(p), IS(p) = kNN(p) union RkNN(p),
/// INFLO(p) = mean of den over IS(p) / den(p).
/// </summary>
/// <remarks>
/// Expected values from NumPy / SciPy on ReferenceData/seeds.csv, k = 10:
/// <code>
/// D = cdist(X, X); np.fill_diagonal(D, np.inf)
/// kd = np.sort(D, 1)[:, k - 1]; den = 1 / kd
/// def inflo(d, kdq):                       # d: distances from q to the training rows
///     IS = (d &lt;= kdq) | (d &lt;= kd)       # kNN(q) (ties included) union RkNN(q)
///     return den[IS].mean() * kdq
/// train = [inflo(D[i], kd[i]) for i in range(n)]   # a training row leaves itself out
/// </code>
/// </remarks>
public class INFLOReferenceTests
{
    [Fact(Timeout = 120000)]
    public async Task INFLO_Seeds_MatchesJin2006()
    {
        await Task.Yield();
        var x = ScikitLearnDefaultsParityTests.ReferenceDataset.Load("seeds.csv").TrainX;
        var detector = new INFLODetector<double>(k: 10);
        detector.Fit(x);

        int[] rows = { 0, 7, 50, 100, 113, 150, 203, 209 };
        double[] expected =
        {
            0.903109849482415, 0.7878836990372164, 1.1083280366123318, 0.9875897165799875,
            1.5104887914202771, 0.9842603765061648, 1.6524774502266215, 1.0271720517854916,
        };
        var scores = detector.ScoreAnomalies(x);
        for (int i = 0; i < rows.Length; i++)
        {
            Assert.True(Math.Abs(scores[rows[i]] - expected[i]) <= 1e-12 * expected[i],
                $"INFLO row {rows[i]}: expected {expected[i]:R}, got {scores[rows[i]]:R}");
        }

        // The threshold comes from the same scores (ScoreAnomalies on the training rows reproduces Fit)
        Assert.True(Math.Abs(detector.Threshold - 1.3244828480510644) <= 1e-12, $"threshold {detector.Threshold:R}");

        var query = detector.ScoreAnomalies(new Matrix<double>(new[,] { { 17.0, 15.5, 0.87, 6.0, 3.6, 8.0, 5.5 } }));
        Assert.True(Math.Abs(query[0] - 2.1359912422605505) <= 1e-12 * 2.14, $"query {query[0]:R}");
    }
}
