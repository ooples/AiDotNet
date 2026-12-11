using AiDotNet.AnomalyDetection.DistanceBased;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.ScikitLearnParity;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>
/// Issue #2833: SOSDetector scored queries by appending them to the training set, so a training row passed back
/// in sat next to its own duplicate (up to 40% off its fit-time score on UCI Seeds) and a row's score depended on
/// the rest of the batch (row 113: 0.630 in the 210-row batch, 0.624 alone, 0.698 at fit time).
/// </summary>
/// <remarks>
/// Expected values from NumPy / SciPy on ReferenceData/seeds.csv (perplexity 30). Fit-time scores are paper SOS
/// (Janssens et al. 2012) on the training set, the precision of each row found by brentq:
/// <code>
/// D2 = ((X[:, None] - X[None]) ** 2).sum(-1)
/// for i in range(n):                                     # entropy of row i's affinities = log(perplexity)
///     d = np.delete(D2[i], i)
///     H = lambda lb: entropy(normalized np.exp(-(d - d.min()) * np.exp(lb))) - np.log(30)
///     beta[i] = np.exp(brentq(H, -30, 30, xtol=1e-14)); A[i] = np.exp(-D2[i] * beta[i]); A[i, i] = 0
/// S = A.sum(1); fit = np.prod(1 - A / S[:, None], axis=0)
/// </code>
/// A query q joins the training set on its own, every training row keeping its precision:
/// <c>a = np.exp(-((X - q) ** 2).sum(1) * beta); score = np.prod(1 - a / (S + a))</c>. A query equal to a
/// training row takes that row's place, which gives back its fit-time score. AiDotNet computes
/// log(1 - b + 1e-10) to stay finite when b = 1, a relative shift of about 2e-8 here, hence the 1e-7 tolerance.
/// </remarks>
public class SOSReferenceTests
{
    private static readonly int[] Rows = { 0, 7, 50, 100, 113, 150, 203, 209 };

    private static readonly double[] FitScores =
    {
        0.2725583960751206, 0.23885736667222288, 0.3590276711764662, 0.33674611268893917,
        0.6977879232855551, 0.23607706573961248, 0.7319042741428555, 0.31666033852693276,
    };

    [Fact(Timeout = 120000)]
    public async Task SOS_Seeds_TrainingRowsGetTheirFitTimeScores()
    {
        await Task.Yield();
        var x = ScikitLearnDefaultsParityTests.ReferenceDataset.Load("seeds.csv").TrainX;
        var detector = new SOSDetector<double>();
        detector.Fit(x);

        AssertRelative(FitScores, Rows, detector.ScoreAnomalies(x), 1e-7, "SOS training score");
        AssertRelative(new[] { 0.5704178560579701 }, new[] { 0 }, new Vector<double>(new[] { detector.Threshold }), 1e-7, "SOS threshold");
    }

    [Fact(Timeout = 120000)]
    public async Task SOS_Seeds_ScoreOfARowDoesNotDependOnTheBatch()
    {
        await Task.Yield();
        var x = ScikitLearnDefaultsParityTests.ReferenceDataset.Load("seeds.csv").TrainX;
        var detector = new SOSDetector<double>();
        detector.Fit(x);

        // Row 113 alone, then the query rows alone and in one batch with training rows
        var row113 = new Matrix<double>(1, x.Columns);
        for (int c = 0; c < x.Columns; c++)
        {
            row113[0, c] = x[113, c];
        }

        AssertRelative(new[] { 0.6977879232855551 }, new[] { 0 }, detector.ScoreAnomalies(row113), 1e-7, "SOS row 113 alone");

        var batch = new Matrix<double>(new[,]
        {
            { 17.0, 15.5, 0.87, 6.0, 3.6, 8.0, 5.5 },
            { x[0, 0], x[0, 1], x[0, 2], x[0, 3], x[0, 4], x[0, 5], x[0, 6] },
        });
        var batchScores = detector.ScoreAnomalies(batch);
        var alone = detector.ScoreAnomalies(new Matrix<double>(new[,] { { 17.0, 15.5, 0.87, 6.0, 3.6, 8.0, 5.5 } }));
        AssertRelative(new[] { 0.9477656160585979, FitScores[0] }, new[] { 0, 1 }, batchScores, 1e-7, "SOS batch score");
        Assert.Equal(alone[0], batchScores[0], 15);
    }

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
