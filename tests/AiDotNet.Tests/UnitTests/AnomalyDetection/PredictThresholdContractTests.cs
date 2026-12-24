using AiDotNet.Interfaces;
using AiDotNet.AnomalyDetection.Statistical;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.ScikitLearnParity;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>
/// Issue #2828: ZScore, ModifiedZScore, ChiSquare and DixonQTest overrode Predict to compare against a fixed
/// statistical cut-off, so Predict disagreed with ScoreAnomalies &gt; Threshold (the IAnomalyDetector contract that
/// every other detector keeps). On UCI Seeds (210 x 7, default options, contamination 0.1) the issue counted
/// 20 / 20 / 20 / 10 rows above Threshold but 2 / 0 / 14 / 0 rows flagged by Predict.
/// </summary>
/// <remarks>
/// Expected values from NumPy 2 / SciPy on ReferenceData/seeds.csv, transcribing each detector's score
/// (Threshold = np.percentile(score, 90), pyod's threshold_, issue #3007; flagged = score &gt; Threshold, 21 rows):
/// <code>
/// z   = np.max(np.abs(X - X.mean(0)) / X.std(0), 1)                       # ZScore (population std)
/// med = np.median(X, 0); mad = np.median(np.abs(X - med), 0)
/// mz  = np.max(np.abs(0.6745 * (X - med)) / mad, 1)                         # MAD
/// c   = X - X.mean(0); chi = np.einsum('ij,jk,ik->i', c, np.linalg.inv(np.cov(X.T)), c)   # ChiSquare
/// s = np.sort(X, 0); lo, hi, r = s[1], s[-2], s[-1] - s[0]
/// q = np.max(np.where(X &lt; lo, (lo - X) / r, np.where(X &gt; hi, (X - hi) / r, 0)), 1)    # DixonQTest
/// </code>
/// </remarks>
public class PredictThresholdContractTests
{
    public static TheoryData<string> Detectors => new() { "ZScore", "MAD", "ChiSquare", "DixonQTest" };

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Detectors))]
    public async Task Predict_Seeds_FlagsExactlyTheScoresAboveThreshold(string name)
    {
        await Task.Yield();
        var x = ScikitLearnDefaultsParityTests.ReferenceDataset.Load("seeds.csv").TrainX;
        var (detector, threshold, flagged) = Create(name);
        detector.Fit(x);

        Assert.True(Math.Abs(detector.Threshold - threshold) <= 1e-9 * Math.Max(1.0, Math.Abs(threshold)),
            $"{name} Threshold: expected {threshold:R}, got {detector.Threshold:R}");

        var scores = detector.ScoreAnomalies(x);
        var predictions = detector.Predict(x);
        for (int i = 0; i < x.Rows; i++)
        {
            Assert.Equal(scores[i] > detector.Threshold ? -1.0 : 1.0, predictions[i]);
        }

        var predicted = new System.Collections.Generic.List<int>();
        for (int i = 0; i < predictions.Length; i++)
        {
            if (predictions[i] == -1.0)
            {
                predicted.Add(i);
            }
        }

        Assert.Equal(flagged, predicted.ToArray());
    }

    /// <summary>A row is an outlier when its score exceeds the threshold; rows that tie with it are not.</summary>
    [Fact(Timeout = 120000)]
    public async Task Predict_ScoresEqualToTheThreshold_AreNotFlagged()
    {
        await Task.Yield();
        // Mean 0 and standard deviation 1: every row scores exactly 1, and so does the threshold
        var x = new Matrix<double>(20, 1);
        for (int i = 0; i < 20; i++) x[i, 0] = i % 2 == 0 ? 1.0 : -1.0;
        var detector = new ZScoreDetector<double>(contamination: 0.1);
        detector.Fit(x);

        Assert.Equal(1.0, detector.Threshold);
        Assert.All(detector.ScoreAnomalies(x).ToArray(), score => Assert.Equal(1.0, score));
        Assert.All(detector.Predict(x).ToArray(), label => Assert.Equal(1.0, label));
        Assert.Equal(new[] { 1.0, 1.0, -1.0 },
            detector.Predict(new Matrix<double>(new[,] { { 1.0 }, { 0.5 }, { 1.0000001 } })).ToArray());
    }

    private static (IAnomalyDetector<double> Detector, double Threshold, int[] Flagged) Create(string name) => name switch
    {
        // Old Predict (|z| > 3.0) flagged 2 rows
        "ZScore" => (new ZScoreDetector<double>(contamination: 0.1), 2.0817798812465553,
            new[] { 77, 87, 88, 90, 94, 97, 108, 114, 141, 145, 149, 151, 157, 158, 170, 174, 185, 186, 188, 203, 207 }),
        // Old Predict (|modified z| > 3.5) flagged none
        "MAD" => (new MADDetector<double>(scaleFactor: 1.0 / 0.6745, contamination: 0.1), 2.562356340526733,
            new[] { 77, 78, 83, 87, 88, 89, 90, 94, 96, 97, 98, 103, 108, 114, 119, 149, 157, 158, 174, 203, 207 }),
        // Old Predict (D^2 > Wilson-Hilferty chi-square(7) 95% critical value) flagged 14
        "ChiSquare" => (new ChiSquareDetector<double>(contamination: 0.1), 12.162282342880866,
            new[] { 3, 24, 59, 76, 77, 82, 88, 89, 94, 97, 108, 113, 114, 120, 122, 124, 149, 157, 170, 203, 207 }),
        // 200 rows score 0 (inside the band of every feature), so Threshold is 0 and the 10 positive rows are
        // flagged; old Predict (Q > Q critical) flagged none
        "DixonQTest" => (new DixonQTestDetector<double>(contamination: 0.1), 0.0,
            new[] { 16, 22, 59, 88, 108, 114, 157, 189, 193, 203 }),
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };
}
