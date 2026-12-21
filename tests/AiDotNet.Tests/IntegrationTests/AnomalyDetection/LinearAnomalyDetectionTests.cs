using AiDotNet.AnomalyDetection;
using AiDotNet.AnomalyDetection.Linear;
using AiDotNet.LinearAlgebra;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.IntegrationTests.AnomalyDetection;

/// <summary>
/// Integration tests for linear anomaly detection classes.
/// Verifies that each detector correctly identifies known outliers.
/// </summary>
public class LinearAnomalyDetectionTests
{
    private const int OutlierIndex = 29; // Last row

    private static Matrix<double> CreateTestData()
    {
        int n = 30;
        var data = new double[n, 3];
        for (int i = 0; i < n - 1; i++) FillNormalRow(data, i);

        data[n - 1, 0] = 100.0;
        data[n - 1, 1] = 100.0;
        data[n - 1, 2] = 100.0;

        return new Matrix<double>(data);
    }

    // Inlier-only training set (the 29 normal rows of CreateTestData, without the
    // outlier at row 29). Kernel PCA novelty detection (Hoffmann 2007) assumes an
    // anomaly-free training set: the detector learns the normal manifold and then
    // flags points that cannot be reconstructed from it. Fitting on the contaminated
    // set instead lets the lone outlier dominate its own principal component and be
    // reconstructed with ~zero residual — outside the method's scope.
    private static Matrix<double> CreateCleanTrainingData()
    {
        int n = 29;
        var data = new double[n, 3];
        for (int i = 0; i < n; i++) FillNormalRow(data, i);
        return new Matrix<double>(data);
    }

    /// <summary>Writes the three normal-row features for row <paramref name="i"/>.</summary>
    /// <remarks>
    /// ONE FORMULA, TWO GENERATORS. CreateCleanTrainingData is documented as "the 29 normal rows of
    /// CreateTestData", and it used to be a COPY of those three lines with nothing enforcing the
    /// claim. An edit to one left the other behind, and the novelty-detection premise the clean set
    /// exists to satisfy -- an anomaly-free training set -- silently became false while both tests
    /// carried on passing.
    /// </remarks>
    private static void FillNormalRow(double[,] data, int i)
    {
        data[i, 0] = 1.0 + 0.1 * (i % 5);
        data[i, 1] = 2.0 + 0.1 * (i % 7);
        data[i, 2] = 0.5 + 0.05 * (i % 3);
    }

    private static void AssertOutlierScoresHighest(Vector<double> scores, int outlierIdx)
    {
        double outlierScore = scores[outlierIdx];
        for (int i = 0; i < scores.Length; i++)
        {
            if (i == outlierIdx) continue;
            Assert.True(outlierScore > scores[i],
                $"Outlier score ({outlierScore:F4}) at index {outlierIdx} should be higher than " +
                $"inlier score ({scores[i]:F4}) at index {i}");
        }
    }

    private static void AssertPredictClassifiesCorrectly(Vector<double> predictions, int outlierIdx)
    {
        Assert.Equal(-1.0, predictions[outlierIdx]);

        int normalCount = 0;
        int inlierCount = 0;
        for (int i = 0; i < predictions.Length; i++)
        {
            if (i == outlierIdx) continue;
            inlierCount++;
            if (predictions[i] == 1.0) normalCount++;
        }

        Assert.True(normalCount >= inlierCount * 0.8,
            $"Expected at least {inlierCount * 0.8} inliers classified as normal, got {normalCount}/{inlierCount}");
    }

    #region PCADetector Tests

    [Fact(Timeout = 120000)]
    public async Task PCA_Construction_NotFittedByDefault()
    {
        var detector = new PCADetector<double>();
        Assert.False(detector.IsFitted);
    }

    [Fact(Timeout = 120000)]
    public async Task PCA_OutlierGetsHighestScore()
    {
        var detector = new PCADetector<double>();
        var data = CreateTestData();
        detector.Fit(data);
        Assert.True(detector.IsFitted);
        var scores = detector.ScoreAnomalies(data);
        Assert.Equal(data.Rows, scores.Length);
        AssertOutlierScoresHighest(scores, OutlierIndex);
    }

    [Fact(Timeout = 120000)]
    public async Task PCA_PredictClassifiesOutlierAsAnomaly()
    {
        var detector = new PCADetector<double>();
        var data = CreateTestData();
        detector.Fit(data);
        var predictions = detector.Predict(data);
        AssertPredictClassifiesCorrectly(predictions, OutlierIndex);
    }

    #endregion

    #region OneClassSVM Tests

    [Fact(Timeout = 120000)]
    public async Task OneClassSVM_OutlierGetsHighestScore()
    {
        var detector = new OneClassSVM<double>();
        var data = CreateTestData();
        detector.Fit(data);
        var scores = detector.ScoreAnomalies(data);
        Assert.Equal(data.Rows, scores.Length);
        AssertOutlierScoresHighest(scores, OutlierIndex);
    }

    [Fact(Timeout = 120000)]
    public async Task OneClassSVM_PredictClassifiesOutlierAsAnomaly()
    {
        var detector = new OneClassSVM<double>();
        var data = CreateTestData();
        detector.Fit(data);
        var predictions = detector.Predict(data);
        AssertPredictClassifiesCorrectly(predictions, OutlierIndex);
    }

    [Fact(Timeout = 120000)]
    public async Task OneClassSVM_SolvesTheDualToItsMinimum()
    {
        await Task.Yield();
        // Scholkopf et al. (2001): minimize 1/2 a'Ka subject to sum(a) = 1, 0 <= a_i <= 1/(nu n).
        // Points 0, 0, 10 with gamma = 1: K = [[1, 1, e], [1, 1, e], [e, e, 1]] with e = exp(-100) ~ 0,
        // so 1/2 a'Ka ~ 1/2 ((a0 + a1)^2 + a2^2), minimized at a0 + a1 = a2 = 1/2 (inside the bound
        // 1/(0.5 * 3) = 2/3). Every decision value sum_j a_j K[i, j] is then 1/2, rho (their mean over
        // the free support vectors) is 1/2, and every training score -(f - rho) is 0. Stepping uphill
        // instead drives the multipliers to the bounds and the scores away from 0.
        var data = new Matrix<double>(new double[,] { { 0 }, { 0 }, { 10 } });
        var detector = new OneClassSVM<double>(nu: 0.5, gamma: 1.0);
        detector.Fit(data);
        var scores = detector.ScoreAnomalies(data);

        Assert.Equal(0.0, scores[0], 1e-9);
        Assert.Equal(0.0, scores[1], 1e-9);
        Assert.Equal(0.0, scores[2], 1e-9);
    }

    #endregion

    #region EllipticEnvelopeDetector Tests

    [Fact(Timeout = 120000)]
    public async Task EllipticEnvelope_OutlierGetsHighestScore()
    {
        var detector = new EllipticEnvelopeDetector<double>();
        var data = CreateTestData();
        detector.Fit(data);
        var scores = detector.ScoreAnomalies(data);
        Assert.Equal(data.Rows, scores.Length);
        AssertOutlierScoresHighest(scores, OutlierIndex);
    }

    [Fact(Timeout = 120000)]
    public async Task EllipticEnvelope_PredictClassifiesOutlierAsAnomaly()
    {
        var detector = new EllipticEnvelopeDetector<double>();
        var data = CreateTestData();
        detector.Fit(data);
        var predictions = detector.Predict(data);
        AssertPredictClassifiesCorrectly(predictions, OutlierIndex);
    }

    #endregion

    #region MCDDetector Tests

    [Fact(Timeout = 120000)]
    public async Task MCD_OutlierGetsHighestScore()
    {
        var detector = new MCDDetector<double>();
        var data = CreateTestData();
        detector.Fit(data);
        var scores = detector.ScoreAnomalies(data);
        Assert.Equal(data.Rows, scores.Length);
        AssertOutlierScoresHighest(scores, OutlierIndex);
    }

    [Fact(Timeout = 120000)]
    public async Task MCD_PredictClassifiesOutlierAsAnomaly()
    {
        var detector = new MCDDetector<double>();
        var data = CreateTestData();
        detector.Fit(data);
        var predictions = detector.Predict(data);
        AssertPredictClassifiesCorrectly(predictions, OutlierIndex);
    }

    #endregion

    #region KernelPCADetector Tests

    [Fact(Timeout = 120000)]
    public async Task KernelPCA_OutlierGetsHighestScore()
    {
        // HELD OUT, not in-sample. KPCA's novelty score is Hoffmann's feature-space reconstruction
        // error, and an in-sample fitted point is reconstructed with near-zero residual whenever its
        // own direction is retained by the decomposition -- so fitting on data that CONTAINS the
        // extreme row and then asserting that row scores highest expects the documented failure mode
        // to behave as the success path. The detector is fitted on the inliers alone and scored on a
        // matrix whose last row is a genuinely new, extreme point.
        var detector = new KernelPCADetector<double>();
        detector.Fit(CreateCleanTrainingData());

        var scored = CreateTestData();
        var scores = detector.ScoreAnomalies(scored);

        Assert.Equal(scored.Rows, scores.Length);
        AssertOutlierScoresHighest(scores, OutlierIndex);
    }

    [Fact(Timeout = 120000)]
    public async Task KernelPCA_PredictClassifiesOutlierAsAnomaly()
    {
        var detector = new KernelPCADetector<double>();
        detector.Fit(CreateCleanTrainingData());
        var data = CreateTestData();
        var predictions = detector.Predict(data);
        AssertPredictClassifiesCorrectly(predictions, OutlierIndex);
    }

    #endregion

    #region RobustPCADetector Tests

    [Fact(Timeout = 120000)]
    public async Task RobustPCA_OutlierGetsHighestScore()
    {
        // Fit on clean inliers before scoring the extreme (100, 100, 100) row: under Candes et al. (2011)
        // mean-centered PCP (pinned to tensorly in AnomalyDetectorReferenceTests), an in-sample outlier 1000x
        // larger than the inlier spread shifts all 29 inliers along (-1, -1, -1), making L rank-1 collinear with
        // the outlier so its orthogonal residual vanishes.
        var detector = new RobustPCADetector<double>();
        detector.Fit(CreateCleanTrainingData());
        var data = CreateTestData();
        var scores = detector.ScoreAnomalies(data);
        Assert.Equal(data.Rows, scores.Length);
        AssertOutlierScoresHighest(scores, OutlierIndex);
    }

    [Fact(Timeout = 120000)]
    public async Task RobustPCA_PredictClassifiesOutlierAsAnomaly()
    {
        var detector = new RobustPCADetector<double>();
        detector.Fit(CreateCleanTrainingData());
        var data = CreateTestData();
        var predictions = detector.Predict(data);
        AssertPredictClassifiesCorrectly(predictions, OutlierIndex);
    }

    #endregion

    #region Cross-Detector Tests

    [Fact(Timeout = 120000)]
    public async Task AllLinearDetectors_PredictBeforeFit_Throws()
    {
        var detectors = new AnomalyDetectorBase<double>[]
        {
            new PCADetector<double>(),
            new OneClassSVM<double>(),
            new EllipticEnvelopeDetector<double>(),
            new MCDDetector<double>(),
            new KernelPCADetector<double>(),
            new RobustPCADetector<double>(),
        };

        var data = CreateTestData();
        foreach (var detector in detectors)
        {
            Assert.Throws<InvalidOperationException>(() => detector.Predict(data));
        }
    }

    #endregion
}
