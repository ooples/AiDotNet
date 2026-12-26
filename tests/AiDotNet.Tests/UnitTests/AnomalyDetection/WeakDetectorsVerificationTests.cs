using System;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.AnomalyDetection.DistanceBased;
using AiDotNet.AnomalyDetection.Ensemble;
using AiDotNet.AnomalyDetection.NeuralNetwork;
using AiDotNet.AnomalyDetection.Probabilistic;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Subspace;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

public class WeakDetectorsVerificationTests
{
    private static (Matrix<double> X, Vector<double> Y, int NumInliers) CreateOutlierBenchmark(int nInliers = 40, int nOutliers = 4, int d = 4)
    {
        int n = nInliers + nOutliers;
        var data = new double[n, d];
        var labels = new double[n];
        var rng = new Random(12345);

        for (int i = 0; i < nInliers; i++)
        {
            for (int j = 0; j < d; j++)
            {
                // Tight Gaussian-like cluster around 0
                double u1 = 1.0 - rng.NextDouble();
                double u2 = 1.0 - rng.NextDouble();
                data[i, j] = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2) * 0.5;
            }
            labels[i] = 0.0;
        }

        for (int i = nInliers; i < n; i++)
        {
            int idx = i - nInliers;
            for (int j = 0; j < d; j++)
            {
                // Place outliers in distinct directions so they are isolated (not a tight micro-cluster)
                double sign = ((idx >> (j % 3)) & 1) == 0 ? 1.0 : -1.0;
                data[i, j] = sign * (10.0 + idx * 2.0 + j * 0.5);
            }
            labels[i] = 1.0;
        }

        return (new Matrix<double>(data), new Vector<double>(labels), nInliers);
    }

    private static Matrix<double> CreateCliqueBenchmark()
    {
        // Two well-separated dense clusters in 2D (30 points each)
        var data = new double[60, 2];
        var rng = new Random(42);
        for (int i = 0; i < 30; i++)
        {
            data[i, 0] = 1.0 + rng.NextDouble() * 0.5;
            data[i, 1] = 1.0 + rng.NextDouble() * 0.5;
        }
        for (int i = 30; i < 60; i++)
        {
            data[i, 0] = 8.0 + rng.NextDouble() * 0.5;
            data[i, 1] = 8.0 + rng.NextDouble() * 0.5;
        }
        return new Matrix<double>(data);
    }

    private static void AssertOutliersScoreHigher(Vector<double> scores, int nInliers, string name)
    {
        double maxInlier = double.NegativeInfinity;
        double sumInlier = 0;
        for (int i = 0; i < nInliers; i++)
        {
            Assert.False(double.IsNaN(scores[i]) || double.IsInfinity(scores[i]), $"{name}: non-finite inlier score at {i}");
            maxInlier = Math.Max(maxInlier, scores[i]);
            sumInlier += scores[i];
        }
        double meanInlier = sumInlier / nInliers;

        double minOutlier = double.PositiveInfinity;
        double sumOutlier = 0;
        int nOutliers = scores.Length - nInliers;
        for (int i = nInliers; i < scores.Length; i++)
        {
            Assert.False(double.IsNaN(scores[i]) || double.IsInfinity(scores[i]), $"{name}: non-finite outlier score at {i}");
            minOutlier = Math.Min(minOutlier, scores[i]);
            sumOutlier += scores[i];
        }
        double meanOutlier = sumOutlier / nOutliers;

        Assert.True(meanOutlier > meanInlier,
            $"{name}: expected mean outlier score ({meanOutlier:F4}) > mean inlier score ({meanInlier:F4})");
    }

    private static void AssertSaveLoadCloneMatch(
        IAnomalyDetector<double> detector,
        Func<IAnomalyDetector<double>> createFresh,
        Matrix<double> X,
        string name,
        double tolerance = 1e-6)
    {
        var origScores = detector.ScoreAnomalies(X);

        // Clone
        var fullModel = (IFullModel<double, Matrix<double>, Vector<double>>)detector;
        var cloned = (IAnomalyDetector<double>)fullModel.Clone();
        var cloneScores = cloned.ScoreAnomalies(X);
        Assert.Equal(origScores.Length, cloneScores.Length);
        for (int i = 0; i < origScores.Length; i++)
        {
            Assert.True(Math.Abs(origScores[i] - cloneScores[i]) <= tolerance,
                $"{name} Clone mismatch at {i}: orig={origScores[i]}, clone={cloneScores[i]}");
        }

        // Serialize / Deserialize
        byte[] bytes = fullModel.Serialize();
        Assert.NotEmpty(bytes);
        var restored = createFresh();
        ((IFullModel<double, Matrix<double>, Vector<double>>)restored).Deserialize(bytes);
        var restoredScores = restored.ScoreAnomalies(X);
        Assert.Equal(origScores.Length, restoredScores.Length);
        for (int i = 0; i < origScores.Length; i++)
        {
            Assert.True(Math.Abs(origScores[i] - restoredScores[i]) <= tolerance,
                $"{name} Deserialize mismatch at {i}: orig={origScores[i]}, restored={restoredScores[i]}");
        }
    }

    private static void AssertBadInputsThrow(IAnomalyDetector<double> fitted, Matrix<double> X, string name)
    {
        Assert.ThrowsAny<ArgumentException>(() => fitted.Fit(new Matrix<double>(0, X.Columns)));
        Assert.ThrowsAny<ArgumentException>(() => fitted.ScoreAnomalies(new Matrix<double>(3, X.Columns + 1)));

        var nanMatrix = new Matrix<double>(X.Rows, X.Columns);
        for (int i = 0; i < X.Rows; i++)
            for (int j = 0; j < X.Columns; j++)
                nanMatrix[i, j] = X[i, j];
        nanMatrix[0, 0] = double.NaN;
        Assert.ThrowsAny<ArgumentException>(() => fitted.ScoreAnomalies(nanMatrix));
    }

    [Fact]
    public async Task HBOSDetector_FullVerification()
    {
        var (X, Y, nInliers) = CreateOutlierBenchmark();
        var detector = new HBOSDetector<double>();
        detector.Fit(X);
        var scores = detector.ScoreAnomalies(X);
        AssertOutliersScoreHigher(scores, nInliers, "HBOS");
        AssertSaveLoadCloneMatch(detector, () => new HBOSDetector<double>(), X, "HBOS");
        AssertBadInputsThrow(detector, X, "HBOS");

        // Options effect: nBins=5 vs nBins=10, alpha=0.5 vs 0.1
        var d2 = new HBOSDetector<double>(nBins: 5, alpha: 0.5, tolerance: 0.2);
        d2.Fit(X);
        var s2 = d2.ScoreAnomalies(X);
        Assert.True(Enumerable.Range(0, X.Rows).Any(i => Math.Abs(scores[i] - s2[i]) > 1e-6), "HBOS options had no effect");

        // AiModelBuilder
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new HBOSDetector<double>())
            .Build(X, Y);
        Assert.NotNull(result);

        // Cancellation
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
            new AiModelBuilder<double, Matrix<double>, Vector<double>>()
                .ConfigureModel(new HBOSDetector<double>())
                .BuildAsync(X, Y, cts.Token));
    }

    [Fact]
    public async Task SOSDetector_FullVerification()
    {
        var (X, Y, nInliers) = CreateOutlierBenchmark(nInliers: 30, nOutliers: 3, d: 3);
        var detector = new SOSDetector<double>();
        detector.Fit(X);
        var scores = detector.ScoreAnomalies(X);
        AssertOutliersScoreHigher(scores, nInliers, "SOS");
        AssertSaveLoadCloneMatch(detector, () => new SOSDetector<double>(), X, "SOS");
        AssertBadInputsThrow(detector, X, "SOS");

        // Options effect: perplexity=10, squaredDistances=false
        var d2 = new SOSDetector<double>(perplexity: 10.0, squaredDistances: false);
        d2.Fit(X);
        var s2 = d2.ScoreAnomalies(X);
        Assert.True(Enumerable.Range(0, X.Rows).Any(i => Math.Abs(scores[i] - s2[i]) > 1e-6), "SOS options had no effect");

        // AiModelBuilder
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new SOSDetector<double>())
            .Build(X, Y);
        Assert.NotNull(result);

        // Cancellation
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
            new AiModelBuilder<double, Matrix<double>, Vector<double>>()
                .ConfigureModel(new SOSDetector<double>())
                .BuildAsync(X, Y, cts.Token));
    }

    [Fact]
    public async Task LOCIDetector_FullVerification()
    {
        var (X, Y, nInliers) = CreateOutlierBenchmark(nInliers: 30, nOutliers: 3, d: 3);
        var detector = new LOCIDetector<double>();
        detector.Fit(X);
        var scores = detector.ScoreAnomalies(X);
        AssertOutliersScoreHigher(scores, nInliers, "LOCI");
        AssertSaveLoadCloneMatch(detector, () => new LOCIDetector<double>(), X, "LOCI");
        AssertBadInputsThrow(detector, X, "LOCI");

        // Options effect: alpha=0.25, minNeighbors=10, allRadii=false
        var d2 = new LOCIDetector<double>(alpha: 0.25, minNeighbors: 10, allRadii: false);
        d2.Fit(X);
        var s2 = d2.ScoreAnomalies(X);
        Assert.True(Enumerable.Range(0, X.Rows).Any(i => Math.Abs(scores[i] - s2[i]) > 1e-6), "LOCI options had no effect");

        // AiModelBuilder
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new LOCIDetector<double>())
            .Build(X, Y);
        Assert.NotNull(result);

        // Cancellation
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
            new AiModelBuilder<double, Matrix<double>, Vector<double>>()
                .ConfigureModel(new LOCIDetector<double>())
                .BuildAsync(X, Y, cts.Token));
    }

    [Fact]
    public async Task XGBODDetector_FullVerification()
    {
        var (X, Y, nInliers) = CreateOutlierBenchmark(nInliers: 40, nOutliers: 4, d: 4);
        var detector = new XGBODDetector<double>();
        detector.Fit(X);
        var scores = detector.ScoreAnomalies(X);
        AssertOutliersScoreHigher(scores, nInliers, "XGBOD");
        AssertSaveLoadCloneMatch(detector, () => new XGBODDetector<double>(), X, "XGBOD");
        AssertBadInputsThrow(detector, X, "XGBOD");

        // Options effect: nEstimators=3, boostingRounds=10
        var d2 = new XGBODDetector<double>(nEstimators: 3, boostingRounds: 10);
        d2.Fit(X);
        var s2 = d2.ScoreAnomalies(X);
        Assert.True(Enumerable.Range(0, X.Rows).Any(i => Math.Abs(scores[i] - s2[i]) > 1e-6), "XGBOD options had no effect");

        // AiModelBuilder
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new XGBODDetector<double>())
            .Build(X, Y);
        Assert.NotNull(result);

        // Cancellation
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
            new AiModelBuilder<double, Matrix<double>, Vector<double>>()
                .ConfigureModel(new XGBODDetector<double>())
                .BuildAsync(X, Y, cts.Token));
    }

    [Fact]
    public async Task AnoGANDetector_FullVerification()
    {
        var (X, Y, nInliers) = CreateOutlierBenchmark(nInliers: 30, nOutliers: 3, d: 4);
        var detector = new AnoGANDetector<double>(latentDim: 8, hiddenDim: 16, epochs: 15, inferenceSteps: 15);
        detector.Fit(X);
        var scores = detector.ScoreAnomalies(X);
        AssertOutliersScoreHigher(scores, nInliers, "AnoGAN");
        AssertSaveLoadCloneMatch(detector, () => new AnoGANDetector<double>(latentDim: 8, hiddenDim: 16, epochs: 15, inferenceSteps: 15), X, "AnoGAN");
        AssertBadInputsThrow(detector, X, "AnoGAN");

        // Options effect: discriminationWeight=0.8
        var d2 = new AnoGANDetector<double>(latentDim: 8, hiddenDim: 16, epochs: 15, inferenceSteps: 15, discriminationWeight: 0.8);
        d2.Fit(X);
        var s2 = d2.ScoreAnomalies(X);
        Assert.True(Enumerable.Range(0, X.Rows).Any(i => Math.Abs(scores[i] - s2[i]) > 1e-6), "AnoGAN options had no effect");

        // AiModelBuilder (default settings on tiny dataset)
        var (smallX, smallY, _) = CreateOutlierBenchmark(nInliers: 10, nOutliers: 2, d: 3);
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new AnoGANDetector<double>(latentDim: 8, hiddenDim: 16, epochs: 5, inferenceSteps: 5))
            .Build(smallX, smallY);
        Assert.NotNull(result);

        // Cancellation
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
            new AiModelBuilder<double, Matrix<double>, Vector<double>>()
                .ConfigureModel(new AnoGANDetector<double>(latentDim: 8, hiddenDim: 16, epochs: 5, inferenceSteps: 5))
                .BuildAsync(smallX, smallY, cts.Token));
    }

    [Fact]
    public async Task DevNetDetector_FullVerification()
    {
        var (X, Y, nInliers) = CreateOutlierBenchmark(nInliers: 40, nOutliers: 4, d: 4);
        var detector = new DevNetDetector<double>(hiddenDim: 32, epochs: 30);
        detector.Fit(X, Y);
        var scores = detector.ScoreAnomalies(X);
        AssertOutliersScoreHigher(scores, nInliers, "DevNet");
        AssertSaveLoadCloneMatch(detector, () => new DevNetDetector<double>(hiddenDim: 32, epochs: 30), X, "DevNet");
        AssertBadInputsThrow(detector, X, "DevNet");

        // Options effect: marginScale=2.0 vs 5.0
        var d2 = new DevNetDetector<double>(hiddenDim: 32, epochs: 30, marginScale: 2.0);
        d2.Fit(X, Y);
        var s2 = d2.ScoreAnomalies(X);
        Assert.True(Enumerable.Range(0, X.Rows).Any(i => Math.Abs(scores[i] - s2[i]) > 1e-6), "DevNet options had no effect");

        // AiModelBuilder (default settings)
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new DevNetDetector<double>())
            .Build(X, Y);
        Assert.NotNull(result);

        // Cancellation
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
            new AiModelBuilder<double, Matrix<double>, Vector<double>>()
                .ConfigureModel(new DevNetDetector<double>())
                .BuildAsync(X, Y, cts.Token));
    }

    [Fact]
    public async Task CLIQUE_FullVerification()
    {
        var X = CreateCliqueBenchmark();
        var clique = new CLIQUE<double>(new CLIQUEOptions<double>());
        clique.Train(X, new Vector<double>(X.Rows));
        var labels = clique.Predict(X);

        // Cluster accuracy: first 30 points should be in one cluster, next 30 in another
        double c0 = labels[0];
        double c1 = labels[30];
        Assert.True(c0 >= 0, $"CLIQUE: cluster 0 labeled as noise ({c0})");
        Assert.True(c1 >= 0, $"CLIQUE: cluster 1 labeled as noise ({c1})");
        Assert.NotEqual(c0, c1);
        for (int i = 0; i < 30; i++) Assert.Equal(c0, labels[i]);
        for (int i = 30; i < 60; i++) Assert.Equal(c1, labels[i]);

        // Clone
        var cloned = (CLIQUE<double>)clique.Clone();
        var cloneLabels = cloned.Predict(X);
        for (int i = 0; i < X.Rows; i++) Assert.Equal(labels[i], cloneLabels[i]);

        // Serialize / Deserialize
        byte[] bytes = clique.Serialize();
        Assert.NotEmpty(bytes);
        var restored = new CLIQUE<double>(new CLIQUEOptions<double>());
        restored.Deserialize(bytes);
        var restoredLabels = restored.Predict(X);
        for (int i = 0; i < X.Rows; i++) Assert.Equal(labels[i], restoredLabels[i]);

        // Options effect: DensityThreshold=0.9 should yield all noise (-1)
        var strict = new CLIQUE<double>(new CLIQUEOptions<double> { DensityThreshold = 0.9 });
        strict.Train(X, new Vector<double>(X.Rows));
        var strictLabels = strict.Predict(X);
        Assert.All(Enumerable.Range(0, X.Rows), i => Assert.Equal(-1.0, strictLabels[i]));

        // Bad input
        Assert.ThrowsAny<ArgumentException>(() => clique.Predict(new Matrix<double>(3, 5)));

        // AiModelBuilder
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new CLIQUE<double>(new CLIQUEOptions<double>()))
            .Build(X, new Vector<double>(X.Rows));
        Assert.NotNull(result);

        // Cancellation
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
            new AiModelBuilder<double, Matrix<double>, Vector<double>>()
                .ConfigureModel(new CLIQUE<double>(new CLIQUEOptions<double>()))
                .BuildAsync(X, new Vector<double>(X.Rows), cts.Token));
    }
}
