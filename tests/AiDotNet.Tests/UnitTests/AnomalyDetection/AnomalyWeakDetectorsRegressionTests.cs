using AiDotNet.AnomalyDetection.NeuralNetwork;
using AiDotNet.AnomalyDetection.TreeBased;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>
/// Regression tests verifying tabular outlier separation and threshold calibration for
/// DAGMMDetector, AutoencoderDetector, GANomalyDetector, and SCiForest.
/// </summary>
public class AnomalyWeakDetectorsRegressionTests
{
    private static (Matrix<double> Train, Matrix<double> Test, int[] TestLabels) MakeCorrelatedOutlierSplit(
        int nNormal, int nOutliers, int features, int seed)
    {
        var rng = new Random(seed);
        double NextNormal()
        {
            double u1 = 1.0 - rng.NextDouble();
            double u2 = 1.0 - rng.NextDouble();
            return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Sin(2.0 * Math.PI * u2);
        }

        int total = nNormal + nOutliers;
        var rows = new double[total][];
        var labels = new int[total];
        for (int i = 0; i < total; i++)
        {
            bool isOutlier = i >= nNormal;
            labels[i] = isOutlier ? 1 : 0;
            double z0 = NextNormal();
            double z1 = NextNormal();
            double z2 = NextNormal();
            var row = new double[features];
            for (int j = 0; j < features; j++)
            {
                double baseVal = (j % 3 == 0 ? z0 : j % 3 == 1 ? z1 : z2) + 0.2 * NextNormal();
                row[j] = isOutlier ? baseVal + 2.5 + 0.5 * NextNormal() : baseVal;
            }

            rows[i] = row;
        }

        var order = Enumerable.Range(0, total).OrderBy(_ => rng.NextDouble()).ToArray();
        int nTrain = (int)(total * 0.8);
        int nTest = total - nTrain;
        var train = new Matrix<double>(nTrain, features);
        var test = new Matrix<double>(nTest, features);
        var testLabels = new int[nTest];
        for (int i = 0; i < nTrain; i++)
        {
            for (int j = 0; j < features; j++)
            {
                train[i, j] = rows[order[i]][j];
            }
        }

        for (int i = 0; i < nTest; i++)
        {
            int idx = order[nTrain + i];
            testLabels[i] = labels[idx];
            for (int j = 0; j < features; j++)
            {
                test[i, j] = rows[idx][j];
            }
        }

        return (train, test, testLabels);
    }

    private static (double Auc, double BalancedAccuracy) Evaluate(
        AiDotNet.AnomalyDetection.AnomalyDetectorBase<double> detector,
        Matrix<double> train, Matrix<double> test, int[] labels)
    {
        detector.Fit(train);
        var scores = detector.ScoreAnomalies(test).ToArray();
        var preds = detector.Predict(test).ToArray();
        var anomalies = scores.Where((_, i) => labels[i] == 1).ToArray();
        var normals = scores.Where((_, i) => labels[i] == 0).ToArray();
        double auc = anomalies.Average(a => normals.Average(b => a > b ? 1.0 : a == b ? 0.5 : 0.0));
        double tpr = preds.Where((_, i) => labels[i] == 1).Average(p => p < 0 ? 1.0 : 0.0);
        double tnr = preds.Where((_, i) => labels[i] == 0).Average(p => p >= 0 ? 1.0 : 0.0);
        return (auc, 0.5 * (tpr + tnr));
    }

    [Fact]
    public void DAGMMDetector_ShortScheduleHonorsDifferentCustomLearningRates()
    {
        var (train, test, _) = MakeCorrelatedOutlierSplit(72, 8, 6, seed: 17);
        var slow = new DAGMMDetector<double>(epochs: 2, learningRate: 0.0002, randomSeed: 42);
        var fast = new DAGMMDetector<double>(epochs: 2, learningRate: 0.0008, randomSeed: 42);
        slow.Fit(train);
        fast.Fit(train);

        // Both rates used to be promoted to 0.005, producing identical fits.
        Assert.NotEqual(slow.ScoreAnomalies(test).ToArray(), fast.ScoreAnomalies(test).ToArray());
    }

    [Fact]
    public void AutoencoderDetector_PartialBatchStillTakesASecondStep()
    {
        var (train, test, _) = MakeCorrelatedOutlierSplit(71, 8, 6, seed: 23);
        Assert.Equal(63, train.Rows);
        var split = new AutoencoderDetector<double>(epochs: 1, batchSize: 32, randomSeed: 42);
        var full = new AutoencoderDetector<double>(epochs: 1, batchSize: 63, randomSeed: 42);
        split.Fit(train);
        full.Fit(train);

        Assert.NotEqual(split.ScoreAnomalies(test).ToArray(), full.ScoreAnomalies(test).ToArray());

        // Three rows split into one then two after shuffling. Swap one feature for
        // every pair, preserving its mean and variance exactly. One swap therefore
        // changes only the second update, regardless of which row was shuffled first.
        double[] Scores(int left, int right)
        {
            var rows = new Matrix<double>(3, 6);
            for (int row = 0; row < 3; row++)
                for (int column = 0; column < 6; column++)
                    rows[row, column] = (row + column) % 3 - 1;
            (rows[left, 0], rows[right, 0]) = (rows[right, 0], rows[left, 0]);
            var detector = new AutoencoderDetector<double>(epochs: 1, batchSize: 2, randomSeed: 42);
            detector.Fit(rows);
            return detector.ScoreAnomalies(test).ToArray();
        }

        var baseline = Scores(0, 0);
        Assert.NotEqual(baseline, Scores(0, 1));
        Assert.NotEqual(baseline, Scores(0, 2));
        Assert.NotEqual(baseline, Scores(1, 2));
    }

    [Fact(Timeout = 120000)]
    public async Task DAGMMDetector_ShortEpochSchedule_ConvergesAndSeparatesOutliers()
    {
        await Task.Yield();
        var (train, test, labels) = MakeCorrelatedOutlierSplit(200, 22, 12, seed: 17);
        var detector = new DAGMMDetector<double>(epochs: 100, randomSeed: 42);
        var (auc, balAcc) = Evaluate(detector, train, test, labels);
        Assert.True(auc >= 0.85, $"Expected DAGMM(epochs: 100) AUC >= 0.85, got {auc:F3}.");
        Assert.True(balAcc >= 0.70, $"Expected DAGMM(epochs: 100) balanced accuracy >= 0.70, got {balAcc:F3}.");
    }

    [Fact(Timeout = 120000)]
    public async Task AutoencoderDetector_CorrelatedHighDimData_GeneralizesWithoutOverfitting()
    {
        await Task.Yield();
        var (train, test, labels) = MakeCorrelatedOutlierSplit(180, 20, 30, seed: 23);
        var detector = new AutoencoderDetector<double>(randomSeed: 42);
        var (auc, balAcc) = Evaluate(detector, train, test, labels);
        Assert.True(auc >= 0.90, $"Expected AutoencoderDetector AUC >= 0.90, got {auc:F3}.");
        Assert.True(balAcc >= 0.80, $"Expected AutoencoderDetector balanced accuracy >= 0.80, got {balAcc:F3}.");
    }

    [Fact(Timeout = 120000)]
    public async Task GANomalyDetector_WhenLatentDimExceedsInputDim_SeparatesOutliersAndRestores()
    {
        await Task.Yield();
        var (train, test, labels) = MakeCorrelatedOutlierSplit(180, 20, 12, seed: 31);
        var detector = new GANomalyDetector<double>(randomSeed: 42);
        var (auc, balAcc) = Evaluate(detector, train, test, labels);
        Assert.True(auc >= 0.90, $"Expected GANomalyDetector AUC >= 0.90, got {auc:F3}.");
        Assert.True(balAcc >= 0.80, $"Expected GANomalyDetector balanced accuracy >= 0.80, got {balAcc:F3}.");

        byte[] bytes = detector.Serialize();
        var restored = new GANomalyDetector<double>();
        restored.Deserialize(bytes);
        var origScores = detector.ScoreAnomalies(test).ToArray();
        var restoredScores = restored.ScoreAnomalies(test).ToArray();
        Assert.Equal(origScores.Length, restoredScores.Length);
        for (int i = 0; i < origScores.Length; i++)
        {
            Assert.Equal(origScores[i], restoredScores[i], 1e-9);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task SCiForest_SkewedHighDimData_CalibratesThresholdAndSeparatesOutliers()
    {
        await Task.Yield();
        var (train, test, labels) = MakeCorrelatedOutlierSplit(180, 20, 24, seed: 41);
        var detector = new SCiForest<double>(randomSeed: 42);
        var (auc, balAcc) = Evaluate(detector, train, test, labels);
        Assert.True(auc >= 0.90, $"Expected SCiForest AUC >= 0.90, got {auc:F3}.");
        Assert.True(balAcc >= 0.80, $"Expected SCiForest balanced accuracy >= 0.80, got {balAcc:F3}.");
    }
}
