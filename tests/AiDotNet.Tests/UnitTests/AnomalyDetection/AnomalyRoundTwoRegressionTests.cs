using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.AnomalyDetection.Ensemble;
using AiDotNet.AnomalyDetection.NeuralNetwork;
using AiDotNet.AnomalyDetection.Probabilistic;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>
/// Regression tests for issue #3007 (anomaly detection round 2): the contamination threshold, AutoencoderDetector
/// standardization, the DevNet deviation loss, the XGBOD AdaBoost stump weight and bias-free Deep SVDD.
/// </summary>
public class AnomalyRoundTwoRegressionTests
{
    // Inliers from three Gaussian blobs plus uniform outliers, like the issue's probe data.
    private static Matrix<double> BlobData(int inliers, int outliers, int features, int seed, int blobs = 3)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(inliers + outliers, features);
        for (int i = 0; i < inliers; i++)
        {
            int blob = i % blobs;
            for (int j = 0; j < features; j++)
            {
                double u1 = 1.0 - rng.NextDouble();
                double u2 = rng.NextDouble();
                double z = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
                x[i, j] = 3.0 * blob + 0.5 * z;
            }
        }

        for (int i = inliers; i < inliers + outliers; i++)
        {
            for (int j = 0; j < features; j++)
            {
                x[i, j] = -6.0 + 18.0 * rng.NextDouble();
            }
        }

        return x;
    }

    private static Matrix<double> Scale(Matrix<double> x, double factor)
    {
        var y = new Matrix<double>(x.Rows, x.Columns);
        for (int i = 0; i < x.Rows; i++)
        {
            for (int j = 0; j < x.Columns; j++)
            {
                y[i, j] = factor * x[i, j];
            }
        }

        return y;
    }

    private static double Auc(Vector<double> scores, int inliers)
    {
        double wins = 0;
        int outliers = scores.Length - inliers;
        for (int o = inliers; o < scores.Length; o++)
        {
            for (int i = 0; i < inliers; i++)
            {
                wins += scores[o] > scores[i] ? 1.0 : scores[o] == scores[i] ? 0.5 : 0.0;
            }
        }

        return wins / (outliers * (double)inliers);
    }

    // pyod labels_ = scores > np.percentile(scores, 100 * (1 - contamination)); issue #3007 table.
    [Theory(Timeout = 120000)]
    [InlineData(100, 0.05, 5)]
    [InlineData(220, 0.10, 22)]
    [InlineData(50, 0.20, 10)]
    public async Task Predict_FlagsAsManyRowsAsPyod(int n, double contamination, int expected)
    {
        await Task.Yield();
        var x = BlobData(n - n / 10, n / 10, 6, 7);
        var detector = new BayesianDetector<double>(contamination: contamination);
        detector.Fit(x);
        int flagged = detector.Predict(x).ToArray().Count(v => v == -1.0);
        Assert.Equal(expected, flagged);
    }

    [Fact(Timeout = 120000)]
    public async Task Autoencoder_IsUnitInvariant_AndFiniteOnLargeFeatures()
    {
        await Task.Yield();
        var x = BlobData(200, 20, 6, 11);
        var reference = new AutoencoderDetector<double>(randomSeed: 42);
        reference.Fit(x);
        var baseScores = reference.ScoreAnomalies(x);

        foreach (double factor in new[] { 10.0, 100.0 })
        {
            var scaled = Scale(x, factor);
            var detector = new AutoencoderDetector<double>(randomSeed: 42);
            detector.Fit(scaled);
            var scores = detector.ScoreAnomalies(scaled);
            for (int i = 0; i < scores.Length; i++)
            {
                Assert.False(double.IsNaN(scores[i]) || double.IsInfinity(scores[i]), $"score {i} is not finite at x{factor}");
                Assert.Equal(baseScores[i], scores[i], 1e-6 * Math.Max(1.0, Math.Abs(baseScores[i])));
            }
        }

        Assert.True(Auc(baseScores, 200) > 0.9, "Autoencoder should rank the uniform outliers above the blobs.");
    }

    [Fact(Timeout = 120000)]
    public async Task DevNet_UsesLabelsAndMarginScale()
    {
        await Task.Yield();
        var x = BlobData(200, 20, 6, 13);
        var labels = new Vector<double>(220);
        // A few labeled anomalies, as DevNet is designed for (Pang et al. 2019)
        for (int i = 200; i < 205; i++)
        {
            labels[i] = 1.0;
        }

        Vector<double> Scores(double margin)
        {
            var d = new DevNetDetector<double>(epochs: 100, learningRate: 0.005, marginScale: margin, randomSeed: 42);
            d.Fit(x, labels);
            return d.ScoreAnomalies(x);
        }

        var a1 = Scores(1.0);
        var a5 = Scores(5.0);
        double maxDiff = 0;
        for (int i = 0; i < a1.Length; i++)
        {
            maxDiff = Math.Max(maxDiff, Math.Abs(a1[i] - a5[i]));
        }

        Assert.True(maxDiff > 1e-3, $"marginScale must change the fitted scores (max diff {maxDiff}).");

        // The labeled anomalies are pushed towards a deviation of `margin` and the unlabeled rows towards 0
        double labeledMean = Enumerable.Range(200, 5).Average(i => a5[i]);
        double inlierMedian = Enumerable.Range(0, 200).Select(i => a5[i]).OrderBy(v => v).ElementAt(100);
        Assert.True(labeledMean > inlierMedian + 1.0,
            $"labeled anomalies ({labeledMean}) should be pushed well above the unlabeled inliers ({inlierMedian}).");

        // The unlabeled outliers (rows 205..219) also rank above the inliers
        var unlabeledOutliers = Enumerable.Range(205, 15).Select(i => a5[i]).ToArray();
        Assert.True(unlabeledOutliers.Average() > inlierMedian);

        Assert.Throws<ArgumentException>(() =>
            new DevNetDetector<double>().Fit(x, new Vector<double>(3)));
    }

    // AdaBoost alpha = 0.5 ln((1 - error) / error); issue #3007 table.
    [Theory(Timeout = 120000)]
    [InlineData(0.01, 2.297559925067295)]
    [InlineData(0.05, 1.4722194895832201)]
    [InlineData(0.25, 0.5493061443340549)]
    [InlineData(0.45, 0.10033534773107562)]
    public async Task XGBOD_StumpWeight_IsAdaBoostAlpha(double error, double expected)
    {
        await Task.Yield();
        Assert.Equal(expected, XGBODDetector<double>.StumpWeight(error), 12);
    }

    [Fact(Timeout = 120000)]
    public async Task DeepSVDD_IsBiasFree_AndDoesNotCollapseWithLongTraining()
    {
        await Task.Yield();
        // One normal cluster, as the method assumes. The settings were chosen from PyOD 3.6.10 alone, over 10 seeds of
        // this kind of data: its defaults give AUC 0.952 to 0.992 and a largest score of 0.3 to 4.7. With 300 epochs at
        // rate 0.01 its AUC is 0.876 to 0.995, so only the scores are checked there (largest 0.31 to 0.7).
        var x = BlobData(200, 20, 6, 17, blobs: 1);
        var detector = new DeepSVDDDetector<double>();
        detector.Fit(x);

        // Bias-free layers: 6*64 + 64*32 trainable weights and nothing else (the fitted threshold and the center are
        // learned state, not trainable slots)
        long trainableCount = detector.ParameterLayout.Slots
            .Where(slot => slot.Role == AiDotNet.Models.Parameters.ParameterSlotRole.Trainable)
            .Sum(slot => slot.ParameterCount.GetValueOrDefault());
        Assert.Equal(6L * 64 + 64 * 32, trainableCount);

        var scores = detector.ScoreAnomalies(x);
        Assert.True(Auc(scores, 200) > 0.9, $"AUC {Auc(scores, 200)}");

        var longTrained = new DeepSVDDDetector<double>(epochs: 300, learningRate: 0.01);
        longTrained.Fit(x);
        foreach (double maxScore in new[] { scores.ToArray().Max(), longTrained.ScoreAnomalies(x).ToArray().Max() })
        {
            Assert.True(maxScore > 0.05, $"scores collapsed toward the center (max {maxScore}).");
        }
    }

    [Fact(Timeout = 60000)]
    public async Task DeepSVDD_Center_IsTheMeanOutput_LiftedAwayFromZero()
    {
        await Task.Yield();
        // init_center_c of the authors and PyOD: c = mean output; |c_i| < 0.1 becomes -0.1 or 0.1, and 0 stays.
        var outputs = new Tensor<double>(new[] { 2, 5 }, new Vector<double>(new[]
        {
            0.10, -0.02, 0.0, 0.4, -0.2,
            0.00, -0.06, 0.0, 0.6, -0.4,
        }));
        var center = DeepSVDDDetector<double>.FindCenter(outputs);
        double[] expected = { 0.1, -0.1, 0.0, 0.5, -0.3 };
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i], center[i], 12);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task Threshold_KeepsTheConfiguredContamination()
    {
        await Task.Yield();
        // numpy: scores |x - 4.6| / std of [0..8, 10]; percentile 99 = (4.6 + 0.91 * 0.8) / std = 5.328 / std, so
        // 9.5 (score 4.9 / std) is an inlier. Flooring the contamination at 1/n moved it to 4.68 / std.
        var data = new Matrix<double>(10, 1);
        double[] values = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 10 };
        for (int i = 0; i < 10; i++) data[i, 0] = values[i];
        var detector = new AiDotNet.AnomalyDetection.Statistical.ZScoreDetector<double>(contamination: 0.01);
        detector.Fit(data);
        var query = new Matrix<double>(1, 1);
        query[0, 0] = 9.5;
        Assert.Equal(1.0, detector.Predict(query)[0]);
    }

    [Fact(Timeout = 60000)]
    public async Task DevNet_RejectsNonFiniteMargins_AndNearBinaryLabels()
    {
        await Task.Yield();
        Assert.Throws<ArgumentOutOfRangeException>(() => new DevNetDetector<double>(marginScale: double.NaN));
        Assert.Throws<ArgumentOutOfRangeException>(() => new DevNetDetector<double>(marginScale: double.PositiveInfinity));

        var x = BlobData(20, 0, 3, 5);
        var labels = new Vector<double>(20);
        labels[0] = 1.00000001;
        Assert.Throws<ArgumentException>(() => new DevNetDetector<double>(epochs: 1).Fit(x, labels));
        labels[0] = 1e-50;
        Assert.Throws<ArgumentException>(() => new DevNetDetector<double>(epochs: 1).Fit(x, labels));
    }
}
