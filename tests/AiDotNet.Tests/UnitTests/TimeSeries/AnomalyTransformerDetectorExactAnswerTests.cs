using AiDotNet.AnomalyDetection.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.TimeSeries;

/// <summary>
/// The Anomaly Transformer detector's closed-form score: a series shorter than one window is covered by no window,
/// and each point scores norm (1 + norm), norm = |x - mean| / sd with the training mean and population standard
/// deviation. Tolerance 1e-12: a handful of operations on values of order 10.
/// </summary>
public class AnomalyTransformerDetectorExactAnswerTests
{
    private static Matrix<double> Column(double[] values)
    {
        var m = new Matrix<double>(values.Length, 1);
        for (int i = 0; i < values.Length; i++) m[i, 0] = values[i];
        return m;
    }

    [Fact]
    public void PointsNoWindowCovers_ScoreNormTimesOnePlusNorm()
    {
        double[] training = Enumerable.Range(0, 12).Select(i => Math.Sin(i) * 3 + i * 0.5).ToArray();
        var detector = new AnomalyTransformerDetector<double>(modelDim: 4, numHeads: 2, seqLength: 8, epochs: 1);
        detector.Fit(Column(training));
        double mean = training.Average();
        double sd = Math.Sqrt(training.Sum(v => (v - mean) * (v - mean)) / training.Length);

        double[] x = { 0.0, 9.5, -4.0 };
        double[] scores = detector.ScoreAnomalies(Column(x)).ToArray();
        for (int i = 0; i < x.Length; i++)
        {
            double norm = Math.Abs(x[i] - mean) / sd;
            double expected = norm * (1 + norm);
            Assert.True(Math.Abs(scores[i] - expected) <= 1e-12, $"score[{i}] = {scores[i]:R}, expected {expected:R}");
        }
    }
}
