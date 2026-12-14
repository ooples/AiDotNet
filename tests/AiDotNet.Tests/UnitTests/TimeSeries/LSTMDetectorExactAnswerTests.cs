using AiDotNet.AnomalyDetection.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.TimeSeries;

/// <summary>
/// Closed-form scores of the LSTM detector: a point with no full window of history before it is scored by its squared
/// standardised distance from the training mean, ((x - mean) / sd)^2, with the training series' mean and population
/// standard deviation. Tolerance 1e-12: a handful of operations on values of order 10.
/// </summary>
public class LSTMDetectorExactAnswerTests
{
    private static readonly double[] Training = { 3, 5, 4, 6, 8, 7, 9, 11, 10, 12, 14, 13 };

    private static (LSTMDetector<double> Detector, double Mean, double Sd) Fit()
    {
        var detector = new LSTMDetector<double>(hiddenDim: 2, seqLength: 10, epochs: 1);
        detector.Fit(Column(Training));
        double mean = Training.Average();
        double sd = Math.Sqrt(Training.Sum(v => (v - mean) * (v - mean)) / Training.Length);
        return (detector, mean, sd);
    }

    private static Matrix<double> Column(double[] values)
    {
        var m = new Matrix<double>(values.Length, 1);
        for (int i = 0; i < values.Length; i++) m[i, 0] = values[i];
        return m;
    }

    [Fact]
    public void SeriesShorterThanAWindow_IsScoredByItsSquaredStandardisedDistance()
    {
        var (detector, mean, sd) = Fit();
        double[] x = { 8.5, -1.0, 20.0 };
        double[] scores = detector.ScoreAnomalies(Column(x)).ToArray();
        for (int i = 0; i < x.Length; i++)
        {
            double expected = Math.Pow((x[i] - mean) / sd, 2);
            Assert.True(Math.Abs(scores[i] - expected) <= 1e-12, $"score[{i}] = {scores[i]:R}, expected {expected:R}");
        }
    }

    [Fact]
    public void TrainingWarmUp_IsScoredByItsSquaredStandardisedDistance()
    {
        var (detector, mean, sd) = Fit();
        double[] scores = detector.ScoreAnomalies(Column(Training)).ToArray();
        for (int i = 0; i < 10; i++)
        {
            double expected = Math.Pow((Training[i] - mean) / sd, 2);
            Assert.True(Math.Abs(scores[i] - expected) <= 1e-12, $"score[{i}] = {scores[i]:R}, expected {expected:R}");
        }
    }
}
