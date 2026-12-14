using AiDotNet.AnomalyDetection.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.TimeSeries;

/// <summary>
/// Exact scores of the N-BEATS detector where the network's output is known in closed form. A constant training
/// series c standardises to zeros (its zero standard deviation is replaced by 1): every lookback window is zero, every
/// target is zero, the biases start at zero and their gradients are zero, so each block's ReLU layers output zero and
/// so does its forecast, whatever the random weights. A series scored later is standardised as (x - c) / 1; a point
/// after a zero window scores (x - c)^2, and the first <c>lookback</c> points score the sentinel 0.
/// </summary>
public class NBEATSDetectorExactAnswerTests
{
    private static Matrix<double> Column(double[] values)
    {
        var m = new Matrix<double>(values.Length, 1);
        for (int i = 0; i < values.Length; i++) m[i, 0] = values[i];
        return m;
    }

    [Fact]
    public void ConstantTraining_ScoresASpikeByItsSquaredSize()
    {
        const double c = 5.0, spike = 3.0;
        var detector = new NBEATSDetector<double>(numStacks: 1, numBlocks: 2, hiddenDim: 8, lookback: 4, epochs: 3);
        detector.Fit(Column(Enumerable.Repeat(c, 16).ToArray()));

        var x = Enumerable.Repeat(c, 12).ToArray();
        x[11] = c + spike;
        double[] scores = detector.ScoreAnomalies(Column(x)).ToArray();
        for (int i = 0; i < 11; i++) Assert.Equal(0.0, scores[i]);
        Assert.True(Math.Abs(scores[11] - spike * spike) <= 1e-12, $"spike score {scores[11]:R}, expected {spike * spike}");
    }

    [Fact]
    public void SeriesNoLongerThanTheLookback_ScoresZero()
    {
        var detector = new NBEATSDetector<double>(numStacks: 1, numBlocks: 1, hiddenDim: 8, lookback: 4, epochs: 2);
        detector.Fit(Column(new double[] { 1, 3, 2, 5, 4, 6, 5, 8, 7, 9 }));
        double[] scores = detector.ScoreAnomalies(Column(new double[] { 2, 40, -7, 3 })).ToArray();
        Assert.Equal(4, scores.Length);
        Assert.All(scores, s => Assert.Equal(0.0, s));
    }
}
