using AiDotNet.AnomalyDetection.Probabilistic;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>
/// Goldstein and Dengel 2012, equation 1: the score of a row is the sum over its features of log(1 / histogram height), here
/// with PyOD's base 2, unit-area heights and added alpha. The heights below are counted by hand.
/// </summary>
public class HBOSDetectorPaperTests
{
    // Four bins of width 1 holding 6, 2, 1 and 1 of the 10 values
    private static readonly double[] First = { 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 1.2, 1.8, 2.5, 4.0 };
    private static readonly double[] FirstHeights = { 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.2, 0.2, 0.1, 0.1 };
    // Four bins of width 2.5 holding 8, 0, 0 and 2
    private static readonly double[] Second = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0, 10.0 };
    private static readonly double[] SecondHeights = { 0.32, 0.32, 0.32, 0.32, 0.32, 0.32, 0.32, 0.32, 0.08, 0.08 };

    [Theory(Timeout = 60000)]
    [InlineData(1.9999999999999998, 2.0000000000000004)]
    [InlineData(-double.MaxValue, double.MaxValue)]
    public async Task Fit_RejectsCollapsedOrNonFiniteBinWidths(double low, double high)
    {
        await Task.Yield();
        var detector = new HBOSDetector<double>(nBins: 3);
        var rows = new Matrix<double>(new[,] { { low }, { high } });
        Assert.Contains("Rescale", Assert.Throws<ArgumentException>(() => detector.Fit(rows)).Message);
    }

    [Theory(Timeout = 60000)]
    [InlineData(0.1)]
    [InlineData(1e-9)]
    public async Task Score_IsTheSumOfLogInverseHeights(double alpha)
    {
        await Task.Yield();
        var x = new Matrix<double>(10, 2);
        for (int i = 0; i < 10; i++)
        {
            x[i, 0] = First[i];
            x[i, 1] = Second[i];
        }

        var detector = new HBOSDetector<double>(nBins: 4, alpha: alpha);
        detector.Fit(x);
        var scores = detector.ScoreAnomalies(x);
        for (int i = 0; i < 10; i++)
        {
            double expected = Math.Log(1.0 / (FirstHeights[i] + alpha), 2.0) + Math.Log(1.0 / (SecondHeights[i] + alpha), 2.0);
            Assert.Equal(expected, scores[i], 1e-9);
        }
    }

    /// <summary>Features count independently: the score of two features is the sum of the scores of each alone.</summary>
    [Fact(Timeout = 60000)]
    public async Task Score_AddsUpOverFeatures()
    {
        await Task.Yield();
        var both = new Matrix<double>(10, 2);
        var one = new Matrix<double>(10, 1);
        var other = new Matrix<double>(10, 1);
        for (int i = 0; i < 10; i++)
        {
            both[i, 0] = one[i, 0] = First[i];
            both[i, 1] = other[i, 0] = Second[i];
        }

        double[] Scores(Matrix<double> x)
        {
            var detector = new HBOSDetector<double>();
            detector.Fit(x);
            return detector.ScoreAnomalies(x).ToArray();
        }

        double[] together = Scores(both);
        double[] first = Scores(one);
        double[] second = Scores(other);
        for (int i = 0; i < 10; i++) Assert.Equal(first[i] + second[i], together[i], 1e-12);
    }
}
