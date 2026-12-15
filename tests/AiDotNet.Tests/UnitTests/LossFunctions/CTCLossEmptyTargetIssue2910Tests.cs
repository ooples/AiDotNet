using AiDotNet.LossFunctions;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.LossFunctions;

/// <summary>
/// Issue #2910: an empty CTC target is valid (its only alignment is all blanks, loss = -sum_t log p(blank), as
/// torch.nn.functional.ctc_loss scores it), and a target too long for its input scores +infinity whether it is too
/// long outright or only once the blanks between repeated labels are counted.
/// </summary>
public class CTCLossEmptyTargetIssue2910Tests
{
    private const int Frames = 6;
    private const int Classes = 5;

    /// <summary>Log-softmax rows of fixed pseudo-random logits, [1, Frames, Classes].</summary>
    private static (Tensor<double> LogProbs, double[,] Values) LogSoftmax()
    {
        var random = new Random(3);
        var values = new double[Frames, Classes];
        var flat = new double[Frames * Classes];
        for (int t = 0; t < Frames; t++)
        {
            var logits = Enumerable.Range(0, Classes).Select(_ => random.NextDouble() * 2 - 1).ToArray();
            double max = logits.Max();
            double logSum = max + Math.Log(logits.Sum(l => Math.Exp(l - max)));
            for (int c = 0; c < Classes; c++)
            {
                values[t, c] = logits[c] - logSum;
                flat[t * Classes + c] = values[t, c];
            }
        }

        return (new Tensor<double>(flat, new[] { 1, Frames, Classes }), values);
    }

    [Fact]
    public void EmptyTarget_ScoresTheAllBlankPath()
    {
        var (logProbs, values) = LogSoftmax();
        var loss = new CTCLoss<double>(numClasses: Classes, blankIndex: 0);

        double value = loss.CalculateLoss(logProbs, new[] { Array.Empty<int>() }, new[] { Frames }, new[] { 0 });

        double expected = 0;
        for (int t = 0; t < Frames; t++) expected -= values[t, 0];
        Assert.Equal(expected, value, 10);

        // d loss / d log p(blank, t) = -1 on every frame, 0 elsewhere.
        var gradient = loss.CalculateGradient(logProbs, new[] { Array.Empty<int>() }, new[] { Frames }, new[] { 0 }).ToArray();
        for (int t = 0; t < Frames; t++)
            for (int c = 0; c < Classes; c++)
                Assert.Equal(c == 0 ? -1.0 : 0.0, gradient[t * Classes + c], 10);
    }

    [Fact]
    public void InfeasibleTargets_BothScoreInfinity()
    {
        var (logProbs, _) = LogSoftmax();
        var loss = new CTCLoss<double>(numClasses: Classes, blankIndex: 0);

        // Four repeats of one label need 7 frames (blanks between repeats); seven labels need 7 frames.
        double repeats = loss.CalculateLoss(logProbs, new[] { new[] { 2, 2, 2, 2 } }, new[] { Frames }, new[] { 4 });
        double tooLong = loss.CalculateLoss(logProbs, new[] { new[] { 1, 2, 3, 4, 1, 2, 3 } }, new[] { Frames }, new[] { 7 });

        Assert.True(double.IsPositiveInfinity(repeats), $"repeats: {repeats}");
        Assert.True(double.IsPositiveInfinity(tooLong), $"too long: {tooLong}");
    }

    [Fact]
    public void NegativeTargetLength_StillThrows()
    {
        var (logProbs, _) = LogSoftmax();
        var loss = new CTCLoss<double>(numClasses: Classes, blankIndex: 0);

        Assert.Throws<ArgumentException>(() =>
            loss.CalculateLoss(logProbs, new[] { Array.Empty<int>() }, new[] { Frames }, new[] { -1 }));
    }
}
