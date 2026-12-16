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
    public void ZeroInfinity_InfeasibleSequenceScoresZeroLossAndZeroGradient()
    {
        // torch.nn.CTCLoss(zero_infinity=True): an infeasible sequence contributes 0 loss and 0 gradient, so a batch of
        // [feasible, infeasible] has mean loss L_feasible / 2 and the feasible item's gradient is half its own.
        var (single, _) = LogSoftmax();
        var flat = single.ToArray();
        var pair = new Tensor<double>(flat.Concat(flat).ToArray(), new[] { 2, Frames, Classes });
        var feasible = new[] { 1, 2, 3 };
        var infeasible = new[] { 2, 2, 2, 2 };

        var plain = new CTCLoss<double>(numClasses: Classes, blankIndex: 0);
        double feasibleLoss = plain.CalculateLoss(single, new[] { feasible }, new[] { Frames }, new[] { 3 });
        var feasibleGradient = plain.CalculateGradient(single, new[] { feasible }, new[] { Frames }, new[] { 3 }).ToArray();

        var zeroInf = new CTCLoss<double>(numClasses: Classes, blankIndex: 0, zeroInfinity: true);
        Assert.True(zeroInf.ZeroInfinity);
        var targets = new[] { feasible, infeasible };
        double loss = zeroInf.CalculateLoss(pair, targets, new[] { Frames, Frames }, new[] { 3, 4 });
        Assert.Equal(feasibleLoss / 2, loss, 10);

        var gradient = zeroInf.CalculateGradient(pair, targets, new[] { Frames, Frames }, new[] { 3, 4 }).ToArray();
        int item = Frames * Classes;
        for (int i = 0; i < item; i++)
        {
            Assert.Equal(feasibleGradient[i] / 2, gradient[i], 10);
            Assert.Equal(0.0, gradient[item + i], 12);
        }

        // Without zero_infinity the same batch is +infinity.
        Assert.True(double.IsPositiveInfinity(plain.CalculateLoss(pair, targets, new[] { Frames, Frames }, new[] { 3, 4 })));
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
