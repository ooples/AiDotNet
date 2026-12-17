using System.Reflection;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Depth;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Video.Depth;

/// <summary>
/// Regression tests for issue #2998 item 4. Expected values come from a torch replay of MiDaS's
/// <c>ScaleAndShiftInvariantLoss</c> (isl-org/MiDaS <c>loss.py</c>: <c>compute_scale_and_shift</c>, batch-based
/// <c>MSELoss</c> and 4-scale <c>GradientLoss</c>, alpha 0.5) in float64.
/// </summary>
public class MiDaSScaleShiftInvariantLossTests
{
    private static Tensor<double> Image(int b, int h, int w, Func<int, double> value)
    {
        var t = new Tensor<double>(new[] { b, h, w });
        for (int i = 0; i < t.Length; i++) t[i] = value(i);
        return t;
    }

    [Fact]
    public void ScaleAndShiftInvariantLoss_MatchesMiDaSReference()
    {
        var pred = Image(2, 7, 9, i => (i * 0.37) % 1.0);
        var target = Image(2, 7, 9, i => 0.2 + (i * 0.61) % 1.3);

        double full = new ScaleAndShiftInvariantLoss<double>().ComputeTapeLoss(pred, target).GetFlat(0);
        double dataOnly = new ScaleAndShiftInvariantLoss<double>(alpha: 0).ComputeTapeLoss(pred, target).GetFlat(0);

        Assert.Equal(1.195255061294888, full, 9);
        Assert.Equal(0.07004793519005076, dataOnly, 9);
    }

    [Fact]
    public void ScaleAndShiftInvariantLoss_IsInvariantToScaleAndShift()
    {
        double[] gt = { 0.2, 0.5, 1.0, 1.5, 2.0, 3.0 };
        var target = Image(1, 2, 3, i => gt[i]);
        var loss = new ScaleAndShiftInvariantLoss<double>();

        // Eigen's log loss gives 0.240, 0.269 and 0.555 here; the MiDaS loss is 0 for all three.
        Assert.Equal(0.0, loss.ComputeTapeLoss(Image(1, 2, 3, i => 2 * gt[i]), target).GetFlat(0), 9);
        Assert.Equal(0.0, loss.ComputeTapeLoss(Image(1, 2, 3, i => gt[i] + 0.5), target).GetFlat(0), 9);
        Assert.Equal(0.0, loss.ComputeTapeLoss(Image(1, 2, 3, i => 2 * gt[i] + 0.5), target).GetFlat(0), 9);
    }

    [Fact]
    public void MiDaS_DefaultsToScaleAndShiftInvariantLoss()
    {
        var midas = new MiDaS<double>(new AiDotNet.NeuralNetworks.NeuralNetworkArchitecture<double>(
            AiDotNet.Enums.InputType.ThreeDimensional, AiDotNet.Enums.NeuralNetworkTaskType.Regression,
            inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 1));
        var field = typeof(MiDaS<double>).GetField("_lossFunction", BindingFlags.Instance | BindingFlags.NonPublic);
        Assert.NotNull(field);
        Assert.IsType<ScaleAndShiftInvariantLoss<double>>(field?.GetValue(midas));
    }

    [Fact]
    public void ScaleInvariantDepthLoss_ReportedAndTrainedLossAgree_ForNonPositivePredictions()
    {
        double[] gt = { 0.2, 0.5, 1.0, 1.5, 2.0, 3.0 };
        var predicted = new Vector<double>(gt.Select(v => v - 1).ToArray()); // contains 0 and negatives
        var actual = new Vector<double>(gt);
        var loss = new ScaleInvariantDepthLoss<double>();

        double reported = loss.CalculateLoss(predicted, actual);
        double trained = loss.ComputeTapeLoss(predicted.AsTensor(), actual.AsTensor()).GetFlat(0);

        // They used to be 1.385e5 and 39.95.
        Assert.Equal(trained, reported, 9);
    }
}
