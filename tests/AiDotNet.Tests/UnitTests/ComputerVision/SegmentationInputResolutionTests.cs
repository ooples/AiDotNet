using AiDotNet.ComputerVision.Segmentation.Efficient;
using AiDotNet.ComputerVision.Segmentation.Semantic;
using AiDotNet.Enums;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.ComputerVision;

/// <summary>
/// Regression tests for issue #2909 item 3: semantic segmentation models return per-pixel logits at the input
/// resolution (the decoder's coarse grid resampled bilinearly, align_corners=False), not a 1/32 map.
/// </summary>
public class SegmentationInputResolutionTests
{
    private static NeuralNetworkArchitecture<double> Arch() => new(
        inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.Regression,
        complexity: NetworkComplexity.Deep, inputSize: 0, inputHeight: 64, inputWidth: 64, inputDepth: 3);

    private static Tensor<double> Image()
    {
        var x = new Tensor<double>(new[] { 1, 3, 64, 64 });
        for (int i = 0; i < x.Length; i++) x[i] = Math.Sin(0.37 * i);
        return x;
    }

    [Fact(Timeout = 300000)]
    public async Task SegFormer_Segment_ReturnsInputResolutionLogits()
    {
        await Task.Yield();
        using var model = new SegFormer<double>(Arch(), options: new SegFormerOptions { NumClasses = 4 });
        var logits = model.Segment(Image());
        Assert.Equal(new[] { 1, 4, 64, 64 }, logits.Shape.ToArray());
        for (int i = 0; i < logits.Length; i++) Assert.False(double.IsNaN(logits[i]) || double.IsInfinity(logits[i]));
    }

    [Fact(Timeout = 300000)]
    public async Task PIDNet_Segment_ReturnsInputResolutionLogits()
    {
        await Task.Yield();
        using var model = new PIDNet<double>(Arch(), options: new PIDNetOptions { NumClasses = 4 });
        Assert.Equal(new[] { 1, 4, 64, 64 }, model.Segment(Image()).Shape.ToArray());
    }

    [Fact(Timeout = 300000)]
    public async Task SegFormer_Trains_AgainstAnInputResolutionTarget()
    {
        await Task.Yield();
        using var model = new SegFormer<double>(Arch(), options: new SegFormerOptions { NumClasses = 4 });
        var image = Image();
        // One-hot per-pixel target at the image size, the shape Predict returns: training resamples the logits to it.
        var target = new Tensor<double>(new[] { 1, 4, 64, 64 });
        for (int y = 0; y < 64; y++)
            for (int x = 0; x < 64; x++)
                target[0, (x / 16 + y / 16) % 4, y, x] = 1;
        var before = model.GetParameters().ToArray();
        model.Train(image, target);
        var after = model.GetParameters().ToArray();
        double moved = 0;
        for (int i = 0; i < before.Length; i++) moved += Math.Abs(after[i] - before[i]);
        Assert.True(moved > 0, "training against an input-resolution target left every parameter unchanged");
        Assert.Equal(new[] { 1, 4, 64, 64 }, model.Predict(image).Shape.ToArray());
    }

    [Fact(Timeout = 300000)]
    public async Task SegFormer_EvaluatedObjective_UsesTheInputResolutionOutput()
    {
        await Task.Yield();
        // The paper's head drops whole channels before its classifier in training mode, a fresh draw per forward; with
        // that off, the two training-mode forwards compared here are the same function.
        using var model = new SegFormer<double>(Arch(), options: new SegFormerOptions { NumClasses = 4, DropRate = 0.0 });
        var image = Image();
        var target = new Tensor<double>(new[] { 1, 4, 64, 64 });
        for (int y = 0; y < 64; y++)
            for (int x = 0; x < 64; x++)
                target[0, (x / 16 + y / 16) % 4, y, x] = 1;
        // The objective a numerical gradient check evaluates reads the same resampled output the differentiated
        // training objective does, so an input-resolution target fits it.
        // The training-mode output, resampled to the input resolution, and its MSE against the target computed here:
        // the objective must be exactly that value (a constant, a coarse-grid or a target-free objective is not).
        var prediction = model.ForwardPreparedForTraining(image);
        Assert.Equal(new[] { 1, 4, 64, 64 }, prediction.Shape.ToArray());
        double expected = 0;
        for (int i = 0; i < prediction.Length; i++)
        {
            double residual = prediction[i] - target[i];
            expected += residual * residual;
        }

        expected /= prediction.Length;
        double objective = model.EvaluateTrainingObjective(image, target, new MeanSquaredErrorLoss<double>());
        Assert.False(double.IsNaN(objective) || double.IsInfinity(objective));
        Assert.True(expected > 0, "the expected objective is zero, so the comparison would not discriminate");
        Assert.Equal(expected, objective, 1e-9 * Math.Max(1.0, Math.Abs(expected)));
    }
}
