using AiDotNet.ActivationFunctions;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// Issue #3096: in evaluation mode the fused dense path mapped every LeakyReLU to the fused kernel, whose slope is fixed
/// at 0.01, so LeakyReLU(0.2) returned -0.01 for x = -1 (torch.nn.LeakyReLU(0.2) gives -0.2 in both modes).
/// </summary>
public class LeakyReLUEvaluationSlopeIssue3096Tests
{
    private static Tensor<double> MinusOne() => new(new[] { 1, 1 }, new Vector<double>(new[] { -1.0 }));

    private static void AssertSlope(LayerBase<double> layer, double alpha)
    {
        var x = MinusOne();
        layer.Forward(x);
        layer.SetParameters(new Vector<double>(new[] { 1.0, 0.0 })); // weight 1, bias 0

        layer.SetTrainingMode(true);
        Assert.Equal(-alpha, layer.Forward(x)[0, 0], 12);
        layer.SetTrainingMode(false);
        Assert.Equal(-alpha, layer.Forward(x)[0, 0], 12);
    }

    [Theory]
    [InlineData(0.2)]
    [InlineData(0.01)]
    public void DenseLayer_EvaluationUsesTheActivationsSlope(double alpha)
        => AssertSlope(new DenseLayer<double>(1, new LeakyReLUActivation<double>(alpha) as IActivationFunction<double>), alpha);

    [Theory]
    [InlineData(0.2)]
    [InlineData(0.01)]
    public void FeedForwardLayer_EvaluationUsesTheActivationsSlope(double alpha)
        => AssertSlope(new FeedForwardLayer<double>(1, new LeakyReLUActivation<double>(alpha) as IActivationFunction<double>), alpha);
}
