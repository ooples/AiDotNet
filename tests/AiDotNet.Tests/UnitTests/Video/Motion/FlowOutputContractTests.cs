using System.Linq;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Motion;
using AiDotNet.Video.Options;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Video.Motion;

/// <summary>
/// Regression tests for issue #3002 item 6: DPFlow with a per-frame architecture, and the unbatched flow shape of
/// FlowFormer and RAPIDFlow (unbatched frames <c>[C, H, W]</c> give <c>[2, H, W]</c>, the layout
/// <c>OpticalFlowBase.ComputeEndpointError</c> requires).
/// </summary>
public class FlowOutputContractTests
{
    private static NeuralNetworkArchitecture<double> Arch(int depth, int size = 32) => new(
        inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.Regression,
        inputHeight: size, inputWidth: size, inputDepth: depth, outputSize: 2);

    private static Tensor<double> Frame(int seed, int size = 32)
    {
        var r = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var t = new Tensor<double>(new[] { 3, size, size });
        for (int i = 0; i < t.Length; i++) t[i] = r.NextDouble();
        return t;
    }

    [Fact]
    public void DPFlow_PerFrameArchitecture_EstimatesRgbFlow()
    {
        // The class docs declare inputDepth: 3; the warm-up locked the first conv to 3 channels and every RGB pair threw.
        var model = new DPFlow<double>(Arch(3), new DPFlowOptions { NumFeatures = 8, NumLayers = 2 });
        var flow = model.EstimateFlow(Frame(1), Frame(2));
        Assert.Equal(new[] { 2, 32, 32 }, flow.Shape.ToArray());
    }

    [Fact]
    public void FlowFormer_UnbatchedFrames_GiveUnbatchedFlow()
    {
        var model = new FlowFormer<double>(Arch(6), new FlowFormerOptions { EmbedDim = 16, NumLayers = 1, NumIterations = 1 });
        var flow = model.EstimateFlow(Frame(3), Frame(4));
        Assert.Equal(new[] { 2, 32, 32 }, flow.Shape.ToArray());
        Assert.Equal(0.0, model.ComputeEndpointError(flow, flow));   // rejected the [1, 2, H, W] output
    }

    [Fact]
    public void RAPIDFlow_UnbatchedFrames_GiveUnbatchedFlow()
    {
        var model = new RAPIDFlow<double>(Arch(3), new RAPIDFlowOptions { NumIterations = 1 });
        var flow = model.EstimateFlow(Frame(5), Frame(6));
        Assert.Equal(new[] { 2, 32, 32 }, flow.Shape.ToArray());
    }
}
