using System;
using System.Linq;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Motion;
using AiDotNet.Video.Options;
using Xunit;
using static AiDotNet.Tests.Video.OpticalFlowReferenceFixture;

namespace AiDotNet.Tests.Video;

/// <summary>
/// VideoFlow (BOFNet, GMA-SK2 decoder) against a float64 PyTorch transcription of github.com/XiaoyuShi97/VideoFlow
/// with the same weights, a frame pair run as the triplet (f0, f0, f1) as ptlflow's videoflow_bof does.
/// </summary>
public class VideoFlowPaperTests
{
    [Fact]
    public void PaddedFlow_RejectsMismatchedBatchesRanksAndSizes()
    {
        var model = new VideoFlow<double>(Architecture(32, 32), new VideoFlowOptions { NumFeatures = 8, NumIterations = 1 });
        var frame = new Tensor<double>([1, 3, 32, 32]);
        Assert.Throws<ArgumentException>(() => model.EstimateFlow(frame, new Tensor<double>([2, 3, 32, 32])));
        Assert.Throws<ArgumentException>(() => model.EstimateFlow(new Tensor<double>([3, 32, 32]), frame));
        Assert.Throws<ArgumentException>(() => model.EstimateFlow(frame, new Tensor<double>([1, 3, 32, 31])));
    }

    [Fact]
    public void AggregationGate_IsZeroOnFirstUseAndRetainsItsLearnedValue()
    {
        var gate = FlowMatching<double>.ScalarHolder();
        Assert.Equal(0.0, FlowMatching<double>.Scalar(gate).AsSpan()[0]);
        gate.SetParameters(new Vector<double>(new[] { 0.25 }));
        Assert.Equal(0.25, FlowMatching<double>.Scalar(gate).AsSpan()[0]);
    }

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task VideoFlow_DecoderMatchesReferenceFlow()
    {
        await System.Threading.Tasks.Task.Yield();
        var model = new VideoFlow<double>(Architecture(128, 128), new VideoFlowOptions { NumFeatures = 8, NumIterations = 2 });
        AssertFlow(ReferenceDecoderFlow(model, model.EncoderLayerCount, model.EstimateEncodedFlow), 128, 128, 39887.095815412504, 50137.797557641075,
            (0, 0, 0, 0.5236714981958474), (1, 37, 91, 1.4266072452814484), (0, 64, 64, 1.222154974904857),
            (1, 127, 127, 0.6686071773186093), (0, 100, 13, 1.2226538153247923));
    }

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task VideoFlow_SeesBeyondItsLocalNeighborhood()
    {
        await System.Threading.Tasks.Task.Yield();
        AssertSeesBeyondNeighborhood(new VideoFlow<double>(Architecture(32, 32), new VideoFlowOptions { NumFeatures = 8, NumIterations = 2 }),
            // PyTorch's default initialization keeps an untrained network's response small; a local network's is exactly 0.
            minimum: 1e-9);
    }
}

/// <summary>
/// MemFlow (GMA-SK2 memory decoder) against a float64 PyTorch transcription of github.com/DQiaole/MemFlow with the
/// same weights, one pair at the start of a sequence (the memory holds the current frame only).
/// </summary>
public class MemFlowPaperTests
{
    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task MemFlow_DecoderMatchesReferenceFlow()
    {
        await System.Threading.Tasks.Task.Yield();
        var model = new MemFlow<double>(Architecture(128, 128), new MemFlowOptions { NumFeatures = 8, NumIterations = 2 });
        AssertFlow(ReferenceDecoderFlow(model, model.EncoderLayerCount, model.EstimateEncodedFlow), 128, 128, -44703.875712897, 65382.65266822904,
            (0, 0, 0, -0.8423036521316846), (1, 37, 91, -1.1729228743145186), (0, 64, 64, -1.800094662047933),
            (1, 127, 127, -0.5108098656696483), (0, 100, 13, -1.799556255516753));
    }

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task MemFlow_SeesBeyondItsLocalNeighborhood()
    {
        await System.Threading.Tasks.Task.Yield();
        AssertSeesBeyondNeighborhood(new MemFlow<double>(Architecture(32, 32), new MemFlowOptions { NumFeatures = 8, NumIterations = 2 }));
    }
}

/// <summary>
/// FlowFormer++ (PerCostFormer3, FlyingThings configuration) against a float64 PyTorch transcription of
/// github.com/XiaoyuShi97/FlowFormerPlusPlus with the same weights.
/// </summary>
public class FlowFormerPlusPlusPaperTests
{
    [Fact(Timeout = 600000)]
    public async System.Threading.Tasks.Task FlowFormerPlusPlus_DecoderMatchesReferenceFlow()
    {
        await System.Threading.Tasks.Task.Yield();
        var model = new FlowFormerPlusPlus<double>(Architecture(128, 128),
            new FlowFormerPlusPlusOptions { NumFeatures = 8, NumLayers = 3, NumIterations = 2 });
        AssertFlow(ReferenceDecoderFlow(model, model.EncoderLayerCount, model.EstimateEncodedFlow), 128, 128, -14545.371387471456, 17572.980240239176,
            (0, 0, 0, -0.3199318186854056), (1, 37, 91, -0.1642030445414399), (0, 64, 64, -0.9505305580658494),
            (1, 127, 127, -0.014325502647042257), (0, 100, 13, -1.5035112337427186));
    }

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task FlowFormerPlusPlus_SeesBeyondItsLocalNeighborhood()
    {
        await System.Threading.Tasks.Task.Yield();
        AssertSeesBeyondNeighborhood(new FlowFormerPlusPlus<double>(Architecture(32, 32),
            new FlowFormerPlusPlusOptions { NumFeatures = 8, NumLayers = 1, NumIterations = 2 }),
            // PyTorch's default initialization keeps an untrained network's response small.
            minimum: 1e-9);
    }
}

/// <summary>Independent float64 checks from tools/reference-data/flow_image_encoders_reference.py.
/// The rectangular input exercises partial local windows and spatial reduction before any decoding.</summary>
public class FlowImageEncoderTests
{
    [Theory]
    [InlineData("Twins", 13.405899137554794, 11.207083824148608, -0.2192747164718334, 0.010680718051852028, 0.06476627080077854)]
    [InlineData("Feature", 7.811444272242012, 80.65204600105609, 0.12545547796765377, -1.0906951947261048, 0.3701588974759994)]
    [InlineData("Context", -4.4768870850779, 47.91076790868716, -0.49715763041551836, 0.3771302002229376, -0.34174487589970726)]
    public void EncodedMapsMatchPyTorch(string branch, double sum, double squared, double first, double middle, double last)
    {
        FlowImageEncoder<double> encoder = branch == "Twins"
            ? new TwinsFlowImageEncoder<double>(8)
            : new MemFlowImageEncoder<double>(16, context: branch == "Context");
        var input = new Tensor<double>([1, 3, 32, 40], Frames(32, 40).Frame0.ToVector());
        foreach (var layer in encoder.Layers) layer.SetTrainingMode(false);
        _ = encoder.Forward(input);
        for (int i = 0; i < encoder.Layers.Count; i++) SetLayerWeights(encoder.Layers[i], i);
        var encoded = encoder.Forward(input);
        Assert.Equal(new[] { 1, 16, 4, 5 }, encoded.Shape.ToArray());
        double[] values = encoded.ToArray();
        Assert.Equal(sum, values.Sum(), 8);
        Assert.Equal(squared, values.Sum(v => v * v), 8);
        Assert.Equal(first, values[0], 9);
        Assert.Equal(middle, values[124], 9);
        Assert.Equal(last, values[319], 9);
    }
}
