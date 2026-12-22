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
    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task VideoFlow_MatchesReferenceFlow()
    {
        await System.Threading.Tasks.Task.Yield();
        var model = new VideoFlow<double>(Architecture(128, 128), new VideoFlowOptions { NumFeatures = 8, NumIterations = 2 });
        SetReferenceWeights(model, 128, 128);
        var (f0, f1) = Frames(128, 128);
        AssertFlow(model.EstimateFlow(f0, f1), 128, 128, 39887.095815412504, 50137.797557641075,
            (0, 0, 0, 0.5236714981958474), (1, 37, 91, 1.4266072452814484), (0, 64, 64, 1.222154974904857),
            (1, 127, 127, 0.6686071773186093), (0, 100, 13, 1.2226538153247923));
    }

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task VideoFlow_SeesBeyondItsLocalNeighborhood()
    {
        await System.Threading.Tasks.Task.Yield();
        AssertSeesBeyondNeighborhood(new VideoFlow<double>(Architecture(32, 32), new VideoFlowOptions { NumFeatures = 8, NumIterations = 2 }));
    }
}

/// <summary>
/// MemFlow (GMA-SK2 memory decoder) against a float64 PyTorch transcription of github.com/DQiaole/MemFlow with the
/// same weights, one pair at the start of a sequence (the memory holds the current frame only).
/// </summary>
public class MemFlowPaperTests
{
    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task MemFlow_MatchesReferenceFlow()
    {
        await System.Threading.Tasks.Task.Yield();
        var model = new MemFlow<double>(Architecture(128, 128), new MemFlowOptions { NumFeatures = 8, NumIterations = 2 });
        SetReferenceWeights(model, 128, 128);
        var (f0, f1) = Frames(128, 128);
        AssertFlow(model.EstimateFlow(f0, f1), 128, 128, -44703.875712897, 65382.65266822904,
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
    public async System.Threading.Tasks.Task FlowFormerPlusPlus_MatchesReferenceFlow()
    {
        await System.Threading.Tasks.Task.Yield();
        var model = new FlowFormerPlusPlus<double>(Architecture(128, 128),
            new FlowFormerPlusPlusOptions { NumFeatures = 8, NumLayers = 3, NumIterations = 2 });
        SetReferenceWeights(model, 128, 128);
        var (f0, f1) = Frames(128, 128);
        AssertFlow(model.EstimateFlow(f0, f1), 128, 128, -13524.328400144517, 14838.237348856645,
            (0, 0, 0, -0.5960473896462662), (1, 37, 91, -0.3172014822384298), (0, 64, 64, -0.379062160662048),
            (1, 127, 127, 0.11887921399934795), (0, 100, 13, -1.1003837824475347));
    }

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task FlowFormerPlusPlus_SeesBeyondItsLocalNeighborhood()
    {
        await System.Threading.Tasks.Task.Yield();
        AssertSeesBeyondNeighborhood(new FlowFormerPlusPlus<double>(Architecture(32, 32),
            new FlowFormerPlusPlusOptions { NumFeatures = 8, NumLayers = 1, NumIterations = 2 }));
    }
}
