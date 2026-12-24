using System;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Motion;
using AiDotNet.Video.Options;
using Xunit;
using static AiDotNet.Tests.Video.OpticalFlowReferenceFixture;

namespace AiDotNet.Tests.Video;

/// <summary>
/// SKFlow against a float64 PyTorch transcription of its published code with the same weights (see
/// <see cref="OpticalFlowReferenceFixture"/>), and its matching stage's reach beyond a local neighborhood.
/// </summary>
public class SKFlowPaperTests
{
    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task SKFlow_MatchesReferenceFlow()
    {
        await System.Threading.Tasks.Task.Yield();
        // 128x128 keeps all four pyramid levels at least 2 cells wide, as the reference requires.
        var model = new SKFlow<double>(Architecture(128, 128), new SKFlowOptions { NumFeatures = 8, NumIterations = 2 });
        SetReferenceWeights(model, 128, 128);
        var (f0, f1) = Frames(128, 128);
        AssertFlow(model.EstimateFlow(f0, f1), 128, 128, -44703.87571289693, 65382.652668228846,
            (0, 0, 0, -0.842303652131684), (1, 37, 91, -1.172922874314514), (0, 64, 64, -1.8000946620479334),
            (1, 127, 127, -0.5108098656696469), (0, 100, 13, -1.7995562555167384));
    }

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task SKFlow_SeesBeyondItsLocalNeighborhood()
    {
        await System.Threading.Tasks.Task.Yield();
        AssertSeesBeyondNeighborhood(new SKFlow<double>(Architecture(32, 32), new SKFlowOptions { NumFeatures = 8, NumIterations = 2 }),
            // PyTorch's default initialization keeps an untrained network's response small; a local network's is exactly 0.
            minimum: 1e-9);
    }
}
