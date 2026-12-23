using System;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Motion;
using AiDotNet.Video.Options;
using Xunit;
using static AiDotNet.Tests.Video.OpticalFlowReferenceFixture;

namespace AiDotNet.Tests.Video;

/// <summary>
/// UniMatch against a float64 PyTorch transcription of its published code with the same weights (see
/// <see cref="OpticalFlowReferenceFixture"/>), and its matching stage's reach beyond a local neighborhood.
/// </summary>
public class UniMatchPaperTests
{
    private static UniMatch<double> CreateUniMatch() =>
        new(Architecture(32, 32), new UniMatchOptions { NumFeatures = 8, NumLayers = 1 });

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task UniMatch_MatchesReferenceFlow()
    {
        await System.Threading.Tasks.Task.Yield();
        var model = new UniMatch<double>(Architecture(32, 24), new UniMatchOptions { NumFeatures = 8, NumLayers = 1 });
        SetReferenceWeights(model, 32, 24);
        var (f0, f1) = Frames(32, 24);
        AssertFlow(model.EstimateFlow(f0, f1), 32, 24, -333.3362844644499, 134.3243260709413,
            (0, 0, 0, -0.26569098660079526), (1, 5, 7, -0.02416126835837101), (0, 16, 12, -0.6143142245403186),
            (1, 31, 23, -0.020829542449497702), (0, 20, 3, -0.37167780187510574));
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task UniMatch_SeesBeyondItsLocalNeighborhood()
    {
        await System.Threading.Tasks.Task.Yield();
        AssertSeesBeyondNeighborhood(CreateUniMatch());
    }
}
