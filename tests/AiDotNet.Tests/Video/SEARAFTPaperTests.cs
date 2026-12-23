using System;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Motion;
using AiDotNet.Video.Options;
using Xunit;
using static AiDotNet.Tests.Video.OpticalFlowReferenceFixture;

namespace AiDotNet.Tests.Video;

/// <summary>
/// SEARAFT against a float64 PyTorch transcription of its published code with the same weights (see
/// <see cref="OpticalFlowReferenceFixture"/>), and its matching stage's reach beyond a local neighborhood.
/// </summary>
public class SEARAFTPaperTests
{
    private static SEARAFT<double> Create(int size) =>
        new(Architecture(size, size), new SEARAFTOptions { NumFeatures = 8, NumLayers = 2, NumIterations = 2 });

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task SEARAFT_MatchesReferenceFlow()
    {
        await System.Threading.Tasks.Task.Yield();
        // 128x128 keeps every pyramid level at least 2 cells wide, as the reference's sampler requires.
        var model = Create(128);
        SetReferenceWeights(model, 128, 128);
        var (f0, f1) = Frames(128, 128);
        AssertFlow(model.EstimateFlow(f0, f1), 128, 128, -48357.30620650254, 11462605.196564762,
            (0, 0, 0, 3.1819446218647816), (1, 37, 91, 20.877123654493204), (0, 64, 64, -23.789567132812195),
            (1, 127, 127, 6.204559010604879), (0, 100, 13, -15.112836583798634));
    }

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task SEARAFT_SeesBeyondItsLocalNeighborhood()
    {
        await System.Threading.Tasks.Task.Yield();
        AssertSeesBeyondNeighborhood(Create(32));
    }
}
