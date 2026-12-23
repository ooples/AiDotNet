using System;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Motion;
using AiDotNet.Video.Options;
using Xunit;
using static AiDotNet.Tests.Video.OpticalFlowReferenceFixture;

namespace AiDotNet.Tests.Video;

/// <summary>
/// NeuFlowV2 against a float64 PyTorch transcription of its published code with the same weights, in eval mode
/// (see <see cref="OpticalFlowReferenceFixture"/>), and its matching stage's reach beyond a local neighborhood.
/// </summary>
public class NeuFlowV2PaperTests
{
    private static NeuFlowV2<double> Create(int size) =>
        new(Architecture(size, size), new NeuFlowV2Options { NumFeatures = 8, NumLayers = 2, NumIterations = 2 });

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task NeuFlowV2_MatchesReferenceFlow()
    {
        await System.Threading.Tasks.Task.Yield();
        var model = Create(64);
        SetReferenceWeights(model, 64, 64);
        var (f0, f1) = Frames(64, 64);
        AssertFlow(model.EstimateFlow(f0, f1), 64, 64, -11869.756505993595, 1450929.1558256703,
            (0, 0, 0, 11.36657571258807), (1, 17, 45, 12.689877600308762), (0, 32, 32, -5.495442591993564),
            (1, 63, 63, -15.60373609826343), (0, 50, 7, 13.19147714565326));
    }

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task NeuFlowV2_SeesBeyondItsLocalNeighborhood()
    {
        await System.Threading.Tasks.Task.Yield();
        AssertSeesBeyondNeighborhood(Create(32));
    }
}
