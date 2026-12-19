using AiDotNet.ActivationFunctions;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using AiDotNet.UncertaintyQuantification.Layers;
using Xunit;

namespace AiDotNet.Tests.UnitTests.UncertaintyQuantification;

/// <summary>
/// A replay of a captured step must evaluate the Bayesian layer with that step's posterior sample, even after a later
/// step refilled the layer's persistent noise tensors (CAVIA replays each support step's draws after the query step).
/// </summary>
[Collection("EngineCurrentGlobalState")]
public class BayesianDenseStepSampleReplayTests : IDisposable
{
    private readonly IEngine _previousEngine = AiDotNetEngine.Current;
    public BayesianDenseStepSampleReplayTests() => AiDotNetEngine.Current = new CpuEngine();
    public void Dispose() => AiDotNetEngine.Current = _previousEngine;

    [Fact]
    public void ReplayingACapturedStep_UsesThatStepsSample_AfterALaterStepResampled()
    {
        var layer = new BayesianDenseLayer<double>(3, 2, new IdentityActivation<double>(), priorSigma: 1.0, randomSeed: 11);
        layer.SetTrainingMode(true);
        var input = new Tensor<double>(new[] { 0.5, -1.0, 2.0, 1.5, 0.25, -0.75 }, new[] { 2, 3 });

        double[] supportOutput;
        CompiledStepRandom<double>.CaptureScope support;
        using (support = CompiledStepRandom<double>.CaptureDraws())
            supportOutput = layer.Forward(input).ToArray();

        // A later step (the query) draws a new sample into the same tensors.
        var queryOutput = layer.Forward(input).ToArray();
        Assert.NotEqual(supportOutput, queryOutput);

        double[] replayed;
        using (CompiledStepRandom<double>.ReplayDraws(support))
            replayed = layer.Forward(input).ToArray();
        Assert.Equal(supportOutput, replayed);

        // The replay restored the support sample without consuming the generator: the next step matches a twin layer
        // that took the same three fresh samples.
        var twin = new BayesianDenseLayer<double>(3, 2, new IdentityActivation<double>(), priorSigma: 1.0, randomSeed: 11);
        twin.SetTrainingMode(true);
        twin.Forward(input);
        twin.Forward(input);
        Assert.Equal(twin.Forward(input).ToArray(), layer.Forward(input).ToArray());
    }
}
