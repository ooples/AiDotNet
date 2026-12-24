using System.Reflection;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.ReinforcementLearning.Agents.DuelingDQN;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

public class PredictionCacheBoundaryTests
{
    [Fact]
    public void DuelingPrediction_ReleasesCaches_ThenTrainingUpdatesWeights()
    {
        using var network = new DuelingNetwork<double>(2, 3, new[] { 4 }, new[] { 4 },
            new[] { 4 }, MathHelper.GetNumericOperations<double>());
        var input = new Vector<double>(new[] { 0.3, -0.2 });
        var expected = network.Forward(input);
        Assert.NotNull(ReadField(network, "_lastSharedOutput"));

        var actual = network.Predict(input);
        Assert.Equal(expected.ToArray(), actual.ToArray());
        foreach (var name in new[] { "_lastSharedOutput", "_lastValueOutput", "_lastAdvantageOutput" })
            Assert.Null(ReadField(network, name));
        foreach (var name in new[] { "_lastSharedInputs", "_lastSharedOutputs", "_lastValueInputs",
            "_lastValueOutputs", "_lastAdvantageInputs", "_lastAdvantageOutputs" })
            Assert.Empty((System.Collections.IEnumerable)ReadField(network, name)!);
        Assert.False(InferenceMode.IsActive);

        network.Forward(input);
        var before = network.GetFlattenedParameters().ToArray();
        network.AccumulateGradients(new Vector<double>(new[] { 1.0, -0.5, 0.25 }));
        // Accumulating differentiates at the current weights and leaves them unchanged; the step applies the sum.
        Assert.True(before.SequenceEqual(network.GetFlattenedParameters().ToArray()));
        network.ApplyAccumulatedGradients(0.01);
        Assert.False(before.SequenceEqual(network.GetFlattenedParameters().ToArray()));
    }

    [Fact]
    public void DuelingPrediction_OnInvalidInput_RestoresInferenceScope()
    {
        using var network = new DuelingNetwork<double>(2, 3, new[] { 4 }, new[] { 4 },
            new[] { 4 }, MathHelper.GetNumericOperations<double>());
        network.EnsureInitialized();
        Assert.ThrowsAny<Exception>(() => network.Predict(null!));
        Assert.False(InferenceMode.IsActive);
    }

    private static object? ReadField(object instance, string name) =>
        instance.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(instance);

}
