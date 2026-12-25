using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.ReinforcementLearning.Agents.DuelingDQN;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

public class PredictionCacheBoundaryTests
{
    [Fact]
    public void DuelingPrediction_ChangesNothing_ThenTrainingUpdatesWeights()
    {
        using var agent = DuelingAgent();
        var state = new Vector<double>(new[] { 0.3, -0.2 });
        var before = agent.GetParameters().ToArray();
        Assert.Equal(agent.Predict(state).ToArray(), agent.Predict(state).ToArray());
        Assert.False(InferenceMode.IsActive);
        Assert.Equal(before, agent.GetParameters().ToArray());

        agent.StoreExperience(state, new Vector<double>(new[] { 0.0, 1.0, 0.0 }), 1.0, state, done: true);
        agent.Train();
        Assert.False(before.SequenceEqual(agent.GetParameters().ToArray()));
    }

    [Fact]
    public void DuelingPrediction_OnInvalidInput_RestoresInferenceScope()
    {
        using var agent = DuelingAgent();
        Assert.ThrowsAny<Exception>(() => agent.Predict(new Vector<double>(5)));
        Assert.False(InferenceMode.IsActive);
    }

    private static DuelingDQNAgent<double> DuelingAgent() => new(new DuelingDQNOptions<double>
    {
        StateSize = 2, ActionSize = 3, SharedLayers = new List<int> { 4 }, ValueStreamLayers = new List<int> { 4 },
        AdvantageStreamLayers = new List<int> { 4 }, BatchSize = 1, WarmupSteps = 0, TrainFrequency = 1, Seed = 3,
    });
}
