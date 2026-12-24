using System.Reflection;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Tabular;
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
    public void AutoIntRegression_PredictionReleasesEmbeddingCache_ForwardRestoresIt()
    {
        var model = new AutoIntRegression<double>(2, options: Options());
        var input = new Tensor<double>(new[] { 1, 2 }, new Vector<double>(new[] { 0.3, -0.2 }));
        var expected = model.Forward(input);
        Assert.NotNull(EmbeddingCache(model));
        Assert.Equal(expected.ToArray(), model.Predict(input).ToArray());
        Assert.Null(EmbeddingCache(model));
        model.Forward(input);
        Assert.NotNull(EmbeddingCache(model));
        Assert.False(InferenceMode.IsActive);
    }

    [Fact]
    public void AutoIntClassifier_TrainingAfterPredictionUpdatesParameters()
    {
        var model = new AutoIntClassifier<double>(2, 2, Options());
        var input = new Tensor<double>(new[] { 1, 2 }, new Vector<double>(new[] { 0.3, -0.2 }));
        model.Forward(input);
        Assert.NotNull(EmbeddingCache(model));
        var probabilities = model.PredictProbabilities(input);
        Assert.Equal(1.0, probabilities.ToArray().Sum(), 10);
        Assert.Null(EmbeddingCache(model));
        var before = model.GetParameters().ToArray();
        model.TrainStep(input, new Vector<int>(new[] { 1 }), 0.01);
        Assert.False(before.SequenceEqual(model.GetParameters().ToArray()));
        Assert.Null(EmbeddingCache(model));
        Assert.False(InferenceMode.IsActive);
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

    private static AutoIntOptions<double> Options() => new()
    {
        EmbeddingDimension = 4, NumLayers = 1, NumHeads = 1,
        AttentionDimension = 4, MLPHiddenDimensions = new[] { 4 }, DropoutRate = 0
    };

    private static object? EmbeddingCache(AutoIntBase<double> model) =>
        typeof(AutoIntBase<double>).GetField("_numericalFeaturesCache", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(model);
}
