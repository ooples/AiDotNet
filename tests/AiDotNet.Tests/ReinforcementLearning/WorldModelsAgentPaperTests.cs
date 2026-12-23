using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.Configuration;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.ReinforcementLearning.Agents;
using AiDotNet.ReinforcementLearning.Agents.WorldModels;
using AiDotNet.ReinforcementLearning.ReplayBuffers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ReinforcementLearning;

/// <summary>
/// World Models against a float64 PyTorch implementation of the paper (tools/reference-data/world_models_reference.py), the paper's
/// parameter counts, and what the agent promises besides: saving, its options and training by the builder.
/// </summary>
public class WorldModelsAgentPaperTests
{
    private const int A = 2;

    private static readonly Lazy<JsonElement> Data = new(() =>
    {
        string relative = Path.Combine("tests", "AiDotNet.Tests", "ReinforcementLearning", "ReferenceData", "world_models_reference.json");
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, relative))) dir = dir.Parent;
        string root = dir?.FullName ?? throw new FileNotFoundException(relative);
        return JsonDocument.Parse(File.ReadAllText(Path.Combine(root, relative))).RootElement;
    });

    private static double[] Values(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static Vector<double> V(params double[] values) => new(values);

    private static Vector<double> Row(double[] values, int row, int width) => V(values.Skip(row * width).Take(width).ToArray());

    /// <summary>
    /// The same weights, data and draws give the same losses, weights, dreams and actions: with dense layers and two LSTM layers, and with
    /// the convolutions, free nats and a bound on M's gradient values.
    /// </summary>
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    public void Training_Dreaming_AndActing_MatchTheReference(int index)
    {
        var fixture = Data.Value.GetProperty("cases")[index];
        bool convolutional = fixture.GetProperty("convolutional").GetBoolean();
        int size = convolutional ? 2 * 14 * 14 : 5;
        using var agent = new WorldModelsAgent<double>(new WorldModelsOptions<double>
        {
            VisionNetwork = convolutional ? WorldModelsVisionNetwork.Convolutional : WorldModelsVisionNetwork.Dense,
            VAEEncoderChannels = convolutional ? [3, 4] : [6, 7], ObservationChannels = 2, StateSize = size, ActionSize = A, LatentSize = 3,
            RNNHiddenSize = 4, RNNLayers = fixture.GetProperty("layers").GetInt32(), NumMixtures = 2, RNNSequenceLength = 5,
            VAEFreeNats = fixture.GetProperty("freeNats").GetDouble(), RNNMaxGradientValue = fixture.GetProperty("maxGradientValue").GetDouble(),
            VAELearningRate = 0.003, RNNLearningRate = 0.01, RNNLearningRateDecay = 0.5, ControllerEvaluationRollouts = 3, RolloutLength = 5,
            Temperature = 1.5, DiscountFactor = 0.9, ReplayBufferSize = 10, Seed = 1,
        });
        var networks = agent.GetNetworks();
        var initial = fixture.GetProperty("initial");
        for (int i = 0; i < networks.Count; i++)
        {
            var weights = Values(initial[i]);
            Assert.Equal(weights.Length, networks[i].ParameterCount);
            networks[i].UpdateParameters(V(weights));
        }

        (typeof(ReinforcementLearningAgentBase<double>).GetField("Random", BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException("The agent has no random source.")).SetValue(agent, RandomHelper.CreateSeededRandom(77));

        var windows = fixture.GetProperty("windows").EnumerateArray().Select(window =>
        {
            double[] states = Values(window.GetProperty("states")), actions = Values(window.GetProperty("actions"));
            double[] rewards = Values(window.GetProperty("rewards")), ends = Values(window.GetProperty("ends"));
            return rewards.Select((reward, t) => new Experience<double, Vector<double>, Vector<double>>(
                Row(states, t, size), Row(actions, t, A), reward, Row(states, t + 1, size), ends[t] != 0.0)).ToList();
        }).ToList();
        double[] losses = Values(fixture.GetProperty("losses"));
        var frames = windows.SelectMany(window => window.Select(step => step.State)).ToList();
        for (int u = 0; u < 3; u++) Assert.Equal(losses[u], agent.TrainVision(frames), 9);
        for (int u = 3; u < 6; u++) Assert.Equal(losses[u], agent.TrainMemory(windows), 9);

        var final = fixture.GetProperty("final");
        for (int i = 0; i < networks.Count; i++)
        {
            double[] expected = Values(final[i]), trained = networks[i].GetParameters().ToArray();
            for (int j = 0; j < expected.Length; j++)
                Assert.True(Math.Abs(expected[j] - trained[j]) < 1e-8, $"network {i}, weight {j}: {trained[j]:R}, reference {expected[j]:R}");
        }

        // One stored episode, from whose first state the dreams start.
        foreach (var step in windows[0]) agent.StoreExperience(step.State, step.Action, step.Reward, step.NextState, done: false);
        agent.ResetEpisode();
        var controllers = fixture.GetProperty("controllers").EnumerateArray().Select(c => V(Values(c))).ToList();
        double[] dreams = Values(fixture.GetProperty("dreams")), dreamed = agent.DreamReturns(controllers).ToArray();
        for (int i = 0; i < dreams.Length; i++) Assert.Equal(dreams[i], dreamed[i], 8);

        var all = agent.GetParameters().ToArray();
        int start = all.Length - agent.ControllerParameterLength;
        // The controller is its own parameter block; find it by its current values.
        var current = agent.GetControllerParameters().ToArray();
        while (start > 0 && !current.SequenceEqual(all.Skip(start).Take(current.Length))) start--;
        Assert.Equal(current, all.Skip(start).Take(current.Length));
        controllers[0].ToArray().CopyTo(all, start);
        agent.SetParameters(V(all));
        double[] acted = Values(fixture.GetProperty("actions"));
        var observations = windows[0].Select(step => step.State).Append(windows[0][windows[0].Count - 1].NextState).ToList();
        for (int t = 0; t < observations.Count; t++)
        {
            var action = agent.SelectAction(observations[t], training: false);
            for (int j = 0; j < A; j++) Assert.Equal(acted[t * A + j], action[j], 8);
        }
    }

    /// <summary>
    /// The paper counts 4,348,547 parameters in V, 422,368 in M and 867 in C for Car Racing. M here also predicts the reward and the ending,
    /// which adds two outputs of 256 weights and a bias.
    /// </summary>
    [Fact]
    public void Defaults_HaveThePapersParameterCounts()
    {
        using var agent = new WorldModelsAgent<float>(new WorldModelsOptions<float> { RNNSequenceLength = 2 });
        var networks = agent.GetNetworks();
        Assert.Equal(4348547, networks[0].ParameterCount + networks[1].ParameterCount);
        Assert.Equal(422368 + 2 * 257, networks[2].ParameterCount);
        Assert.Equal(867, agent.ControllerParameterLength);
    }

    private static WorldModelsOptions<double> Small() => new()
    {
        VisionNetwork = WorldModelsVisionNetwork.Dense, VAEEncoderChannels = [8], StateSize = 3, ActionSize = A, LatentSize = 2,
        RNNHiddenSize = 4, NumMixtures = 2, RNNEpochs = 2, RNNSequenceLength = 7, ControllerGenerations = 3, ControllerPopulationSize = 4,
        ControllerEvaluationRollouts = 2, RolloutLength = 4, BatchSize = 8, ReplayBufferSize = 40, WarmupSteps = 0, Seed = 3,
    };

    private static Vector<double> State(int t) => V(5 * Math.Sin(t), Math.Cos(2 * t), -3 * Math.Sin(3 * t));

    private static void Play(WorldModelsAgent<double> agent, int from, int to)
    {
        for (int t = from; t < to; t++)
        {
            agent.StoreExperience(State(t), agent.SelectAction(State(t)), Math.Cos(t), State(t + 1), t % 7 == 6);
            agent.Train();
        }
    }

    /// <summary>A copy made in any stage, in the middle of an episode, goes on exactly like the original.</summary>
    [Theory]
    [InlineData(9, true)]
    [InlineData(10, false)]
    [InlineData(12, false)]
    [InlineData(13, true)]
    [InlineData(13, false)]
    public void SavedAtAnyPoint_ContinuesIdentically(int steps, bool clone)
    {
        using var agent = new WorldModelsAgent<double>(Small());
        Play(agent, 0, steps);
        using var copy = clone ? Assert.IsType<WorldModelsAgent<double>>(agent.Clone()) : new WorldModelsAgent<double>(Small());
        if (!clone) copy.Deserialize(agent.Serialize());

        Assert.Equal(agent.CurrentStage, copy.CurrentStage);
        Assert.Equal(agent.GetParameters().ToArray(), copy.GetParameters().ToArray());
        Assert.Equal(agent.Predict(State(1)).ToArray(), copy.Predict(State(1)).ToArray());
        for (int t = steps; t < steps + 6; t++)
            Assert.Equal(agent.SelectAction(State(t), training: false).ToArray(), copy.SelectAction(State(t), training: false).ToArray());
    }

    /// <summary>Weights given from outside are not overwritten by the search that was running.</summary>
    [Fact]
    public void SetParameters_EndsTheRunningSearch()
    {
        using var agent = new WorldModelsAgent<double>(Small());
        Play(agent, 0, 60);
        for (int i = 0; i < 100 && agent.ControllerSearch is null; i++) agent.Train();
        Assert.NotNull(agent.ControllerSearch);
        agent.SetParameters(agent.GetParameters());
        Assert.Null(agent.ControllerSearch);
        agent.Train();
        Assert.Equal(1, agent.ControllerSearch?.Generation);
    }

    /// <summary>Until the controller has evolved, data come from random actions; evaluation always uses the controller.</summary>
    [Fact]
    public void FirstData_ComeFromRandomActions()
    {
        using var agent = new WorldModelsAgent<double>(Small());
        var explored = Enumerable.Range(0, 200).Select(_ => agent.SelectAction(State(0))[0]).ToList();
        Assert.True(explored.Max() > 0.9 && explored.Min() < -0.9);
        agent.ResetEpisode();
        Assert.Equal(agent.Predict(State(0)).ToArray(), agent.SelectAction(State(0), training: false).ToArray());
    }

    [Fact]
    public void Pixels_OutsideTheRangeOfTheDecoder_AreRejected()
    {
        var options = new WorldModelsOptions<double>
        {
            StateSize = 14 * 14, ObservationChannels = 1, VAEEncoderChannels = [2, 2], ActionSize = A, LatentSize = 2, RNNHiddenSize = 4,
            RNNSequenceLength = 4,
        };
        var bytes = Vector<double>.CreateDefault(14 * 14, 255.0);
        using (var agent = new WorldModelsAgent<double>(options))
            Assert.Throws<ArgumentOutOfRangeException>(() => agent.SelectAction(bytes));
        options.ObservationScale = 1.0 / 255;
        using var scaled = new WorldModelsAgent<double>(options);
        Assert.Equal(A, scaled.SelectAction(bytes).Length);
    }

    /// <summary>The reward is the first action, so C has to learn in M's dreams to make it large.</summary>
    [Fact(Timeout = 600000)]
    public async Task Builder_TrainsTheControllerInDreams()
    {
        var options = Small();
        options.StateSize = 1;
        options.VAEEpochs = 5;
        options.RNNEpochs = 60;
        options.RNNSequenceLength = 5;
        options.RNNLearningRate = 0.01;
        options.RNNLearningRateDecay = 1.0;
        options.VAELearningRate = 0.005;
        options.ControllerGenerations = 40;
        options.ControllerPopulationSize = 8;
        options.ControllerEvaluationRollouts = 4;
        options.BatchSize = 32;
        options.ReplayBufferSize = 1000;
        options.WarmupSteps = 500;
        var result = await new AiModelBuilder<double, Vector<double>, Vector<double>>()
            .ConfigureReinforcementLearning(new RLTrainingOptions<double>
            {
                Environment = new RewardIsTheFirstAction(), Episodes = 280, MaxStepsPerEpisode = 5, LogFrequency = 0,
            })
            .ConfigureModel(new WorldModelsAgent<double>(options))
            .BuildAsync();

        Assert.True(result.Predict(V(1.0))[0] > 0.5, $"action {result.Predict(V(1.0))[0]}");
    }

    private sealed class RewardIsTheFirstAction : IEnvironment<double>
    {
        private int _steps;

        public int ObservationSpaceDimension => 1;

        public int ActionSpaceSize => A;

        public bool IsContinuousActionSpace => true;

        public Vector<double> Reset()
        {
            _steps = 0;
            return V(1.0);
        }

        public (Vector<double> NextState, double Reward, bool Done, Dictionary<string, object> Info) Step(Vector<double> action)
            => (V(1.0), action[0], ++_steps == 5, new Dictionary<string, object>());

        public void Seed(int seed)
        {
        }

        public void Close()
        {
        }
    }

    public static IEnumerable<object[]> BadOptions() => new Action<WorldModelsOptions<double>>[]
    {
        o => o.VAEFreeNats = -1.0, o => o.ObservationScale = 0.0, o => o.RNNLearningRateDecay = 1.5, o => o.RNNMaxGradientValue = double.NaN,
        o => o.ControllerWeightPenalty = -0.1, o => o.TargetUpdateTau = 0.5, o => o.VAELearningRate = 0.0, o => o.DiscountFactor = 1.5,
        o => o.VisionNetwork = WorldModelsVisionNetwork.Convolutional,
    }.Select(change => new object[] { change });

    [Theory]
    [MemberData(nameof(BadOptions))]
    public void OptionsItCannotUse_AreRejected(Action<WorldModelsOptions<double>> change)
    {
        var options = Small();
        change(options);
        Assert.Throws<ArgumentOutOfRangeException>(() => new WorldModelsAgent<double>(options));
        options = Small();
        options.UsePrioritizedReplay = true;
        Assert.Throws<ArgumentException>(() => new WorldModelsAgent<double>(options));
    }
}
