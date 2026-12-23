using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text.Json;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.ReinforcementLearning.Agents;
using AiDotNet.ReinforcementLearning.Agents.CQL;
using AiDotNet.ReinforcementLearning.Agents.DDPG;
using AiDotNet.ReinforcementLearning.Agents.DoubleDQN;
using AiDotNet.ReinforcementLearning.Agents.DQN;
using AiDotNet.ReinforcementLearning.Agents.DuelingDQN;
using AiDotNet.ReinforcementLearning.Agents.IQL;
using AiDotNet.ReinforcementLearning.Agents.Rainbow;
using AiDotNet.ReinforcementLearning.Agents.SAC;
using AiDotNet.ReinforcementLearning.Agents.TD3;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ReinforcementLearning;

/// <summary>
/// Five updates of every replay-based agent against a float64 PyTorch implementation of its paper
/// (tools/reference-data/deep_rl_reference.py): the same starting weights, transitions and random draws give the same
/// losses and the same final weights, target networks included.
/// </summary>
public class DeepRlReferenceTests
{
    private const int StateSize = 3, ActionSize = 2, Stored = 6, Updates = 5;
    private const int AgentSeed = 77, ReplaySeed = 5, OnlineNoiseSeed = 11, TargetNoiseSeed = 12;

    private static readonly Lazy<JsonElement> Data = new(() =>
    {
        string relative = Path.Combine("tests", "AiDotNet.Tests", "ReinforcementLearning", "ReferenceData", "deep_rl_reference.json");
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, relative))) dir = dir.Parent;
        string root = dir?.FullName ?? throw new FileNotFoundException(relative);
        return JsonDocument.Parse(File.ReadAllText(Path.Combine(root, relative))).RootElement;
    });

    private static double[] Values(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static T Shared<T>(T options, int trainFrequency = 1) where T : OffPolicyAgentOptions<double>
    {
        options.StateSize = StateSize;
        options.ActionSize = ActionSize;
        options.DiscountFactor = 0.9;
        options.BatchSize = 4;
        options.ReplayBufferSize = 100;
        options.WarmupSteps = 0;
        options.TrainFrequency = trainFrequency;
        options.Seed = ReplaySeed;
        return options;
    }

    private static T DeepQ<T>(T options) where T : DeepQOptions<double>
    {
        Shared(options);
        options.LearningRate = 0.01;
        options.TargetUpdateFrequency = 2;
        return options;
    }

    private static T Continuous<T>(T options) where T : OffPolicyAgentOptions<double>
    {
        Shared(options);
        options.TargetUpdateTau = 0.1;
        return options;
    }

    private static CQLOptions<double> Cql(bool lagrange) => Continuous(new CQLOptions<double>
    {
        PolicyHiddenLayers = [6], QHiddenLayers = [6], PolicyLearningRate = 0.001, QLearningRate = 0.01, AlphaLearningRate = 0.01,
        InitialTemperature = 0.5, CQLNumActions = 3, CQLAlpha = 5.0, CQLLagrange = lagrange, CQLTargetActionGap = 1.0,
        BehaviorCloningSteps = 2,
    });

    private static OffPolicyAgentBase<double> Create(string name) => name switch
    {
        "dqn" => new DQNAgent<double>(DeepQ(new DQNOptions<double> { HiddenLayers = [8] })),
        "double" => new DoubleDQNAgent<double>(DeepQ(new DoubleDQNOptions<double> { HiddenLayers = [8] })),
        "dueling" => new DuelingDQNAgent<double>(DeepQ(new DuelingDQNOptions<double>
        {
            SharedLayers = [6], ValueStreamLayers = [5], AdvantageStreamLayers = [4],
        })),
        "rainbow" => new RainbowDQNAgent<double>(DeepQ(new RainbowDQNOptions<double>
        {
            SharedLayers = [6], ValueStreamLayers = [5], AdvantageStreamLayers = [4], NumAtoms = 11, VMin = -4.0, VMax = 4.0,
            NSteps = 2, PriorityBetaSteps = 100,
        })),
        "ddpg" => new DDPGAgent<double>(Continuous(new DDPGOptions<double>
        {
            ActorHiddenLayers = [6, 5], CriticHiddenLayers = [6, 5], ActorLearningRate = 0.001, CriticLearningRate = 0.01,
        })),
        "td3" => new TD3Agent<double>(Continuous(new TD3Options<double>
        {
            ActorHiddenLayers = [6], CriticHiddenLayers = [6], ActorLearningRate = 0.001, CriticLearningRate = 0.01,
        })),
        "sac" => new SACAgent<double>(Continuous(new SACOptions<double>
        {
            PolicyHiddenLayers = [6], QHiddenLayers = [6], PolicyLearningRate = 0.001, QLearningRate = 0.01, AlphaLearningRate = 0.01,
            InitialTemperature = 0.5,
        })),
        "cql" => new CQLAgent<double>(Cql(false)),
        "cql_lagrange" => new CQLAgent<double>(Cql(true)),
        "iql" => new IQLAgent<double>(Continuous(new IQLOptions<double>
        {
            PolicyHiddenLayers = [6], ValueHiddenLayers = [6], QHiddenLayers = [6], PolicyLearningRate = 0.001,
            ValueLearningRate = 0.01, QLearningRate = 0.01, PolicyDecaySteps = 10,
        })),
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };

    // The fixture's network names in the order of the agent's Networks.
    private static string[] NetworkOrder(string name) => name switch
    {
        "dqn" or "double" or "dueling" or "rainbow" => ["online", "target"],
        "ddpg" => ["actor", "critic", "target_actor", "target_critic"],
        "td3" => ["actor", "critic1", "critic2", "target_actor", "target_critic1", "target_critic2"],
        "iql" => ["actor", "value", "critic1", "critic2", "target_critic1", "target_critic2"],
        _ => ["actor", "critic1", "critic2", "target_critic1", "target_critic2"],
    };

    private static void Replace(object owner, Type declaring, string field, object value)
        => (declaring.GetField(field, BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public)
            ?? throw new InvalidOperationException($"{declaring.Name} has no field {field}.")).SetValue(owner, value);

    private static OffPolicyAgentBase<double> CreateFromFixture(string name, JsonElement fixture)
    {
        var agent = Create(name);
        var networks = agent.GetNetworks();
        var order = NetworkOrder(name);
        Assert.Equal(order.Length, networks.Count);
        for (int i = 0; i < order.Length; i++)
        {
            var weights = Values(fixture.GetProperty("initial").GetProperty(order[i]));
            ((NeuralNetworkBase<double>)networks[i]).MaterializeParameters();
            Assert.Equal(weights.Length, networks[i].ParameterCount);
            networks[i].UpdateParameters(new Vector<double>(weights));
            if (name == "rainbow")
                foreach (var layer in ((NeuralNetworkBase<double>)networks[i]).Layers.OfType<DuelingCombinationLayer<double>>())
                    Replace(layer, typeof(DuelingCombinationLayer<double>), "_rng",
                        RandomHelper.CreateSeededRandom(i == 0 ? OnlineNoiseSeed : TargetNoiseSeed));
        }

        Replace(agent, typeof(ReinforcementLearningAgentBase<double>), "Random", RandomHelper.CreateSeededRandom(AgentSeed));
        return agent;
    }

    private static Action<int> Transitions(OffPolicyAgentBase<double> agent, JsonElement fixture)
    {
        var states = Values(fixture.GetProperty("states"));
        var actions = Values(fixture.GetProperty("actions"));
        var rewards = Values(fixture.GetProperty("rewards"));
        var next = Values(fixture.GetProperty("next_states"));
        var dones = fixture.GetProperty("dones").EnumerateArray().Select(v => v.GetBoolean()).ToArray();
        Vector<double> Row(double[] data, int i, int width) => new(data.Skip(i * width).Take(width).ToArray());
        return i => agent.StoreExperience(
            Row(states, i, StateSize), Row(actions, i, ActionSize), rewards[i], Row(next, i, StateSize), dones[i]);
    }

    public static IEnumerable<object[]> Cases()
        => new[] { "dqn", "double", "dueling", "rainbow", "ddpg", "td3", "sac", "cql", "cql_lagrange", "iql" }.Select(name => new object[] { name });

    [Theory]
    [MemberData(nameof(Cases))]
    public void FiveUpdates_MatchTheReference(string name)
    {
        var fixture = Data.Value.GetProperty(name);
        using var agent = CreateFromFixture(name, fixture);
        var store = Transitions(agent, fixture);
        for (int i = 0; i < Stored; i++) store(i);

        var losses = Values(fixture.GetProperty("losses"));
        Assert.Equal(Updates, losses.Length);
        for (int update = 0; update < Updates; update++)
        {
            store(Stored + update);
            double loss = agent.Train();
            Assert.True(Math.Abs(loss - losses[update]) < 1e-9, $"{name} update {update}: loss {loss} vs {losses[update]}");
        }

        var order = NetworkOrder(name);
        for (int i = 0; i < order.Length; i++)
        {
            var expected = Values(fixture.GetProperty("final").GetProperty(order[i]));
            var actual = agent.GetNetworks()[i].GetParameters();
            for (int k = 0; k < expected.Length; k++)
                Assert.True(Math.Abs(expected[k] - actual[k]) < 1e-9, $"{name} {order[i]} weight {k}: {actual[k]} vs {expected[k]}");
        }

        if (fixture.TryGetProperty("alpha", out var alpha))
            Assert.Equal(alpha.GetDouble(), agent.GetMetrics()["Alpha"], 9);
        if (name == "cql_lagrange")
            Assert.Equal(fixture.GetProperty("multiplier").GetDouble(), agent.GetMetrics()["ConservativeMultiplier"], 9);
    }

    /// <summary>
    /// A clone made in the middle of training, optimizer averages, targets, replay and random streams included, goes on
    /// exactly as the original does.
    /// </summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public void CloneInTheMiddle_ContinuesLikeTheOriginal(string name)
    {
        var fixture = Data.Value.GetProperty(name);
        using var original = CreateFromFixture(name, fixture);
        var store = Transitions(original, fixture);
        for (int i = 0; i < Stored + 2; i++)
        {
            store(i);
            if (i >= Stored) original.Train();
        }

        using var clone = (OffPolicyAgentBase<double>)original.Clone();
        var storeInClone = Transitions(clone, fixture);
        for (int i = Stored + 2; i < Stored + Updates; i++)
        {
            store(i);
            storeInClone(i);
            Assert.Equal(original.Train(), clone.Train(), 12);
        }

        for (int i = 0; i < original.GetNetworks().Count; i++)
        {
            var expected = original.GetNetworks()[i].GetParameters();
            var actual = clone.GetNetworks()[i].GetParameters();
            for (int k = 0; k < expected.Length; k++)
                Assert.True(Math.Abs(expected[k] - actual[k]) < 1e-12, $"{name} network {i} weight {k}: {actual[k]} vs {expected[k]}");
        }
    }
}
