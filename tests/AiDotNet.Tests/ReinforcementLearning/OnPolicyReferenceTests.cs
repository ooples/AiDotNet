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
using AiDotNet.ReinforcementLearning.Agents.A2C;
using AiDotNet.ReinforcementLearning.Agents.A3C;
using AiDotNet.ReinforcementLearning.Agents.DQN;
using AiDotNet.ReinforcementLearning.Agents.PPO;
using AiDotNet.ReinforcementLearning.Agents.REINFORCE;
using AiDotNet.ReinforcementLearning.Environments;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ReinforcementLearning;

/// <summary>
/// Two rollouts and their updates of every policy gradient agent against a float64 PyTorch implementation of its paper
/// (tools/reference-data/on_policy_reference.py), and A3C with several workers.
/// </summary>
public class OnPolicyReferenceTests
{
    private const int StateSize = 3, ActionSize = 2, AgentSeed = 77;

    private static readonly Lazy<JsonElement> Data = new(() =>
    {
        string relative = Path.Combine("tests", "AiDotNet.Tests", "ReinforcementLearning", "ReferenceData", "on_policy_reference.json");
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, relative))) dir = dir.Parent;
        string root = dir?.FullName ?? throw new FileNotFoundException(relative);
        return JsonDocument.Parse(File.ReadAllText(Path.Combine(root, relative))).RootElement;
    });

    private static double[] Values(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static T Shared<T>(T options, int steps) where T : OnPolicyAgentOptions<double>
    {
        options.StateSize = StateSize;
        options.ActionSize = ActionSize;
        options.DiscountFactor = 0.9;
        options.PolicyLearningRate = 0.01;
        options.StepsPerUpdate = steps;
        options.PolicyHiddenLayers = [6];
        options.ValueHiddenLayers = [5];
        options.HiddenActivation = new AiDotNet.ActivationFunctions.TanhActivation<double>();
        options.Seed = 5;
        return options;
    }

    private static OnPolicyAgentBase<double> Create(string name, int steps) => name switch
    {
        "ppo" => new PPOAgent<double>(Shared(new PPOOptions<double> { TrainingEpochs = 2, MiniBatchSize = 3, EntropyCoefficient = 0.02 }, steps)),
        "ppo_continuous" => new PPOAgent<double>(Shared(new PPOOptions<double>
        {
            TrainingEpochs = 2, MiniBatchSize = 4, EntropyCoefficient = 0.02, IsContinuous = true, ValueClipRange = 0.05,
        }, steps)),
        "a2c" => new A2CAgent<double>(Shared(new A2COptions<double> { EntropyCoefficient = 0.01 }, steps)),
        "a2c_separate" => new A2CAgent<double>(Shared(new A2COptions<double>
        {
            EntropyCoefficient = 0.01, IsContinuous = true, ValueLearningRate = 0.02,
        }, steps)),
        "a3c" => new A3CAgent<double>(Shared(new A3COptions<double> { EntropyCoefficient = 0.01 }, steps)),
        "reinforce" => new REINFORCEAgent<double>(Shared(new REINFORCEOptions<double>(), steps)),
        // Episodes of 3, 2 and 3 steps: the sixth step is reached inside the third, which is still played to its end.
        "reinforce_episodes" => new REINFORCEAgent<double>(Shared(new REINFORCEOptions<double>(), steps - 2)),
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };

    private static OnPolicyAgentBase<double> CreateFromFixture(string name, JsonElement fixture)
    {
        var agent = Create(name, fixture.GetProperty("rollout").GetInt32());
        for (int i = 0; i < agent.GetNetworks().Count; i++)
        {
            var weights = Values(fixture.GetProperty("initial").GetProperty(i == 0 ? "policy" : "value"));
            Assert.Equal(weights.Length, agent.GetNetworks()[i].ParameterCount);
            agent.GetNetworks()[i].UpdateParameters(new Vector<double>(weights));
        }

        (typeof(ReinforcementLearningAgentBase<double>).GetField("Random", BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException("The agent's random source was renamed."))
            .SetValue(agent, RandomHelper.CreateSeededRandom(AgentSeed));
        return agent;
    }

    private static void Store(OnPolicyAgentBase<double> agent, JsonElement fixture, int i)
    {
        Vector<double> Row(string field, int width) => new(Values(fixture.GetProperty(field)).Skip(i * width).Take(width).ToArray());
        agent.StoreExperience(
            Row("states", StateSize), Row("actions", ActionSize), Row("rewards", 1)[0], Row("next_states", StateSize),
            fixture.GetProperty("dones")[i].GetBoolean(), fixture.GetProperty("truncated")[i].GetBoolean());
    }

    public static IEnumerable<object[]> Cases()
        => new[] { "ppo", "ppo_continuous", "a2c", "a2c_separate", "a3c", "reinforce", "reinforce_episodes" }.Select(name => new object[] { name });

    [Theory]
    [MemberData(nameof(Cases))]
    public void TwoRollouts_MatchTheReference(string name)
    {
        var fixture = Data.Value.GetProperty(name);
        using var agent = CreateFromFixture(name, fixture);
        var losses = Values(fixture.GetProperty("losses"));
        int rollout = fixture.GetProperty("rollout").GetInt32();
        for (int i = 0; i < losses.Length * rollout; i++)
        {
            Store(agent, fixture, i);
            double loss = agent.Train();
            double expected = i % rollout == rollout - 1 ? losses[i / rollout] : 0.0;
            Assert.True(Math.Abs(loss - expected) < 1e-9, $"{name} step {i}: loss {loss} vs {expected}");
        }

        for (int i = 0; i < agent.GetNetworks().Count; i++)
        {
            string network = i == 0 ? "policy" : "value";
            var expected = Values(fixture.GetProperty("final").GetProperty(network));
            var actual = agent.GetNetworks()[i].GetParameters();
            for (int k = 0; k < expected.Length; k++)
                Assert.True(Math.Abs(expected[k] - actual[k]) < 1e-9, $"{name} {network} weight {k}: {actual[k]} vs {expected[k]}");
        }
    }

    /// <summary>A clone made in the middle of a rollout goes on exactly as the original does.</summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public void CloneInTheMiddle_ContinuesLikeTheOriginal(string name)
    {
        var fixture = Data.Value.GetProperty(name);
        using var original = CreateFromFixture(name, fixture);
        int rollout = fixture.GetProperty("rollout").GetInt32(), half = rollout + rollout / 2;
        for (int i = 0; i < half; i++)
        {
            Store(original, fixture, i);
            original.Train();
        }

        using var clone = (OnPolicyAgentBase<double>)original.Clone();
        for (int i = half; i < 2 * rollout; i++)
        {
            Store(original, fixture, i);
            Store(clone, fixture, i);
            Assert.Equal(original.Train(), clone.Train(), 12);
        }

        Assert.Equal(original.GetParameters().ToArray(), clone.GetParameters().ToArray());
    }

    /// <summary>The published initialization: orthogonal weights with gains of sqrt(2) and 0.01, biases at zero.</summary>
    [Fact]
    public void InitialWeights_AreOrthogonalWithThePublishedGains()
    {
        using var agent = new PPOAgent<double>(new PPOOptions<double> { StateSize = 4, ActionSize = 3, Seed = 1 });

        var weights = agent.GetNetworks()[0].GetParameters();

        // First layer: 4 inputs, 64 units. Its four input rows are orthogonal with norm sqrt(2).
        for (int a = 0; a < 4; a++)
            for (int b = 0; b < 4; b++)
                Assert.Equal(a == b ? 2.0 : 0.0, Enumerable.Range(0, 64).Sum(k => weights[a * 64 + k] * weights[b * 64 + k]), 9);
        Assert.All(Enumerable.Range(4 * 64, 64), i => Assert.Equal(0.0, weights[i]));

        // Policy output: 64 inputs, 3 logits; its columns are orthogonal with norm 0.01.
        int head = 4 * 64 + 64 + 64 * 64 + 64;
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++)
                Assert.Equal(a == b ? 1e-4 : 0.0, Enumerable.Range(0, 64).Sum(k => weights[head + k * 3 + a] * weights[head + k * 3 + b]), 12);
    }

    private static A3COptions<double> A3C(int workers) => new()
    {
        StateSize = 1, ActionSize = 2, NumWorkers = workers, PolicyHiddenLayers = [8], ValueHiddenLayers = [8], Seed = 3,
    };

    private static RLTrainingOptions<double> Bandits(System.Collections.Concurrent.ConcurrentDictionary<int, IEnvironment<double>> created) => new()
    {
        Environment = new DeterministicBanditEnvironment<double>(actionSpaceSize: 2, observationSpaceDimension: 1, maxSteps: 5),
        EnvironmentFactory = worker => created.GetOrAdd(
            worker, _ => new DeterministicBanditEnvironment<double>(actionSpaceSize: 2, observationSpaceDimension: 1, maxSteps: 5)),
        Episodes = 24, MaxStepsPerEpisode = 5, LogFrequency = 0, Seed = 9,
    };

    /// <summary>
    /// Four workers with four environments train the one agent the caller holds, and every episode and step is counted.
    /// </summary>
    [Fact]
    public async Task A3C_WorkersTrainTheSharedAgentInTheirOwnEnvironments()
    {
        using var agent = new A3CAgent<double>(A3C(4));
        var before = agent.GetParameters().ToArray();
        var environments = new System.Collections.Concurrent.ConcurrentDictionary<int, IEnvironment<double>>();
        var options = Bandits(environments);
        int episodes = 0;
        RLTrainingSummary<double>? summary = null;
        options.OnEpisodeComplete = _ => episodes++;
        options.OnTrainingComplete = result => summary = result;

        await new AiModelBuilder<double, Vector<double>, Vector<double>>()
            .ConfigureReinforcementLearning(options).ConfigureModel(agent).BuildAsync();

        Assert.Equal(new[] { 0, 1, 2, 3 }, environments.Keys.OrderBy(k => k));
        Assert.Equal(24, episodes);
        Assert.Equal(24 * 5, summary?.TotalSteps);
        Assert.NotEqual(before, agent.GetParameters().ToArray());
    }

    /// <summary>A failure in a worker reaches the caller instead of ending a thread unseen.</summary>
    [Fact]
    public async Task A3C_WorkerFailureReachesTheCaller()
    {
        using var agent = new A3CAgent<double>(A3C(2));
        var options = Bandits(new());
        options.EnvironmentFactory = _ => throw new TimeoutException("no environment");

        var error = await Assert.ThrowsAnyAsync<Exception>(() => new AiModelBuilder<double, Vector<double>, Vector<double>>()
            .ConfigureReinforcementLearning(options).ConfigureModel(agent).BuildAsync());

        Assert.Contains("no environment", error.ToString());
    }

    [Fact]
    public async Task EnvironmentFactory_IsRejectedForAnAgentWithOneWorker()
    {
        using var agent = new DQNAgent<double>(new DQNOptions<double> { StateSize = 1, ActionSize = 2, HiddenLayers = [4] });

        await Assert.ThrowsAsync<NotSupportedException>(() => new AiModelBuilder<double, Vector<double>, Vector<double>>()
            .ConfigureReinforcementLearning(Bandits(new())).ConfigureModel(agent).BuildAsync());
    }
}
