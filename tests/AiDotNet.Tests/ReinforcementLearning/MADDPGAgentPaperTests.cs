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
using AiDotNet.ReinforcementLearning.Agents.MADDPG;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ReinforcementLearning;

/// <summary>
/// MADDPG against a float64 PyTorch implementation of the paper and the authors' code
/// (tools/reference-data/maddpg_reference.py): the same starting weights, joint steps and random draws give the same losses
/// and the same final weights, target networks included.
/// </summary>
public class MADDPGAgentPaperTests
{
    private const int Agents = 3, StateSize = 3, ActionSize = 2, Stored = 6, Updates = 4;

    private static readonly Lazy<JsonElement> Data = new(() =>
    {
        string relative = Path.Combine("tests", "AiDotNet.Tests", "ReinforcementLearning", "ReferenceData", "maddpg_reference.json");
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, relative))) dir = dir.Parent;
        string root = dir?.FullName ?? throw new FileNotFoundException(relative);
        return JsonDocument.Parse(File.ReadAllText(Path.Combine(root, relative))).RootElement;
    });

    private static double[] Values(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static MADDPGOptions<double> Options(bool discrete) => new()
    {
        NumAgents = Agents, StateSize = StateSize, ActionSize = ActionSize, DiscreteActions = discrete,
        ActorHiddenLayers = [5], CriticHiddenLayers = [5], ActorLearningRate = 0.02, CriticLearningRate = 0.03,
        DiscountFactor = 0.9, TargetUpdateTau = 0.1, BatchSize = 4, ReplayBufferSize = 100, WarmupSteps = 0, TrainFrequency = 1,
        Seed = 5,
    };

    private static MADDPGAgent<double> FromFixture(string name)
    {
        var agent = new MADDPGAgent<double>(Options(name == "discrete"));
        var weights = Values(Data.Value.GetProperty(name).GetProperty("initial"));
        var networks = agent.GetNetworks();
        Assert.Equal(4 * Agents, networks.Count);
        // Policies, critics, then the targets of both.
        for (int half = 0, network = 0; half < 2; half++)
        {
            int read = 0;
            for (int i = 0; i < 2 * Agents; i++, network++)
            {
                ((NeuralNetworkBase<double>)networks[network]).MaterializeParameters();
                int count = (int)networks[network].ParameterCount;
                networks[network].UpdateParameters(new Vector<double>(weights.Skip(read).Take(count).ToArray()));
                read += count;
            }

            Assert.Equal(weights.Length, read);
        }

        (typeof(ReinforcementLearningAgentBase<double>).GetField("Random", BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException("The agent has no random source.")).SetValue(agent, RandomHelper.CreateSeededRandom(77));
        return agent;
    }

    private static void Store(MADDPGAgent<double> agent, string name, int step)
    {
        var fixture = Data.Value.GetProperty(name);
        List<Vector<double>> PerAgent(string key, int size)
        {
            var values = Values(fixture.GetProperty(key));
            return Enumerable.Range(0, Agents)
                .Select(i => new Vector<double>(values.Skip((step * Agents + i) * size).Take(size).ToArray())).ToList();
        }

        agent.StoreMultiAgentExperience(
            PerAgent("states", StateSize), PerAgent("actions", ActionSize), PerAgent("rewards", 1).Select(r => r[0]).ToList(),
            PerAgent("nextStates", StateSize), fixture.GetProperty("done")[step].GetBoolean());
    }

    [Theory]
    [InlineData("continuous")]
    [InlineData("discrete")]
    public void Updates_MatchTheReference(string name)
    {
        using var agent = FromFixture(name);
        for (int i = 0; i < Stored; i++) Store(agent, name, i);
        var losses = Values(Data.Value.GetProperty(name).GetProperty("losses"));
        Assert.Equal(Updates, losses.Length);
        for (int update = 0; update < Updates; update++)
        {
            Store(agent, name, Stored + update);
            double loss = agent.Train();
            Assert.True(Math.Abs(loss - losses[update]) < 1e-9, $"{name} update {update}: loss {loss} vs {losses[update]}");
        }

        var expected = Values(Data.Value.GetProperty(name).GetProperty("final"))
            .Concat(Values(Data.Value.GetProperty(name).GetProperty("targets"))).ToArray();
        var actual = agent.GetNetworks().SelectMany(network => network.GetParameters().ToArray()).ToArray();
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) < 1e-9, $"{name} weight {i}: {actual[i]} vs {expected[i]}");
    }

    /// <summary>A clone and a loaded agent keep the targets, optimizer averages, rewards per agent and random streams.</summary>
    [Theory]
    [InlineData("continuous")]
    [InlineData("discrete")]
    public void CloneAndLoad_ContinueLikeTheOriginal(string name)
    {
        using var agent = FromFixture(name);
        for (int i = 0; i < Stored + 1; i++) Store(agent, name, i);
        agent.Train();
        var clone = Assert.IsType<MADDPGAgent<double>>(agent.Clone());
        var loaded = new MADDPGAgent<double>(Options(name == "discrete"));
        loaded.Deserialize(agent.Serialize());

        foreach (var each in new[] { agent, clone, loaded }) Store(each, name, Stored + 1);
        double loss = agent.Train();
        foreach (var copy in new[] { clone, loaded })
        {
            Assert.Equal(loss, copy.Train(), 12);
            for (int i = 0; i < agent.GetNetworks().Count; i++)
            {
                var expected = agent.GetNetworks()[i].GetParameters();
                var actual = copy.GetNetworks()[i].GetParameters();
                for (int k = 0; k < expected.Length; k++) Assert.Equal(expected[k], actual[k], 12);
            }
        }
    }

    /// <summary>The policies' last layer has no activation of its own: every weight starts as Glorot and Bengio (2010) draw it.</summary>
    [Fact]
    public void InitialWeights_AreGlorotUniform_AndBiasesZero()
    {
        var options = Options(discrete: false);
        options.ActorHiddenLayers = [200];
        using var agent = new MADDPGAgent<double>(options);
        var actor = (NeuralNetworkBase<double>)agent.GetNetworks()[0];
        actor.MaterializeParameters();
        var weights = actor.GetParameters().ToArray();
        double limit = Math.Sqrt(6.0 / (StateSize + 200));
        var first = weights.Take(StateSize * 200).ToArray();

        Assert.True(first.Max(Math.Abs) <= limit);
        Assert.InRange(first.Select(w => w * w).Average(), 0.8 * limit * limit / 3, 1.2 * limit * limit / 3);
        Assert.All(weights.Skip(StateSize * 200).Take(200), bias => Assert.Equal(0.0, bias));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Actions_AreBounded_AndTheJointActionIsEveryAgentsOwn(bool discrete)
    {
        using var agent = new MADDPGAgent<double>(Options(discrete));
        var joint = new Vector<double>(Enumerable.Range(0, Agents * StateSize).Select(i => Math.Sin(i)).ToArray());
        var action = agent.SelectAction(joint, training: false);
        Assert.Equal(Agents * ActionSize, action.Length);
        for (int i = 0; i < Agents; i++)
        {
            var state = joint.GetSubVector(i * StateSize, StateSize);
            var own = agent.SelectActionForAgent(i, state, training: false).ToArray();
            Assert.Equal(own, action.GetSubVector(i * ActionSize, ActionSize).ToArray());
            var explored = agent.SelectActionForAgent(i, state, training: true).ToArray();
            Assert.NotEqual(own, explored);
            Assert.All(explored, value => Assert.InRange(value, discrete ? 0.0 : -1.0, 1.0));
            if (!discrete) continue;
            Assert.Equal(1.0, explored.Sum(), 12);
            Assert.Equal([0.0, 1.0], own.OrderBy(value => value));
        }
    }

    /// <summary>Drawn discrete actions follow the policy: the largest entry is action a with the softmax's probability.</summary>
    [Fact]
    public void DiscreteDraws_FollowTheSoftmaxOfTheOutput()
    {
        using var agent = new MADDPGAgent<double>(Options(discrete: true));
        var state = new Vector<double>([0.4, -1.2, 0.9]);
        var output = agent.GetNetworks()[0].Predict(Tensor<double>.FromVector(state, [1, StateSize])).ToVector();
        double probability = 1.0 / (1.0 + Math.Exp(output[1] - output[0]));
        const int draws = 4000;
        int first = Enumerable.Range(0, draws).Count(_ =>
        {
            var action = agent.SelectActionForAgent(0, state, training: true);
            return action[0] > action[1];
        });

        // Four standard errors.
        Assert.InRange(first / (double)draws, probability - 4 * Math.Sqrt(0.25 / draws), probability + 4 * Math.Sqrt(0.25 / draws));
    }

    [Fact]
    public void AStepOfOneAgent_IsRejectedWhenItIsStored()
    {
        using var agent = new MADDPGAgent<double>(Options(discrete: false));
        var error = Assert.Throws<ArgumentException>(() => agent.StoreExperience(
            new Vector<double>(StateSize), new Vector<double>(ActionSize), 1.0, new Vector<double>(StateSize), true));
        Assert.Contains(nameof(agent.StoreMultiAgentExperience), error.Message);
        Assert.Throws<ArgumentException>(() => agent.StoreMultiAgentExperience([new Vector<double>(StateSize)], [], [], [], true));
    }

    public static IEnumerable<object[]> BadOptions() => new Action<MADDPGOptions<double>>[]
    {
        o => o.NumAgents = 0, o => o.ExplorationNoise = -1.0, o => o.MaxGradientNorm = double.NaN,
        o => o.PolicyRegularization = -1.0, o => o.GumbelTemperature = 0.0, o => o.ActorLearningRate = 0.0,
    }.Select(change => new object[] { change });

    [Theory]
    [MemberData(nameof(BadOptions))]
    public void OptionsItCannotUse_AreRejected(Action<MADDPGOptions<double>> change)
    {
        var options = Options(discrete: false);
        change(options);
        Assert.Throws<ArgumentOutOfRangeException>(() => new MADDPGAgent<double>(options));
    }

    /// <summary>A team environment through the builder: each agent is paid for showing the sign it sees.</summary>
    [Fact]
    public async Task Builder_TrainsTheTeam()
    {
        var agent = new MADDPGAgent<double>(new MADDPGOptions<double>
        {
            NumAgents = 2, StateSize = 1, ActionSize = 1, ActorHiddenLayers = [16], CriticHiddenLayers = [32],
            DiscountFactor = 0.0, BatchSize = 64, WarmupSteps = 100, TrainFrequency = 1, ExplorationNoise = 0.4, Seed = 3,
        });
        var result = await new AiModelBuilder<double, Vector<double>, Vector<double>>()
            .ConfigureReinforcementLearning(new RLTrainingOptions<double>
            {
                Environment = new ShowTheSign(), Episodes = 100, MaxStepsPerEpisode = 10, LogFrequency = 0,
            })
            .ConfigureModel(agent)
            .BuildAsync();

        foreach (var (first, second) in new[] { (1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0) })
        {
            var action = result.Predict(new Vector<double>([first, second]));
            Assert.True(action[0] * first > 0.3 && action[1] * second > 0.3, $"({first}, {second}) gave ({action[0]}, {action[1]})");
        }
    }

    private sealed class ShowTheSign : IEnvironment<double>
    {
        private Random _random = RandomHelper.CreateSeededRandom(9);
        private Vector<double> _state = new(2);
        private int _step;

        public int ObservationSpaceDimension => 2;

        public int ActionSpaceSize => 2;

        public bool IsContinuousActionSpace => true;

        private Vector<double> Draw() => _state = new Vector<double>([_random.Next(2) * 2 - 1, _random.Next(2) * 2 - 1]);

        public Vector<double> Reset()
        {
            _step = 0;
            return Draw();
        }

        public (Vector<double> NextState, double Reward, bool Done, Dictionary<string, object> Info) Step(Vector<double> action)
        {
            double reward = _state[0] * action[0] + _state[1] * action[1];
            return (Draw(), reward, ++_step == 10, new Dictionary<string, object>());
        }

        public void Seed(int seed) => _random = RandomHelper.CreateSeededRandom(seed);

        public void Close()
        {
        }
    }
}
