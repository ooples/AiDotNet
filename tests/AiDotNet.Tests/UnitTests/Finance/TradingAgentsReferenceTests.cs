using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.Enums;
using AiDotNet.Finance.Trading.Agents;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using static AiDotNet.Tests.UnitTests.Finance.FinancialAgentTestKit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// The update rules of FinancialDQNAgent, FinancialA2CAgent and MarketMakingAgent against float64 PyTorch restatements of
/// their papers and Stable-Baselines3 (tools/reference-data/trading_agents_reference.py): the same starting weights,
/// transitions and replay draws give the same losses and the same final weights, target networks included.
/// FinancialPPOAgent and FinancialSACAgent have theirs in PpoReferenceTests and SacReferenceTests.
/// </summary>
public sealed class TradingAgentsReferenceTests
{
    private const int StateSize = 3, ActionSize = 3, Stored = 6, Updates = 5, Seed = 5;
    private const double Tolerance = 1e-9;

    private static readonly Lazy<JsonElement> Data = new(() =>
    {
        string relative = Path.Combine("tests", "AiDotNet.Tests", "UnitTests", "Finance", "ReferenceData", "trading_agents_reference.json");
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, relative))) dir = dir.Parent;
        string root = dir?.FullName ?? throw new FileNotFoundException(relative);
        return JsonDocument.Parse(File.ReadAllText(Path.Combine(root, relative))).RootElement;
    });

    private static double[] Values(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static Vector<double> Row(double[] data, int i, int width) => new(data.Skip(i * width).Take(width).ToArray());

    private static T Shared<T>(T options) where T : TradingAgentOptions<double>
    {
        options.StateSize = StateSize;
        options.ActionSize = ActionSize;
        options.LearningRate = 0.01;
        options.DiscountFactor = 0.9;
        options.BatchSize = 4;
        options.ReplayBufferSize = 100;
        options.WarmupSteps = 0;
        options.Seed = Seed;
        return options;
    }

    // Loads the fixture's starting weights; the networks size themselves on their first input.
    private static void Load(TradingAgentBase<double> agent, JsonElement fixture)
    {
        agent.SelectAction(Row(Values(fixture.GetProperty("states")), 0, StateSize), training: false);
        var weights = InLayout(agent, fixture.GetProperty("initial"));
        Assert.Equal(agent.ParameterCount, weights.Length);
        agent.SetParameters(new Vector<double>(weights));
    }

    // The agent's flat parameter vector, network by network as GetParameterStateChunks lays it out.
    private static double[] InLayout(TradingAgentBase<double> agent, JsonElement networks)
        => agent.GetParameterStateChunks()
            .Select(chunk => chunk.StableId.Substring(chunk.StableId.IndexOf("::_", StringComparison.Ordinal) + 3).Split('/', '.', ':')[0])
            .Distinct().SelectMany(name => Values(networks.GetProperty(name))).ToArray();

    private static void AssertFinalWeights(string name, TradingAgentBase<double> agent, JsonElement fixture)
    {
        var expected = InLayout(agent, fixture.GetProperty("final"));
        var actual = agent.GetParameters();
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) < Tolerance, $"{name}: parameter {i}: {actual[i]} vs {expected[i]}");
    }

    private static void AssertReplayUpdates(string name, TradingAgentBase<double> agent)
    {
        var fixture = Data.Value.GetProperty(name);
        Load(agent, fixture);
        var states = Values(fixture.GetProperty("states"));
        var actions = Values(fixture.GetProperty("actions"));
        var rewards = Values(fixture.GetProperty("rewards"));
        var next = Values(fixture.GetProperty("next_states"));
        var dones = fixture.GetProperty("dones").EnumerateArray().Select(v => v.GetBoolean()).ToArray();
        void Store(int i) => agent.StoreExperience(
            Row(states, i, StateSize), Row(actions, i, ActionSize), rewards[i], Row(next, i, StateSize), dones[i]);

        for (int i = 0; i < Stored; i++) Store(i);
        var losses = Values(fixture.GetProperty("losses"));
        Assert.Equal(Updates, losses.Length);
        for (int update = 0; update < Updates; update++)
        {
            Store(Stored + update);
            double loss = agent.Train();
            Assert.True(Math.Abs(loss - losses[update]) < Tolerance * Math.Max(1.0, Math.Abs(losses[update])),
                $"{name} update {update}: loss {loss} vs {losses[update]}");
        }

        AssertFinalWeights(name, agent, fixture);
    }

    // Plain TradingAgentOptions, as an application that has no agent-specific options passes, and DQN's own.
    [Theory]
    [InlineData("dqn", false)]
    [InlineData("dqn", true)]
    [InlineData("dqn_double", true)]
    [InlineData("dqn_large_errors", false)]
    public void DqnUpdates_MatchThePaper(string name, bool ownOptions)
    {
        var options = Shared(ownOptions
            ? new FinancialDQNAgentOptions<double> { UseDoubleDQN = Data.Value.GetProperty(name).GetProperty("double").GetBoolean() }
            : new TradingAgentOptions<double>());
        options.HiddenLayers = new[] { 8 };
        options.TargetUpdateFrequency = 2;
        using var agent = new FinancialDQNAgent<double>(Arch(StateSize, ActionSize), options);
        AssertReplayUpdates(name, agent);
    }

    [Fact]
    public void MarketMakingUpdates_MatchDdpg()
    {
        var options = Shared(new MarketMakingOptions<double>());
        options.HiddenLayers = new[] { 6 };
        options.Tau = 0.1;
        options.MaxPositionSize = 1000.0; // the reference's policy is unbounded
        using var agent = new MarketMakingAgent<double>(Arch(StateSize, ActionSize), options);
        AssertReplayUpdates("market_making", agent);
    }

    [Theory]
    [InlineData("a2c")]
    [InlineData("a2c_two_streams")]
    public void A2CUpdates_MatchStableBaselines3(string name)
    {
        var fixture = Data.Value.GetProperty(name);
        var options = Shared(new FinancialA2CAgentOptions<double>
        {
            NSteps = fixture.GetProperty("steps").GetInt32(),
            NumEnvironments = fixture.GetProperty("streams").GetInt32(),
        });
        options.EntropyCoefficient = 0.01;
        options.ValueCoefficient = 0.5;
        var actorArchitecture = Arch(StateSize, ActionSize);
        var criticArchitecture = Arch(StateSize, 1);
        AddLayers(actorArchitecture, 8, ActionSize);
        AddLayers(criticArchitecture, 6, 1);
        using var agent = new FinancialA2CAgent<double>(actorArchitecture, criticArchitecture, options);
        Load(agent, fixture);

        var states = Values(fixture.GetProperty("states"));
        var actions = Values(fixture.GetProperty("actions"));
        var rewards = Values(fixture.GetProperty("rewards"));
        var next = Values(fixture.GetProperty("next_states"));
        var dones = fixture.GetProperty("dones").EnumerateArray().Select(v => v.GetBoolean()).ToArray();
        var losses = Values(fixture.GetProperty("losses"));
        int rollout = options.NSteps * options.NumEnvironments;
        Assert.Equal(losses.Length * rollout, rewards.Length);
        for (int update = 0; update < losses.Length; update++)
        {
            for (int i = update * rollout; i < (update + 1) * rollout; i++)
            {
                var state = Row(states, i, StateSize);
                agent.StoreExperience(state, SampleActionForIndex(agent, state, ArgMax(Row(actions, i, ActionSize))),
                    rewards[i], Row(next, i, StateSize), dones[i]);
            }

            double loss = agent.Train();
            Assert.True(Math.Abs(loss - losses[update]) < Tolerance, $"{name} update {update}: loss {loss} vs {losses[update]}");
        }

        AssertFinalWeights(name, agent, fixture);
    }

    private static void AddLayers(NeuralNetworkArchitecture<double> architecture, int hidden, int outputs)
    {
        architecture.Layers.Add(new AiDotNet.NeuralNetworks.Layers.DenseLayer<double>(
            hidden, (AiDotNet.Interfaces.IActivationFunction<double>)new AiDotNet.ActivationFunctions.ReLUActivation<double>()));
        architecture.Layers.Add(new AiDotNet.NeuralNetworks.Layers.DenseLayer<double>(
            outputs, (AiDotNet.Interfaces.IActivationFunction<double>)new AiDotNet.ActivationFunctions.IdentityActivation<double>()));
    }

    [Fact]
    public void ValueCoefficient_WeighsTheCriticInTheA2CUpdate()
    {
        double[] Train(double coefficient)
        {
            var options = Shared(new FinancialA2CAgentOptions<double> { NSteps = 4, ValueCoefficient = coefficient });
            options.HiddenLayers = new[] { 6 };
            using var agent = new FinancialA2CAgent<double>(Arch(StateSize, ActionSize), Arch(StateSize, 1), options);
            for (int i = 0; i < 4; i++)
            {
                var state = State(StateSize, salt: i);
                agent.StoreExperience(state, SampleActionForIndex(agent, state, i % ActionSize), 1.0 + i, State(StateSize, salt: i + 1), done: false);
            }

            agent.Train();
            return agent.GetParameters().ToArray();
        }

        Assert.NotEqual(Train(0.5), Train(0.05));
    }

    // Plain options carry no PPO section; their BatchSize must still reach PPO's minibatches, here by its limit.
    [Fact]
    public void Ppo_ReadsTheBatchSizeOfPlainOptions()
    {
        var options = Shared(new TradingAgentOptions<double>());
        options.BatchSize = new FinancialPPOAgentOptions<double>().RolloutLength + 1;
        Assert.Throws<ArgumentOutOfRangeException>(
            () => new FinancialPPOAgent<double>(Arch(StateSize, ActionSize), Arch(StateSize, 1), options));
    }

    [Fact]
    public void PpoOptionsCopy_KeepsThePrivilegedCriticInputSize()
        => Assert.Equal(3, new FinancialPPOAgentOptions<double>(
            new FinancialPPOAgentOptions<double> { PrivilegedCriticInputSize = 3 }).PrivilegedCriticInputSize);

    [Fact]
    public void AnAgent_LeavesTheCallersOptionsAsTheyAre()
    {
        var options = Shared(new TradingAgentOptions<double>());
        options.LossFunction = null;
        using var agent = new FinancialDQNAgent<double>(Arch(StateSize, ActionSize), options);
        Assert.Null(options.LossFunction);
    }

    // Plain options learn the temperature. Stepping on alpha itself crossed zero after 1 / LearningRate updates and threw.
    [Fact]
    public void Sac_WithPlainOptions_KeepsItsTemperaturePositive()
    {
        var options = Shared(new TradingAgentOptions<double>());
        options.HiddenLayers = new[] { 8 };
        options.LearningRate = 0.05;
        using var agent = new FinancialSACAgent<double>(Arch(StateSize, 2 * ActionSize), Arch(StateSize + ActionSize, 1), options);
        for (int i = 0; i < 16; i++)
        {
            var state = State(StateSize, salt: i);
            agent.StoreExperience(state, agent.SelectAction(state), 0.001, State(StateSize, salt: i + 1), done: false);
        }

        for (int update = 0; update < 60; update++) agent.Train();
        double alpha = agent.GetMetrics()["Alpha"];
        Assert.InRange(alpha, 1e-6, 0.9);
    }

    // A file from before the logarithm was learned has no such entry, its value is the temperature itself, and its stored
    // SAC options say so.
    [Fact]
    public void Sac_ReadsTheTemperatureOfAnOlderFile()
    {
        FinancialSACAgent<double> Agent()
        {
            var options = Shared(new TradingAgentOptions<double>());
            options.HiddenLayers = new[] { 4 };
            var made = new FinancialSACAgent<double>(Arch(StateSize, 2 * ActionSize), Arch(StateSize + ActionSize, 1), options);
            made.SelectAction(State(StateSize, salt: 0), training: false);
            return made;
        }

        using var agent = Agent();
        double[] start = agent.GetParameters().ToArray();
        byte[] FileWith(int slot, double value)
        {
            var values = (double[])start.Clone();
            values[slot] = value;
            agent.SetParameters(new Vector<double>(values));
            return agent.Serialize();
        }

        double before = agent.GetMetrics()["Alpha"];
        int temperature = Enumerable.Range(0, start.Length).Single(i =>
        {
            var values = (double[])start.Clone();
            values[i] += 0.5;
            agent.SetParameters(new Vector<double>(values));
            return agent.GetMetrics()["Alpha"] != before;
        });

        using var current = Agent();
        current.Deserialize(FileWith(temperature, 0.5));
        Assert.Equal(Math.Exp(0.5), current.GetMetrics()["Alpha"], 12);

        var saved = (FinancialSACAgentOptions<double>)typeof(FinancialSACAgent<double>)
            .GetField("_sacOptions", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!.GetValue(agent)!;
        saved.TemperatureParameter = SacTemperatureParameter.Alpha;
        byte[] olderFile = WithoutEntry(FileWith(temperature, 0.5), "FinancialSACAgent.$temperature");
        double[] action = agent.SelectAction(State(StateSize, salt: 3), training: false).ToArray();

        using var older = Agent();
        older.Deserialize(olderFile);
        Assert.Equal(0.5, older.GetMetrics()["Alpha"], 12);
        Assert.Equal(action, older.SelectAction(State(StateSize, salt: 3), training: false).ToArray());

        // Saved again, it is a current file, and it trains on with a positive temperature.
        using var again = Agent();
        again.Deserialize(older.Serialize());
        Assert.Equal(0.5, again.GetMetrics()["Alpha"], 12);
        for (int i = 0; i < 16; i++)
        {
            var state = State(StateSize, salt: i);
            older.StoreExperience(state, older.SelectAction(state), 0.001, State(StateSize, salt: i + 1), done: false);
        }

        for (int update = 0; update < 5; update++) older.Train();
        Assert.InRange(older.GetMetrics()["Alpha"], 1e-6, 1.0);
        Assert.NotEqual(0.5, older.GetMetrics()["Alpha"]);

        using var refused = Agent();
        Assert.Throws<InvalidDataException>(
            () => refused.Deserialize(WithoutEntry(FileWith(temperature, -0.5), "FinancialSACAgent.$temperature")));
    }

    // Renames a state entry, so that a reader finds none of that name.
    private static byte[] WithoutEntry(byte[] file, string name)
    {
        byte[] wanted = System.Text.Encoding.UTF8.GetBytes(name);
        var changed = (byte[])file.Clone();
        int found = 0;
        for (int i = 0; i + wanted.Length <= file.Length; i++)
        {
            if (!file.Skip(i).Take(wanted.Length).SequenceEqual(wanted)) continue;
            changed[i] = (byte)'_';
            found++;
        }

        Assert.Equal(1, found);
        return changed;
    }

    [Fact]
    public void MarketMaking_NamesTheSizesWhenAFileHasOthers()
    {
        MarketMakingAgent<double> Agent(params int[] hidden)
        {
            var options = Shared(new MarketMakingOptions<double>());
            options.HiddenLayers = hidden;
            var made = new MarketMakingAgent<double>(Arch(StateSize, ActionSize), options);
            made.SelectAction(State(StateSize, salt: 0), training: false);
            return made;
        }

        using var saved = Agent(6, 5);
        using var other = Agent(9, 7);
        var refusal = Assert.Throws<InvalidDataException>(() => other.Deserialize(saved.Serialize()));
        Assert.Contains("HiddenLayers [9, 7]", refusal.Message);
        Assert.Contains("[64, 64]", refusal.Message);
    }

    [Fact]
    public void Defaults_FollowThePapers()
    {
        var dqn = new FinancialDQNAgentOptions<double>();
        Assert.Equal(0.00025, dqn.LearningRate);
        Assert.Equal(32, dqn.BatchSize);
        Assert.Equal(1_000_000, dqn.ReplayBufferSize);
        Assert.Equal(50_000, dqn.WarmupSteps);
        Assert.Equal(10_000, dqn.TargetUpdateFrequency);
        Assert.Equal(0.1, dqn.EpsilonEnd);
        Assert.Equal(0.1, Math.Pow(dqn.EpsilonDecay, 1_000_000), 6);
        Assert.False(dqn.UseDoubleDQN);

        Assert.Equal(0.0007, new FinancialA2CAgentOptions<double>().LearningRate);

        var marketMaking = new MarketMakingOptions<double>();
        Assert.Equal(0.001, marketMaking.Tau);
        Assert.Equal(1_000_000, marketMaking.ReplayBufferSize);
        Assert.Equal(new[] { 400, 300 }, marketMaking.HiddenLayers);
        Assert.Equal(0.001, marketMaking.LearningRate);
    }
}

/// <summary>
/// Every trading agent learns the best policy of a market whose best policy is known: a price move of +1 or -1 repeats
/// with probability 0.9, so holding the direction of the last move earns 0.8 per step, which no policy beats, and a
/// policy that ignores the state earns 0.
/// </summary>
public sealed class TradingAgentsKnownBestPolicyTests
{
    private const double RepeatProbability = 0.9;
    private const double BestReward = (2.0 * RepeatProbability) - 1.0;

    /// <summary>The market; its state is the last two moves.</summary>
    private sealed class TrendMarket
    {
        private readonly Random _random;
        private double _previous = 1.0, _current = 1.0;

        public TrendMarket(int seed) => _random = new Random(seed);

        public Vector<double> State => new(new[] { _current, _previous });

        public double Step(double position)
        {
            double next = _random.NextDouble() < RepeatProbability ? _current : -_current;
            (_previous, _current) = (_current, next);
            return position * next;
        }
    }

    // One-hot hold, buy, sell; or one continuous position, limited to 1.
    private static double Position(Vector<double> action) => action.Length == 1
        ? Math.Max(-1.0, Math.Min(1.0, action[0]))
        : ArgMax(action) switch { 1 => 1.0, 2 => -1.0, _ => 0.0 };

    private static double AverageGreedyReward(TradingAgentBase<double> agent)
    {
        const int steps = 2000;
        var market = new TrendMarket(seed: 1001);
        double total = 0.0;
        for (int i = 0; i < steps; i++) total += market.Step(Position(agent.SelectAction(market.State, training: false)));
        return total / steps;
    }

    private static (TradingAgentOptions<double> Options, int Steps) Setting(FinancialAgentKind kind)
    {
        var options = Options(kind, stateSize: 2, actionSize: kind is Sac or MarketMaking ? 1 : 3, seed: 11);
        options.HiddenLayers = new[] { 32, 32 };
        options.DiscountFactor = 0.9;
        options.BatchSize = 32;
        options.ReplayBufferSize = 10000;
        options.WarmupSteps = 64;
        options.LearningRate = 0.003;
        switch (options)
        {
            case FinancialDQNAgentOptions<double> dqn:
                dqn.LearningRate = 0.001;
                dqn.TargetUpdateFrequency = 50;
                dqn.EpsilonDecay = 0.995;
                return (dqn, 1500);
            case FinancialA2CAgentOptions<double> a2c:
                a2c.LearningRate = 0.01;
                a2c.NSteps = 8;
                return (a2c, 6000);
            case FinancialPPOAgentOptions<double> ppo:
                ppo.RolloutLength = 256;
                return (ppo, 2560);
            case MarketMakingOptions<double> marketMaking:
                marketMaking.Tau = 0.01;
                return (marketMaking, 1500);
            default:
                options.Tau = 0.01;
                return (options, 1500);
        }
    }

    [Theory]
    [InlineData(Dqn)]
    [InlineData(A2C)]
    [InlineData(Ppo)]
    [InlineData(Sac)]
    [InlineData(MarketMaking)]
    public void Agent_LearnsTheBestPolicyOfATrendingMarket(FinancialAgentKind kind)
    {
        var (options, steps) = Setting(kind);
        using var agent = Create(kind, options);

        var market = new TrendMarket(seed: 7);
        for (int i = 0; i < steps; i++)
        {
            var state = market.State;
            var action = agent.SelectAction(state, training: true);
            double reward = market.Step(Position(action));
            agent.StoreExperience(state, action, reward, market.State, done: false);
            agent.Train();
        }

        double trained = AverageGreedyReward(agent);
        Assert.True(trained > 0.8 * BestReward,
            $"{kind} earns {trained:F3} per step after {steps} steps; the best policy earns {BestReward:F3} and one that ignores the state 0.");
    }
}
