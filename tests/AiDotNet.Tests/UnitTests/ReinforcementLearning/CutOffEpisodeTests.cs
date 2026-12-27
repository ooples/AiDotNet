using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.Finance.Trading.Agents;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.ReinforcementLearning;
using AiDotNet.ReinforcementLearning.Agents;
using AiDotNet.ReinforcementLearning.Agents.A3C;
using AiDotNet.ReinforcementLearning.Agents.AdvancedRL;
using AiDotNet.ReinforcementLearning.Agents.DoubleQLearning;
using AiDotNet.ReinforcementLearning.Agents.Dreamer;
using AiDotNet.ReinforcementLearning.Agents.EligibilityTraces;
using AiDotNet.ReinforcementLearning.Agents.ExpectedSARSA;
using AiDotNet.ReinforcementLearning.Agents.MonteCarlo;
using AiDotNet.ReinforcementLearning.Agents.NStepQLearning;
using AiDotNet.ReinforcementLearning.Agents.NStepSARSA;
using AiDotNet.ReinforcementLearning.Agents.SARSA;
using AiDotNet.ReinforcementLearning.Agents.TabularQLearning;
using AiDotNet.ReinforcementLearning.ReplayBuffers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.UnitTests.Finance;
using Xunit;

namespace AiDotNet.Tests.UnitTests.ReinforcementLearning;

/// <summary>
/// A time limit cuts an episode off in a state that still has a value (Pardo et al. 2018, "Time Limits in Reinforcement
/// Learning"; Gymnasium's terminated and truncated). Every agent that learns from the value of the next state must keep it
/// after a truncation, and drop it only after a termination.
/// </summary>
public class CutOffEpisodeTests
{
    private const double Gamma = 0.9;
    private const double Rate = 0.5;

    // One-hot, so that the linear agents have one weight for each state and action.
    private static readonly Vector<double> S0 = Vec(1.0, 0.0, 0.0);
    private static readonly Vector<double> S1 = Vec(0.0, 1.0, 0.0);
    private static readonly Vector<double> S2 = Vec(0.0, 0.0, 1.0);
    private static readonly Vector<double> First = Vec(1.0, 0.0);
    private static readonly Vector<double> Second = Vec(0.0, 1.0);

    private static Vector<double> Vec(params double[] values) => new(values);

    private static object Member(object owner, string name)
    {
        const BindingFlags flags = BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public;
        return owner.GetType().GetField(name, flags)?.GetValue(owner)
            ?? owner.GetType().GetProperty(name, flags)?.GetValue(owner)
            ?? throw new InvalidOperationException($"{owner.GetType().Name} has no {name}.");
    }

    private static object Call(object owner, string name, params object?[] arguments)
        => (owner.GetType().GetMethod(name, BindingFlags.Instance | BindingFlags.Static | BindingFlags.NonPublic)
                ?? throw new InvalidOperationException($"{owner.GetType().Name} has no {name}.")).Invoke(owner, arguments)
            ?? throw new InvalidOperationException($"{name} returned nothing.");

    private static string Key(object agent, Vector<double> state)
        => (string)Call(agent, agent.GetType().GetMethod("GetStateKey", BindingFlags.Instance | BindingFlags.Static | BindingFlags.NonPublic) is null
            ? "VectorToStateKey" : "GetStateKey", state);

    private static double Q(object agent, Vector<double> state, int action, string table = "_qTable")
        => ((Dictionary<string, Dictionary<int, double>>)Member(agent, table))[Key(agent, state)][action];

    private static double Weight(object agent, int state, int action) => ((Matrix<double>)Member(agent, "_weights"))[action, state];

    private static double Learned(object agent, Vector<double> state, int action)
        => agent is LinearQLearningAgent<double> or LinearSARSAAgent<double>
            ? Weight(agent, Enumerable.Range(0, state.Length).Single(i => state[i] == 1.0), action)
            : Q(agent, state, action);

    /// <summary>The agents that keep one value for each state and action. None of them explores here.</summary>
    private static ReinforcementLearningAgentBase<double> Create(string name) => name switch
    {
        "Q" => new TabularQLearningAgent<double>(new TabularQLearningOptions<double>
            { StateSize = 3, ActionSize = 2, LearningRate = Rate, DiscountFactor = Gamma, EpsilonStart = 0.0, EpsilonEnd = 0.0, Seed = 1 }),
        "SARSA" => new SARSAAgent<double>(new SARSAOptions<double>
            { StateSize = 3, ActionSize = 2, LearningRate = Rate, DiscountFactor = Gamma, EpsilonStart = 0.0, EpsilonEnd = 0.0, Seed = 1 }),
        "ExpectedSARSA" => new ExpectedSARSAAgent<double>(new ExpectedSARSAOptions<double>(stateSize: 3, actionSize: 2)
            { LearningRate = Rate, DiscountFactor = Gamma, EpsilonStart = 0.0, EpsilonEnd = 0.0, Seed = 1 }),
        "NStepQ" => new NStepQLearningAgent<double>(new NStepQLearningOptions<double>
            { StateSize = 3, ActionSize = 2, NSteps = 3, LearningRate = Rate, DiscountFactor = Gamma, EpsilonStart = 0.0, EpsilonEnd = 0.0, Seed = 1 }),
        "NStepSARSA" => new NStepSARSAAgent<double>(new NStepSARSAOptions<double>
            { StateSize = 3, ActionSize = 2, NSteps = 3, LearningRate = Rate, DiscountFactor = Gamma, EpsilonStart = 0.0, EpsilonEnd = 0.0, Seed = 1 }),
        "Watkins" => new WatkinsQLambdaAgent<double>(new WatkinsQLambdaOptions<double>
            { StateSize = 3, ActionSize = 2, LearningRate = Rate, DiscountFactor = Gamma, EpsilonStart = 0.0, EpsilonEnd = 0.0, Seed = 1 }),
        "SARSALambda" => new SARSALambdaAgent<double>(new SARSALambdaOptions<double>
            { StateSize = 3, ActionSize = 2, LearningRate = Rate, DiscountFactor = Gamma, EpsilonStart = 0.0, EpsilonEnd = 0.0, Seed = 1 }),
        "LinearQ" => new LinearQLearningAgent<double>(new LinearQLearningOptions<double>
            { FeatureSize = 3, ActionSize = 2, LearningRate = Rate, DiscountFactor = Gamma, EpsilonStart = 0.0, EpsilonEnd = 0.0, Seed = 1 }),
        "LinearSARSA" => new LinearSARSAAgent<double>(new LinearSARSAOptions<double>
            { FeatureSize = 3, ActionSize = 2, LearningRate = Rate, DiscountFactor = Gamma, EpsilonStart = 0.0, EpsilonEnd = 0.0, Seed = 1 }),
        "FirstVisit" => new FirstVisitMonteCarloAgent<double>(new MonteCarloOptions<double>
            { StateSize = 3, ActionSize = 2, DiscountFactor = Gamma, EpsilonStart = 0.0, EpsilonEnd = 0.0, Seed = 1 }),
        "EveryVisit" => new EveryVisitMonteCarloAgent<double>(new MonteCarloOptions<double>
            { StateSize = 3, ActionSize = 2, DiscountFactor = Gamma, EpsilonStart = 0.0, EpsilonEnd = 0.0, Seed = 1 }),
        "OnPolicy" => new OnPolicyMonteCarloAgent<double>(new OnPolicyMonteCarloOptions<double>
            { StateSize = 3, ActionSize = 2, DiscountFactor = Gamma, EpsilonStart = 0.0, EpsilonEnd = 0.0, Seed = 1 }),
        "OffPolicy" => new OffPolicyMonteCarloAgent<double>(new OffPolicyMonteCarloOptions<double>
            { StateSize = 3, ActionSize = 2, DiscountFactor = Gamma, BehaviorEpsilon = 0.0, Seed = 1 }),
        "ExploringStarts" => new MonteCarloExploringStartsAgent<double>(new MonteCarloExploringStartsOptions<double>
            { StateSize = 3, ActionSize = 2, DiscountFactor = Gamma, Seed = 1 }),
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, "Unknown agent."),
    };

    /// <summary>
    /// S1 has been worth something. Then S0 leads to S1 with reward 1 and the time limit strikes: the target is
    /// 1 + gamma Q(S1), and 1 alone when the episode really ended there. A Monte Carlo agent takes the whole target over.
    /// </summary>
    [Theory]
    [InlineData("Q", Rate)]
    [InlineData("SARSA", Rate)]
    [InlineData("ExpectedSARSA", Rate)]
    [InlineData("NStepQ", Rate)]
    [InlineData("NStepSARSA", Rate)]
    [InlineData("Watkins", Rate)]
    [InlineData("SARSALambda", Rate)]
    [InlineData("LinearQ", Rate)]
    [InlineData("LinearSARSA", Rate)]
    [InlineData("FirstVisit", 1.0)]
    [InlineData("EveryVisit", 1.0)]
    [InlineData("OnPolicy", 1.0)]
    [InlineData("OffPolicy", 1.0)]
    [InlineData("ExploringStarts", 1.0)]
    public void AValueTable_KeepsTheNextStatesValueAfterATruncationOnly(string name, double rate)
    {
        foreach (bool truncated in new[] { true, false })
        {
            using var agent = Create(name);
            agent.StoreExperience(S1, First, 10.0, S2, terminated: true, truncated: false);
            agent.ResetEpisode();
            double next = Learned(agent, S1, 0);
            Assert.Equal(rate * 10.0, next, 9);

            agent.StoreExperience(S0, First, 1.0, S1, terminated: !truncated, truncated: truncated);
            agent.ResetEpisode();

            Assert.Equal(rate * (truncated ? 1.0 + Gamma * next : 1.0), Learned(agent, S0, 0), 9);
        }
    }

    /// <summary>The agents that wait for later rewards carry the value back to every step that was still waiting.</summary>
    [Theory]
    [InlineData("NStepQ", Rate)]
    [InlineData("NStepSARSA", Rate)]
    [InlineData("FirstVisit", 1.0)]
    [InlineData("EveryVisit", 1.0)]
    [InlineData("OnPolicy", 1.0)]
    [InlineData("OffPolicy", 1.0)]
    [InlineData("ExploringStarts", 1.0)]
    public void ATruncation_ReachesEveryPendingStep(string name, double rate)
    {
        using var agent = Create(name);
        agent.StoreExperience(S1, First, 10.0, S2, terminated: true, truncated: false);
        agent.ResetEpisode();
        double next = Learned(agent, S1, 0);

        agent.StoreExperience(S0, First, 1.0, S2, terminated: false, truncated: false);
        agent.StoreExperience(S2, Second, 2.0, S1, terminated: false, truncated: true);
        agent.ResetEpisode();

        double last = 2.0 + Gamma * next;
        Assert.Equal(rate * last, Learned(agent, S2, 1), 9);
        Assert.Equal(rate * (1.0 + Gamma * last), Learned(agent, S0, 0), 9);
    }

    [Fact]
    public void EpsilonGreedyValue_WeighsTheBestActionAgainstTheAverage()
    {
        Assert.Equal(10.0, RLTensorOps.EpsilonGreedyValue(Vec(0.0, 10.0), 0.0), 12);
        Assert.Equal(7.5, RLTensorOps.EpsilonGreedyValue(Vec(0.0, 10.0), 0.5), 12);
    }

    [Fact]
    public void DoubleQLearning_KeepsTheNextStatesValueAfterATruncation()
    {
        using var agent = new DoubleQLearningAgent<double>(new DoubleQLearningOptions<double>
            { StateSize = 3, ActionSize = 2, LearningRate = Rate, DiscountFactor = Gamma, EpsilonStart = 0.0, EpsilonEnd = 0.0, Seed = 1 });
        for (int i = 0; i < 200; i++)
        {
            agent.StoreExperience(S1, First, 10.0, S2, terminated: true, truncated: false);
            agent.ResetEpisode();
        }

        agent.StoreExperience(S0, First, 1.0, S1, terminated: false, truncated: true);

        // One of the two tables was updated, toward 1 + 0.9 * 10.
        Assert.Equal(Rate * 10.0, Q(agent, S0, 0, "_qTable1") + Q(agent, S0, 0, "_qTable2"), 6);
    }

    [Fact]
    public void TabularActorCritic_KeepsTheNextStatesValueAfterATruncation()
    {
        using var agent = new TabularActorCriticAgent<double>(new TabularActorCriticOptions<double>
            { StateSize = 3, ActionSize = 2, CriticLearningRate = Rate, DiscountFactor = Gamma, Seed = 1 });
        agent.StoreExperience(S1, First, 10.0, S2, terminated: true, truncated: false);
        agent.StoreExperience(S0, First, 1.0, S1, terminated: false, truncated: true);

        var values = (Dictionary<string, double>)Member(agent, "_valueTable");
        Assert.Equal(5.0, values[Key(agent, S1)], 9);
        Assert.Equal(Rate * (1.0 + Gamma * 5.0), values[Key(agent, S0)], 9);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void LeastSquaresAgents_KeepTheNextStatesValueAfterATruncation(bool iterates)
    {
        using ReinforcementLearningAgentBase<double> agent = iterates
            ? new LSPIAgent<double>(new LSPIOptions<double> { FeatureSize = 3, ActionSize = 2, RegularizationParam = 1e-6, DiscountFactor = Gamma, Seed = 1 })
            : new LSTDAgent<double>(new LSTDOptions<double> { FeatureSize = 3, ActionSize = 2, RegularizationParam = 1e-6, DiscountFactor = Gamma, Seed = 1 });
        agent.StoreExperience(S1, First, 10.0, S2, terminated: true, truncated: false);
        agent.StoreExperience(S0, First, 1.0, S1, terminated: false, truncated: true);
        agent.Train();

        Assert.Equal(10.0, Weight(agent, state: 1, action: 0), 3);
        Assert.Equal(1.0 + Gamma * 10.0, Weight(agent, state: 0, action: 0), 3);
    }

    /// <summary>
    /// A3C's loss is the mean squared advantage. A step cut off in the middle of the rollout has the return r + gamma V(s'),
    /// and nothing of the next episode.
    /// </summary>
    [Fact]
    public void A3C_BootstrapsATruncatedStepAndStopsTheReturnThere()
    {
        using var agent = new A3CAgent<double>(new A3COptions<double>
        {
            StateSize = 3, ActionSize = 2, DiscountFactor = Gamma, PolicyHiddenLayers = [8], ValueHiddenLayers = [8], Seed = 5,
        });
        var network = (INeuralNetwork<double>)Member(agent, "_globalValueNetwork");
        double Value(Vector<double> state) => network.Predict(Tensor<double>.FromVector(state)).ToVector()[0];
        double cutOff = 1.0 + Gamma * Value(S1) - Value(S0), ended = 0.5 - Value(S2);

        agent.StoreExperience(S0, First, 1.0, S1, terminated: false, truncated: true);
        agent.StoreExperience(S2, First, 0.5, S0, terminated: true, truncated: false);

        Assert.Equal((cutOff * cutOff + ended * ended) / 2.0, agent.Train(), 9);
    }

    [Theory]
    [InlineData(FinancialAgentKind.Dqn, false)]
    [InlineData(FinancialAgentKind.Dqn, true)]
    [InlineData(FinancialAgentKind.Sac, false)]
    [InlineData(FinancialAgentKind.MarketMaking, false)]
    public void TradingAgentsWithAMemory_StoreATruncationAsOneNotAsAnEnding(FinancialAgentKind kind, bool wrapped)
    {
        var options = FinancialAgentTestKit.Options(kind, stateSize: 4, actionSize: 2, seed: 3);
        using TradingAgentBase<double> agent = wrapped
            ? new FinRLAgent<double>(FinancialAgentTestKit.Arch(4, 2), options, FinRLAlgorithm.DQN)
            : FinancialAgentTestKit.Create(kind, options);
        agent.StoreExperience(Vec(0.1, 0.2, 0.3, 0.4), First, 1.0, Vec(0.2, 0.3, 0.4, 0.5), terminated: false, truncated: true);

        var memory = (UniformReplayBuffer<double, Vector<double>, Vector<double>>)Member(wrapped ? Member(agent, "_innerAgent") : agent, "ReplayBuffer");
        var stored = memory.SequenceFromSlot(0, 1).Single();
        Assert.False(stored.Done);
        Assert.True(stored.Truncated);
    }

    [Fact]
    public void FinancialA2C_StoresATruncationAsOneNotAsAnEnding()
    {
        var options = FinancialAgentTestKit.Options(FinancialAgentKind.A2C, stateSize: 4, actionSize: 2, seed: 3);
        using var agent = FinancialAgentTestKit.Create(FinancialAgentKind.A2C, options);
        var state = Vec(0.1, 0.2, 0.3, 0.4);
        agent.StoreExperience(state, agent.SelectAction(state, training: true), 1.0, Vec(0.2, 0.3, 0.4, 0.5), terminated: false, truncated: true);

        var pending = (System.Collections.IEnumerable)Member(Member(agent, "_policyRuntime"), "Pending");
        var stored = pending.Cast<Experience<double, Vector<double>, Vector<double>>>().Single();
        Assert.False(stored.Done);
        Assert.True(stored.Truncated);
    }

    [Fact]
    public void FinancialPPO_BootstrapsATruncatedStepAndStopsTheChainThere()
    {
        var options = FinancialAgentTestKit.Options(FinancialAgentKind.Ppo, stateSize: 4, actionSize: 2, seed: 3);
        using var agent = FinancialAgentTestKit.Create(FinancialAgentKind.Ppo, options);
        Vector<double> start = Vec(0.1, 0.2, 0.3, 0.4), cut = Vec(0.2, 0.3, 0.4, 0.5), other = Vec(-0.5, 0.1, 0.0, 0.3);
        double next = (double)Call(agent, "CriticValue", cut, null);

        agent.StoreExperience(start, First, 1.0, cut, terminated: false, truncated: true);
        agent.StoreExperience(other, First, 0.5, start, terminated: true, truncated: false);

        var (_, returns) = ((Tensor<double> Advantages, Tensor<double> Returns))Call(agent, "AdvantagesAndReturns");
        Assert.Equal(1.0 + options.DiscountFactor * next, returns.ToVector()[0], 9);
        Assert.Equal(0.5, returns.ToVector()[1], 9);
    }

    /// <summary>Dreamer's sequences stay within one episode, also when a time limit ended it.</summary>
    [Fact]
    public void Dreamer_SequencesStopAtATruncation()
    {
        var replay = new DreamerAgent<double>.SequenceReplay(16);
        for (int i = 0; i < 6; i++)
        {
            replay.Add(new Experience<double, Vector<double>, Vector<double>>(S0, First, 0.0, S1, false) { Truncated = i % 3 == 2 });
        }

        Assert.Equal(3, replay.LongestSequence(5));
    }

    [Fact]
    public void OffPolicyMonteCarlo_ReportsTheSizeOfItsStateAsItsFeatureCount()
    {
        using var agent = Create("OffPolicy");
        Assert.Equal(3, agent.FeatureCount);
    }
}
