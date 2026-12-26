using System;
using AiDotNet.Finance.Trading.Agents;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using static AiDotNet.Tests.UnitTests.Finance.FinancialAgentTestKit;

namespace AiDotNet.Tests.UnitTests.Finance;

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
