using System;
using AiDotNet.ReinforcementLearning.Policies.Exploration;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.IntegrationTests.ReinforcementLearning;

[Collection("NonParallelIntegration")]
public class ExplorationStrategiesIntegrationTests
{
    [Fact(Timeout = 120000)]
    public async Task NoExploration_ReturnsPolicyAction()
    {
        var strategy = new NoExploration<double>();
        var policyAction = CreateVector(3, 0.2);

        var action = strategy.GetExplorationAction(new Vector<double>(1), policyAction, 3, AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(1));

        Assert.Same(policyAction, action);
    }

    [Fact(Timeout = 120000)]
    public async Task EpsilonGreedyExploration_UpdateAndReset_AdjustsEpsilon()
    {
        var strategy = new EpsilonGreedyExploration<double>(epsilonStart: 1.0, epsilonEnd: 0.1, epsilonDecay: 0.5);
        var policyAction = CreateOneHotAction(3, 2);

        var randomAction = strategy.GetExplorationAction(new Vector<double>(1), policyAction, 3, AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(2));

        AssertOneHot(randomAction, 3);
        Assert.Equal(1.0, strategy.CurrentEpsilon, precision: 12);

        strategy.Update();
        Assert.Equal(0.5, strategy.CurrentEpsilon, precision: 12);

        strategy.Reset();
        Assert.Equal(1.0, strategy.CurrentEpsilon, precision: 12);
    }

    [Fact(Timeout = 120000)]
    public async Task BoltzmannExploration_HandlesDiscreteAndContinuousActions()
    {
        var discrete = new BoltzmannExploration<double>();
        var state = new Vector<double>(1);
        var discreteResult = discrete.GetExplorationAction(state, CreateOneHotAction(3, 1), 3,
            AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(3));
        Assert.True(discrete.UsesActionValues);
        AssertOneHot(discreteResult, 3);

        const double temperature = 0.1;
        var continuous = new BoltzmannExploration<double>(temperatureStart: temperature, continuousActions: true);
        Assert.False(continuous.UsesActionValues);
        var policy = CreateVector(2, 0.25);
        var result = continuous.GetExplorationAction(state, policy, 2,
            AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(3));
        AssertVectorInRange(result, 2, -1.0, 1.0);

        var draws = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(3);
        for (int i = 0; i < policy.Length; i++)
        {
            double expected = 0.25 + i * 0.05 + temperature * AiDotNet.Extensions.RandomExtensions.NextGaussian(draws);
            Assert.InRange(expected, 0.01, 0.99);
            Assert.Equal(expected, result[i], 12);
        }

        continuous.Update();
        Assert.True(continuous.CurrentTemperature < temperature);
        continuous.Reset();
        Assert.Equal(temperature, continuous.CurrentTemperature);
    }

    [Fact(Timeout = 120000)]
    public async Task GaussianNoiseExploration_ZeroNoise_KeepsAction()
    {
        var strategy = new GaussianNoiseExploration<double>(initialStdDev: 0.0, noiseDecay: 1.0, minNoise: 0.0);
        var policyAction = CreateVector(2, 0.3);

        var result = strategy.GetExplorationAction(new Vector<double>(1), policyAction, 2, AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(4));

        Assert.Equal(policyAction.Length, result.Length);
        for (int i = 0; i < result.Length; i++)
        {
            Assert.Equal(policyAction[i], result[i]);
        }

        strategy.Update();
    }

    [Fact(Timeout = 120000)]
    public async Task OrnsteinUhlenbeckNoise_ValidatesActionSizeAndResets()
    {
        var strategy = new OrnsteinUhlenbeckNoise<double>(actionSize: 2);
        var policyAction = CreateVector(2, 0.1);

        var result = strategy.GetExplorationAction(new Vector<double>(1), policyAction, 2, AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(5));
        AssertVectorInRange(result, 2, -1.0, 1.0);

        Assert.Throws<ArgumentException>(() => strategy.GetExplorationAction(new Vector<double>(1), policyAction, 3, AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(5)));

        Assert.IsAssignableFrom<IEpisodeAwareExploration>(strategy).StartEpisode();
        var restarted = strategy.GetExplorationAction(new Vector<double>(1), policyAction, 2,
            AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(5));
        Assert.Equal(result.ToArray(), restarted.ToArray());
        strategy.Reset();
    }

    [Fact(Timeout = 120000)]
    public async Task UpperConfidenceBoundExploration_TracksSteps()
    {
        var strategy = new UpperConfidenceBoundExploration<double>(explorationConstant: 1.0);
        var qValues = CreateVector(3, 0.1);

        var firstAction = strategy.GetExplorationAction(new Vector<double>(1), qValues, 3, AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(6));
        AssertOneHot(firstAction, 3);
        Assert.Equal(1, strategy.TotalSteps);

        var secondAction = strategy.GetExplorationAction(new Vector<double>(1), qValues, 3, AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(6));
        AssertOneHot(secondAction, 3);
        Assert.Equal(2, strategy.TotalSteps);

        strategy.Reset();
        Assert.Equal(0, strategy.TotalSteps);
    }

    [Fact(Timeout = 120000)]
    public async Task ThompsonSamplingExploration_UpdateDistributionAndReset()
    {
        var strategy = new ThompsonSamplingExploration<double>(priorAlpha: 1.0, priorBeta: 1.0);
        var policyAction = CreateVector(2, 0.1);

        var action = strategy.GetExplorationAction(new Vector<double>(1), policyAction, 2, AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(7));
        AssertOneHot(action, 2);

        var feedback = Assert.IsAssignableFrom<IRewardAwareExploration<double>>(strategy);
        var expected = new ThompsonSamplingExploration<double>();
        for (int i = 0; i < 12; i++)
        {
            feedback.ObserveReward(CreateOneHotAction(2, 0), 1);
            feedback.ObserveReward(CreateOneHotAction(2, 1), 0);
            expected.UpdateDistribution(actionIndex: 0, reward: 1.0);
            expected.UpdateDistribution(actionIndex: 1, reward: 0.0);
        }

        var expectedDraws = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(9);
        var draws = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(9);
        for (int i = 0; i < 16; i++)
        {
            var state = new Vector<double>(1);
            Assert.Equal(expected.GetExplorationAction(state, policyAction, 2, expectedDraws).ToArray(),
                strategy.GetExplorationAction(state, policyAction, 2, draws).ToArray());
        }

        strategy.Reset();
    }

    private static Vector<double> CreateVector(int size, double start)
    {
        var vector = new Vector<double>(size);
        for (int i = 0; i < size; i++)
        {
            vector[i] = start + i * 0.05;
        }

        return vector;
    }

    private static Vector<double> CreateOneHotAction(int size, int index)
    {
        var action = new Vector<double>(size);
        action[index] = 1.0;
        return action;
    }

    private static void AssertOneHot(Vector<double> action, int actionSize)
    {
        Assert.Equal(actionSize, action.Length);

        int nonZeroCount = 0;
        double nonZeroValue = 0.0;
        for (int i = 0; i < action.Length; i++)
        {
            if (Math.Abs(action[i]) > 1e-6)
            {
                nonZeroCount++;
                nonZeroValue = action[i];
            }
        }

        Assert.Equal(1, nonZeroCount);
        Assert.Equal(1.0, nonZeroValue, precision: 6);
    }

    private static void AssertVectorInRange(Vector<double> action, int actionSize, double min, double max)
    {
        Assert.Equal(actionSize, action.Length);
        for (int i = 0; i < action.Length; i++)
        {
            Assert.InRange(action[i], min, max);
        }
    }
}
