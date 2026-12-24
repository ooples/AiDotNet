using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.ReinforcementLearning.Policies;
using AiDotNet.ReinforcementLearning.Policies.Exploration;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ReinforcementLearning;

/// <summary>
/// Log-probabilities and training steps of the policies against torch.distributions
/// (tools/reference-data/policy_reference.py), and their copies.
/// </summary>
public abstract class PolicyReferenceTestBase
{
    protected const int StateSize = 3, Discrete = 4, Continuous = 2, Components = 3;

    private static readonly Lazy<JsonElement> Data = new(() =>
    {
        string relative = Path.Combine("tests", "AiDotNet.Tests", "ReinforcementLearning", "ReferenceData", "policy_reference.json");
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, relative))) dir = dir.Parent;
        string root = dir?.FullName ?? throw new FileNotFoundException(relative);
        return JsonDocument.Parse(File.ReadAllText(Path.Combine(root, relative))).RootElement;
    });

    /// <summary>The fixture's cases of the policy, without the "_mse" ending.</summary>
    protected abstract string[] Kinds { get; }

    private protected static double[] Values(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private protected static Vector<double> Row(double[] values, int row, int width) => new(values.Skip(row * width).Take(width).ToArray());

    private static NeuralNetwork<double> Network(double[] weights)
    {
        int outputs = (weights.Length - (StateSize + 1) * 6) / 7;
        var layers = new List<ILayer<double>>
        {
            new DenseLayer<double>(6, activationFunction: new TanhActivation<double>()),
            new DenseLayer<double>(outputs, activationFunction: (IActivationFunction<double>)new IdentityActivation<double>()),
        };
        var network = new NeuralNetwork<double>(
            new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
                inputSize: StateSize, outputSize: outputs, layers: layers),
            new GradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(null,
                new GradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
                {
                    InitialLearningRate = 0.05, UseAdaptiveLearningRate = false, EnableGradientClipping = false,
                    RegularizationOptions = new RegularizationOptions { Type = RegularizationType.None },
                }),
            options: new NeuralNetworkDefaultOptions { MaxGradNorm = 0.0 });
        _ = network.Predict(new Tensor<double>(new[] { 1, StateSize }));
        network.UpdateParameters(new Vector<double>(weights));
        return network;
    }

    protected static PolicyBase<double> Create(string name, JsonElement fixture)
    {
        var networks = fixture.GetProperty("initial").EnumerateArray().Select(w => Network(Values(w))).ToList();
        ILossFunction<double>? loss = name.EndsWith("_mse", StringComparison.Ordinal) ? new MeanSquaredErrorLoss<double>() : null;
        var explore = new NoExploration<double>();
        var random = RandomHelper.CreateSeededRandom(5);
        return (loss is null ? name : name.Substring(0, name.Length - 4)) switch
        {
            "discrete" => new DiscretePolicy<double>(networks[0], Discrete, explore, random, loss),
            "continuous" => new ContinuousPolicy<double>(networks[0], Continuous, explore, false, random, loss),
            "continuous_squashed" => new ContinuousPolicy<double>(networks[0], Continuous, explore, true, random, loss),
            "beta" => new BetaPolicy<double>(networks[0], Continuous, explore, -2.0, 1.0, random, loss),
            "multi_modal" => new MultiModalPolicy<double>(networks[0], Continuous, Components, explore, random, loss),
            "mixed" => new MixedPolicy<double>(networks[0], networks[1], Discrete, Continuous, explore, explore, false, random, loss),
            "mixed_shared" => new MixedPolicy<double>(networks[0], networks[0], Discrete, Continuous, explore, explore, true, random, loss),
            "deterministic" => new DeterministicPolicy<double>(networks[0], Continuous, explore, true, random, loss),
            _ => throw new ArgumentOutOfRangeException(nameof(name)),
        };
    }

    protected static JsonElement Fixture(string name)
        => Data.Value.GetProperty(name == "deterministic" ? "deterministic_mse" : name);

    /// <summary>The log-probability, and the weights after two training steps, of every case.</summary>
    protected void MatchTheReference()
    {
        foreach (string kind in Kinds)
        {
            if (kind != "deterministic") MatchReference(kind);
            MatchReference(kind + "_mse");
        }
    }

    private static void MatchReference(string name)
    {
        var fixture = Fixture(name);
        using var policy = Create(name, fixture);
        var states = Values(fixture.GetProperty("states"));
        var actions = Values(fixture.GetProperty("actions"));
        int steps = states.Length / StateSize, width = actions.Length / steps;

        if (fixture.GetProperty("log_probability").ValueKind == JsonValueKind.Number)
        {
            double expected = fixture.GetProperty("log_probability").GetDouble();
            double actual = policy.ComputeLogProb(Row(states, 0, StateSize), Row(actions, 0, width));
            Assert.True(Math.Abs(expected - actual) < 1e-9, $"{name}: log-probability {actual} vs {expected}");
        }

        for (int i = 0; i < steps; i++) policy.Train(Row(states, i, StateSize), Row(actions, i, width));

        var final = fixture.GetProperty("final");
        Assert.Equal(final.GetArrayLength(), policy.GetNetworks().Count);
        for (int n = 0; n < policy.GetNetworks().Count; n++)
        {
            var expected = Values(final[n]);
            var actual = policy.GetNetworks()[n].GetParameters();
            Assert.Equal(expected.Length, actual.Length);
            for (int k = 0; k < expected.Length; k++)
                Assert.True(Math.Abs(expected[k] - actual[k]) < 1e-9, $"{name} network {n} weight {k}: {actual[k]} vs {expected[k]}");
        }
    }

    /// <summary>A copy acts and trains like the original, and training it leaves the original alone.</summary>
    [Fact]
    public void Copy_ActsTheSameAndIsIndependent()
    {
        foreach (string kind in Kinds) CheckCopy(kind);
    }

    private static void CheckCopy(string kind)
    {
        var fixture = Fixture(kind);
        using var original = Create(kind, fixture);
        var actions = Values(fixture.GetProperty("actions"));
        var state = Row(Values(fixture.GetProperty("states")), 0, StateSize);
        var action = Row(actions, 0, actions.Length / 2);

        var copy = Assert.IsAssignableFrom<PolicyBase<double>>(original.DeepCopy());
        Assert.Equal(original.GetNetworks().Count, copy.GetNetworks().Count);
        Assert.Equal(original.Predict(state).ToArray(), copy.Predict(state).ToArray());
        Assert.Equal(original.SelectAction(state).ToArray(), copy.SelectAction(state).ToArray());

        var before = original.GetParameters().ToArray();
        copy.Train(state, action);
        Assert.Equal(before, original.GetParameters().ToArray());
        Assert.NotEqual(before, copy.GetParameters().ToArray());

        original.Train(state, action);
        Assert.Equal(original.GetParameters().ToArray(), copy.GetParameters().ToArray());
    }

    /// <summary>The loss function belongs to the policy, so a copy keeps it.</summary>
    [Fact]
    public void Copy_KeepsTheLossFunction()
    {
        string name = Kinds[0] + "_mse";
        var fixture = Fixture(name);
        using var original = Create(name, fixture);
        var actions = Values(fixture.GetProperty("actions"));
        var state = Row(Values(fixture.GetProperty("states")), 0, StateSize);
        var action = Row(actions, 0, actions.Length / 2);
        var copy = original.DeepCopy();

        original.Train(state, action);
        copy.Train(state, action);

        Assert.Equal(original.GetParameters().ToArray(), ((PolicyBase<double>)copy).GetParameters().ToArray());
    }

    /// <summary>A saved policy, loaded into one that started from other weights, acts the same.</summary>
    [Fact]
    public void SavedPolicy_LoadsTheSame()
    {
        foreach (string kind in Kinds)
        {
            var fixture = Fixture(kind);
            using var original = Create(kind, fixture);
            using var loaded = Create(kind, fixture);
            var actions = Values(fixture.GetProperty("actions"));
            var state = Row(Values(fixture.GetProperty("states")), 0, StateSize);
            loaded.Train(state, Row(actions, 0, actions.Length / 2));
            Assert.NotEqual(original.GetParameters().ToArray(), loaded.GetParameters().ToArray());

            loaded.Deserialize(original.Serialize());

            Assert.Equal(original.GetParameters().ToArray(), loaded.GetParameters().ToArray());
            Assert.Equal(original.Predict(state).ToArray(), loaded.Predict(state).ToArray());
        }
    }

    /// <summary>
    /// The actions drawn in training follow the density <c>ComputeLogProb</c> reports. The density is integrated on a
    /// grid of midpoints: it has to add up to 1, and its first two moments have to be those of the samples, within five
    /// standard errors.
    /// </summary>
    /// <param name="discrete">Size of the one-hot part at the start of the action.</param>
    /// <param name="lower">Lower end of the continuous actions; null when they have none.</param>
    /// <param name="upper">Upper end of the continuous actions.</param>
    protected static void SamplesFollowTheDensity(string kind, int discrete, double? lower = null, double? upper = null)
    {
        const int Samples = 20000, Cells = 80;
        var fixture = Fixture(kind);
        using var policy = Create(kind, fixture);
        var state = Row(Values(fixture.GetProperty("states")), 0, StateSize);
        var samples = Enumerable.Range(0, Samples).Select(_ => policy.SelectAction(state, training: true).ToArray()).ToList();

        double[] Centres(int dimension, out double width)
        {
            double low = samples.Min(a => a[discrete + dimension]), high = samples.Max(a => a[discrete + dimension]);
            double margin = 0.5 * (high - low);
            double from = lower ?? low - margin, to = upper ?? high + margin;
            double cell = width = (to - from) / Cells;
            return Enumerable.Range(0, Cells).Select(i => from + (i + 0.5) * cell).ToArray();
        }

        double[] first = Centres(0, out double firstWidth), second = Centres(1, out double secondWidth);
        double total = 0;
        var mean = new double[discrete + Continuous];
        var square = new double[discrete + Continuous];
        for (int choice = 0; choice < Math.Max(1, discrete); choice++)
        {
            foreach (double x in first)
            {
                foreach (double y in second)
                {
                    var action = new double[discrete + Continuous];
                    if (discrete > 0) action[choice] = 1.0;
                    action[discrete] = x;
                    action[discrete + 1] = y;
                    double mass = Math.Exp(policy.ComputeLogProb(state, new Vector<double>(action))) * firstWidth * secondWidth;
                    total += mass;
                    for (int d = 0; d < action.Length; d++)
                    {
                        mean[d] += mass * action[d];
                        square[d] += mass * action[d] * action[d];
                    }
                }
            }
        }

        Assert.True(Math.Abs(total - 1.0) < 0.005, $"{kind}: the density integrates to {total}");
        for (int d = 0; d < mean.Length; d++)
        {
            CheckMoment(samples.Select(a => a[d]).ToArray(), mean[d], $"{kind} action {d} mean");
            CheckMoment(samples.Select(a => a[d] * a[d]).ToArray(), square[d], $"{kind} action {d} second moment");
        }
    }

    /// <summary>The mean of the draws is within five standard errors, plus the grid's error, of the expected one.</summary>
    protected static void CheckMoment(double[] draws, double expected, string what)
    {
        double average = draws.Average();
        double error = Math.Sqrt(draws.Sum(v => (v - average) * (v - average)) / (draws.Length - 1.0) / draws.Length);
        Assert.True(Math.Abs(average - expected) <= 5.0 * error + 0.005 * Math.Abs(expected),
            $"{what}: {average} drawn, {expected} expected, standard error {error}");
    }
}

/// <summary>The softmax policy.</summary>
public class DiscretePolicyPaperTests : PolicyReferenceTestBase
{
    /// <inheritdoc/>
    protected override string[] Kinds => ["discrete"];

    [Fact]
    public void LogProbabilityAndTwoSteps_MatchTheReference() => MatchTheReference();

    /// <summary>Every action is drawn as often as its probability says.</summary>
    [Fact]
    public void Samples_FollowTheProbabilities()
    {
        var fixture = Fixture("discrete");
        using var policy = Create("discrete", fixture);
        var state = Row(Values(fixture.GetProperty("states")), 0, StateSize);
        var samples = Enumerable.Range(0, 20000).Select(_ => policy.SelectAction(state, training: true).ToArray()).ToList();
        double total = 0;
        for (int choice = 0; choice < Discrete; choice++)
        {
            var action = new Vector<double>(Discrete) { [choice] = 1.0 };
            double probability = Math.Exp(policy.ComputeLogProb(state, action));
            total += probability;
            CheckMoment(samples.Select(a => a[choice]).ToArray(), probability, $"action {choice}");
        }

        Assert.Equal(1.0, total, 9);
    }
}

/// <summary>The Gaussian policy, with and without tanh squashing.</summary>
public class ContinuousPolicyPaperTests : PolicyReferenceTestBase
{
    /// <inheritdoc/>
    protected override string[] Kinds => ["continuous", "continuous_squashed"];

    [Fact]
    public void LogProbabilityAndTwoSteps_MatchTheReference() => MatchTheReference();

    [Fact]
    public void Samples_FollowTheDensity()
    {
        SamplesFollowTheDensity("continuous", 0);
        SamplesFollowTheDensity("continuous_squashed", 0, -1.0, 1.0);
    }
}

/// <summary>The Beta policy of Chou et al. (2017).</summary>
public class BetaPolicyPaperTests : PolicyReferenceTestBase
{
    /// <inheritdoc/>
    protected override string[] Kinds => ["beta"];

    [Fact]
    public void LogProbabilityAndTwoSteps_MatchTheReference() => MatchTheReference();

    [Fact]
    public void Samples_FollowTheDensity() => SamplesFollowTheDensity("beta", 0, -2.0, 1.0);
}

/// <summary>The mixture density network of Bishop (1994).</summary>
public class MultiModalPolicyPaperTests : PolicyReferenceTestBase
{
    /// <inheritdoc/>
    protected override string[] Kinds => ["multi_modal"];

    [Fact]
    public void LogProbabilityAndTwoSteps_MatchTheReference() => MatchTheReference();

    [Fact]
    public void Samples_FollowTheDensity() => SamplesFollowTheDensity("multi_modal", 0);
}

/// <summary>The policy with a discrete and a continuous part.</summary>
public class MixedPolicyPaperTests : PolicyReferenceTestBase
{
    /// <inheritdoc/>
    protected override string[] Kinds => ["mixed", "mixed_shared"];

    [Fact]
    public void LogProbabilityAndTwoSteps_MatchTheReference() => MatchTheReference();

    [Fact]
    public void Samples_FollowTheDensity() => SamplesFollowTheDensity("mixed", Discrete);

    /// <summary>One network that carries both heads is counted, and copied, once.</summary>
    [Fact]
    public void SharedNetwork_StaysOneNetwork()
    {
        using var policy = Create("mixed_shared", Fixture("mixed_shared"));

        Assert.Equal(policy.GetNetworks()[0].ParameterCount, policy.ParameterCount);
        Assert.Single(((PolicyBase<double>)policy.DeepCopy()).GetNetworks());
    }
}

/// <summary>The deterministic policy of Silver et al. (2014).</summary>
public class DeterministicPolicyPaperTests : PolicyReferenceTestBase
{
    /// <inheritdoc/>
    protected override string[] Kinds => ["deterministic"];

    [Fact]
    public void LogProbabilityAndTwoSteps_MatchTheReference() => MatchTheReference();

    [Fact]
    public void DeterministicPolicy_HasNoLogProbability()
    {
        using var policy = Create("deterministic", Fixture("deterministic"));

        Assert.Throws<NotSupportedException>(() => policy.ComputeLogProb(new Vector<double>(StateSize), new Vector<double>(Continuous)));
    }
}

/// <summary>Copies of the exploration strategies.</summary>
public class ExplorationStrategyCopyTests
{
    private const int StateSize = 3, Continuous = 2;

    public static IEnumerable<object[]> Strategies() => new[]
    {
        new object[] { new OrnsteinUhlenbeckNoise<double>(Continuous) },
        new object[] { new UpperConfidenceBoundExploration<double>() },
        new object[] { new ThompsonSamplingExploration<double>() },
        new object[] { new EpsilonGreedyExploration<double>() },
        new object[] { new GaussianNoiseExploration<double>() },
    };

    /// <summary>A copied strategy starts where the original is, and using the original does not move it.</summary>
    [Theory]
    [MemberData(nameof(Strategies))]
    public void StrategyCopy_ContinuesOnItsOwn(object strategy)
    {
        var original = Assert.IsAssignableFrom<ExplorationStrategyBase<double>>(strategy);
        void Use(IExplorationStrategy<double> used, Random random)
        {
            for (int i = 0; i < 5; i++)
            {
                var chosen = used.GetExplorationAction(new Vector<double>(StateSize), new Vector<double>(Continuous), Continuous, random);
                if (used is IRewardAwareExploration<double> learner) learner.ObserveReward(chosen, 1.0);
                used.Update();
            }
        }

        double[] Next(IExplorationStrategy<double> used)
        {
            var random = RandomHelper.CreateSeededRandom(9);
            return Enumerable.Range(0, 20).SelectMany(_ => used.GetExplorationAction(
                new Vector<double>(StateSize), new Vector<double>(Continuous), Continuous, random).ToArray()).ToArray();
        }

        Use(original, RandomHelper.CreateSeededRandom(3));
        var copy = original.DeepCopy();
        var second = original.DeepCopy();
        var expected = Next(copy);
        Use(original, RandomHelper.CreateSeededRandom(4));

        Assert.Equal(expected, Next(second));
    }
}
