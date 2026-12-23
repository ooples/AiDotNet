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
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.ReinforcementLearning.Agents;
using AiDotNet.ReinforcementLearning.Agents.Dreamer;
using AiDotNet.ReinforcementLearning.ReplayBuffers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ReinforcementLearning;

/// <summary>
/// Dreamer against a float64 PyTorch implementation of the paper (tools/reference-data/dreamer_reference.py), and what the
/// agent promises besides its update: initial weights, endings, saving, its options and training by the builder.
/// </summary>
public class DreamerAgentPaperTests
{
    private const int S = 3, A = 2, Batch = 3, Length = 4, Updates = 3;

    private static readonly Lazy<JsonElement> Data = new(() =>
    {
        string relative = Path.Combine("tests", "AiDotNet.Tests", "ReinforcementLearning", "ReferenceData", "dreamer_reference.json");
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, relative))) dir = dir.Parent;
        string root = dir?.FullName ?? throw new FileNotFoundException(relative);
        return JsonDocument.Parse(File.ReadAllText(Path.Combine(root, relative))).RootElement;
    });

    private static double[] Values(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static Vector<double> V(params double[] values) => new(values);

    private static DreamerOptions<double> Options() => new()
    {
        StateSize = S, ActionSize = A, DeterministicSize = 4, StochasticSize = 2, HiddenSize = 5, BatchSize = Batch, BatchLength = Length,
        ImaginationHorizon = 3, Lambda = 0.8, DiscountFactor = 0.9, LearningRate = 0.01, ActorLearningRate = 0.004,
        ValueLearningRate = 0.006, ReplayBufferSize = 100, WarmupSteps = 0, TrainFrequency = 1, GradientSteps = 1, Seed = 1,
    };

    /// <summary>
    /// The same weights, sequences and draws give the same losses, weights and actions, with the discount model and with free
    /// nats and a gradient limit that act.
    /// </summary>
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    public void TrainingAndActing_MatchTheReference(int index)
    {
        var fixture = Data.Value.GetProperty("cases")[index];
        var scales = Values(fixture.GetProperty("scales"));
        var options = Options();
        options.KLScale = scales[0];
        options.RewardScale = scales[1];
        options.ContinueScale = scales[2];
        options.FreeNats = fixture.GetProperty("freeNats").GetDouble();
        options.MaxGradientNorm = fixture.GetProperty("maxGradientNorm").GetDouble();
        using var agent = new DreamerAgent<double>(options);
        var networks = agent.GetNetworks();
        var initial = fixture.GetProperty("initial");
        Assert.Equal(networks.Count, initial.GetArrayLength());
        for (int i = 0; i < networks.Count; i++)
        {
            ((NeuralNetworkBase<double>)networks[i]).MaterializeParameters();
            var weights = Values(initial[i]);
            Assert.Equal(weights.Length, networks[i].ParameterCount);
            networks[i].UpdateParameters(V(weights));
        }

        (typeof(ReinforcementLearningAgentBase<double>).GetField("Random", BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException("The agent has no random source.")).SetValue(agent, RandomHelper.CreateSeededRandom(77));

        double[] states = Values(fixture.GetProperty("states")), actions = Values(fixture.GetProperty("actions"));
        double[] rewards = Values(fixture.GetProperty("rewards")), ends = Values(fixture.GetProperty("ends"));
        double[] losses = Values(fixture.GetProperty("losses")), divergences = Values(fixture.GetProperty("divergences"));
        static Vector<double> Row(double[] values, int row, int width) => V(values.Skip(row * width).Take(width).ToArray());
        for (int u = 0; u < Updates; u++)
        {
            var sequences = Enumerable.Range(0, Batch).Select(b => Enumerable.Range(0, Length).Select(t =>
            {
                int state = (u * Batch + b) * (Length + 1) + t, step = (u * Batch + b) * Length + t;
                return new Experience<double, Vector<double>, Vector<double>>(
                    Row(states, state, S), Row(actions, step, A), rewards[step], Row(states, state + 1, S), ends[step] != 0.0);
            }).ToList()).ToList();
            Assert.Equal(losses[u], agent.UpdateOn(sequences), 9);
            Assert.Equal(divergences[u], agent.LastWorldModelTerms.Divergence, 9);
        }

        var final = fixture.GetProperty("final");
        for (int i = 0; i < networks.Count; i++)
        {
            double[] expected = Values(final[i]), trained = networks[i].GetParameters().ToArray();
            for (int j = 0; j < expected.Length; j++)
                Assert.True(Math.Abs(expected[j] - trained[j]) < 1e-9, $"network {i}, weight {j}: {trained[j]:R}, reference {expected[j]:R}");
        }

        double[] observations = Values(fixture.GetProperty("observations"));
        foreach (var (name, explore) in new[] { ("evaluationActions", false), ("explorationActions", true) })
        {
            agent.ResetEpisode();
            double[] expected = Values(fixture.GetProperty(name));
            for (int t = 0; t < observations.Length / S; t++)
            {
                var action = agent.SelectAction(Row(observations, t, S), training: explore);
                for (int j = 0; j < A; j++) Assert.Equal(expected[t * A + j], action[j], 8);
            }
        }
    }

    /// <summary>The authors' Keras layers: Glorot's uniform weights, orthogonal recurrent ones, zero biases.</summary>
    [Fact]
    public void InitialWeights_AreDistributedAsKerasDoes()
    {
        using var agent = new DreamerAgent<double>(new DreamerOptions<double> { StateSize = 10, ActionSize = 2, DeterministicSize = 30, HiddenSize = 40 });
        var networks = agent.GetNetworks().Cast<NeuralNetworkBase<double>>().ToList();
        for (int n = 0; n < networks.Count; n++)
        {
            networks[n].MaterializeParameters();
            foreach (var layer in networks[n].Layers.Cast<DenseLayer<double>>())
            {
                Assert.All(layer.GetBiases().ToVector().ToArray(), bias => Assert.Equal(0.0, bias));
                var tensor = layer.GetWeights();
                int inputs = tensor.Shape[0], outputs = tensor.Shape[1];
                var weights = tensor.ToVector().ToArray();
                if (n == 3)
                {
                    // Orthonormal rows, since there are more outputs than inputs.
                    for (int a = 0; a < inputs; a++)
                        for (int b = 0; b <= a; b++)
                            Assert.Equal(a == b ? 1.0 : 0.0, Enumerable.Range(0, outputs).Sum(o => weights[a * outputs + o] * weights[b * outputs + o]), 9);
                    continue;
                }

                double bound = Math.Sqrt(6.0 / (inputs + outputs));
                Assert.All(weights, weight => Assert.InRange(weight, -bound, bound));
                if (weights.Length >= 900) Assert.InRange(weights.Max(Math.Abs), 0.98 * bound, bound);
            }
        }
    }

    [Fact]
    public void UnseededAgents_StartFromDifferentWeights()
    {
        static double[] Fresh()
        {
            var options = Options();
            options.Seed = null;
            using var agent = new DreamerAgent<double>(options);
            return agent.GetParameters().ToArray();
        }

        Assert.NotEqual(Fresh(), Fresh());
    }

    private static Vector<double> State(int t) => V(Math.Sin(t), Math.Cos(2 * t), Math.Sin(3 * t));

    private static void Play(DreamerAgent<double> agent, int from, int to, bool terminated = true)
    {
        for (int t = from; t < to; t++)
        {
            bool ends = t % 7 == 6;
            agent.StoreExperience(State(t), agent.SelectAction(State(t)), Math.Cos(t), State(t + 1), ends && terminated, ends && !terminated);
        }
    }

    /// <summary>A time limit is not an ending: the discount model learns to expect one only where an episode terminated.</summary>
    [Fact]
    public void TimeLimits_AreNotEndings()
    {
        double DiscountLoss(bool terminated)
        {
            var options = Options();
            options.DiscountFactor = 1.0 - 1e-12;
            options.LearningRate = 0.02;
            using var agent = new DreamerAgent<double>(options);
            Play(agent, 0, 70, terminated);
            for (int i = 0; i < 200; i++) agent.Train();
            return agent.LastWorldModelTerms.Continue;
        }

        // With labels that are all 1 the loss goes to 0.
        Assert.InRange(DiscountLoss(terminated: false), 0.0, 0.01);
        Assert.True(DiscountLoss(terminated: true) > 0.01);
    }

    /// <summary>A copy made in the middle of an episode acts and trains exactly like the original.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void SavedInTheMiddleOfAnEpisode_ContinuesIdentically(bool clone)
    {
        using var agent = new DreamerAgent<double>(Options());
        Play(agent, 0, 30);
        for (int i = 0; i < 3; i++) agent.Train();
        using var copy = clone ? Assert.IsType<DreamerAgent<double>>(agent.Clone()) : new DreamerAgent<double>(Options());
        if (!clone) copy.Deserialize(agent.Serialize());

        Assert.Equal(agent.GetParameters().ToArray(), copy.GetParameters().ToArray());
        Assert.Equal(agent.StoredExperience.Count, copy.StoredExperience.Count);
        for (int t = 30; t < 40; t++)
        {
            var action = agent.SelectAction(State(t), training: false);
            Assert.Equal(action.ToArray(), copy.SelectAction(State(t), training: false).ToArray());
            foreach (var player in new[] { agent, copy })
                player.StoreExperience(State(t), action, Math.Cos(t), State(t + 1), t % 7 == 6);
        }

        copy.Train();
        Assert.Equal(Length, copy.LastSequenceLength);
    }

    /// <summary>The seed steps are random; after them exploration is noise around the policy's action.</summary>
    [Fact]
    public void ExplorationNoise_AndSeedSteps_ActOnlyWhileTraining()
    {
        var options = Options();
        options.WarmupSteps = 5;
        options.RandomWarmupActions = true;
        options.ExplorationNoise = 0.0;
        options.StochasticSize = 1;
        using var agent = new DreamerAgent<double>(options);
        var early = Enumerable.Range(0, 5).Select(t =>
        {
            var action = agent.SelectAction(State(0));
            agent.StoreExperience(State(0), action, 0.0, State(0), done: true);
            return action[0];
        }).ToList();
        Assert.Equal(5, early.Distinct().Count());
        Assert.Equal(agent.Predict(State(0)).ToArray(), agent.SelectAction(State(0), training: false).ToArray());
    }

    /// <summary>Whatever the state, the reward is the action, so the policy has to move to the largest action.</summary>
    [Fact(Timeout = 300000)]
    public async Task Builder_TrainsThePolicyInImagination()
    {
        var options = new DreamerOptions<double>
        {
            StateSize = 1, ActionSize = 1, DeterministicSize = 8, StochasticSize = 2, HiddenSize = 16, BatchSize = 8, BatchLength = 5,
            ImaginationHorizon = 4, LearningRate = 5e-3, ActorLearningRate = 5e-3, ValueLearningRate = 5e-3, WarmupSteps = 50,
            TrainFrequency = 5, GradientSteps = 2, ReplayBufferSize = 2000, Seed = 8,
        };
        var result = await new AiModelBuilder<double, Vector<double>, Vector<double>>()
            .ConfigureReinforcementLearning(new RLTrainingOptions<double>
            {
                Environment = new RewardIsTheAction(), Episodes = 100, MaxStepsPerEpisode = 5, LogFrequency = 0,
            })
            .ConfigureModel(new DreamerAgent<double>(options))
            .BuildAsync();

        Assert.True(result.Predict(V(1.0))[0] > 0.5, $"action {result.Predict(V(1.0))[0]}");
    }

    private sealed class RewardIsTheAction : IEnvironment<double>
    {
        private int _steps;

        public int ObservationSpaceDimension => 1;

        public int ActionSpaceSize => 1;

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

    public static IEnumerable<object[]> BadOptions() => new Action<DreamerOptions<double>>[]
    {
        o => o.MaxGradientNorm = -1.0, o => o.ExplorationNoise = double.NaN, o => o.TargetUpdateTau = 0.5, o => o.LearningRate = 0.0,
        o => o.StateSize = 0, o => o.TrainFrequency = 0,
    }.Select(change => new object[] { change });

    [Theory]
    [MemberData(nameof(BadOptions))]
    public void OptionsItCannotUse_AreRejected(Action<DreamerOptions<double>> change)
    {
        var options = Options();
        change(options);
        Assert.Throws<ArgumentOutOfRangeException>(() => new DreamerAgent<double>(options));
        options = Options();
        options.UsePrioritizedReplay = true;
        Assert.Throws<ArgumentException>(() => new DreamerAgent<double>(options));
    }
}
