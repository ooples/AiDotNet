using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.ReinforcementLearning.Agents;
using AiDotNet.ReinforcementLearning.Agents.DecisionTransformer;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech.CodecBased;
using Xunit;

namespace AiDotNet.Tests.ReinforcementLearning;

/// <summary>
/// Chen et al. 2021, Decision Transformer: (return-to-go, state, action) tokens per timestep with a learned timestep
/// embedding, a causally masked GPT, actions predicted from state tokens, and return-conditioned acting (section 3,
/// appendix A.2) (#2397).
/// </summary>
public class DecisionTransformerAgentPaperTests
{
    private static Vector<double> V(params double[] values) => new(values);

    private static DecisionTransformerOptions<double> Small(bool continuous = true) => new()
    {
        StateSize = 2, ActionSize = 2, EmbeddingDim = 16, NumLayers = 2, NumHeads = 2, ContextLength = 4,
        DropoutRate = 0.0, MaxEpisodeLength = 16, IsContinuous = continuous, Seed = 1,
    };

    [Fact(Timeout = 60000)]
    public async Task Defaults_AreTheGymModel()
    {
        await Task.Yield();
        var o = new DecisionTransformerOptions<double>();
        Assert.Equal((3, 1, 128, 20), (o.NumLayers, o.NumHeads, o.EmbeddingDim, o.ContextLength));
        Assert.Equal(0.1, o.DropoutRate);
        Assert.Equal(100000, o.WarmupSteps);
        Assert.Equal(1000, o.MaxEpisodeLength);
    }

    [Fact(Timeout = 60000)]
    public async Task Network_IsACausalGptOverReturnStateActionTokens()
    {
        await Task.Yield();
        var agent = new DecisionTransformerAgent<double>(Small());
        var network = agent.Network;
        Assert.Equal(2, network.Blocks.Count);
        Assert.All(network.Blocks, b => Assert.True(Assert.IsType<MultiHeadAttentionLayer<double>>(b.AttentionLayer).UseCausalMask));

        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(2);
        var input = new Tensor<double>(new[] { 4, network.StepWidth });
        for (int t = 0; t < 4; t++)
        {
            for (int j = 0; j < network.StepWidth - 1; j++) input[t, j] = rng.NextDouble() - 0.5;
            input[t, network.StepWidth - 1] = t;
        }
        var baseline = network.Predict(input);
        Assert.Equal(new[] { 4, 2 }, baseline.Shape.ToArray());

        // a_t is predicted from s_t: changing the action a_2 (a later token) leaves the predictions up to t = 2 alone and
        // changes the one at t = 3, which sees it.
        var changed = input.Clone();
        changed[2, 1 + 2] += 1.0;
        var output = network.Predict(changed);
        for (int t = 0; t <= 2; t++) for (int j = 0; j < 2; j++) Assert.Equal(baseline[t, j], output[t, j], 12);
        Assert.NotEqual(baseline[3, 0], output[3, 0], 9);

        // The return-to-go R_1 precedes s_1 and conditions its prediction.
        changed = input.Clone();
        changed[1, 0] += 1.0;
        output = network.Predict(changed);
        Assert.Equal(baseline[0, 0], output[0, 0], 12);
        Assert.NotEqual(baseline[1, 0], output[1, 0], 9);

        // Continuous actions are tanh outputs.
        Assert.All(Enumerable.Range(0, baseline.Length), i => Assert.InRange(baseline[i], -1.0, 1.0));
    }

    [Fact(Timeout = 300000)]
    public async Task ReturnConditioning_SelectsTheBehaviourThatEarnedTheReturn()
    {
        await Task.Yield();
        // One-step episodes from two behaviours: action +0.5 earned a return of 1, action -0.5 earned 0. Behaviour cloning
        // conditioned on the return separates them (section 4).
        var agent = new DecisionTransformerAgent<double>(new DecisionTransformerOptions<double>
        {
            StateSize = 2, ActionSize = 2, EmbeddingDim = 16, NumLayers = 2, NumHeads = 2, ContextLength = 4,
            DropoutRate = 0.0, MaxEpisodeLength = 16, BatchSize = 32, WarmupSteps = 1, Seed = 3,
        });
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(4);
        var data = new List<List<(Vector<double>, Vector<double>, double)>>();
        for (int i = 0; i < 200; i++)
        {
            bool good = i % 2 == 0;
            double a = good ? 0.5 : -0.5;
            data.Add(new List<(Vector<double>, Vector<double>, double)> { (V(rng.NextDouble(), rng.NextDouble()), V(a, a), good ? 1.0 : 0.0) });
        }
        agent.LoadOfflineData(data);
        double first = agent.Train();
        double last = first;
        for (int step = 0; step < 400; step++) last = agent.Train();
        Assert.True(last < 0.1 * first, $"loss {first:G4} -> {last:G4}");

        agent.ResetEpisode();
        var high = agent.SelectActionWithReturn(V(0.3, 0.6), 1.0, training: false);
        agent.ResetEpisode();
        var low = agent.SelectActionWithReturn(V(0.3, 0.6), 0.0, training: false);
        Assert.True(high[0] > 0.3 && low[0] < -0.3, $"return 1 -> {high[0]:F3}, return 0 -> {low[0]:F3}");
    }

    [Fact(Timeout = 120000)]
    public async Task Acting_DecrementsTheReturnToGoByEachReward()
    {
        await Task.Yield();
        // Algorithm 1's evaluation loop: R <- R - r after each step, and the context keeps the last K timesteps.
        var agent = new DecisionTransformerAgent<double>(new DecisionTransformerOptions<double>
        {
            StateSize = 2, ActionSize = 2, EmbeddingDim = 16, NumLayers = 1, NumHeads = 1, ContextLength = 2,
            DropoutRate = 0.0, MaxEpisodeLength = 16, TargetReturn = 5.0, Seed = 5,
            NormalizeStates = false, // Isolate return/context updates from dataset-statistic updates on ResetEpisode.
        });
        var s = V(0.1, 0.2);
        var expected = agent.SelectActionWithReturn(s, 5.0, training: false);
        agent.ResetEpisode();
        Assert.Equal(expected[0], agent.SelectAction(s, training: false)[0], 12);
        agent.StoreExperience(s, expected, 2.0, s, done: false);
        // The next step conditions on 5 - 2 = 3.
        var second = agent.SelectAction(s, training: false);
        agent.ResetEpisode();
        agent.SelectActionWithReturn(s, 5.0, training: false);
        Assert.Equal(second[0], agent.SelectActionWithReturn(s, 3.0, training: false)[0], 12);
    }

    [Fact(Timeout = 300000)]
    public async Task Discrete_LearnsWithCrossEntropy()
    {
        await Task.Yield();
        var agent = new DecisionTransformerAgent<double>(new DecisionTransformerOptions<double>
        {
            StateSize = 2, ActionSize = 2, EmbeddingDim = 16, NumLayers = 1, NumHeads = 2, ContextLength = 3,
            DropoutRate = 0.0, MaxEpisodeLength = 16, BatchSize = 32, WarmupSteps = 1, IsContinuous = false, Seed = 6,
        });
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(7);
        var data = new List<List<(Vector<double>, Vector<double>, double)>>();
        for (int i = 0; i < 100; i++)
        {
            var episode = new List<(Vector<double>, Vector<double>, double)>();
            for (int t = 0; t < 3; t++)
            {
                var state = V(rng.NextDouble(), rng.NextDouble());
                int best = state[0] > state[1] ? 0 : 1;
                episode.Add((state, best == 0 ? V(1, 0) : V(0, 1), 1.0));
            }
            data.Add(episode);
        }
        agent.LoadOfflineData(data);
        double first = agent.Train(), last = first;
        for (int step = 0; step < 300; step++) last = agent.Train();
        Assert.True(last < 0.5 * first, $"cross-entropy {first:G4} -> {last:G4}");
        agent.ResetEpisode();
        var action = agent.SelectActionWithReturn(V(0.9, 0.1), 3.0, training: false);
        Assert.Equal(new[] { 1.0, 0.0 }, new[] { action[0], action[1] });
    }
    // ── Hugging Face's port of the authors' model (tools/reference-data/decision_transformer_reference.py) ──

    private static readonly Lazy<JsonElement> Data = new(() =>
    {
        string relative = Path.Combine("tests", "AiDotNet.Tests", "ReinforcementLearning", "ReferenceData", "decision_transformer_reference.json");
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, relative))) dir = dir.Parent;
        string root = dir?.FullName ?? throw new FileNotFoundException(relative);
        return JsonDocument.Parse(File.ReadAllText(Path.Combine(root, relative))).RootElement;
    });

    private const int S = 3, A = 2, Hidden = 8;

    private static double[] Values(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static Vector<double> Row(double[] values, int row, int width) => new(values.Skip(row * width).Take(width).ToArray());

    private static double[] Transposed(double[] values, int rows)
    {
        int columns = values.Length / rows;
        return Enumerable.Range(0, values.Length).Select(i => values[(i % rows) * columns + i / rows]).ToArray();
    }

    /// <summary>Every trained tensor, its name and layout in PyTorch, and the values the fixture has for it.</summary>
    private static List<(string Name, Tensor<double> Here, double[] There)> Weights(DecisionTransformerNetwork<double> network, JsonElement state)
    {
        network.MaterializeParameters();
        var pairs = new List<(string, Tensor<double>, double[])>();
        double[] There(string name) => Values(state.GetProperty(name));
        void Dense(ILayer<double> layer, string name, bool conv1D)
        {
            var dense = (DenseLayer<double>)layer;
            // nn.Linear stores [out, in]; GPT-2's Conv1D stores [in, out], as AiDotNet does.
            var weight = There(name + ".weight");
            pairs.Add((name + ".weight", dense.GetWeights(), conv1D ? weight : Transposed(weight, dense.GetBiases().Length)));
            pairs.Add((name + ".bias", dense.GetBiases(), There(name + ".bias")));
        }
        void Norm(LayerNormalizationLayer<double> norm, string name)
        {
            pairs.Add((name + ".weight", norm.GetGammaTensor(), There(name + ".weight")));
            pairs.Add((name + ".bias", norm.GetBetaTensor(), There(name + ".bias")));
        }

        var layers = network.Layers;
        Dense(layers[0], "embed_return", false);
        Dense(layers[1], "embed_state", false);
        Dense(layers[2], "embed_action", false);
        pairs.Add(("embed_timestep.weight", ((EmbeddingLayer<double>)layers[3]).GetMaterializedEmbeddingTable(), There("embed_timestep.weight")));
        Norm((LayerNormalizationLayer<double>)layers[4], "embed_ln");
        for (int i = 0; i < network.Blocks.Count; i++)
        {
            string name = $"encoder.h.{i}";
            var block = network.Blocks[i];
            var attention = Assert.IsType<MultiHeadAttentionLayer<double>>(block.AttentionLayer);
            Norm((LayerNormalizationLayer<double>)block.Norm1Layer, name + ".ln_1");
            Norm((LayerNormalizationLayer<double>)block.Norm2Layer, name + ".ln_2");
            double[] projections = There(name + ".attn.c_attn.weight"), biases = There(name + ".attn.c_attn.bias");
            double[] Part(int part) => projections.Where((_, index) => index % (3 * Hidden) / Hidden == part).ToArray();
            pairs.Add((name + ".query", attention.GetQueryWeights(), Part(0)));
            pairs.Add((name + ".key", attention.GetKeyWeights(), Part(1)));
            pairs.Add((name + ".value", attention.GetValueWeights(), Part(2)));
            pairs.Add((name + ".query.bias", Assert.IsType<Tensor<double>>(attention.GetQueryBias()), biases.Take(Hidden).ToArray()));
            pairs.Add((name + ".value.bias", Assert.IsType<Tensor<double>>(attention.GetValueBias()), biases.Skip(2 * Hidden).ToArray()));
            pairs.Add((name + ".output", attention.GetOutputWeights(), There(name + ".attn.c_proj.weight")));
            pairs.Add((name + ".output.bias", attention.GetOutputBias(), There(name + ".attn.c_proj.bias")));
            Dense(block.FfnUpLayer, name + ".mlp.c_fc", true);
            Dense(block.FfnDownLayer, name + ".mlp.c_proj", true);
        }

        Norm(layers.OfType<LayerNormalizationLayer<double>>().Last(), "encoder.ln_f");
        Dense(layers[layers.Count - 1], "predict_action.0", false);
        Assert.Equal(network.ParameterCount, pairs.Sum(pair => (long)pair.Item2.Length));
        return pairs;
    }

    private static DecisionTransformerAgent<double> FromFixture(JsonElement fixture)
    {
        var agent = new DecisionTransformerAgent<double>(new DecisionTransformerOptions<double>
        {
            StateSize = S, ActionSize = A, EmbeddingDim = Hidden, NumLayers = 2, NumHeads = 2, ContextLength = 4, DropoutRate = 0.0,
            MaxEpisodeLength = 6, IsContinuous = fixture.GetProperty("continuous").GetBoolean(), ReturnScale = 2.0, TargetReturn = 6.0,
            BatchSize = 5, LearningRate = 0.01, WarmupSteps = 3, WeightDecay = 0.1, Seed = 1,
        });
        foreach (var (_, here, there) in Weights(agent.Network, fixture.GetProperty("initial")))
        {
            Assert.Equal(there.Length, here.Length);
            there.AsSpan().CopyTo(here.AsWritableSpan());
            AiDotNetEngine.Current.InvalidatePersistentTensor(here);
        }

        (typeof(ReinforcementLearningAgentBase<double>).GetField("Random", BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException("The agent has no random source.")).SetValue(agent, RandomHelper.CreateSeededRandom(77));
        agent.LoadOfflineData(fixture.GetProperty("episodes").EnumerateArray().Select(episode =>
        {
            double[] states = Values(episode.GetProperty("states")), actions = Values(episode.GetProperty("actions"));
            return Values(episode.GetProperty("rewards")).Select((reward, t) => (Row(states, t, S), Row(actions, t, A), reward)).ToList();
        }).ToList());
        return agent;
    }

    /// <summary>
    /// The same weights, episodes and draws give the same losses, weights after four updates, and actions in an episode
    /// longer than the context. Most sequences of the batches are shorter than the context.
    /// </summary>
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    public void TrainingAndActing_MatchTheReference(int index)
    {
        var fixture = Data.Value.GetProperty("cases")[index];
        using var agent = FromFixture(fixture);
        double[] mean = Values(fixture.GetProperty("mean")), std = Values(fixture.GetProperty("std"));
        for (int j = 0; j < S; j++)
        {
            Assert.Equal(mean[j], agent.GetStateMean()[j], 12);
            Assert.Equal(std[j], agent.GetStateStd()[j], 12);
        }

        foreach (double loss in Values(fixture.GetProperty("losses"))) Assert.Equal(loss, agent.Train(), 10);
        foreach (var (name, here, there) in Weights(agent.Network, fixture.GetProperty("final")))
        {
            var trained = here.AsSpan().ToArray();
            for (int i = 0; i < there.Length; i++)
                Assert.True(Math.Abs(there[i] - trained[i]) < 1e-9, $"{name}[{i}]: {trained[i]:R}, reference {there[i]:R}");
        }

        double[] observed = Values(fixture.GetProperty("observed")), expected = Values(fixture.GetProperty("evaluationActions"));
        double[] rewards = Values(fixture.GetProperty("evaluationRewards"));
        for (int t = 0; t < rewards.Length; t++)
        {
            var action = agent.SelectAction(Row(observed, t, S), training: false);
            for (int j = 0; j < A; j++) Assert.Equal(expected[t * A + j], action[j], 9);
            agent.StoreExperience(Row(observed, t, S), action, rewards[t], Row(observed, t, S), done: false);
        }
    }

    /// <summary>The authors' weights: N(0, 0.02) in the GPT, N(0, 1) timesteps, PyTorch's defaults elsewhere, zero biases in the GPT.</summary>
    [Fact]
    public void InitialWeights_AreDistributedAsTheAuthors()
    {
        using var agent = new DecisionTransformerAgent<double>(new DecisionTransformerOptions<double> { StateSize = 48, Seed = 3 });
        var network = agent.Network;
        network.MaterializeParameters();
        static double Deviation(Tensor<double> tensor)
        {
            var values = tensor.AsSpan().ToArray();
            double mean = values.Average();
            return Math.Sqrt(values.Average(v => (v - mean) * (v - mean)));
        }

        foreach (var block in network.Blocks)
        {
            var attention = Assert.IsType<MultiHeadAttentionLayer<double>>(block.AttentionLayer);
            var up = (DenseLayer<double>)block.FfnUpLayer;
            var down = (DenseLayer<double>)block.FfnDownLayer;
            foreach (var weights in new[]
            {
                attention.GetQueryWeights(), attention.GetKeyWeights(), attention.GetValueWeights(), attention.GetOutputWeights(),
                up.GetWeights(), down.GetWeights(),
            })
                Assert.InRange(Deviation(weights), 0.0195, 0.0205);
            foreach (var bias in new[] { attention.GetQueryBias(), attention.GetValueBias(), attention.GetOutputBias(), up.GetBiases(), down.GetBiases() })
                Assert.All(Assert.IsType<Tensor<double>>(bias).AsSpan().ToArray(), value => Assert.Equal(0.0, value));
        }

        Assert.InRange(Deviation(((EmbeddingLayer<double>)network.Layers[3]).GetMaterializedEmbeddingTable()), 0.98, 1.02);
        double bound = 1.0 / Math.Sqrt(48);
        var state = ((DenseLayer<double>)network.Layers[1]).GetWeights().AsSpan().ToArray();
        Assert.All(state, value => Assert.InRange(value, -bound, bound));
        Assert.InRange(Deviation(((DenseLayer<double>)network.Layers[1]).GetWeights()), 0.95 * bound / Math.Sqrt(3), 1.05 * bound / Math.Sqrt(3));
    }

    [Fact]
    public void UnseededAgents_StartFromDifferentWeights()
    {
        static double[] Fresh()
        {
            using var agent = new DecisionTransformerAgent<double>(new DecisionTransformerOptions<double>
            {
                StateSize = 2, ActionSize = 2, EmbeddingDim = 8, NumLayers = 1, ContextLength = 2, MaxEpisodeLength = 4,
            });
            return agent.GetParameters().ToArray();
        }

        Assert.NotEqual(Fresh(), Fresh());
    }

    /// <summary>A copy made between two steps of an episode acts and trains exactly like the original.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void SavedInTheMiddleOfAnEpisode_ContinuesIdentically(bool clone)
    {
        var options = Small();
        using var agent = new DecisionTransformerAgent<double>(options);
        double Reward(int t) => Math.Sin(t);
        Vector<double> State(int t) => V(Math.Cos(t), Math.Sin(2 * t));
        void Play(DecisionTransformerAgent<double> player, int from, int to)
        {
            for (int t = from; t < to; t++)
                player.StoreExperience(State(t), player.SelectAction(State(t)), Reward(t), State(t + 1), done: t % 6 == 5);
        }

        Play(agent, 0, 15);
        for (int i = 0; i < 3; i++) agent.Train();
        using var copy = clone ? Assert.IsType<DecisionTransformerAgent<double>>(agent.Clone()) : new DecisionTransformerAgent<double>(options);
        if (!clone) copy.Deserialize(agent.Serialize());

        Assert.Equal(agent.StoredTransitionCount, copy.StoredTransitionCount);
        Assert.Equal(agent.CurrentContextReturnsToGo, copy.CurrentContextReturnsToGo);
        for (int t = 15; t < 24; t++)
        {
            Assert.Equal(agent.SelectAction(State(t)).ToArray(), copy.SelectAction(State(t)).ToArray());
            agent.StoreExperience(State(t), V(0.1, 0.2), Reward(t), State(t + 1), done: t % 6 == 5);
            copy.StoreExperience(State(t), V(0.1, 0.2), Reward(t), State(t + 1), done: t % 6 == 5);
        }

        for (int i = 0; i < agent.StoredTrajectoryCount; i++) Assert.Equal(agent.GetStoredReturnsToGo(i), copy.GetStoredReturnsToGo(i));
        Assert.Equal(agent.GetStateStd(), copy.GetStateStd());
    }

    [Fact]
    public void WithoutSaveReplayBuffer_ACopyActsAlike_ButHasNoData()
    {
        var options = new DecisionTransformerOptions<double>
        {
            StateSize = 2, ActionSize = 2, EmbeddingDim = 8, NumLayers = 1, ContextLength = 2, MaxEpisodeLength = 4, DropoutRate = 0.0,
            SaveReplayBuffer = false, Seed = 2,
        };
        using var agent = new DecisionTransformerAgent<double>(options);
        agent.StoreExperience(V(0.5, 3.0), V(0.1, 0.2), 2.0, V(0, 0), done: false);
        agent.StoreExperience(V(1.5, 1.0), V(0.3, 0.2), 1.0, V(0, 0), done: true);
        using var copy = Assert.IsType<DecisionTransformerAgent<double>>(agent.Clone());
        Assert.Equal(0, copy.StoredTransitionCount);
        Assert.Equal(agent.GetStateMean(), copy.GetStateMean());
        Assert.Equal(agent.Predict(V(0.2, 0.4)).ToArray(), copy.Predict(V(0.2, 0.4)).ToArray());
    }

    /// <summary>An episode a time limit cuts is data too, and the next one starts from its first timestep.</summary>
    [Fact]
    public void TruncatedEpisode_JoinsTheData()
    {
        using var agent = new DecisionTransformerAgent<double>(Small());
        agent.StoreExperience(V(0, 1), V(0.1, 0.2), 1.0, V(1, 0), terminated: false, truncated: false);
        agent.StoreExperience(V(1, 0), V(0.1, 0.2), 2.0, V(1, 1), terminated: false, truncated: true);
        Assert.Equal(1, agent.StoredTrajectoryCount);
        Assert.Equal(new[] { 3.0, 2.0 }, agent.GetStoredReturnsToGo(0));
    }

    [Fact]
    public void WrongLengths_AreRejected()
    {
        using var agent = new DecisionTransformerAgent<double>(Small());
        Assert.Throws<ArgumentException>(() => agent.Train(V(0, 1), V(1, 0, 0)));
        Assert.Throws<ArgumentException>(() => agent.Train(V(0, 1, 2), V(1, 0)));
        Assert.Throws<ArgumentException>(() => agent.StoreExperience(V(0, 1), V(1), 0.0, V(0, 1), done: true));
        Assert.Throws<ArgumentException>(() => agent.SelectAction(V(1)));
    }

    /// <summary>A single example is the first step of an episode, so training on it moves what Predict answers.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void SupervisedTraining_TeachesPredict(bool continuous)
    {
        using var agent = new DecisionTransformerAgent<double>(new DecisionTransformerOptions<double>
        {
            StateSize = 2, ActionSize = 2, EmbeddingDim = 16, NumLayers = 1, ContextLength = 2, MaxEpisodeLength = 4, DropoutRate = 0.0,
            IsContinuous = continuous, LearningRate = 0.01, WarmupSteps = 0, TargetReturn = 3.0, Seed = 4,
        });
        Vector<double> first = V(1, 0), second = V(0, 1);
        for (int i = 0; i < 150; i++)
        {
            agent.Train(first, continuous ? V(0.5, -0.5) : V(1, 0));
            agent.Train(second, continuous ? V(-0.5, 0.5) : V(0, 1));
        }

        var one = agent.Predict(first);
        var two = agent.Predict(second);
        Assert.True(one[0] > one[1] + 0.5 && two[1] > two[0] + 0.5, $"({one[0]}, {one[1]}) and ({two[0]}, {two[1]})");
    }

    /// <summary>While training, discrete actions follow the model's distribution; otherwise the most likely one is taken.</summary>
    [Fact]
    public void DiscreteActions_AreSampledWhileTraining()
    {
        using var agent = new DecisionTransformerAgent<double>(Small(continuous: false));
        var state = V(0.3, -0.4);
        var logits = agent.PredictContext([0.0], [state], [null], 0)[0];
        double probability = Math.Exp(logits[0]) / (Math.Exp(logits[0]) + Math.Exp(logits[1]));
        int first = 0;
        const int draws = 1000;
        for (int i = 0; i < draws; i++)
        {
            agent.ResetEpisode();
            if (agent.SelectAction(state, training: true)[0] == 1.0) first++;
        }

        // Five standard deviations of the binomial count.
        Assert.InRange(first / (double)draws, probability - 5 * Math.Sqrt(probability * (1 - probability) / draws),
            probability + 5 * Math.Sqrt(probability * (1 - probability) / draws));
        agent.ResetEpisode();
        Assert.Equal(1.0, agent.SelectAction(state, training: false)[logits[0] >= logits[1] ? 0 : 1]);
    }
}
