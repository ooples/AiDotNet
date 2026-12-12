using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Optimizers;

/// <summary>
/// <see cref="MuonOptimizerOptions{T, TInput, TOutput}.OrthogonalizeEmbeddingAndHead"/>, on one step of a bound network: by
/// default the token embedding (tied to the output head here) takes the AdamW step, and with the option it takes the
/// orthogonalized step, while the learned positional table stays on AdamW either way.
/// </summary>
public class MuonEmbeddingOrthogonalizationTests
{
    private const int Vocab = 16;
    private const int Width = 8;
    private const int Seq = 4;
    private const int Samples = 32;
    private const double LearningRate = 1e-3;

    private static (NeuralNetwork<float> Net, EmbeddingLayer<float> Embedding, LearnedPositionalEmbeddingLayer<float> Positions) CreateModel()
    {
        var embedding = new EmbeddingLayer<float>(Vocab, Width);
        var positions = new LearnedPositionalEmbeddingLayer<float>(Seq, Width);
        var layers = new List<ILayer<float>>
        {
            embedding,
            positions,
            new DenseLayer<float>(Width, (IActivationFunction<float>)new TanhActivation<float>()),
            new TiedEmbeddingHeadLayer<float>(embedding),
        };
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Simple, inputSize: Seq, outputSize: Vocab, layers: layers) { RandomSeed = 5 };
        var net = new NeuralNetwork<float>(architecture, lossFunction: new CrossEntropyWithLogitsLoss<float>());
        _ = net.Predict(new Tensor<float>(new[] { 1, Seq }));
        return (net, embedding, positions);
    }

    private static MuonOptimizerOptions<float, Tensor<float>, Tensor<float>> CreateOptions(bool orthogonalizeEmbedding) =>
        new()
        {
            InitialLearningRate = LearningRate,
            WeightDecay = 0.0,
            MaxIterations = 1,
            BatchSize = Samples,
            UseAdaptiveLearningRate = false,
            UseEarlyStopping = false,
            EnableGradientClipping = false,
            // Far below any gradient here, so a first AdamW step is the learning rate times the gradient's sign.
            Epsilon = 1e-20,
            OrthogonalizeEmbeddingAndHead = orthogonalizeEmbedding,
        };

    /// <summary>
    /// The fraction of changed entries of <paramref name="before"/> -> <paramref name="after"/> whose change is the
    /// learning rate itself: every changed entry for a first AdamW step (m/sqrt(v) is the gradient's sign), few for an
    /// orthogonalized one.
    /// </summary>
    private static double FractionAtLearningRate(float[] before, float[] after)
    {
        int changed = 0, atLr = 0;
        for (int i = 0; i < before.Length; i++)
        {
            double delta = Math.Abs(after[i] - before[i]);
            if (delta < 1e-7) continue;
            changed++;
            if (Math.Abs(delta - LearningRate) < 2e-5) atLr++;
        }

        Assert.True(changed > 0, "The table did not move.");
        LastStats = $"{changed}/{before.Length} entries changed, {atLr} by the learning rate";
        return atLr / (double)changed;
    }

    private static string LastStats = "";

    // One Muon step on the bound network's own parameter tensors with a fixed gradient for each.
    private static (double Embedding, double Positions) RunOneStep(bool orthogonalizeEmbedding)
    {
        var (net, embedding, positions) = CreateModel();
        var muon = new MuonOptimizer<float, Tensor<float>, Tensor<float>>(net, CreateOptions(orthogonalizeEmbedding));
        var parameters = new List<Tensor<float>>();
        foreach (var layer in net.Layers)
            if (layer is LayerBase<float> owner)
                foreach (var leaf in new[] { owner }.Concat(owner.GetSubLayers().OfType<LayerBase<float>>()))
                    foreach (var t in leaf.GetTrainableParameters())
                        if (!parameters.Exists(existing => ReferenceEquals(existing, t))) parameters.Add(t);
        var gradients = new Dictionary<Tensor<float>, Tensor<float>>();
        int seed = 1;
        foreach (var p in parameters)
        {
            var g = new Tensor<float>(p.Shape.ToArray());
            for (int i = 0; i < g.Length; i++) g.SetFlat(i, (float)Math.Sin(0.7 * (i + 1) * seed) * 0.1f);
            gradients[p] = g;
            seed++;
        }

        var embeddingTable = embedding.GetTrainableParameters()[0];
        var positionTable = positions.PositionTable.GetTrainableParameters()[0];
        var embeddingBefore = embeddingTable.ToArray();
        var positionsBefore = positionTable.ToArray();
        muon.Step(new AiDotNet.Tensors.Engines.Autodiff.TapeStepContext<float>(parameters.ToArray(), gradients, 0f));

        double embeddingFraction = FractionAtLearningRate(embeddingBefore, embeddingTable.ToArray());
        string embeddingStats = LastStats;
        double positionsFraction = FractionAtLearningRate(positionsBefore, positionTable.ToArray());
        LastStats = $"embedding: {embeddingStats}; positions: {LastStats}";
        return (embeddingFraction, positionsFraction);
    }

    [Fact]
    public void Default_EmbeddingAndPositionsTakeTheAdamWStep()
    {
        var (embedding, positions) = RunOneStep(orthogonalizeEmbedding: false);
        Assert.True(embedding > 0.99, $"The embedding did not take the AdamW step ({embedding:P1} of entries moved by the learning rate; {LastStats}).");
        Assert.True(positions > 0.99, $"The positional table did not take the AdamW step ({positions:P1}; {LastStats}).");
    }

    [Fact]
    public void OrthogonalizeEmbeddingAndHead_OrthogonalizesTheEmbeddingOnly()
    {
        var (embedding, positions) = RunOneStep(orthogonalizeEmbedding: true);
        Assert.True(embedding < 0.5, $"The embedding took the AdamW step ({embedding:P1} of entries moved by the learning rate; {LastStats}).");
        Assert.True(positions > 0.99, $"The positional table left the AdamW step ({positions:P1}; {LastStats}).");
    }

    /// <summary>
    /// A streaming build binds an optimizer constructed without a model to the configured network, as the in-memory
    /// build does. Unbound, Muon could not find the embedding and head it routes to AdamW and orthogonalized them too.
    /// </summary>
    [Fact(Timeout = 180000)]
    public async Task StreamingBuild_BindsTheOptimizerToTheModel()
    {
        var (net, _, _) = CreateModel();
        var muon = new MuonOptimizer<float, Tensor<float>, Tensor<float>>(null, CreateOptions(orthogonalizeEmbedding: false));
        Assert.Null(muon.Model);
        var xs = new Tensor<float>[Samples];
        var ys = new Tensor<float>[Samples];
        for (int i = 0; i < Samples; i++)
        {
            xs[i] = new Tensor<float>(new[] { Seq });
            ys[i] = new Tensor<float>(new[] { Seq });
            for (int t = 0; t < Seq; t++)
            {
                xs[i][t] = (i + t) % Vocab;
                ys[i][t] = (i * 3 + t) % Vocab;
            }
        }

        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(net)
            .ConfigureOptimizer(muon)
            .ConfigureLossFunction(new CrossEntropyWithLogitsLoss<float>())
            .ConfigureDataLoader(
                new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(Samples, (i, _) => Task.FromResult((xs[i], ys[i])), Samples),
                new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>> { Seed = 3 })
            .BuildAsync();

        Assert.Same(net, muon.Model);
        var adamOnly = muon.GetEmbeddingAndOutputHeadParameters();
        Assert.NotNull(adamOnly);
    }

    [Fact]
    public void Options_CopyConstructorKeepsTheSetting()
    {
        var options = new MuonOptimizerOptions<float, Tensor<float>, Tensor<float>> { OrthogonalizeEmbeddingAndHead = true };
        Assert.True(new MuonOptimizerOptions<float, Tensor<float>, Tensor<float>>(options).OrthogonalizeEmbeddingAndHead);
        Assert.False(new MuonOptimizerOptions<float, Tensor<float>, Tensor<float>>().OrthogonalizeEmbeddingAndHead);
    }
}
