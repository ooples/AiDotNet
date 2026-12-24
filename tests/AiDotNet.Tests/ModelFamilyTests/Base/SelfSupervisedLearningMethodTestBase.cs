using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.SelfSupervisedLearning;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// Small, real parts for self-supervised fixtures: the methods wrap an encoder and heads the caller supplies (#2139).
/// </summary>
public static class SslFixtureParts
{
    /// <summary>The seeded configuration every fixture uses, so a run is reproducible.</summary>
    public static SelfSupervisedLearningConfig<double> Config() => new()
    {
        Seed = 1,
        ProjectorOutputDimension = 8,
        ProjectorHiddenDimension = 16,
        MoCo = new MoCoConfig { QueueSize = 16 },
        DINO = new DINOConfig { BottleneckDimension = 4, NumLocalCrops = 1 },
        MAE = new MAEConfig { DecoderEmbedDimension = 8, DecoderDepth = 1, DecoderNumHeads = 2 },
    };

    /// <summary>
    /// A seeded two-layer encoder, already materialized. Every call builds the same weights, so a momentum encoder made
    /// from a second call starts as the online encoder's copy, as a method's own momentum encoder does.
    /// </summary>
    public static NeuralNetwork<double> Encoder(int inputSize = 5, int outputSize = 8)
    {
        var layers = new List<ILayer<double>>
        {
            new DenseLayer<double>(16, activationFunction: new ReLUActivation<double>()),
            new DenseLayer<double>(outputSize, activationFunction: (IActivationFunction<double>?)null),
        };
        var encoder = new NeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: inputSize, outputSize: outputSize,
            layers: layers) { RandomSeed = 7 });
        _ = encoder.Predict(new Tensor<double>(new[] { 1, inputSize }));
        return encoder;
    }

    /// <summary>A small vision transformer for one-channel 8x8 images with 2-pixel patches.</summary>
    public static SelfSupervisedVisionTransformer<double> PatchEncoder() => new(new SelfSupervisedVisionTransformerOptions
    {
        ImageHeight = 8, ImageWidth = 8, Channels = 1, PatchSize = 2, EmbeddingDimension = 8, Depth = 1, Heads = 2, Seed = 7,
    });

    /// <summary>An MLP projection head from the encoder's 8 outputs.</summary>
    public static MLPProjector<double> Mlp(int seed) => new(8, 16, 8, seed: seed);
}

/// <summary>
/// Family invariants for self-supervised learning methods, driven through <see cref="ISelfSupervisedLearningMethod{T}.TrainStep"/> (#2139).
/// </summary>
/// <remarks>
/// Writing this family found that no method trained: TrainStep returned a zero loss and changed nothing for all ten.
/// These invariants hold for every method, contrastive, non-contrastive, self-distillation or generative: a training step
/// reports a real (finite, non-zero) loss and moves the encoder, and encoding is a deterministic read that changes
/// nothing.
/// </remarks>
public abstract class SelfSupervisedLearningMethodTestBase
{
    /// <summary>Subclasses return their concrete method, built from <see cref="SslFixtureParts"/>.</summary>
    protected abstract ISelfSupervisedLearningMethod<double> CreateMethod();

    /// <summary>The batch shape: 8 feature vectors, or 8 one-channel 8x8 images for a method that works on patches.</summary>
    protected virtual int[] BatchShape(ISelfSupervisedLearningMethod<double> method) =>
        method is MAE<double> or iBOT<double> ? new[] { 8, 1, 8, 8 } : new[] { 8, 5 };

    private Tensor<double> Batch(ISelfSupervisedLearningMethod<double> method, int seed)
    {
        var t = new Tensor<double>(BatchShape(method));
        var rng = RandomHelper.CreateSeededRandom(seed);
        for (int i = 0; i < t.Length; i++) t[i] = rng.NextDouble() * 2 - 1;
        return t;
    }

    private static double MaxDifference(Vector<double> a, Vector<double> b)
    {
        double max = 0;
        for (int i = 0; i < a.Length; i++) max = Math.Max(max, Math.Abs(a[i] - b[i]));
        return max;
    }

    [ScaledFact(120000)]
    public async Task TrainStep_ReportsAFiniteNonZeroLoss()
    {
        await Task.Yield();
        var method = CreateMethod();
        var batch = Batch(method, 1);

        for (int step = 0; step < 3; step++)
        {
            double loss = Convert.ToDouble(method.TrainStep(batch).Loss);
            Assert.False(double.IsNaN(loss) || double.IsInfinity(loss), $"Step {step + 1} loss is {loss}.");
            Assert.True(loss != 0.0, $"Step {step + 1} reported a zero loss: the method did not compute its objective.");
        }
    }

    [ScaledFact(120000)]
    public async Task TrainStep_MovesTheEncoder()
    {
        await Task.Yield();
        var method = CreateMethod();
        var batch = Batch(method, 2);
        var before = method.GetEncoder().GetParameters();

        for (int step = 0; step < 3; step++) method.TrainStep(batch);

        Assert.True(MaxDifference(before, method.GetEncoder().GetParameters()) > 0,
            "Three training steps left every encoder parameter unchanged.");
    }

    [ScaledFact(120000)]
    public async Task Encode_IsDeterministicAndChangesNothing()
    {
        await Task.Yield();
        var method = CreateMethod();
        var batch = Batch(method, 3);
        var parameters = method.GetParameters();

        var first = method.Encode(batch);
        var second = method.Encode(batch);

        for (int i = 0; i < first.Length; i++) Assert.Equal(first[i], second[i]);
        Assert.Equal(0.0, MaxDifference(parameters, method.GetParameters()));
    }

    [ScaledFact(120000)]
    public async Task DeepCopy_TrainsOnItsOwnAndLikeTheOriginal()
    {
        await Task.Yield();
        var method = (SelfSupervisedLearningMethodBase<double>)CreateMethod();
        var batch = Batch(method, 4);
        method.TrainStep(batch);

        var copy = (SelfSupervisedLearningMethodBase<double>)method.DeepCopy();
        var before = method.GetParameters();
        Assert.Equal(before.ToArray(), copy.GetParameters().ToArray());
        double copied = copy.TrainStep(batch).Loss;
        copied += copy.TrainStep(batch).Loss;
        Assert.Equal(before.ToArray(), method.GetParameters().ToArray());

        double original = method.TrainStep(batch).Loss;
        original += method.TrainStep(batch).Loss;
        Assert.Equal(original, copied, 10);
        Assert.True(MaxDifference(method.GetParameters(), copy.GetParameters()) < 1e-10);
    }

    [ScaledFact(120000)]
    public async Task SavedState_ContinuesTrainingExactly()
    {
        await Task.Yield();
        var method = (SelfSupervisedLearningMethodBase<double>)CreateMethod();
        var batch = Batch(method, 5);
        method.TrainStep(batch);
        method.TrainStep(batch);

        var restored = (SelfSupervisedLearningMethodBase<double>)CreateMethod();
        restored.Deserialize(method.Serialize());

        for (int step = 0; step < 2; step++)
            Assert.Equal(method.TrainStep(batch).Loss, restored.TrainStep(batch).Loss, 10);
        Assert.True(MaxDifference(method.GetParameters(), restored.GetParameters()) < 1e-10);
        Assert.Equal(method.Encode(batch).ToArray(), restored.Encode(batch).ToArray());
    }

    [ScaledFact(120000)]
    public async Task WithParameters_LeavesTheOriginalAlone()
    {
        await Task.Yield();
        var method = (SelfSupervisedLearningMethodBase<double>)CreateMethod();
        method.Encode(Batch(method, 6));
        var before = method.GetParameters();
        var changed = new Vector<double>(before.Select(value => value + 1).ToArray());

        var copy = method.WithParameters(changed);

        Assert.Equal(before.ToArray(), method.GetParameters().ToArray());
        Assert.Equal(changed.ToArray(), ((SelfSupervisedLearningMethodBase<double>)copy).GetParameters().ToArray());
    }
}
