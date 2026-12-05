using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.CreditAssignment;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.DistributedTraining;

/// <summary>
/// Streaming gradient accumulation under a configured non-backprop credit rule: the accumulated step must train the
/// rule (each micro-batch's gradients from the rule, token-weighted into one step), not back-propagation.
/// </summary>
public sealed partial class StreamingTrainingConfigurationTests
{
    private async Task<Vector<float>> TrainMlpStreaming(
        Tensor<float>[] inputs, Tensor<float>[] targets, int batchSize, int accumulation, long steps, ICreditRule<float>? rule)
    {
        var optimizer = CreateAdam();
        var model = CreateMlp(optimizer);
        model.SetParameters(CreateInitialWeights(model.GetParameters().Length, seed: 702));
        var options = StepOptions(steps);
        options.GradientAccumulationSteps = accumulation;
        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureDataLoader(CreateLoader(inputs, targets, batchSize), options)
            .ConfigureGpuAcceleration(CpuOnlyConfig());
        if (rule is { } r) builder = builder.ConfigureCreditRule(r);
        await builder.BuildAsync();
        return model.GetParameters();
    }

    [Fact(Timeout = 90000)]
    public async Task GradientAccumulation_UnderFeedbackAlignment_TrainsTheRule_AsOneLargerBatch()
    {
        var (inputs, targets) = CreateDataset(sampleCount: 24, seed: 701);
        const long steps = 3;

        var accumulated = await TrainMlpStreaming(inputs, targets, batchSize: 4, accumulation: 2, steps, CreditRules.FeedbackAlignment<float>(seed: 42));
        var oneBatch = await TrainMlpStreaming(inputs, targets, batchSize: 8, accumulation: 1, steps, CreditRules.FeedbackAlignment<float>(seed: 42));
        var backprop = await TrainMlpStreaming(inputs, targets, batchSize: 8, accumulation: 1, steps, rule: null);

        double ruleVsBackprop = MaxAbsDiff(oneBatch, backprop);
        Assert.True(ruleVsBackprop > 1e-4,
            $"Feedback alignment and back-propagation reached the same weights (max diff {ruleVsBackprop:R}); the comparison cannot tell them apart.");
        double diff = MaxAbsDiff(accumulated, oneBatch);
        double vsBackprop = MaxAbsDiff(accumulated, backprop);
        // fp32 summation order differs between 2 x 4 and 1 x 8, and Adam's early steps (about lr * sign(g)) amplify
        // that rounding on near-zero gradients; the bug this guards against moved the weights by about 6e-2.
        Assert.True(diff <= 1e-4,
            $"2 x 4 accumulated under feedback alignment differs from 1 x 8 under the rule by {diff:R} "
            + $"(and from 1 x 8 back-propagation by {vsBackprop:R}).");
    }

    private const int LmVocab = 24, LmWidth = 12, LmSeq = 4;

    private static (Tensor<float>[] Inputs, Tensor<float>[] Targets) CreateTokenDataset(int sampleCount, int seed)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var inputs = new Tensor<float>[sampleCount];
        var targets = new Tensor<float>[sampleCount];
        for (int i = 0; i < sampleCount; i++)
        {
            var x = new float[LmSeq];
            var y = new float[LmSeq];
            for (int t = 0; t < LmSeq; t++)
            {
                x[t] = rng.Next(LmVocab);
                y[t] = rng.Next(LmVocab);
            }
            inputs[i] = new Tensor<float>(new[] { LmSeq }, new Vector<float>(x));
            targets[i] = new Tensor<float>(new[] { LmSeq }, new Vector<float>(y));
        }
        return (inputs, targets);
    }

    private static NeuralNetwork<float> CreateTinyLm(IGradientBasedOptimizer<float, Tensor<float>, Tensor<float>> optimizer)
    {
        var emb = new EmbeddingLayer<float>(LmVocab, LmWidth);
        var layers = new List<ILayer<float>> { emb };
        for (int b = 0; b < 4; b++)
            layers.Add(new DenseLayer<float>(LmWidth, activationFunction: new TanhActivation<float>()));
        layers.Add(new RMSNormalizationLayer<float>(LmWidth));
        layers.Add(new TiedEmbeddingHeadLayer<float>(emb));
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Simple,
            inputSize: LmWidth,
            outputSize: LmVocab,
            layers: layers)
        {
            RandomSeed = 703,
        };
        var net = new NeuralNetwork<float>(arch, optimizer: optimizer, lossFunction: new CrossEntropyWithLogitsLoss<float>());
        _ = net.Predict(new Tensor<float>(new[] { 1, LmSeq }));
        return net;
    }

    private async Task<Vector<float>> TrainLmStreaming(
        Tensor<float>[] inputs, Tensor<float>[] targets, int batchSize, int accumulation, long steps, bool localObjective)
    {
        var optimizer = CreateAdam();
        var model = CreateTinyLm(optimizer);
        var options = StepOptions(steps);
        options.GradientAccumulationSteps = accumulation;
        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureLossFunction(new CrossEntropyWithLogitsLoss<float>())
            .ConfigureDataLoader(CreateLoader(inputs, targets, batchSize), options)
            .ConfigureGpuAcceleration(CpuOnlyConfig());
        if (localObjective)
        {
            // Every vocabulary row is a candidate (no sampling), so a micro-batch's local losses are exact row means.
            builder = builder.ConfigureCreditRule(new BlockwiseAnchorLocalErrorCreditRule<float>(
                readoutLayerCount: 2, anchorStride: 2, maxCandidates: LmVocab, localWeight: 0.8,
                detachReadoutOnHiddenBlocks: true, useDepthProgressiveWeight: false, streamBlocksSequentially: true, seed: 11));
        }
        await builder.BuildAsync();
        return model.GetParameters();
    }

    [Fact(Timeout = 90000)]
    public async Task GradientAccumulation_UnderALocalObjectiveRule_TrainsTheRule_AsOneLargerBatch()
    {
        var (inputs, targets) = CreateTokenDataset(sampleCount: 24, seed: 704);
        const long steps = 3;

        var accumulated = await TrainLmStreaming(inputs, targets, batchSize: 4, accumulation: 2, steps, localObjective: true);
        var oneBatch = await TrainLmStreaming(inputs, targets, batchSize: 8, accumulation: 1, steps, localObjective: true);
        var backprop = await TrainLmStreaming(inputs, targets, batchSize: 8, accumulation: 1, steps, localObjective: false);

        double ruleVsBackprop = MaxAbsDiff(oneBatch, backprop);
        Assert.True(ruleVsBackprop > 1e-4,
            $"The blockwise local-objective rule and back-propagation reached the same weights (max diff {ruleVsBackprop:R}).");
        double diff = MaxAbsDiff(accumulated, oneBatch);
        double vsBackprop = MaxAbsDiff(accumulated, backprop);
        Assert.True(diff <= 1e-5,
            $"2 x 4 accumulated under the local-objective rule differs from 1 x 8 under the rule by {diff:R} "
            + $"(and from 1 x 8 back-propagation by {vsBackprop:R}).");
    }
}
