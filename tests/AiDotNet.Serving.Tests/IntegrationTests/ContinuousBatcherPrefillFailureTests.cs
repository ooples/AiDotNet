// Copyright (c) CrowdTrainer LLC. All rights reserved.
// A paged prefill forward that throws (e.g. PagedKVCache failing to lazily allocate a block's storage) must
// complete the affected request(s) with an error and free their cache slots, never leave them stuck
// Prefilling with a slot that AllocateSequence rejects on every retry.

using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Inference;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Serving.ContinuousBatching;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Serving.Tests.IntegrationTests;

public class ContinuousBatcherPrefillFailureTests
{
    // Delegates the paged forward to the real incremental model, throwing instead while Fail is set.
    private sealed class FailingForwardModel : NeuralNetwork<float>
    {
        private readonly NeuralNetworkBase<float> _inner;
        public bool Fail { get; set; }
        public int FailedForwards { get; private set; }

        public FailingForwardModel(NeuralNetworkBase<float> inner)
            : base(new NeuralNetworkArchitecture<float>(
                inputType: InputType.OneDimensional,
                taskType: NeuralNetworkTaskType.TextGeneration,
                complexity: NetworkComplexity.Simple,
                inputSize: 1,
                outputSize: 2,
                layers: new List<AiDotNet.Interfaces.ILayer<float>>
                {
                    new DenseLayer<float>(2, activationFunction: new AiDotNet.ActivationFunctions.IdentityActivation<float>())
                }))
        {
            _inner = inner;
        }

        internal override Tensor<float> PredictWithContext(Tensor<float> input, InferenceForwardContext context)
        {
            if (Fail)
            {
                FailedForwards++;
                throw new InvalidOperationException("Failed to allocate PagedKVCache block storage (test).");
            }
            return _inner.PredictWithContext(input, context);
        }
    }

    private static GenerationRequest<float> Greedy(int[] prompt, int maxNew) => new()
    {
        PromptTokenIds = new List<int>(prompt),
        MaxNewTokens = maxNew,
        Temperature = 0f
    };

    // Mirrors the background loop: a Step that throws is swallowed and the loop keeps stepping.
    private static void StepUntil(ContinuousBatcher<float> batcher, Func<bool> done, int budget)
    {
        while (!done() && budget-- > 0)
        {
            try { batcher.Step(); }
            catch (InvalidOperationException) { }
        }
    }

    private static (FailingForwardModel Model, AiDotNet.Inference.PagedAttention.PagedKVCache<float> Cache) Build()
    {
        var wrapper = ContinuousBatcherPagedEquivalenceTests.BuildWrapper();
        var inner = wrapper.IncrementalModel;
        var cache = wrapper.IncrementalCache;
        Assert.True(inner is not null && cache is not null, wrapper.IncrementalUnavailableReason);
        return (new FailingForwardModel(inner!), cache!);
    }

    [Fact(Timeout = 120000)]
    public async Task SinglePrefill_ForwardThrows_FailsRequestAndFreesCache_ThenRetrySucceeds()
    {
        await Task.Yield();
        var (model, cache) = Build();
        var config = new ContinuousBatcherConfig { AutoStart = false, EosTokenId = 999 };
        using var batcher = new ContinuousBatcher<float>(config, model, cache);
        int activeBefore = cache.GetStats().ActiveSequences;

        model.Fail = true;
        var failed = batcher.GenerateAsync(Greedy(new[] { 1, 2, 3 }, 4));
        StepUntil(batcher, () => failed.IsCompleted, 10);

        Assert.True(failed.IsCompleted, "a request whose prefill forward throws must complete, not stay Prefilling");
        var failedResult = await failed;
        Assert.Equal(StopReason.Error, failedResult.FinishReason);
        Assert.Contains("block storage", failedResult.Error);
        Assert.Equal(1, model.FailedForwards);
        Assert.Equal(activeBefore, cache.GetStats().ActiveSequences); // the failed slots were freed

        // Once the forward works again, a new request prefills and generates normally.
        model.Fail = false;
        var retry = batcher.GenerateAsync(Greedy(new[] { 1, 2, 3 }, 4));
        StepUntil(batcher, () => retry.IsCompleted, 20);
        Assert.True(retry.IsCompleted);
        var retryResult = await retry;
        Assert.Null(retryResult.Error);
        Assert.Equal(4, retryResult.GeneratedTokens.Count);
    }

    [Fact(Timeout = 120000)]
    public async Task BatchedPrefill_ForwardThrows_FailsEveryRowAndFreesCache()
    {
        await Task.Yield();
        var (model, cache) = Build();
        var config = new ContinuousBatcherConfig { AutoStart = false, EosTokenId = 999 };
        Assert.True(config.SupportsBatchedPrefill);
        using var batcher = new ContinuousBatcher<float>(config, model, cache);
        int activeBefore = cache.GetStats().ActiveSequences;

        model.Fail = true;
        var a = batcher.GenerateAsync(Greedy(new[] { 1, 2, 3 }, 4));
        var b = batcher.GenerateAsync(Greedy(new[] { 7, 8 }, 4));
        StepUntil(batcher, () => a.IsCompleted && b.IsCompleted, 10);

        Assert.True(a.IsCompleted && b.IsCompleted, "every row of a failed batched prefill must complete");
        Assert.Equal(StopReason.Error, (await a).FinishReason);
        Assert.Equal(StopReason.Error, (await b).FinishReason);
        Assert.Equal(1, model.FailedForwards); // one batched forward, no per-row retry storm
        Assert.Equal(activeBefore, cache.GetStats().ActiveSequences); // the failed slots were freed

        model.Fail = false;
        var retry = batcher.GenerateAsync(Greedy(new[] { 7, 8 }, 3));
        StepUntil(batcher, () => retry.IsCompleted, 20);
        Assert.True(retry.IsCompleted);
        Assert.Null((await retry).Error);
    }
}
