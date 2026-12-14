using System;
using System.Collections.Generic;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.WeightStreaming;

/// <summary>
/// Adam's step over weights paged through the streaming pool. A streamed weight holds an empty vector until the pool
/// pages it back, and each page-in drops the data of every weight the pool evicted to make room. Adam used to fan its
/// per-parameter updates across threads, so one thread's page-in could drop a weight another thread was updating: the
/// update threw on the empty placeholder or landed in a dropped array and was lost.
/// </summary>
[Collection("WeightStreaming-Singleton")]
public sealed class StreamedWeightAdamStepTests : IDisposable
{
    public StreamedWeightAdamStepTests(WeightStreamingResetFixture fixture)
    {
        _ = fixture;
        NeuralNetworkBase<float>.ResetWeightStreamingForTests();
    }

    public void Dispose() => NeuralNetworkBase<float>.ResetWeightStreamingForTests();

    [Fact]
    public void AdamStep_OverManyStreamedWeights_UnderATightBudget_MatchesTheSameStepOnResidentWeights()
    {
        // 64 weights of 1 KB each against a 4 KB budget: almost every page-in evicts, so a parallel step has many
        // threads paging weights in and out of one another for every step.
        const int count = 64;
        const int length = 256;
        const int steps = 20;
        WeightRegistry.Configure(new GpuOffloadOptions { StreamingPoolMaxResidentBytes = 4L * length * sizeof(float) });

        var streamed = new List<Tensor<float>>(count);
        var resident = new List<Tensor<float>>(count);
        var streamedGrads = new Dictionary<Tensor<float>, Tensor<float>>();
        var residentGrads = new Dictionary<Tensor<float>, Tensor<float>>();
        for (int p = 0; p < count; p++)
        {
            var weights = new float[length];
            var grads = new float[length];
            for (int i = 0; i < length; i++)
            {
                weights[i] = (float)Math.Sin(p * 31 + i) * 0.5f;
                grads[i] = (float)Math.Cos(p * 17 + i * 3) * 0.1f;
            }

            var s = new Tensor<float>(new[] { length }, new Vector<float>((float[])weights.Clone()));
            var r = new Tensor<float>(new[] { length }, new Vector<float>(weights));
            s.Lifetime = WeightLifetime.Streaming;
            WeightRegistry.RegisterWeight(s);
            streamed.Add(s);
            resident.Add(r);
            streamedGrads[s] = new Tensor<float>(new[] { length }, new Vector<float>((float[])grads.Clone()));
            residentGrads[r] = new Tensor<float>(new[] { length }, new Vector<float>(grads));
        }

        Assert.True(WeightRegistry.GetStreamingReport().EvictionCount > 0, "The budget must force evictions.");

        var streamedAdam = new AdamOptimizer<float, Tensor<float>, Tensor<float>>(
            null, new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>> { InitialLearningRate = 0.01 });
        var residentAdam = new AdamOptimizer<float, Tensor<float>, Tensor<float>>(
            null, new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>> { InitialLearningRate = 0.01 });
        for (int step = 0; step < steps; step++)
        {
            streamedAdam.Step(new TapeStepContext<float>(streamed, streamedGrads, 0f));
            residentAdam.Step(new TapeStepContext<float>(resident, residentGrads, 0f));
        }

        for (int p = 0; p < count; p++)
        {
            float[] expected = resident[p].ToArray();
            float[] actual = streamed[p].ToArray();
            Assert.Equal(length, actual.Length);
            for (int i = 0; i < length; i++)
            {
                Assert.True(AiDotNet.MixedPrecision.BitConverterHelper.SingleToInt32Bits(expected[i]) == AiDotNet.MixedPrecision.BitConverterHelper.SingleToInt32Bits(actual[i]),
                    $"Weight {p}[{i}]: streamed {actual[i]:R}, resident {expected[i]:R}.");
            }
        }
    }
}
