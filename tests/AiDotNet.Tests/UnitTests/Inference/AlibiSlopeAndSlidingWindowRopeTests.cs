// Regression tests for #2945: ALiBi slopes for non-power-of-2 head counts, and RoPE positions under a
// sliding-window KV cache.

using System;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Inference;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Inference;

public class AlibiSlopeAndSlidingWindowRopeTests
{
    // transformers build_alibi_tensor(torch.ones(1, 2), n, torch.float64)[:, 0, 1] (BLOOM / MPT / Falcon), the
    // values quoted in #2945.
    public static TheoryData<int, double[]> ReferenceSlopes => new()
    {
        { 4, new[] { 0.25, 0.0625, 0.015625, 0.00390625 } },
        { 6, new[] { 0.25, 0.0625, 0.015625, 0.00390625, 0.5, 0.125 } },
        { 8, new[] { 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125, 0.00390625 } },
        {
            12,
            new[]
            {
                0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125, 0.00390625,
                0.70710678118654757, 0.35355339059327379, 0.17677669529663687, 0.088388347648318433,
            }
        },
    };

    [Theory(Timeout = 60000)]
    [MemberData(nameof(ReferenceSlopes))]
    public async Task AlibiLayerSlopes_MatchBuildAlibiTensor(int heads, double[] expected)
    {
        await Task.Yield();
        var slopes = new ALiBiPositionalBiasLayer<double>(heads, 16).GetSlopes();
        Assert.Equal(expected.Length, slopes.Length);
        for (int h = 0; h < expected.Length; h++)
            Assert.Equal(expected[h], slopes[h], 12);
    }

    [Theory(Timeout = 60000)]
    [MemberData(nameof(ReferenceSlopes))]
    public async Task SharedSlopeHelper_MatchesBuildAlibiTensor_ForEveryAlibiPath(int heads, double[] expected)
    {
        await Task.Yield();
        // The helper feeds the layer, the paged attention kernels, LlamaNetwork's sqrt-ALiBi and Voicebox.
        var slopes = AlibiSlopeHelper.ComputeSlopes(heads);
        var single = AlibiSlopeHelper.ComputeSlopesSingle(heads);
        var llama = LlamaNetwork<double>.AlibiSlopes(heads);
        for (int h = 0; h < expected.Length; h++)
        {
            Assert.Equal(expected[h], slopes[h], 12);
            Assert.Equal((float)expected[h], single[h]);
            Assert.Equal(expected[h], llama[h], 12);
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task SlidingWindowCache_WithRoPE_MatchesWindowedFullForward(bool groupedQuery)
    {
        await Task.Yield();
        // #2945 repro: one causal RoPE layer, window W = 4, decoding one token at a time. Reference: Mistral-style
        // sliding-window attention, i.e. the uncached forward over the last W tokens (RoPE is relative, so its last
        // row is exactly the windowed output at that step). Before the fix the error was 1e-2 from t = 5 on.
        const int L = 10, E = 8, H = 2, W = 4;
        int kvHeads = groupedQuery ? 1 : H;
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(2945);

        AiDotNet.Interfaces.ILayer<double> layer;
        if (groupedQuery)
        {
            var gqa = new CachedGroupedQueryAttention<double>(L, E, H, kvHeads,
                useFlashAttention: false, layerIndex: 0, useCausalMask: true);
            gqa.ConfigurePositionalEncoding(PositionalEncodingType.Rotary, maxSequenceLength: 64);
            layer = gqa;
        }
        else
        {
            var mha = new CachedMultiHeadAttention<double>(L, E, H,
                useFlashAttention: false, layerIndex: 0, useCausalMask: true);
            mha.ConfigurePositionalEncoding(PositionalEncodingType.Rotary, maxSequenceLength: 64);
            layer = mha;
        }

        var p = layer.GetParameters();
        var w = new double[p.Length];
        for (int i = 0; i < w.Length; i++) w[i] = rng.NextDouble() - 0.5;
        layer.SetParameters(new Vector<double>(w));

        var x = new double[L * E];
        for (int i = 0; i < x.Length; i++) x[i] = 2.0 * rng.NextDouble() - 1.0;

        void Attach(KVCache<double>? cache, bool inference)
        {
            if (layer is CachedMultiHeadAttention<double> m) { m.Cache = cache; m.InferenceMode = inference; }
            else if (layer is CachedGroupedQueryAttention<double> g) { g.Cache = cache; g.InferenceMode = inference; }
        }

        var cache = new KVCache<double>(new KVCacheConfig
        {
            NumLayers = 1, NumHeads = kvHeads, HeadDimension = E / H, MaxSequenceLength = 64, MaxBatchSize = 1,
            UseSlidingWindow = true, WindowSize = W,
        });
        Attach(cache, true);
        var cached = new double[L][];
        for (int t = 0; t < L; t++)
        {
            var token = new double[E];
            Array.Copy(x, t * E, token, 0, E);
            cached[t] = layer.Forward(new Tensor<double>(token, new[] { 1, 1, E })).ToArray();
        }

        Assert.Equal(W, cache.GetLayerSequenceLength(0));
        Assert.Equal(L, cache.GetLayerPosition(0));

        Attach(null, false);
        for (int t = 0; t < L; t++)
        {
            int start = Math.Max(0, t - W + 1);
            int len = t - start + 1;
            var window = new double[len * E];
            Array.Copy(x, start * E, window, 0, window.Length);
            var full = layer.Forward(new Tensor<double>(window, new[] { 1, len, E })).ToArray();
            double maxDiff = 0;
            for (int d = 0; d < E; d++)
                maxDiff = Math.Max(maxDiff, Math.Abs(full[(len - 1) * E + d] - cached[t][d]));
            Assert.True(maxDiff < 1e-9, $"step {t}: sliding-window cached decode differs from the windowed forward by {maxDiff:E3}.");
        }
    }

    [Fact(Timeout = 60000)]
    public async Task RopeTables_GrowGeometrically_SoAdvancingPositionsDoNotReallocateEveryToken()
    {
        await Task.Yield();
        // With a sliding window the absolute position keeps advancing; growing the tables one row at a time copied
        // them on every token. They now at least double, so positions 9..16 share one reallocation.
        var layer = new RotaryPositionalEncodingLayer<double>(8, 4);
        var (first, _) = layer.GetInterleavedCaches(9);
        Assert.True(first.Shape[0] >= 16, $"expected the tables to double to 16 rows, got {first.Shape[0]}.");
        for (int length = 10; length <= 16; length++)
        {
            var (cos, sin) = layer.GetInterleavedCaches(length);
            Assert.Same(first, cos);
            for (int pos = 0; pos < length; pos++)
                Assert.Equal(Math.Cos(pos), cos[new[] { pos, 0 }], 9);
            Assert.Equal(cos.Shape[0], sin.Shape[0]);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task KVCache_PositionSurvivesEviction_AndFollowsTruncationAndClear()
    {
        await Task.Yield();
        var cache = new KVCache<double>(new KVCacheConfig
        {
            NumLayers = 1, NumHeads = 1, HeadDimension = 2, MaxSequenceLength = 16, MaxBatchSize = 2,
            UseSlidingWindow = true, WindowSize = 4,
        });
        for (int t = 0; t < 6; t++)
        {
            var kv = new Tensor<double>(new double[] { t, t }, new[] { 1, 1, 1, 2 });
            cache.Append(0, kv, kv);
        }

        Assert.Equal(4, cache.GetLayerSequenceLength(0));
        Assert.Equal(6, cache.GetLayerPosition(0));

        // Dropping the last stored token (speculative rejection) moves the next position back by one.
        cache.Truncate(3);
        Assert.Equal(3, cache.GetLayerSequenceLength(0));
        Assert.Equal(5, cache.GetLayerPosition(0));

        cache.CopyBatchState(0, 1);
        Assert.Equal(5, cache.GetLayerPosition(0, 1));

        cache.Clear();
        Assert.Equal(0, cache.GetLayerPosition(0));
    }
}
