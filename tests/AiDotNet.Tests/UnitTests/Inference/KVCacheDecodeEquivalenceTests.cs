// Copyright (c) CrowdTrainer LLC. All rights reserved.
// #1632 / #95 item: wire + verify KV-cache autoregressive decode. The KV cache only saves
// compute if a decode loop feeds ONE token at a time and relies on the cache instead of
// recomputing the whole prefix. This proves that incremental cached decode (token-by-token)
// produces the SAME output as a single full-sequence forward — i.e. the cache path is causally
// correct and the wired KV cache actually works for decode.

using System;
using System.Threading.Tasks;
using AiDotNet.Inference;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Inference;

public class KVCacheDecodeEquivalenceTests
{
    [Fact(Timeout = 120000)]
    public async Task IncrementalCachedDecode_MatchesFullSequenceForward()
    {
        await Task.Yield();
        const int seqLen = 6, embDim = 16, heads = 4, headDim = embDim / heads;

        var mha = new CachedMultiHeadAttention<float>(
            sequenceLength: seqLen, embeddingDimension: embDim, headCount: heads,
            useFlashAttention: true, layerIndex: 0, useCausalMask: true)
        {
            InferenceMode = true,
        };
        var cache = new KVCache<float>(numLayers: 1, numHeads: heads, headDim: headDim,
            maxSeqLen: seqLen, maxBatchSize: 1);
        mha.Cache = cache;

        // Deterministic input [1, seqLen, embDim].
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(20260616);
        var data = new float[seqLen * embDim];
        for (int i = 0; i < data.Length; i++) data[i] = (float)(rng.NextDouble() - 0.5);
        var full = new Tensor<float>(data, new[] { 1, seqLen, embDim });

        // Run A — one full-sequence forward (token t attends 0..t via the causal mask).
        cache.Clear();
        var outFull = mha.Forward(full);
        Assert.Equal(new[] { 1, seqLen, embDim }, outFull.Shape.ToArray());

        // Run B — autoregressive decode: feed one token at a time; the cache accumulates K/V so
        // token t attends over the cached 0..t. This is the real decode path.
        cache.Clear();
        var outIncr = new float[seqLen * embDim];
        for (int t = 0; t < seqLen; t++)
        {
            var tok = new float[embDim];
            Array.Copy(data, t * embDim, tok, 0, embDim);
            var stepOut = mha.Forward(new Tensor<float>(tok, new[] { 1, 1, embDim }));
            Assert.Equal(new[] { 1, 1, embDim }, stepOut.Shape.ToArray());
            var s = stepOut.AsSpan();
            for (int e = 0; e < embDim; e++) outIncr[t * embDim + e] = s[e];
        }
        // The cache must have grown to the full sequence — proves decode actually used it.
        Assert.Equal(seqLen, cache.CurrentLength);

        // Causal equivalence: per-token incremental decode == the full forward's per-token output.
        var f = outFull.AsSpan();
        double num = 0, den = 1e-12;
        for (int i = 0; i < outIncr.Length; i++) { double d = outIncr[i] - f[i]; num += d * d; den += (double)f[i] * f[i]; }
        double relErr = Math.Sqrt(num / den);
        Assert.True(relErr < 1e-4,
            $"incremental cached decode diverges from the full-sequence forward (relErr={relErr:E3}) — "
          + "the KV-cache decode path is not causally equivalent to a single forward.");
    }
    // Issue #2890 (1): in a stack sharing one KVCache, layer 0 has already appended the step's tokens when
    // layer 1 runs, so a RoPE start position read from layer 0's length rotated layer 1's new Q/K at n + seqLen
    // instead of n. Prefill 3 tokens, decode 3 one at a time through two RoPE layers; the cached outputs must
    // equal a full causal forward (the issue measured 6.8e-3 on the decode steps).
    [Theory(Timeout = 120000)]
    [InlineData(false, true)]
    [InlineData(false, false)]
    [InlineData(true, true)]
    [InlineData(true, false)]
    public async Task TwoLayerRoPEStack_CachedDecode_MatchesFullForward(bool groupedQuery, bool flash)
    {
        await Task.Yield();
        const int nLayers = 2, seqLen = 6, embDim = 8, heads = 2, headDim = embDim / heads;
        int kvHeads = groupedQuery ? 1 : heads;

        var layers = new AiDotNet.Interfaces.ILayer<double>[nLayers];
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(2890);
        for (int l = 0; l < nLayers; l++)
        {
            if (groupedQuery)
            {
                var gqa = new CachedGroupedQueryAttention<double>(seqLen, embDim, heads, kvHeads,
                    useFlashAttention: flash, layerIndex: l, useCausalMask: true);
                gqa.ConfigurePositionalEncoding(AiDotNet.Enums.PositionalEncodingType.Rotary, maxSequenceLength: 64);
                layers[l] = gqa;
            }
            else
            {
                var mha = new CachedMultiHeadAttention<double>(seqLen, embDim, heads,
                    useFlashAttention: flash, layerIndex: l, useCausalMask: true);
                mha.ConfigurePositionalEncoding(AiDotNet.Enums.PositionalEncodingType.Rotary, maxSequenceLength: 64);
                layers[l] = mha;
            }

            var p = layers[l].GetParameters();
            var w = new double[p.Length];
            for (int i = 0; i < w.Length; i++) w[i] = (rng.NextDouble() - 0.5) * 0.8;
            layers[l].SetParameters(new AiDotNet.Tensors.LinearAlgebra.Vector<double>(w));
        }

        var data = new double[seqLen * embDim];
        for (int i = 0; i < data.Length; i++) data[i] = rng.NextDouble() - 0.5;

        Tensor<double> RunStack(Tensor<double> x)
        {
            foreach (var layer in layers) x = layer.Forward(x);
            return x;
        }

        void SetInference(bool on, KVCache<double>? cache)
        {
            foreach (var layer in layers)
            {
                if (layer is CachedMultiHeadAttention<double> m) { m.Cache = cache; m.InferenceMode = on; }
                else if (layer is CachedGroupedQueryAttention<double> g) { g.Cache = cache; g.InferenceMode = on; }
            }
        }

        SetInference(false, null);
        var full = RunStack(new Tensor<double>((double[])data.Clone(), new[] { 1, seqLen, embDim })).ToArray();

        var kv = new KVCache<double>(nLayers, kvHeads, headDim, 64, 1);
        SetInference(true, kv);
        var cached = new double[seqLen * embDim];
        const int prefill = 3;
        var pre = new double[prefill * embDim];
        Array.Copy(data, pre, pre.Length);
        Array.Copy(RunStack(new Tensor<double>(pre, new[] { 1, prefill, embDim })).ToArray(), cached, pre.Length);
        for (int t = prefill; t < seqLen; t++)
        {
            var tok = new double[embDim];
            Array.Copy(data, t * embDim, tok, 0, embDim);
            Array.Copy(RunStack(new Tensor<double>(tok, new[] { 1, 1, embDim })).ToArray(), 0, cached, t * embDim, embDim);
        }

        Assert.Equal(seqLen, kv.GetLayerSequenceLength(0));
        Assert.Equal(seqLen, kv.GetLayerSequenceLength(1));
        double maxDiff = 0;
        for (int i = 0; i < full.Length; i++) maxDiff = Math.Max(maxDiff, Math.Abs(full[i] - cached[i]));
        // Flash attention's blockwise softmax rounds differently from the full forward (~1e-8); the bug is 1e-3.
        Assert.True(maxDiff < 1e-6, $"cached decode diverges from the full forward (max abs diff {maxDiff:E3}).");
    }
}
