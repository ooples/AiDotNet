using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Linq;
using AiDotNet.Agentic.Models.Local;
using AiDotNet.Configuration;
using AiDotNet.Inference;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.ModelLoading
{
    /// <summary>
    /// Regression tests for pretrained decoder loading against Hugging Face transformers: <c>rope_scaling</c> (llama3,
    /// longrope, yarn, linear, dynamic) applied with the reference frequencies and attention factor, list-valued
    /// <c>eos_token_id</c>, KV-cached decoding with an explicit <c>head_dim</c> / Q-K-V biases, and the transformers-5 fused
    /// Mixtral layout. Reference values are computed here from the formulas in transformers' <c>modeling_rope_utils.py</c>.
    /// </summary>
    [Collection("RealModelInference")]
    public class PretrainedDecoderConfigRegressionTests
    {
        // ---------------------------------------------------------------- rope_scaling

        [Fact]
        public void Llama3RopeScaling_LoaderFrequencies_MatchTransformersReference()
        {
            // Llama 3.1/3.2's rule: factor 32, low_freq_factor 1, high_freq_factor 4, original context 8192. With theta
            // 500000 and head_dim 8 the four pairs cover all three branches (kept, smoothed, divided by the factor).
            const double theta = 500000.0, factor = 32, low = 1, high = 4;
            const int original = 8192, dim = 8;
            var config = HuggingFaceConfig.Parse(LlamaConfigJson(hidden: 16, heads: 2, kvHeads: 1, headDim: null,
                extra: @"""rope_theta"": 500000.0, ""rope_scaling"": { ""rope_type"": ""llama3"", ""factor"": 32.0,
                    ""low_freq_factor"": 1.0, ""high_freq_factor"": 4.0, ""original_max_position_embeddings"": 8192 }",
                includeRopeTheta: false));

            var reference = new double[dim / 2];
            double lowWavelength = original / low, highWavelength = original / high;
            for (int k = 0; k < reference.Length; k++)
            {
                double f = 1.0 / Math.Pow(theta, 2.0 * k / dim);
                double wavelength = 2 * Math.PI / f;
                if (wavelength < highWavelength) reference[k] = f;
                else if (wavelength > lowWavelength) reference[k] = f / factor;
                else
                {
                    double smooth = (original / wavelength - low) / (high - low);
                    reference[k] = (1 - smooth) * f / factor + smooth * f;
                }
            }
            // The four pairs really exercise the kept, smoothed and divided branches.
            Assert.Equal(1.0, reference[0], 6);
            Assert.True(reference[3] < 1.0 / Math.Pow(theta, 0.75) / 2);

            var rope = BuildAndGetRope(config);
            AssertRelativelyEqual(reference, rope.InverseFrequencies(1), 1e-5);
            Assert.Equal(1.0, rope.AttentionScaling);

            // The tables the attention reads: sin(position * frequency) at position 1.
            var (_, sin) = rope.GetInterleavedCaches(4);
            for (int k = 0; k < reference.Length; k++)
                Assert.Equal(Math.Sin(reference[k]), sin[1, k], 6);
        }

        [Fact]
        public void LongRopeScaling_LoaderFrequencies_AndAttentionFactor_MatchTransformersReference()
        {
            // Phi-3.5's layout: a top-level original_max_position_embeddings and short/long factors; no explicit factor,
            // so the extension is max/original = 64/16 = 4 and the attention factor sqrt(1 + ln 4 / ln 16).
            const double theta = 10000.0;
            const int dim = 8, original = 16;
            double[] shortFactor = { 1.0, 1.5, 2.0, 3.0 };
            double[] longFactor = { 2.0, 4.0, 8.0, 16.0 };
            var config = HuggingFaceConfig.Parse(LlamaConfigJson(hidden: 16, heads: 2, kvHeads: 1, headDim: null,
                extra: @"""original_max_position_embeddings"": 16, ""rope_scaling"": { ""type"": ""longrope"",
                    ""short_factor"": [1.0, 1.5, 2.0, 3.0], ""long_factor"": [2.0, 4.0, 8.0, 16.0] }"));

            double attention = Math.Sqrt(1 + Math.Log(64.0 / original) / Math.Log(original));
            var shortReference = Enumerable.Range(0, dim / 2).Select(k => 1.0 / (shortFactor[k] * Math.Pow(theta, 2.0 * k / dim))).ToArray();
            var longReference = Enumerable.Range(0, dim / 2).Select(k => 1.0 / (longFactor[k] * Math.Pow(theta, 2.0 * k / dim))).ToArray();

            var rope = BuildAndGetRope(config);
            Assert.Equal(attention, rope.AttentionScaling, 12);
            AssertRelativelyEqual(shortReference, rope.InverseFrequencies(original), 1e-12);
            AssertRelativelyEqual(longReference, rope.InverseFrequencies(original + 1), 1e-12);

            // cos and sin carry the attention factor; past the original context the tables switch to the long factors,
            // and back for a short sequence.
            var (_, shortSin) = rope.GetInterleavedCaches(3);
            for (int k = 0; k < dim / 2; k++) Assert.Equal(attention * Math.Sin(shortReference[k]), shortSin[1, k], 10);
            var (_, longSin) = rope.GetInterleavedCaches(original + 4);
            for (int k = 0; k < dim / 2; k++) Assert.Equal(attention * Math.Sin(longReference[k]), longSin[1, k], 10);
            var (_, shortAgain) = rope.GetInterleavedCaches(5);
            for (int k = 0; k < dim / 2; k++) Assert.Equal(attention * Math.Sin(shortReference[k]), shortAgain[1, k], 10);
        }

        [Fact]
        public void YarnLinearDynamicRopeScaling_MatchTransformersReference()
        {
            const double theta = 10000.0;
            const int dim = 8;
            double Default(int k, double b) => 1.0 / Math.Pow(b, 2.0 * k / dim);

            // yarn: factor 4 over an original context of 16, beta_fast 32 / beta_slow 1, truncated correction range.
            var yarn = Scaling(@"{ ""rope_type"": ""yarn"", ""factor"": 4.0, ""original_max_position_embeddings"": 16 }", maxPositions: 64);
            double CorrectionDim(double rotations) => dim * Math.Log(16 / (rotations * 2 * Math.PI)) / (2 * Math.Log(theta));
            double lowDim = Math.Max(Math.Floor(CorrectionDim(32)), 0), highDim = Math.Min(Math.Ceiling(CorrectionDim(1)), dim - 1);
            if (lowDim == highDim) highDim += 0.001;
            var yarnReference = new double[dim / 2];
            for (int k = 0; k < yarnReference.Length; k++)
            {
                double ramp = Math.Min(Math.Max((k - lowDim) / (highDim - lowDim), 0), 1);
                double extrapolationFactor = 1 - ramp;
                yarnReference[k] = Default(k, theta) / 4 * (1 - extrapolationFactor) + Default(k, theta) * extrapolationFactor;
            }
            AssertRelativelyEqual(yarnReference, yarn.InverseFrequencies(theta, dim, 1), 1e-12);
            Assert.Equal(0.1 * Math.Log(4) + 1.0, yarn.AttentionScaling, 12);

            // linear: every frequency divided by the factor.
            var linear = Scaling(@"{ ""type"": ""linear"", ""factor"": 4.0 }", maxPositions: 64);
            AssertRelativelyEqual(Enumerable.Range(0, dim / 2).Select(k => Default(k, theta) / 4).ToArray(),
                linear.InverseFrequencies(theta, dim, 1), 1e-12);
            Assert.Equal(1.0, linear.AttentionScaling);

            // dynamic NTK: unchanged up to max_position_embeddings, then base * (f*L/max - (f-1))^(dim/(dim-2)).
            var dynamic = Scaling(@"{ ""rope_type"": ""dynamic"", ""factor"": 2.0 }", maxPositions: 16);
            AssertRelativelyEqual(Enumerable.Range(0, dim / 2).Select(k => Default(k, theta)).ToArray(),
                dynamic.InverseFrequencies(theta, dim, 16), 1e-12);
            double grownBase = theta * Math.Pow(2.0 * 32 / 16 - 1, dim / (dim - 2.0));
            AssertRelativelyEqual(Enumerable.Range(0, dim / 2).Select(k => Default(k, grownBase)).ToArray(),
                dynamic.InverseFrequencies(theta, dim, 32), 1e-12);
        }

        [Fact]
        public void RopeScaling_UnknownType_Throws_DefaultIsPlain_AndTransformers5RopeParametersParse()
        {
            Assert.Throws<NotSupportedException>(() => HuggingFaceConfig.Parse(LlamaConfigJson(16, 2, 1, null,
                @"""rope_scaling"": { ""rope_type"": ""made_up_rule"", ""factor"": 2.0 }")));

            Assert.Null(HuggingFaceConfig.Parse(LlamaConfigJson(16, 2, 1, null,
                @"""rope_scaling"": { ""rope_type"": ""default"" }")).RopeScaling);

            // transformers 5: rope_theta and the rule live in one rope_parameters block.
            var v5 = HuggingFaceConfig.Parse(LlamaConfigJson(16, 2, 1, null,
                @"""rope_parameters"": { ""rope_type"": ""llama3"", ""rope_theta"": 500000.0, ""factor"": 32.0,
                    ""low_freq_factor"": 1.0, ""high_freq_factor"": 4.0, ""original_max_position_embeddings"": 8192 }",
                includeRopeTheta: false));
            Assert.Equal(500000.0, v5.RopeTheta);
            Assert.NotNull(v5.RopeScaling);
            Assert.Equal("llama3", v5.RopeScaling?.RopeType);
        }

        [Fact]
        public void RopeScaling_SurvivesLayerMetadataRoundTrip()
        {
            var config = HuggingFaceConfig.Parse(LlamaConfigJson(16, 2, 1, null,
                @"""original_max_position_embeddings"": 16, ""rope_scaling"": { ""type"": ""longrope"",
                    ""short_factor"": [1.0, 1.5, 2.0, 3.0], ""long_factor"": [2.0, 4.0, 8.0, 16.0] }"));
            var scaling = config.RopeScaling ?? throw new InvalidOperationException("rope_scaling was not parsed.");
            var restored = new RotaryScaling(scaling.Serialize());

            Assert.Equal(scaling.AttentionScaling, restored.AttentionScaling);
            Assert.Equal(scaling.InverseFrequencies(10000.0, 8, 4), restored.InverseFrequencies(10000.0, 8, 4));
            Assert.Equal(scaling.InverseFrequencies(10000.0, 8, 40), restored.InverseFrequencies(10000.0, 8, 40));

            // The attention layer writes it into its metadata, so clones and reloads keep the scaled RoPE.
            var net = LlamaModelBuilder<double>.Build(config, new InMemorySource(LlamaWeights(16, 2, 1, 8, bias: false)));
            var gqa = Assert.IsType<GroupedQueryAttentionLayer<double>>(Assert.IsType<PreLNTransformerBlock<double>>(net.Layers[1]).AttentionLayer);
            Assert.True(gqa.GetMetadata().ContainsKey(RotaryScaling.MetadataKey));
        }

        // ---------------------------------------------------------------- eos_token_id

        [Fact]
        public void PretrainedDecoder_TrainingLoss_IsSoftmaxCrossEntropyOnLogits_LikeHuggingFaceLabelsLoss()
        {
            // Issue #3076: the LM head emits raw logits, so the default loss must be cross-entropy on logits. Reference:
            // transformers 5.27.1 LlamaForCausalLM in float64 with these weights (by HF name),
            // torch.nn.functional.cross_entropy(logits[0], [1, 4, 1, 5, 9, 2]) = 2.4462671462649785.
            // CategoricalCrossEntropyLoss on the same logits, -mean(log(clamp(logit[target], 1e-7))), gives 6.0222.
            var config = HuggingFaceConfig.Parse(LlamaConfigJson(8, 2, 1, null, null));
            var net = LlamaModelBuilder<double>.Build(config, new InMemorySource(LlamaWeights(8, 2, 1, 4, bias: false)));

            int[] ids = { 3, 1, 4, 1, 5, 9 }, next = { 1, 4, 1, 5, 9, 2 };
            var x = new Tensor<double>(new[] { 1, ids.Length });
            var y = new Tensor<double>(new[] { 1, ids.Length, 10 });
            for (int i = 0; i < ids.Length; i++)
            {
                x[0, i] = ids[i];
                y[0, i, next[i]] = 1.0;
            }

            net.Train(x, y);
            Assert.Equal(2.4462671462649785, net.GetLastLoss(), 6);
        }

        [Fact]
        public void EosTokenId_AcceptsAListOrAnInt()
        {
            var list = HuggingFaceConfig.Parse(LlamaConfigJson(16, 2, 1, null,
                @"""bos_token_id"": 128000, ""eos_token_id"": [128001, 128008, 128009]"));
            Assert.Equal(128001, list.EosTokenId);
            Assert.Equal(new[] { 128001, 128008, 128009 }, list.EosTokenIds);
            Assert.Equal(128000, list.BosTokenId);

            var single = HuggingFaceConfig.Parse(LlamaConfigJson(16, 2, 1, null, @"""eos_token_id"": 2"));
            Assert.Equal(2, single.EosTokenId);
            Assert.Equal(new[] { 2 }, single.EosTokenIds);

            var none = HuggingFaceConfig.Parse(LlamaConfigJson(16, 2, 1, null, @"""eos_token_id"": null"));
            Assert.Null(none.EosTokenId);
            Assert.Empty(none.EosTokenIds);
        }

        // ---------------------------------------------------------------- KV-cached decoding

        [Fact]
        public void CachedDecode_ExplicitHeadDim_WithLinearRopeScaling_MatchesFullForward()
        {
            // head_dim 6 with 2 heads over hidden 8 (numHeads * headDim != hidden): the paged layer cannot hold it, so the
            // contiguous cached GQA must carry the source's head dimension (and its rope scaling).
            string scaling = @"""rope_scaling"": { ""type"": ""linear"", ""factor"": 4.0 }";
            var config = HuggingFaceConfig.Parse(LlamaConfigJson(8, 2, 1, 6, scaling));
            var weights = LlamaWeights(8, 2, 1, 6, bias: false);
            var net = LlamaModelBuilder<double>.Build(config, new InMemorySource(weights));

            double scale = AssertKvCachedDecodeMatchesFullForward<CachedGroupedQueryAttention<double>>(net, relativeTolerance: 1e-5);

            // The scaling is real: the same checkpoint without it predicts differently, by far more than the tolerance.
            var plain = LlamaModelBuilder<double>.Build(HuggingFaceConfig.Parse(LlamaConfigJson(8, 2, 1, 6, null)), new InMemorySource(weights));
            Assert.True(MaxAbsDifference(FullForwardLogits(net), FullForwardLogits(plain)) > 1e-3 * scale);
        }

        [Fact]
        public void CachedDecode_ExplicitHeadDim_WithQkvBias_MatchesFullForward()
        {
            // Qwen2-style projection biases plus an explicit head_dim: the cached replacement keeps both.
            var config = HuggingFaceConfig.Parse(LlamaConfigJson(8, 2, 1, 6, null, architecture: "Qwen2ForCausalLM", modelType: "qwen2"));
            Assert.True(PretrainedArchitectures<double>.TryResolve(config, null, out var factory));
            var net = factory(config, new InMemorySource(LlamaWeights(8, 2, 1, 6, bias: true)));

            var block = Assert.IsType<PreLNTransformerBlock<double>>(net.Layers[1]);
            var source = Assert.IsType<GroupedQueryAttentionLayer<double>>(block.AttentionLayer);
            AssertKvCachedDecodeMatchesFullForward<CachedGroupedQueryAttention<double>>(net, relativeTolerance: 1e-5,
                inspect: cached =>
                {
                    Assert.Equal(source.ParameterCount, cached.ParameterCount);
                    Assert.Equal(source.HeadDimension, cached.HeadDimension);
                    Assert.True(cached.UsesProjectionBias);
                });
        }

        [Fact]
        public void PagedDecode_WithLinearRopeScaling_MatchesFullForward()
        {
            // Default head dimension: the paged layer takes it and must rotate with the scaled frequencies.
            string scaling = @"""rope_scaling"": { ""type"": ""linear"", ""factor"": 4.0 }";
            var config = HuggingFaceConfig.Parse(LlamaConfigJson(8, 2, 1, null, scaling));
            var weights = LlamaWeights(8, 2, 1, 4, bias: false);
            var net = LlamaModelBuilder<double>.Build(config, new InMemorySource(weights));

            // The paged kernels compute in float32.
            double scale = AssertKvCachedDecodeMatchesFullForward<PagedCachedMultiHeadAttention<double>>(net, relativeTolerance: 1e-4,
                inspect: paged => Assert.Equal("linear", paged.RotaryScaling?.RopeType));

            var plain = LlamaModelBuilder<double>.Build(HuggingFaceConfig.Parse(LlamaConfigJson(8, 2, 1, null, null)), new InMemorySource(weights));
            Assert.True(MaxAbsDifference(FullForwardLogits(net), FullForwardLogits(plain)) > 1e-2 * scale);
        }

        [Theory]
        [InlineData(@"""rope_scaling"": { ""type"": ""longrope"", ""short_factor"": [1.0, 1.0], ""long_factor"": [2.0, 2.0] }")]
        [InlineData(@"""rope_scaling"": { ""rope_type"": ""dynamic"", ""factor"": 2.0 }")]
        public void LengthDependentRopeScaling_IsNotKvCached_AndDecodeAcrossTheSwitchMatchesFullForward(string scaling)
        {
            // LongRoPE switches past original_max_position_embeddings (4), dynamic NTK past max_position_embeddings (64): a
            // prompt of exactly that length, then decoding crosses the switch. A cache would keep the prompt's keys in the
            // old rotation; transformers drops its cache there, so the layer must stay uncached and every step must equal
            // a full forward of the prefix.
            int threshold = scaling.Contains("dynamic") ? 64 : 4;
            var config = HuggingFaceConfig.Parse(LlamaConfigJson(8, 2, 1, null,
                @"""original_max_position_embeddings"": 4, " + scaling));
            var net = LlamaModelBuilder<double>.Build(config, new InMemorySource(LlamaWeights(8, 2, 1, 4, bias: false)));

            var prior = AiDotNetEngine.Current;
            AiDotNetEngine.Current = new CpuEngine();
            try
            {
                var optimizer = new InferenceOptimizer<double>(new InferenceOptimizationConfig
                {
                    EnableKVCache = true,
                    EnablePagedKVCache = true,
                    AttentionMasking = AttentionMaskingMode.Causal,
                });
                var (optimized, _) = optimizer.OptimizeForInference(net, cloneModel: true);
                for (int layer = 1; layer <= 2; layer++)
                    Assert.IsType<GroupedQueryAttentionLayer<double>>(Assert.IsType<PreLNTransformerBlock<double>>(optimized.Layers[layer]).AttentionLayer);

                var prompt = Enumerable.Range(0, threshold).Select(i => (3 * i + 1) % 10).ToArray();
                using var lm = new NeuralNetworkCausalLanguageModel<double>(net, 10);
                var context = new List<int>(prompt);
                var steps = new List<(double[] Decoded, double[] Full)> { (lm.StartSequence(prompt).ToArray(), LastPositionLogits(net.Predict(Tokens(context)))) };
                foreach (var token in new[] { 9, 3, 4 })
                {
                    context.Add(token);
                    steps.Add((lm.AppendToken(token).ToArray(), LastPositionLogits(net.Predict(Tokens(context)))));
                }
                double scale = steps.Max(st => st.Full.Max(x => Math.Abs(x)));
                foreach (var (decoded, full) in steps)
                    Assert.True(MaxAbsDifference(decoded, full) <= 1e-9 * scale);
            }
            finally
            {
                AiDotNetEngine.Current = prior;
            }
        }

        [Fact]
        public void MixedPagedAndContiguousReplacements_BothGetACache()
        {
            // Block 0 fits the paged layer; block 1 has a non-default score scale (query_pre_attn_scalar), which only the
            // contiguous cached GQA carries. Both caches must be initialized or block 1 attends to the new token alone.
            var config = HuggingFaceConfig.Parse(LlamaConfigJson(8, 2, 1, null, null));
            var net = LlamaModelBuilder<double>.Build(config, new InMemorySource(LlamaWeights(8, 2, 1, 4, bias: false)));
            var secondAttention = Assert.IsType<GroupedQueryAttentionLayer<double>>(
                Assert.IsType<PreLNTransformerBlock<double>>(net.Layers[2]).AttentionLayer);
            secondAttention.ConfigureQueryPreAttentionScalar(2.0);

            AssertKvCachedDecodeMatchesFullForward<PagedCachedMultiHeadAttention<double>>(net, relativeTolerance: 1e-4,
                inspectModel: optimized =>
                {
                    var contiguous = Assert.IsType<CachedGroupedQueryAttention<double>>(
                        Assert.IsType<PreLNTransformerBlock<double>>(optimized.Layers[2]).AttentionLayer);
                    Assert.NotNull(contiguous.Cache);
                    Assert.True(contiguous.InferenceMode);
                });
        }

        [Fact]
        public void RotaryLayerClone_KeepsItsScaling()
        {
            var config = HuggingFaceConfig.Parse(LlamaConfigJson(16, 2, 1, null, @"""rope_scaling"": { ""type"": ""linear"", ""factor"": 4.0 }"));
            var rope = BuildAndGetRope(config);
            var clone = Assert.IsType<RotaryPositionalEncodingLayer<double>>(rope.Clone());

            Assert.Equal(rope.SerializedScaling, clone.SerializedScaling);
            Assert.Equal(rope.InverseFrequencies(1), clone.InverseFrequencies(1));
            Assert.Equal(0.25, clone.InverseFrequencies(1)[0], 12);
            var (_, sin) = rope.GetInterleavedCaches(4);
            var (_, cloneSin) = clone.GetInterleavedCaches(4);
            for (int k = 0; k < 4; k++) Assert.Equal(sin[3, k], cloneSin[3, k], 12);
        }

        [Theory]
        [InlineData(@"{ ""type"": ""longrope"", ""short_factor"": [0.0, 1.0, 1.0, 1.0], ""long_factor"": [1.0, 1.0, 1.0, 1.0] }")]
        [InlineData(@"{ ""type"": ""longrope"", ""short_factor"": [1.0, 1.0, 1.0, 1.0], ""long_factor"": [1.0, -2.0, 1.0, 1.0] }")]
        [InlineData(@"{ ""type"": ""linear"", ""factor"": 0.0 }")]
        [InlineData(@"{ ""type"": ""linear"", ""factor"": -2.0 }")]
        [InlineData(@"{ ""rope_type"": ""yarn"", ""factor"": 4.0, ""attention_factor"": 0.0 }")]
        [InlineData(@"{ ""rope_type"": ""yarn"", ""factor"": 4.0, ""original_max_position_embeddings"": 0 }")]
        [InlineData(@"{ ""rope_type"": ""yarn"", ""factor"": 4.0, ""mscale"": -100.0, ""mscale_all_dim"": 1.0 }")]
        [InlineData(@"{ ""rope_type"": ""llama3"", ""factor"": 8.0, ""low_freq_factor"": 0.0, ""high_freq_factor"": 4.0, ""original_max_position_embeddings"": 8192 }")]
        [InlineData(@"{ ""rope_type"": ""llama3"", ""factor"": 8.0, ""low_freq_factor"": 1.0, ""high_freq_factor"": 4.0, ""original_max_position_embeddings"": -1 }")]
        public void RopeScaling_InvalidValues_ThrowInvalidDataException(string ropeScaling)
        {
            Assert.Throws<InvalidDataException>(() => HuggingFaceConfig.Parse(LlamaConfigJson(16, 2, 1, null, $@"""rope_scaling"": {ropeScaling}")));
        }

        // ---------------------------------------------------------------- transformers-5 Mixtral

        [Fact]
        public void Mixtral_Transformers5FusedLayout_LoadsAndMatchesTheLegacyLayout()
        {
            var config = HuggingFaceConfig.Parse(@"{ ""architectures"": [""MixtralForCausalLM""],
                ""model_type"": ""mixtral"", ""hidden_size"": 8, ""intermediate_size"": 16,
                ""num_hidden_layers"": 1, ""num_attention_heads"": 2, ""num_key_value_heads"": 2,
                ""vocab_size"": 6, ""num_local_experts"": 4, ""num_experts_per_tok"": 2,
                ""tie_word_embeddings"": false }");
            int h = 8, ffn = 16, vocab = 6, E = 4;

            var shared = new Dictionary<string, double[]>
            {
                ["model.embed_tokens.weight"] = Fill(vocab * h, 50),
                ["model.layers.0.input_layernorm.weight"] = Fill(h, 51),
                ["model.layers.0.post_attention_layernorm.weight"] = Fill(h, 52),
                ["model.layers.0.self_attn.q_proj.weight"] = Fill(h * h, 53),
                ["model.layers.0.self_attn.k_proj.weight"] = Fill(h * h, 54),
                ["model.layers.0.self_attn.v_proj.weight"] = Fill(h * h, 55),
                ["model.layers.0.self_attn.o_proj.weight"] = Fill(h * h, 56),
                ["model.norm.weight"] = Fill(h, 90),
                ["lm_head.weight"] = Fill(vocab * h, 91),
            };
            var router = Fill(E * h, 57);
            var gateUp = Fill(E * 2 * ffn * h, 58);   // [E, 2I, H]: gate rows, then up rows
            var down = Fill(E * h * ffn, 59);         // [E, H, I]

            // transformers 5: router and fused experts under mlp.
            var fused = new Dictionary<string, double[]>(shared)
            {
                ["model.layers.0.mlp.gate.weight"] = router,
                ["model.layers.0.mlp.experts.gate_up_proj"] = gateUp,
                ["model.layers.0.mlp.experts.down_proj"] = down,
            };

            // The same weights in the legacy per-expert block_sparse_moe layout (w1 = gate half, w3 = up half, w2 = down).
            var legacy = new Dictionary<string, double[]>(shared) { ["model.layers.0.block_sparse_moe.gate.weight"] = router };
            int slice = ffn * h;
            for (int e = 0; e < E; e++)
            {
                string ep = $"model.layers.0.block_sparse_moe.experts.{e}.";
                legacy[ep + "w1.weight"] = gateUp.Skip(e * 2 * slice).Take(slice).ToArray();
                legacy[ep + "w3.weight"] = gateUp.Skip(e * 2 * slice + slice).Take(slice).ToArray();
                legacy[ep + "w2.weight"] = down.Skip(e * h * ffn).Take(h * ffn).ToArray();
            }

            var fusedNet = MoEModelBuilder<double>.Build(config, new InMemorySource(fused));
            var legacyNet = MoEModelBuilder<double>.Build(config, new InMemorySource(legacy));

            var tokens = new Tensor<double>(new[] { 1, 3 });
            tokens[0, 0] = 1; tokens[0, 1] = 4; tokens[0, 2] = 2;
            var a = Flatten(fusedNet.Predict(tokens));
            var b = Flatten(legacyNet.Predict(tokens));
            Assert.Equal(b.Length, a.Length);
            for (int i = 0; i < a.Length; i++) Assert.Equal(b[i], a[i], 12);
        }

        [Fact]
        public void Mixtral_Transformers5FusedLayout_FromSafetensors_ReadsOneExpertWindowAtATime()
        {
            var config = HuggingFaceConfig.Parse(@"{ ""architectures"": [""MixtralForCausalLM""],
                ""model_type"": ""mixtral"", ""hidden_size"": 8, ""intermediate_size"": 16,
                ""num_hidden_layers"": 1, ""num_attention_heads"": 2, ""num_key_value_heads"": 2,
                ""vocab_size"": 6, ""num_local_experts"": 4, ""num_experts_per_tok"": 2,
                ""tie_word_embeddings"": false }");
            int h = 8, ffn = 16, vocab = 6, E = 4;
            var tensors = new Dictionary<string, (int[] Shape, float[] Data)>
            {
                ["model.embed_tokens.weight"] = (new[] { vocab, h }, Floats(vocab * h, 50)),
                ["model.layers.0.input_layernorm.weight"] = (new[] { h }, Floats(h, 51)),
                ["model.layers.0.post_attention_layernorm.weight"] = (new[] { h }, Floats(h, 52)),
                ["model.layers.0.self_attn.q_proj.weight"] = (new[] { h, h }, Floats(h * h, 53)),
                ["model.layers.0.self_attn.k_proj.weight"] = (new[] { h, h }, Floats(h * h, 54)),
                ["model.layers.0.self_attn.v_proj.weight"] = (new[] { h, h }, Floats(h * h, 55)),
                ["model.layers.0.self_attn.o_proj.weight"] = (new[] { h, h }, Floats(h * h, 56)),
                ["model.layers.0.mlp.gate.weight"] = (new[] { E, h }, Floats(E * h, 57)),
                ["model.layers.0.mlp.experts.gate_up_proj"] = (new[] { E, 2 * ffn, h }, Floats(E * 2 * ffn * h, 58)),
                ["model.layers.0.mlp.experts.down_proj"] = (new[] { E, h, ffn }, Floats(E * h * ffn, 59)),
                ["model.norm.weight"] = (new[] { h }, Floats(h, 90)),
                ["lm_head.weight"] = (new[] { vocab, h }, Floats(vocab * h, 91)),
            };
            var file = SafetensorsReader.Read(SafetensorsBytes(tensors));

            // The fused source reads exactly the expert's window from the file.
            var experts = new FusedExpertSource(file, E);
            var gateUp = tensors["model.layers.0.mlp.experts.gate_up_proj"].Data;
            int slice = ffn * h;
            Assert.Equal(gateUp.Skip(2 * 2 * slice + slice).Take(slice).Select(v => (double)v).ToArray(),
                experts.ReadAsDouble("model.layers.0.mlp.experts.2.w3.weight"));
            Assert.Equal(tensors["model.layers.0.mlp.experts.down_proj"].Data.Skip(3 * h * ffn).Take(h * ffn).Select(v => (double)v).ToArray(),
                experts.ReadAsDouble("model.layers.0.mlp.experts.3.w2.weight"));

            // And the whole decoder loads from it and matches the same weights held in memory.
            var inMemory = tensors.ToDictionary(kv => kv.Key, kv => kv.Value.Data.Select(v => (double)v).ToArray());
            var fromFile = MoEModelBuilder<double>.Build(config, file);
            var fromMemory = MoEModelBuilder<double>.Build(config, new InMemorySource(inMemory));
            var tokens = Tokens(new[] { 1, 4, 2 });
            var a = Flatten(fromFile.Predict(tokens));
            var b = Flatten(fromMemory.Predict(tokens));
            for (int i = 0; i < a.Length; i++) Assert.Equal(b[i], a[i], 12);
        }

        private static float[] Floats(int n, int seed) => Fill(n, seed).Select(v => (float)v).ToArray();

        // A minimal F32 safetensors image: 8-byte header length, JSON header, then the tensors back to back.
        private static byte[] SafetensorsBytes(Dictionary<string, (int[] Shape, float[] Data)> tensors)
        {
            var header = new JObject();
            long offset = 0;
            foreach (var kv in tensors)
            {
                long bytes = kv.Value.Data.Length * 4L;
                header[kv.Key] = new JObject
                {
                    ["dtype"] = "F32",
                    ["shape"] = new JArray(kv.Value.Shape.Select(d => (object)d).ToArray()),
                    ["data_offsets"] = new JArray(offset, offset + bytes),
                };
                offset += bytes;
            }
            byte[] headerBytes = Encoding.UTF8.GetBytes(header.ToString(Newtonsoft.Json.Formatting.None));
            using var stream = new MemoryStream();
            using (var writer = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true))
            {
                writer.Write((long)headerBytes.Length);
                writer.Write(headerBytes);
                foreach (var kv in tensors)
                    foreach (var v in kv.Value.Data)
                        writer.Write(v);
            }
            return stream.ToArray();
        }

        // ---------------------------------------------------------------- helpers

        private static RotaryScaling Scaling(string ropeScalingJson, int maxPositions)
            => HuggingFaceConfig.Parse(LlamaConfigJson(16, 2, 1, null,
                    $@"""rope_scaling"": {ropeScalingJson}", maxPositions: maxPositions)).RopeScaling
                ?? throw new InvalidOperationException("rope_scaling was not parsed.");

        private static string LlamaConfigJson(int hidden, int heads, int kvHeads, int? headDim, string? extra,
            string architecture = "LlamaForCausalLM", string modelType = "llama", int maxPositions = 64, bool includeRopeTheta = true)
            => $@"{{ ""architectures"": [""{architecture}""], ""model_type"": ""{modelType}"",
                ""hidden_size"": {hidden}, ""intermediate_size"": 16, ""num_hidden_layers"": 2,
                ""num_attention_heads"": {heads}, ""num_key_value_heads"": {kvHeads},
                {(headDim is int hd ? $@"""head_dim"": {hd}," : string.Empty)}
                ""vocab_size"": 10, ""rms_norm_eps"": 1e-5, ""max_position_embeddings"": {maxPositions},
                {(includeRopeTheta ? @"""rope_theta"": 10000.0," : string.Empty)}
                {(extra is null ? string.Empty : extra + ",")}
                ""tie_word_embeddings"": false }}";

        // Every tensor a 2-layer Llama-family decoder needs (with Q/K/V biases when asked), filled with deterministic
        // values large enough that attention is far from uniform.
        private static Dictionary<string, double[]> LlamaWeights(int h, int heads, int kvHeads, int headDim, bool bias)
        {
            const int ffn = 16, vocab = 10;
            int qDim = heads * headDim, kvDim = kvHeads * headDim;
            var t = new Dictionary<string, double[]> { ["model.embed_tokens.weight"] = Fill(vocab * h, 1) };
            for (int i = 0; i < 2; i++)
            {
                string p = $"model.layers.{i}.";
                t[p + "input_layernorm.weight"] = Fill(h, i + 2, offset: 1.0);
                t[p + "post_attention_layernorm.weight"] = Fill(h, i + 3, offset: 1.0);
                t[p + "self_attn.q_proj.weight"] = Fill(qDim * h, i + 4);
                t[p + "self_attn.k_proj.weight"] = Fill(kvDim * h, i + 5);
                t[p + "self_attn.v_proj.weight"] = Fill(kvDim * h, i + 6);
                t[p + "self_attn.o_proj.weight"] = Fill(h * qDim, i + 7);
                if (bias)
                {
                    t[p + "self_attn.q_proj.bias"] = Fill(qDim, i + 11);
                    t[p + "self_attn.k_proj.bias"] = Fill(kvDim, i + 12);
                    t[p + "self_attn.v_proj.bias"] = Fill(kvDim, i + 13);
                }
                t[p + "mlp.gate_proj.weight"] = Fill(ffn * h, i + 8);
                t[p + "mlp.up_proj.weight"] = Fill(ffn * h, i + 9);
                t[p + "mlp.down_proj.weight"] = Fill(h * ffn, i + 10);
            }
            t["model.norm.weight"] = Fill(h, 99, offset: 1.0);
            t["lm_head.weight"] = Fill(vocab * h, 42);
            return t;
        }

        private static double[] Fill(int n, int seed, double offset = 0.0)
        {
            var a = new double[n];
            for (int i = 0; i < n; i++) a[i] = offset + 0.5 * Math.Sin(0.37 * i + 1.3 * seed);
            return a;
        }

        private static RotaryPositionalEncodingLayer<double> BuildAndGetRope(HuggingFaceConfig config)
        {
            var net = LlamaModelBuilder<double>.Build(config,
                new InMemorySource(LlamaWeights(config.HiddenSize, config.NumAttentionHeads, config.NumKeyValueHeads, config.HeadDim, bias: false)));
            var block = Assert.IsType<PreLNTransformerBlock<double>>(net.Layers[1]);
            var gqa = Assert.IsType<GroupedQueryAttentionLayer<double>>(block.AttentionLayer);
            Assert.NotNull(gqa.RotaryScaling);
            return gqa.GetSubLayers().OfType<RotaryPositionalEncodingLayer<double>>().Single();
        }

        // Rewrites the decoder for KV-cached generation (the path NeuralNetworkCausalLanguageModel.StartSequence /
        // AppendToken take, with a float32 cache so the comparison can be tight), checks the attention replacement, primes
        // the cache with a prompt and appends tokens one at a time. Every step's last-position logits must equal a full
        // forward of the same prefix. Returns the logit scale.
        private static double AssertKvCachedDecodeMatchesFullForward<TLayer>(NeuralNetworkBase<double> net, double relativeTolerance,
            Action<TLayer>? inspect = null, Action<NeuralNetworkBase<double>>? inspectModel = null,
            int[]? promptTokens = null, int[]? appendedTokens = null) where TLayer : class
        {
            var prior = AiDotNetEngine.Current;
            AiDotNetEngine.Current = new CpuEngine();
            try
            {
                var optimizer = new InferenceOptimizer<double>(new InferenceOptimizationConfig
                {
                    EnableKVCache = true,
                    EnablePagedKVCache = true,
                    AttentionMasking = AttentionMaskingMode.Causal,
                    KVCacheWindowSize = 4096,
                    KVCachePrecision = KVCachePrecisionMode.Float32,
                });
                var (optimized, applied) = optimizer.OptimizeForInference(net, cloneModel: true);
                Assert.True(applied);
                var block = Assert.IsType<PreLNTransformerBlock<double>>(optimized.Layers[1]);
                inspect?.Invoke(Assert.IsType<TLayer>(block.AttentionLayer));
                inspectModel?.Invoke(optimized);

                var prompt = promptTokens ?? new[] { 1, 5, 7, 2, 9, 3 };
                var appended = appendedTokens ?? new[] { 4, 8, 6, 1 };
                optimizer.ClearCache();
                optimized.ResetState();

                var context = new List<int>(prompt);
                var steps = new List<(double[] Cached, double[] Full)>
                {
                    (LastPositionLogits(optimized.Predict(Tokens(prompt))), LastPositionLogits(net.Predict(Tokens(context)))),
                };
                foreach (var token in appended)
                {
                    context.Add(token);
                    steps.Add((LastPositionLogits(optimized.Predict(Tokens(new[] { token }))), LastPositionLogits(net.Predict(Tokens(context)))));
                }

                double scale = steps.Max(s => s.Full.Max(x => Math.Abs(x)));
                Assert.True(scale > 0);
                for (int step = 0; step < steps.Count; step++)
                {
                    double diff = MaxAbsDifference(steps[step].Cached, steps[step].Full);
                    Assert.True(diff <= relativeTolerance * scale,
                        $"Cached decode diverged from the full forward at step {step}: max |diff| {diff:G6}, logit scale {scale:G6}.");
                }
                return scale;
            }
            finally
            {
                AiDotNetEngine.Current = prior;
            }
        }

        private static Tensor<double> Tokens(IReadOnlyList<int> ids)
        {
            var tokens = new Tensor<double>(new[] { 1, ids.Count });
            for (int i = 0; i < ids.Count; i++) tokens[0, i] = ids[i];
            return tokens;
        }

        private static double[] LastPositionLogits(Tensor<double> logits)
        {
            int last = logits.Shape[1] - 1, vocab = logits.Shape[2];
            var a = new double[vocab];
            for (int v = 0; v < vocab; v++) a[v] = logits[0, last, v];
            return a;
        }

        private static double[] FullForwardLogits(NeuralNetworkBase<double> net)
        {
            var prior = AiDotNetEngine.Current;
            AiDotNetEngine.Current = new CpuEngine();
            try
            {
                return Flatten(net.Predict(Tokens(new[] { 1, 5, 7, 2, 9, 3, 4, 8 })));
            }
            finally
            {
                AiDotNetEngine.Current = prior;
            }
        }

        // Logits [1, seq, vocab] in row-major order.
        private static double[] Flatten(Tensor<double> logits)
        {
            int seq = logits.Shape[1], vocab = logits.Shape[2];
            var a = new double[seq * vocab];
            for (int s = 0; s < seq; s++)
                for (int v = 0; v < vocab; v++)
                    a[s * vocab + v] = logits[0, s, v];
            return a;
        }

        private static double MaxAbsDifference(double[] a, double[] b)
        {
            Assert.Equal(a.Length, b.Length);
            double max = 0;
            for (int i = 0; i < a.Length; i++) max = Math.Max(max, Math.Abs(a[i] - b[i]));
            return max;
        }

        private static void AssertRelativelyEqual(double[] expected, double[] actual, double relativeTolerance)
        {
            Assert.Equal(expected.Length, actual.Length);
            for (int k = 0; k < expected.Length; k++)
                Assert.True(Math.Abs(expected[k] - actual[k]) <= relativeTolerance * Math.Abs(expected[k]),
                    $"frequency {k}: expected {expected[k]:R}, got {actual[k]:R}");
        }

        private sealed class InMemorySource : INamedTensorSource
        {
            private readonly Dictionary<string, double[]> _tensors;
            public InMemorySource(Dictionary<string, double[]> tensors) => _tensors = tensors;
            public IReadOnlyCollection<string> TensorNames => _tensors.Keys;
            public double[] ReadAsDouble(string name) => _tensors[name];
        }
    }
}
