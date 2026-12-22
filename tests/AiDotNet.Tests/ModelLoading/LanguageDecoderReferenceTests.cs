using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AiDotNet.Agentic.Models.Local;
using AiDotNet.Configuration;
using AiDotNet.Diffusion.Conditioning;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Inference;
using AiDotNet.Inference.Quantization;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.UnitTests.Diffusion.Conditioning;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.ModelLoading;

/// <summary>
/// The shared language decoder against transformers' Llama, Mistral, Qwen2 and Gemma, with the references of
/// tools/reference-data/language_decoder_reference.py. The text conditioners' own tests cover ChatGLM3 and padding.
/// </summary>
[Collection("RealModelInference")]
public class LanguageDecoderReferenceTests
{
    private sealed class Tensors : INamedTensorSource
    {
        private readonly JObject _values;
        public Tensors(JObject values) => _values = values;
        public IReadOnlyCollection<string> TensorNames => _values.Properties().Select(p => p.Name).ToArray();
        public double[] ReadAsDouble(string name) => TextEncoderReference.Values(_values, name);
    }

    private static NeuralNetworkBase<double> Build(TextEncoderReference reference, string set = "state")
    {
        var config = HuggingFaceConfig.Parse(TextEncoderReference.Required<JObject>(reference.Case, "config").ToString());
        Assert.True(PretrainedArchitectures<double>.TryResolve(config, null, out var factory));
        return factory(config, new Tensors(TextEncoderReference.Required<JObject>(reference.Case, set)));
    }

    private static Tensor<double> Run(NeuralNetworkBase<double> model, Tensor<double> ids)
    {
        var x = ids;
        foreach (var layer in model.Layers) x = layer.Forward(x);
        return x;
    }

    private static Tensor<double> Tokens(IEnumerable<double> ids)
    {
        var values = ids.ToArray();
        return new Tensor<double>(new[] { 1, values.Length }, new Vector<double>(values));
    }

    [Theory]
    [InlineData("llama")]
    [InlineData("llama_biased")]
    [InlineData("mistral")]
    [InlineData("qwen2")]
    [InlineData("gemma")]
    public void LogitsAndOneTrainingStep_MatchTheReference(string name)
    {
        using var reference = new TextEncoderReference(name);
        var model = Build(reference);
        TextEncoderReference.Same(TextEncoderReference.Values(reference.Case, "output"), Run(model, reference.Ids), "logits");
        var clone = (NeuralNetworkBase<double>)model.Clone();
        TextEncoderReference.Same(TextEncoderReference.Values(reference.Case, "output"), Run(clone, reference.Ids), "clone's logits");
        int trained = 0;
        // CheckStep asks for the model with the gradients as its weights, then with the updated weights.
        reference.CheckStep(_ => Build(reference, trained++ == 0 ? "gradients" : "updated"), model, () => Run(model, reference.Ids), null);
    }

    [Theory]
    [InlineData("llama", true)]
    [InlineData("llama", false)]
    [InlineData("llama_biased", true)]
    [InlineData("mistral", true)]
    [InlineData("qwen2", true)]
    [InlineData("gemma", true)]
    public void CachedGeneration_MatchesTheReference(string name, bool paged)
    {
        using var reference = new TextEncoderReference(name);
        var expected = TextEncoderReference.Values(reference.Case, "cached_logits");
        int prompt = (int)TextEncoderReference.Required<JValue>(reference.Case, "prompt"), length = reference.Ids.Shape[1];
        var ids = reference.Ids.ToArray().Skip(length).ToArray();
        CheckCached(Build(reference), ids, prompt, paged, expected);
    }

    [Fact]
    public void CachedChatGlm_MatchesTheFullForward()
    {
        using var reference = new TextEncoderReference("chatglm3_text");
        var model = new ChatGLM3TextConditioner<double>(TextEncoderReference.Tokenizer(),
            options: new ChatGLM3TextConditionerOptions { Pretrained = reference.Checkpoint() });
        int length = reference.Ids.Shape[1], width = model.EmbeddingDimension;
        // The reference's second row, from the last token of the prompt on.
        var expected = TextEncoderReference.Values(reference.Case, "output").Skip((length + 3) * width).ToArray();
        CheckCached(model, reference.Ids.ToArray().Skip(length).ToArray(), 4, paged: false, expected);
    }

    // The last position's output after the prompt and after each later token. The caches hold float32.
    private static void CheckCached(NeuralNetworkBase<double> model, double[] ids, int prompt, bool paged, double[] expected)
    {
        var prior = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var optimizer = new InferenceOptimizer<double>(new InferenceOptimizationConfig
            {
                EnableKVCache = true,
                EnablePagedKVCache = paged,
                AttentionMasking = AttentionMaskingMode.Causal,
                KVCacheWindowSize = 4096,
                KVCachePrecision = KVCachePrecisionMode.Float32,
            });
            var (optimized, applied) = optimizer.OptimizeForInference(model, cloneModel: true);
            Assert.True(applied);
            foreach (var block in optimized.Layers.OfType<PreLNTransformerBlock<double>>())
                Assert.IsNotType<GroupedQueryAttentionLayer<double>>(block.AttentionLayer);
            optimizer.ClearCache();

            var actual = new List<double>();
            void Step(IEnumerable<double> tokens)
            {
                var output = Run(optimized, Tokens(tokens)).ToArray();
                int width = expected.Length / (ids.Length - prompt + 1);
                actual.AddRange(output.Skip(output.Length - width));
            }
            Step(ids.Take(prompt));
            foreach (double id in ids.Skip(prompt)) Step(new[] { id });
            TextEncoderReference.Same(expected, new Tensor<double>(new[] { actual.Count }, new Vector<double>(actual.ToArray())), "cached output", 1e-4);
        }
        finally
        {
            AiDotNetEngine.Current = prior;
        }
    }

    [Fact]
    public void MissingBias_IsRefused()
    {
        using var reference = new TextEncoderReference("llama_biased");
        var state = TextEncoderReference.Required<JObject>(reference.Case, "state");
        state = (JObject)state.DeepClone();
        state.Remove("model.layers.0.self_attn.o_proj.bias");
        var config = HuggingFaceConfig.Parse(TextEncoderReference.Required<JObject>(reference.Case, "config").ToString());
        Assert.ThrowsAny<Exception>(() => LlamaModelBuilder<double>.Build(config, new Tensors(state)));
    }

    [Fact]
    public void DecoderSavedBeforeItsBiasSettings_IsRefused()
    {
        using var reference = new TextEncoderReference("llama");
        var block = Assert.IsType<PreLNTransformerBlock<double>>(Build(reference).Layers[1]);
        LayerBase<double> Restore(Func<string, bool> keep) => (LayerBase<double>)DeserializationHelper.CreateLayerFromType<double>(
            block.GetType().Name, block.GetInputShape(), block.GetOutputShape(),
            block.GetMetadata().Where(p => keep(p.Key)).ToDictionary(p => p.Key, p => (object)p.Value));

        Assert.Equal(block.ParameterCount, Restore(_ => true).ParameterCount);
        var refusal = Assert.Throws<NotSupportedException>(() => Restore(key => key != "UseFfnBias"));
        Assert.Contains("earlier version", refusal.Message);
    }

    [Theory]
    [InlineData("mistral", null, "3,3")]
    [InlineData("mistral", "\"sliding_window\": null", null)]
    [InlineData("qwen2", null, "0,3")]
    [InlineData("qwen2", "\"use_sliding_window\": false", null)]
    [InlineData("qwen2", "\"layer_types\": [\"sliding_attention\", \"full_attention\"]", "3,0")]
    [InlineData("llama", "\"sliding_window\": 3", null)]
    public void SlidingWindows_FollowTransformersRules(string name, string? setting, string? expected)
    {
        using var reference = new TextEncoderReference(name);
        var config = (JObject)TextEncoderReference.Required<JObject>(reference.Case, "config").DeepClone();
        if (setting is not null) config.Merge(JObject.Parse("{" + setting + "}"), new JsonMergeSettings { MergeNullValueHandling = MergeNullValueHandling.Merge });
        var windows = HuggingFaceConfig.Parse(config.ToString()).SlidingWindows;
        Assert.Equal(expected, windows is null ? null : string.Join(",", windows));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void EightBitGroupedQueryAttention_KeepsBiasesMaskAndScale(bool outputBias)
    {
        const int length = 6, width = 16;
        var source = new GroupedQueryAttentionLayer<float>(length, width, numHeads: 4, numKVHeads: 2,
            useProjectionBias: true, attnLogitSoftcap: 5.0, useCausalMask: true) { UseOutputBias = outputBias };
        source.ConfigureQueryPreAttentionScalar(2.0);
        source.ConfigurePositionalEncoding(PositionalEncodingType.Rotary, 10000.0, length);
        var (query, key, value) = source.GetProjectionBiases();
        foreach (var bias in outputBias ? new[] { query, key, value, source.GetOutputBias() } : new[] { query, key, value })
        {
            for (int i = 0; i < bias.Length; i++) bias[i] = (float)Math.Cos(i + bias.Length);
            AiDotNetEngine.Current.InvalidatePersistentTensor(bias);
        }
        var input = new Tensor<float>(new[] { 1, length, width });
        for (int i = 0; i < input.Length; i++) input[i] = (float)Math.Sin(1.7 * i);
        source.SetTrainingMode(false);
        var expected = source.Forward(input).ToArray();
        var actual = new QuantizedAttentionLayer(source).Forward(input).ToArray();
        float largest = expected.Max(v => Math.Abs(v));
        // Eight-bit weights move the output by about a percent; a lost bias, mask or scale moves it by far more.
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) < 0.05f * largest, $"[{i}]: expected {expected[i]}, got {actual[i]}");
    }

    [Fact]
    public void AttentionDropout_IsSavedAndCopied()
    {
        var attention = new GroupedQueryAttentionLayer<double>(8, 8, numHeads: 2, numKVHeads: 1, useCausalMask: true);
        attention.ConfigureAttentionDropout(0.25);
        var restored = Assert.IsType<GroupedQueryAttentionLayer<double>>(DeserializationHelper.CreateLayerFromType<double>(
            attention.GetType().Name, attention.GetInputShape(), attention.GetOutputShape(),
            attention.GetMetadata().ToDictionary(p => p.Key, p => (object)p.Value)));
        Assert.Equal(0.25, restored.AttentionDropoutRate);
        Assert.Throws<ArgumentOutOfRangeException>(() => attention.ConfigureAttentionDropout(1.0));
    }
}
