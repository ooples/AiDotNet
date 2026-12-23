using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.VisionLanguage;

/// <summary>
/// The shared decoder loaded from InternLM2 and Phi-3 checkpoints, the decoders of InternVL 2, 2.5 and 3, against
/// InternLM's published code and transformers' (tools/reference-data/internlm2_phi3_reference.py).
/// </summary>
public class InternLm2Phi3ReferenceTests
{
    private static JsonElement Fixture()
    {
        string relative = Path.Combine("tests", "AiDotNet.Tests", "NeuralNetworks", "ReferenceData", "internlm2_phi3_reference.json");
        var folder = new DirectoryInfo(AppContext.BaseDirectory);
        while (folder is not null && !File.Exists(Path.Combine(folder.FullName, relative))) folder = folder.Parent;
        return JsonDocument.Parse(File.ReadAllText(Path.Combine(folder?.FullName ?? throw new FileNotFoundException(relative), relative))).RootElement;
    }

    private static double[] Values(JsonElement list) => list.EnumerateArray().Select(value => value.GetDouble()).ToArray();

    private static int[,] Ids(JsonElement list)
    {
        var ids = new int[1, list.GetArrayLength()];
        for (int i = 0; i < ids.Length; i++) ids[0, i] = list[i].GetInt32();
        return ids;
    }

    private static void Close(double[] expected, Tensor<double> actual, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-10 * Math.Max(1, Math.Abs(expected[i])), $"{what}[{i}]: {expected[i]} vs {actual[i]}");
    }

    private static (LlamaNetwork<double> Network, List<LayerBase<double>> Layers) Load(LlamaCheckpoint checkpoint, JsonElement tensors)
    {
        var layers = new List<LayerBase<double>>();
        var network = new LlamaNetwork<double>(AiDotNetEngine.Current, layers, checkpoint.Configuration);
        var read = new HashSet<string>();
        network.LoadTorchWeights(checkpoint.Weights(TorchTensorSource.From(name =>
        {
            if (!tensors.TryGetProperty(name, out var values)) return null;
            read.Add(name);
            return Values(values);
        })));
        Assert.Empty(tensors.EnumerateObject().Select(tensor => tensor.Name).Where(name => !read.Contains(name)));
        return (network, layers);
    }

    [Theory(Timeout = 300000)]
    [InlineData("internlm2")]
    [InlineData("phi3")]
    public async Task MatchesTheReference_WithinAndBeyondTheOriginalContext(string kind)
    {
        await Task.Yield();
        var fixture = Fixture();
        var reference = fixture.GetProperty(kind);
        var checkpoint = new LlamaCheckpoint(JObject.Parse(reference.GetProperty("config").GetRawText()));
        Assert.Equal(kind, checkpoint.ModelType);
        var (network, layers) = Load(checkpoint, reference.GetProperty("state"));
        int[,] shortIds = Ids(fixture.GetProperty("short_ids")), longIds = Ids(fixture.GetProperty("long_ids"));

        using (new NoGradScope<double>())
        {
            var logits = network.ForwardWithLogits(network.Embed(shortIds)).Logits;
            Close(Values(reference.GetProperty("short")), logits, "short");

            var cache = new LlamaCache<double>();
            Tensor<double>? last = null;
            for (int t = 0; t < shortIds.Length; t++)
                last = network.Forward(network.Embed(new[,] { { shortIds[0, t] } }), null, null, cache, lastLogitsOnly: true).Logits;
            Assert.NotNull(last);
            Close(logits.ToArray().Skip(logits.Length - last.Length).ToArray(), last, "last position through the cache");
        }

        var parameters = layers.OfType<BiasFreeLinearLayer<double>>().Select(layer => layer.Weights).ToArray();
        Dictionary<Tensor<double>, Tensor<double>> gradients;
        using (var tape = new GradientTape<double>())
        {
            var logits = network.ForwardWithLogits(network.Embed(longIds)).Logits;
            var loss = network.CausalLmLoss(logits, longIds);
            Close(Values(reference.GetProperty("long")), logits, "long");
            Assert.Equal(reference.GetProperty("loss").GetDouble(), loss[0], 10);
            gradients = tape.ComputeGradients(loss, sources: parameters);
        }

        // The reference's gradients, taken apart and transposed by the same loader as its weights.
        var expected = Load(checkpoint, reference.GetProperty("gradients")).Layers.OfType<BiasFreeLinearLayer<double>>().ToArray();
        Assert.Equal(parameters.Length, expected.Length);
        for (int i = 0; i < parameters.Length; i++)
            Close(expected[i].Weights.ToArray(), gradients[parameters[i]], $"gradient {i}");
    }

    [Fact]
    public void InternVL3_9BsDecoder_IsReadAsPublished()
    {
        // The llm_config of OpenGVLab/InternVL3-9B.
        var checkpoint = new LlamaCheckpoint(JObject.Parse("""
            {"model_type": "internlm2", "hidden_size": 4096, "intermediate_size": 10240, "num_hidden_layers": 48,
             "num_attention_heads": 32, "num_key_value_heads": 2, "rope_theta": 50000000, "bias": false, "hidden_act": "silu",
             "rope_scaling": {"factor": 2.0, "type": "dynamic"}, "rms_norm_eps": 1e-05, "vocab_size": 128142,
             "max_position_embeddings": 32768, "tie_word_embeddings": false, "sliding_window": null}
            """));
        var c = checkpoint.Configuration;
        Assert.Equal((4096, 10240, 48, 32, 2, 128142), (c.Hidden, c.Intermediate, c.Layers, c.Heads, c.KeyValueHeads, c.VocabSize));
        Assert.Equal(128, c.ResolvedHeadDim);
        Assert.Equal("dynamic", c.RotaryScaling?.RopeType);
        Assert.Equal(50000000, c.RopeTheta);
    }

    [Theory]
    [InlineData("model_type", "\"mamba\"", "mamba")]
    [InlineData("bias", "true", "bias")]
    [InlineData("hidden_act", "\"gelu\"", "gelu")]
    public void WhatTheDecoderDoesNotCompute_IsRefused(string key, string value, string named)
    {
        var config = JObject.Parse(Fixture().GetProperty("internlm2").GetProperty("config").GetRawText());
        config[key] = JToken.Parse(value);
        Assert.Contains(named, Assert.Throws<NotSupportedException>(() => new LlamaCheckpoint(config)).Message);
    }

    [Fact]
    public void Phi3_WithAWindowShorterThanItsContext_IsRefused()
    {
        var config = JObject.Parse(Fixture().GetProperty("phi3").GetProperty("config").GetRawText());
        config["sliding_window"] = 16;
        Assert.Contains("window", Assert.Throws<NotSupportedException>(() => new LlamaCheckpoint(config)).Message);
    }

    [Fact]
    public void AJointMatrixOfAnotherSize_IsRefused()
    {
        var checkpoint = new LlamaCheckpoint(JObject.Parse(Fixture().GetProperty("internlm2").GetProperty("config").GetRawText()));
        var weights = checkpoint.Weights(TorchTensorSource.From(name => new double[10]));
        Assert.Throws<InvalidDataException>(() => weights.Read("model.layers.0.self_attn.q_proj.weight", Array.Empty<int>()));
    }
}
