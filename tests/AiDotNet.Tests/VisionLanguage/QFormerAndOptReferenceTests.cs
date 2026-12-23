using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ComputerVision;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.VisionLanguage;

/// <summary>BLIP-2's Q-Former and OPT against Hugging Face transformers (tools/reference-data/qformer_opt_reference.py).</summary>
public class QFormerAndOptReferenceTests
{
    private static readonly int[,] Text = { { 5, 9, 2, 7, 11 }, { 3, 8, 1, 0, 0 } };
    private static readonly bool[,] Mask = { { true, true, true, true, true }, { true, true, true, false, false } };

    private static readonly Lazy<JObject> Fixture = new(() =>
    {
        string relative = Path.Combine("tests", "AiDotNet.Tests", "VisionLanguage", "ReferenceData", "qformer_opt_reference.json");
        string copied = Path.Combine(AppContext.BaseDirectory, "VisionLanguage", "ReferenceData", "qformer_opt_reference.json");
        if (File.Exists(copied)) return JObject.Parse(File.ReadAllText(copied));
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, relative))) dir = dir.Parent;
        return JObject.Parse(File.ReadAllText(Path.Combine(dir?.FullName ?? throw new FileNotFoundException(relative), relative)));
    });

    private static double[] Numbers(string path) => (Fixture.Value.SelectToken(path) ?? throw new InvalidDataException(path)).Select(v => (double)v).ToArray();

    private static void Close(double[] expected, IReadOnlyList<double> actual, string what, double tolerance = 1e-9)
    {
        Assert.Equal(expected.Length, actual.Count);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance * Math.Max(1, Math.Abs(expected[i])), $"{what} {i}: {expected[i]:R} and {actual[i]:R}");
    }

    private static Tensor<double> Noise(string name, params int[] shape) =>
        new(shape, new Vector<double>(EastReferenceTests.Uniforms(name, shape.Aggregate(1, (a, s) => a * s)).Select(v => v - 0.5).ToArray()));

    private static readonly QFormerConfiguration Small = new()
    {
        Queries = 4, Hidden = 16, Layers = 3, Heads = 4, Intermediate = 24, EncoderHidden = 10, VocabSize = 20, MaxPositions = 12,
    };

    private static QFormerNetwork<double> QFormer(QFormerConfiguration configuration, List<LayerBase<double>>? layers = null)
    {
        var network = new QFormerNetwork<double>(AiDotNetEngine.Current, layers ?? new List<LayerBase<double>>(), configuration);
        network.LoadTorchWeights(TorchTensorSource.From(GlammReferenceTests.Synthetic).WithNames(name => name.Replace("embeddings.layernorm.", "layernorm.")));
        return network;
    }

    [Fact]
    public void QFormer_MatchesTransformers()
    {
        var network = QFormer(Small);
        var features = Noise("features", 2, 6, 10);
        Close(Numbers("qformer.queries"), network.Forward(features).ToArray(), "queries");
        Close(Numbers("qformer.queries"), QFormer(Small with { VocabSize = 0 }).Forward(features).ToArray(), "queries without text layers");
        Close(Numbers("qformer.with_text"), network.Forward(features, Text, Mask).ToArray(), "queries and text");
        Close(Numbers("qformer.text"), network.Forward(null, Text, Mask).ToArray(), "text");
        Close(Numbers("qformer.writing"), network.Forward(features, Text, Mask, writing: true).ToArray(), "writing");
        Close(Numbers("qformer.masked_features"), network.Forward(features, null, featureMask: new[,]
        {
            { true, true, true, true, true, true }, { true, true, false, false, true, true },
        }).ToArray(), "masked features");
    }

    [Fact]
    public void QFormerWriting_ShowsTheQueriesNoText()
    {
        var network = QFormer(Small);
        var features = Noise("features", 2, 6, 10);
        var written = network.Forward(features, Text, writing: true).ToArray();
        var alone = network.Forward(features).ToArray();
        int row = 4 * 16;
        Close(alone.Take(row).ToArray(), written.Take(row).ToArray(), "queries", 1e-12);
    }

    [Fact]
    public void QFormer_ReadsTheNamesOfLavis()
    {
        var asked = new List<string>();
        var network = new QFormerNetwork<double>(AiDotNetEngine.Current, new List<LayerBase<double>>(), Small with { Layers = 1, IncludeHead = true });
        network.LoadTorchWeights(TorchTensorSource.From((name, shape) =>
        {
            asked.Add(name);
            return new double[shape.Aggregate(1, (a, s) => a * s)];
        }).WithNames(name => QFormerNetwork<double>.LavisNames(name)));
        foreach (string name in new[]
        {
            "query_tokens", "Qformer.bert.embeddings.word_embeddings.weight", "Qformer.bert.embeddings.LayerNorm.weight",
            "Qformer.bert.encoder.layer.0.attention.self.query.weight", "Qformer.bert.encoder.layer.0.attention.output.dense.bias",
            "Qformer.bert.encoder.layer.0.crossattention.self.key.weight", "Qformer.bert.encoder.layer.0.intermediate_query.dense.weight",
            "Qformer.bert.encoder.layer.0.output.LayerNorm.weight", "Qformer.cls.predictions.transform.dense.weight", "Qformer.cls.predictions.bias",
        })
            Assert.Contains(name, asked);
    }

    [Fact]
    public void QFormer_StartsLikeBlip2_AndSaysWhatItCannotDo()
    {
        var network = new QFormerNetwork<double>(AiDotNetEngine.Current, new List<LayerBase<double>>(), Small with { Hidden = 64, Heads = 4 });
        network.InitializeLikeReference(new Random(3));
        var queries = network.Queries.Weights.ToArray();
        Assert.InRange(Math.Sqrt(queries.Average(v => v * v)), 0.017, 0.023);
        var layer = network.Layers[0];
        Assert.NotNull(layer.Text);
        Assert.Equal(layer.Text?.Up.GetParameters().ToArray(), layer.Query.Up.GetParameters().ToArray());

        var silent = QFormer(Small with { VocabSize = 0 });
        Assert.Throws<InvalidOperationException>(() => silent.Forward(Noise("features", 2, 6, 10), Text));
        Assert.Throws<InvalidOperationException>(() => QFormer(Small).Scores(new Tensor<double>(new[] { 1, 1, 16 })));
        Assert.Throws<ArgumentException>(() => silent.Forward(Noise("features", 2, 6, 9)));
        Assert.Throws<ArgumentException>(() => silent.Forward(null, null));
    }

    private static LlamaNetwork<double> Opt()
    {
        var network = new LlamaNetwork<double>(AiDotNetEngine.Current, new List<LayerBase<double>>(),
            LlamaNetwork<double>.Opt(vocabulary: 30, hidden: 16, layers: 2, heads: 4, intermediate: 24, positions: 14, dropout: 0));
        network.LoadOptWeights(TorchTensorSource.From(GlammReferenceTests.Synthetic));
        return network;
    }

    [Fact]
    public void Opt_MatchesTransformers_WithPaddingAndCache()
    {
        var network = Opt();
        var x = Noise("opt", 2, 7, 16);
        var mask = new bool[2, 7];
        for (int i = 0; i < 2; i++) for (int j = 0; j < 7; j++) mask[i, j] = i == 1 || j == 0 || j > 2;
        var logits = network.ForwardWithLogits(x, mask).Logits;
        int row = 7 * 30;
        Close(Numbers("opt.logits"), logits.ToArray().Skip(row).ToArray(), "logits");
        Close(Numbers("opt.padded_logits"), logits.ToArray().Take(row).Skip(3 * 30).ToArray(), "logits after padding");

        var cache = new LlamaCache<double>();
        var engine = AiDotNetEngine.Current;
        network.Forward(engine.TensorNarrow(x, 1, 0, 4), null, null, cache, lastLogitsOnly: false);
        var rest = network.Forward(engine.TensorNarrow(x, 1, 4, 3), null, null, cache, lastLogitsOnly: false).Logits;
        Assert.NotNull(rest);
        Close(Numbers("opt.logits").Skip(4 * 30).ToArray(), rest.ToArray().Skip(3 * 30).ToArray(), "cached logits");
        Assert.Throws<ArgumentException>(() => network.Forward(new Tensor<double>(new[] { 1, 15, 16 })));
    }

    [Fact]
    public void OptLossAndGradients_MatchTransformers()
    {
        var network = Opt();
        var x = Noise("opt", 2, 7, 16);
        var mask = new bool[2, 7];
        for (int i = 0; i < 2; i++) for (int j = 0; j < 7; j++) mask[i, j] = i == 1 || j == 0 || j > 2;
        var parameters = new[]
        {
            network.PositionEmbeddings?.Weights, network.Layers[1].Up.Weights, network.Layers[0].OutputBias?.Weights,
        }.OfType<Tensor<double>>().ToArray();
        Assert.Equal(3, parameters.Length);
        using var tape = new GradientTape<double>();
        var loss = network.CausalLmLoss(network.ForwardWithLogits(x, mask).Logits, new[,]
        {
            { -100, -100, -100, 4, 9, 12, 2 }, { -100, 3, 17, 21, 4, 4, 2 },
        });
        Assert.Equal((double?)Fixture.Value.SelectToken("opt.loss") ?? double.NaN, loss[0], 9);
        var gradients = tape.ComputeGradients(loss, sources: parameters);
        Close(Numbers("opt.gradient_norms"), parameters.Select(p => Math.Sqrt(gradients[p].ToArray().Sum(v => v * v))).ToArray(), "gradient norms", 1e-8);
    }
}
