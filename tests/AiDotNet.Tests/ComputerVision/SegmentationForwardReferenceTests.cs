using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.ComputerVision.Detection.ObjectDetection.DETR;
using AiDotNet.ComputerVision.Segmentation;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech.CodecBased;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// Forward reference tests of the segmentation heads (#3064): fixed weights are loaded into the reference
/// implementation and into the library's network, and the library's forward pass must equal the reference's to
/// 1e-9 in double on a small input. Each generator in tools/reference-data names its reference (the official package,
/// or a faithful PyTorch re-implementation where the package cannot be installed) and fills every parameter from the
/// formula <see cref="Weights"/> regenerates by name.
/// </summary>
public class SegmentationForwardReferenceTests
{
    private const double Tolerance = 1e-9;

    private static JsonElement Load(string name)
    {
        string relative = Path.Combine("ComputerVision", "ReferenceData", name);
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
        string path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    }

    /// <summary>
    /// The generators' value(): 1-D weights (norm scales) near 1, biases small, other tensors uniform with variance
    /// 1 / fan_in, from a murmur3-style 32-bit mix of (flat index, sum((i + 1) * ord(c)) mod 9973 of the name).
    /// </summary>
    internal static double[] Weights(string name, int[] shape)
    {
        int fanIn = shape.Length > 1 ? shape.Skip(1).Aggregate(1, (a, b) => a * b) : 1;
        bool scale = name.EndsWith(".weight", StringComparison.Ordinal) && shape.Length == 1;
        bool small = name.EndsWith(".bias", StringComparison.Ordinal);
        return Uniform(name, shape.Aggregate(1, (a, b) => a * b))
            .Select(u => scale ? 1.0 + 0.2 * u : small ? 0.1 * u : Math.Sqrt(3.0 / fanIn) * u).ToArray();
    }

    /// <summary>The generators' uniform(): a 32-bit hash of (name, flat index) mapped to [-1, 1).</summary>
    private static double[] Uniform(string name, int count)
    {
        long h = 0;
        for (int i = 0; i < name.Length; i++) h += (i + 1) * (long)name[i];
        uint hash = (uint)(h % 9973);
        var values = new double[count];
        for (int j = 0; j < count; j++)
        {
            uint x = unchecked((uint)j * 0x9E3779B1u + hash * 0x85EBCA77u);
            x ^= x >> 16;
            x = unchecked(x * 0x85EBCA6Bu);
            x ^= x >> 13;
            x = unchecked(x * 0xC2B2AE35u);
            x ^= x >> 16;
            values[j] = x / 2147483648.0 - 1.0;
        }
        return values;
    }

    /// <summary>decode_heads_forward_reference.py's BatchNorm statistics: mean 0.2 u, variance 1 + 0.5 u.</summary>
    private static double[] TensorValue(string name, int[] shape)
    {
        if (name.EndsWith(".running_var", StringComparison.Ordinal)) return Uniform(name, shape[0]).Select(u => 1.0 + 0.5 * u).ToArray();
        if (name.EndsWith(".running_mean", StringComparison.Ordinal)) return Uniform(name, shape[0]).Select(u => 0.2 * u).ToArray();
        return Weights(name, shape);
    }

    /// <summary>
    /// The weight source: <see cref="Weights"/> by name, where <c>name#i/n</c> is the i-th of n equal row blocks of the
    /// named tensor (the q, k and v rows of an <c>nn.MultiheadAttention</c> <c>in_proj_weight</c> / <c>in_proj_bias</c>).
    /// </summary>
    private static readonly TorchTensorSource Source = TorchTensorSource.From((name, shape) =>
    {
        int hash = name.IndexOf('#');
        if (hash < 0) return TensorValue(name, shape);
        string[] part = name.Substring(hash + 1).Split('/');
        int index = int.Parse(part[0], System.Globalization.CultureInfo.InvariantCulture);
        int blocks = int.Parse(part[1], System.Globalization.CultureInfo.InvariantCulture);
        var full = shape.ToArray();
        full[0] *= blocks;
        int size = shape.Aggregate(1, (a, b) => a * b);
        return Weights(name.Substring(0, hash), full).Skip(index * size).Take(size).ToArray();
    });

    private static Tensor<double> Inputs(int[] shape, Func<int, int, double> f)
    {
        // f(flat index, channel) with channel = axis 1.
        int count = shape.Aggregate(1, (a, b) => a * b), inner = shape.Skip(2).Aggregate(1, (a, b) => a * b);
        var values = new double[count];
        for (int i = 0; i < count; i++) values[i] = f(i, i / inner % shape[1]);
        return new Tensor<double>(values, shape);
    }

    // The decoders store H and W alongside a flattened spatial axis. Use those dimensions, independent of the fixture.
    private static Tensor<double> Spatial(Tensor<double> tensor, int height, int width)
    {
        Assert.Equal(3, tensor.Rank);
        Assert.Equal(height * width, tensor.Shape[2]);
        return AiDotNetEngine.Current.Reshape(tensor, new[] { tensor.Shape[0], tensor.Shape[1], height, width });
    }

    private static void AssertMatches(JsonElement reference, Tensor<double> actual, string what, int stride)
    {
        Assert.Equal(reference.GetProperty("shape").EnumerateArray().Select(v => v.GetInt32()).ToArray(), actual.Shape.ToArray());
        Assert.Equal((actual.Length + stride - 1) / stride, reference.GetProperty("samples").GetArrayLength());
        double[] values = actual.Contiguous().ToArray();
        double[] samples = reference.GetProperty("samples").EnumerateArray().Select(v => v.GetDouble()).ToArray();
        double worst = 0;
        int at = 0;
        for (int k = 0; k < samples.Length; k++)
        {
            double error = Math.Abs(samples[k] - values[k * stride]);
            if (error > worst) { worst = error; at = k * stride; }
        }
        Assert.True(worst <= Tolerance, $"{what}[{at}]: reference {samples[at / stride]:R}, AiDotNet {values[at]:R} (|error| {worst:E3}).");
        double sum = reference.GetProperty("sum").GetDouble(), absSum = reference.GetProperty("abs_sum").GetDouble();
        Assert.True(Math.Abs(sum - values.Sum()) <= Tolerance * Math.Max(1.0, absSum), $"{what} sum: reference {sum:R}, AiDotNet {values.Sum():R}.");
    }

    // ---------------------------------------------------------------- weight loading by reference name

    private static void Dense(ILayer<double> layer, int inputs, int outputs, string name, bool bias = true)
        => TorchParameters.Linear(AiDotNetEngine.Current, (DenseLayer<double>)layer, inputs, outputs, Source, name + ".weight", bias ? name + ".bias" : null);

    /// <summary>A bias-free dense layer read as an embedding table: the stored <c>[rows, dim]</c> is the layer's <c>[in, out]</c>.</summary>
    private static void Table(ILayer<double> layer, int rows, int dim, string name)
    {
        var dense = (DenseLayer<double>)layer;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<double>())
            dense.Forward(new Tensor<double>(new[] { 1, rows }));
        var w = dense.GetWeights();
        Source.CopyTo(name, new[] { rows, dim }, w);
        AiDotNetEngine.Current.InvalidatePersistentTensor(w);
    }

    private static void Norm(ILayer<double> layer, string name)
    {
        var engine = AiDotNetEngine.Current;
        switch (layer)
        {
            case LayerNormalizationLayer<double> ln:
                TorchParameters.LayerNorm(engine, ln, Source, name + ".weight", name + ".bias");
                break;
            case GroupNormalizationLayer<double> gn:
                var gamma = gn.GetGammaTensor();
                var beta = gn.GetBetaTensor();
                Source.CopyTo(name + ".weight", new[] { gamma.Length }, gamma);
                Source.CopyTo(name + ".bias", new[] { beta.Length }, beta);
                engine.InvalidatePersistentTensor(gamma);
                engine.InvalidatePersistentTensor(beta);
                break;
            default:
                throw new ArgumentException($"Not a norm layer: {layer.GetType().Name}.", nameof(layer));
        }
    }

    private static void Conv(ILayer<double> layer, int[] shape, string name, bool bias = true)
        => TorchParameters.Conv2d((ConvolutionalLayer<double>)layer, Source, name + ".weight", shape, bias ? name + ".bias" : null);

    /// <summary>Stored <c>[out, in]</c> as the module's <c>[in, out]</c>.</summary>
    private static IEnumerable<double> Transposed(string name, int outputs, int inputs)
    {
        var w = Source.Read(name, new[] { outputs, inputs });
        for (int i = 0; i < inputs; i++)
            for (int o = 0; o < outputs; o++)
                yield return w[o * inputs + i];
    }

    /// <summary>
    /// A deformable encoder layer from a transformers <c>Mask2FormerPixelDecoderEncoderLayer</c> /
    /// Deformable-DETR <c>DeformableTransformerEncoderLayer</c>: <c>self_attn.{sampling_offsets, attention_weights,
    /// value_proj, output_proj}</c>, the first norm, the FFN and the second norm, in the module's parameter order.
    /// </summary>
    private static void DeformableEncoder(DeformableEncoderLayer<double> layer, int d, int ffn, int samples, string prefix,
        string norm1, string fc1, string fc2, string norm2)
    {
        var values = new List<double>();
        void Linear(string name, int inputs, int outputs)
        {
            values.AddRange(Transposed(name + ".weight", outputs, inputs));
            values.AddRange(Source.Read(name + ".bias", new[] { outputs }));
        }
        void LayerNorm(string name)
        {
            values.AddRange(Source.Read(name + ".weight", new[] { d }));
            values.AddRange(Source.Read(name + ".bias", new[] { d }));
        }
        Linear(prefix + "self_attn.sampling_offsets", d, 2 * samples);
        Linear(prefix + "self_attn.attention_weights", d, samples);
        Linear(prefix + "self_attn.value_proj", d, d);
        Linear(prefix + "self_attn.output_proj", d, d);
        LayerNorm(prefix + norm1);
        Linear(prefix + fc1, d, ffn);
        Linear(prefix + fc2, ffn, d);
        LayerNorm(prefix + norm2);
        layer.SetParameters(new Vector<double>(values.ToArray()));
    }

    // ---------------------------------------------------------------- Mask2Former and OneFormer

    /// <summary>A backbone stand-in that returns the reference's res2..res5 maps whatever the image.</summary>
    private sealed class GivenFeatures : IMultiScaleBackbone<double>
    {
        private readonly List<Tensor<double>> _features;

        public GivenFeatures(JsonElement data)
        {
            Channels = data.GetProperty("channels").EnumerateArray().Select(v => v.GetInt32()).ToArray();
            var sizes = data.GetProperty("sizes").EnumerateArray().Select(s => s.EnumerateArray().Select(v => v.GetInt32()).ToArray()).ToArray();
            int batch = data.GetProperty("batch").GetInt32();
            // mask2former_forward_reference.py's features(): 0.5 sin(0.07 i + 0.11 c) + 0.25 cos(0.13 i) per map.
            _features = Enumerable.Range(0, 4).Select(s => Inputs(new[] { batch, Channels[s], sizes[s][0], sizes[s][1] },
                (i, ch) => 0.5 * Math.Sin(0.07 * i + 0.11 * ch) + 0.25 * Math.Cos(0.13 * i))).ToList();
        }

        public IReadOnlyList<int> Channels { get; }

        public List<Tensor<double>> Forward(Tensor<double> image) => _features.ToList();
    }

    /// <summary>The tiny head both generators build: hidden 32, 4 heads, 2 encoder layers, 3 decoder layers, 3 classes.</summary>
    private static Mask2FormerNetworkConfiguration TinyHead(int queries) => new()
    {
        Dim = 32, EncoderLayers = 2, EncoderFeedForward = 48, EncoderHeads = 4, EncoderPoints = 4, Heads = 4,
        FeedForward = 64, DecoderLayers = 3, Queries = queries, Classes = 3,
    };

    /// <summary>
    /// Loads the pixel decoder (registered in <paramref name="layers"/> from <paramref name="start"/>: input_proj conv and
    /// GroupNorm for res5, res4, res3, the level embedding, mask_features, then the res2 lateral (adapter_1) and output
    /// (layer_1) convolutions with their norms) and its deformable encoder layers from transformers' names.
    /// </summary>
    private static void LoadPixelDecoder(Mask2FormerNetwork<double> network, IReadOnlyList<LayerBase<double>> layers, string p)
    {
        var c = network.Configuration;
        var channels = network.Backbone.Channels;
        int d = c.Dim, k = network.PixelDecoderLayerStart;
        for (int l = 0; l < 3; l++)
        {
            Conv(layers[k++], new[] { d, channels[3 - l], 1, 1 }, $"{p}input_projections.{l}.0");
            Norm(layers[k++], $"{p}input_projections.{l}.1");
        }
        Table(layers[k++], 3, d, p + "level_embed");
        Conv(layers[k++], new[] { d, d, 1, 1 }, p + "mask_projection");
        Conv(layers[k++], new[] { d, channels[0], 1, 1 }, p + "adapter_1.0", bias: false);
        Norm(layers[k++], p + "adapter_1.1");
        Conv(layers[k++], new[] { d, d, 3, 3 }, p + "layer_1.0", bias: false);
        Norm(layers[k++], p + "layer_1.1");
        Assert.Same(network.DecoderLayers[0], layers[k]);
        int samples = c.EncoderHeads * c.EncoderLevels * c.EncoderPoints;
        for (int i = 0; i < network.PixelDecoder.EncoderLayers.Count; i++)
            DeformableEncoder(network.PixelDecoder.EncoderLayers[i], d, c.EncoderFeedForward, samples, $"{p}encoder.layers.{i}.",
                "self_attn_layer_norm", "fc1", "fc2", "final_layer_norm");
    }

    /// <summary>The q, k, v and output projections of an <c>nn.MultiheadAttention</c> into four dense layers.</summary>
    private static void MultiheadAttention(IReadOnlyList<ILayer<double>> layers, int at, int d, string name)
    {
        for (int j = 0; j < 3; j++)
            TorchParameters.Linear(AiDotNetEngine.Current, (DenseLayer<double>)layers[at + j], d, d, Source,
                $"{name}.in_proj_weight#{j}/3", $"{name}.in_proj_bias#{j}/3");
        Dense(layers[at + 3], d, d, name + ".out_proj");
    }

    /// <summary>The masked-attention decoder's per-layer modules (cross Q/K/V/O + LN, self Q/K/V/O + LN, FFN + LN).</summary>
    private static void LoadDecoderLayers(IReadOnlyList<ILayer<double>> decoder, Mask2FormerDecoderSpec spec, int ffn,
        Func<int, string> crossAttention, Func<int, string> crossNorm, Func<int, string> selfAttention, Func<int, string> selfNorm,
        Func<int, string> fc1, Func<int, string> fc2, Func<int, string> ffnNorm)
    {
        int d = spec.Hidden;
        for (int l = 0; l < spec.Layers; l++)
        {
            int s = spec.HeadLayerCount + l * Mask2FormerTransformerDecoder.BlockLayerCount;
            MultiheadAttention(decoder, s, d, crossAttention(l));
            Norm(decoder[s + 4], crossNorm(l));
            Dense(decoder[s + 5], d, d, selfAttention(l) + ".q_proj");
            Dense(decoder[s + 6], d, d, selfAttention(l) + ".k_proj");
            Dense(decoder[s + 7], d, d, selfAttention(l) + ".v_proj");
            Dense(decoder[s + 8], d, d, selfAttention(l) + ".out_proj");
            Norm(decoder[s + 9], selfNorm(l));
            Dense(decoder[s + 10], d, ffn, fc1(l));
            Dense(decoder[s + 11], ffn, d, fc2(l));
            Norm(decoder[s + 12], ffnNorm(l));
        }
    }

    private static void AssertPredictions(JsonElement data, IReadOnlyList<Mask2FormerPrediction<double>> predictions, int stride)
    {
        var expected = data.GetProperty("predictions").EnumerateArray().ToArray();
        Assert.Equal(expected.Length, predictions.Count);
        for (int i = 0; i < predictions.Count; i++)
        {
            AssertMatches(expected[i].GetProperty("class_logits"), predictions[i].ClassLogits, $"prediction {i} class logits", stride);
            AssertMatches(expected[i].GetProperty("mask_logits"), Spatial(predictions[i].MaskLogits, predictions[i].Height, predictions[i].Width),
                $"prediction {i} mask logits", stride);
        }
    }

    private static Tensor<double> AnyImage(JsonElement data) => new(new[] { data.GetProperty("batch").GetInt32(), 3, 4, 4 });

    /// <summary>
    /// The shared Mask2Former network (the head of Mask2Former, and the pixel decoder and decoder OMG-Seg, DEVA, UniVS and
    /// ODISE build on): the MSDeformAttn pixel decoder and the masked-attention transformer decoder with the linear class
    /// head against transformers' <c>Mask2FormerPixelDecoder</c> + <c>Mask2FormerTransformerModule</c> +
    /// <c>class_predictor</c> (tools/reference-data/mask2former_forward_reference.py): the mask features, the three
    /// memory levels, and the class and mask logits of every prediction (the initial queries' and each layer's).
    /// </summary>
    [Fact]
    public void Mask2Former_PixelAndTransformerDecoders_MatchTransformers()
    {
        var data = Load("mask2former_forward_reference.json");
        int stride = data.GetProperty("sample_stride").GetInt32();
        var c = TinyHead(5);
        int d = c.Dim;
        var engine = AiDotNetEngine.Current;
        var layers = new List<LayerBase<double>>();
        var network = new Mask2FormerNetwork<double>(engine, layers, c, new GivenFeatures(data));
        var spec = network.Spec;
        var decoder = network.DecoderLayers;

        LoadPixelDecoder(network, layers, "pixel_decoder.");
        const string t = "transformer_module.";
        Table(decoder[spec.QueryFeaturesIndex], c.Queries, d, t + "queries_features.weight");
        Table(decoder[spec.QueryEmbedIndex], c.Queries, d, t + "queries_embedder.weight");
        Norm(decoder[spec.NormIndex], t + "decoder.layernorm");
        Dense(decoder[spec.ClassIndex], d, c.Classes + 1, "class_predictor");
        for (int i = 0; i < 3; i++) Dense(decoder[spec.MaskIndex + i], d, d, $"{t}decoder.mask_predictor.mask_embedder.{i}.0");
        Table(decoder[spec.LevelIndex], 3, d, t + "level_embed.weight");
        LoadDecoderLayers(decoder, spec, c.FeedForward,
            l => $"{t}decoder.layers.{l}.cross_attn", l => $"{t}decoder.layers.{l}.cross_attn_layer_norm",
            l => $"{t}decoder.layers.{l}.self_attn", l => $"{t}decoder.layers.{l}.self_attn_layer_norm",
            l => $"{t}decoder.layers.{l}.fc1", l => $"{t}decoder.layers.{l}.fc2", l => $"{t}decoder.layers.{l}.final_layer_norm");

        foreach (var layer in layers) layer.SetTrainingMode(false);
        long count = layers.Sum(l => (long)l.ParameterCount) + network.EncoderComponent.ParameterCount;
        Assert.Equal(data.GetProperty("parameter_count").GetInt64(), count);

        var (maskFeatures, levels) = network.Encode(AnyImage(data));
        AssertMatches(data.GetProperty("mask_features"), maskFeatures, "mask features", stride);
        var memory = data.GetProperty("memory").EnumerateArray().ToArray();
        for (int l = 0; l < 3; l++)
            AssertMatches(memory[l], Spatial(levels[l].Memory, levels[l].Height, levels[l].Width), $"memory level {l}", stride);
        AssertPredictions(data, network.Decode(maskFeatures, levels), stride);
    }

    /// <summary>
    /// OneFormer's head on the task-token path against transformers' <c>OneFormerPixelDecoder</c> +
    /// <c>OneFormerTaskModel</c> + <c>OneFormerTransformerModule</c> (tools/reference-data/oneformer_forward_reference.py):
    /// the task MLP and its decoder-norm, the class transformer over the sine-encoded 1/4 grid, and the class and mask
    /// logits of every prediction of the masked-attention decoder, for "the task is semantic".
    /// </summary>
    [Fact]
    public void OneFormer_TaskTokenHead_MatchesTransformers()
    {
        var data = Load("oneformer_forward_reference.json");
        int stride = data.GetProperty("sample_stride").GetInt32();
        Assert.Equal(data.GetProperty("task_ids").EnumerateArray().Select(v => (double)v.GetInt32()),
            AiDotNet.ComputerVision.Segmentation.Foundation.OneFormerNetwork<double>.TaskTokens(
                AiDotNet.ComputerVision.Segmentation.Foundation.OneFormerTask.Semantic).Take(7));
        var c = TinyHead(6);
        int d = c.Dim;
        var engine = AiDotNetEngine.Current;
        var layers = new List<LayerBase<double>>();
        var network = new AiDotNet.ComputerVision.Segmentation.Foundation.OneFormerNetwork<double>(engine, layers, c,
            AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(0), new GivenFeatures(data));
        var image = network.Image;
        var spec = image.Spec;
        var decoder = image.DecoderLayers;

        LoadPixelDecoder(image, layers, "pixel_decoder.");
        const string t = "transformer_module.";
        Table(decoder[spec.QueryEmbedIndex], c.Queries, d, t + "queries_embedder.weight");
        Norm(decoder[spec.NormIndex], t + "decoder.decoder_norm");
        Dense(decoder[spec.ClassIndex], d, c.Classes + 1, t + "decoder.class_embed");
        for (int i = 0; i < 3; i++) Dense(decoder[spec.MaskIndex + i], d, d, $"{t}decoder.mask_embed.layers.{i}.0");
        Table(decoder[spec.LevelIndex], 3, d, t + "level_embed.weight");
        LoadDecoderLayers(decoder, spec, c.FeedForward,
            l => $"{t}decoder.layers.{l}.cross_attn.multihead_attn", l => $"{t}decoder.layers.{l}.cross_attn.norm",
            l => $"{t}decoder.layers.{l}.self_attn.self_attn", l => $"{t}decoder.layers.{l}.self_attn.norm",
            l => $"{t}decoder.layers.{l}.ffn.linear1", l => $"{t}decoder.layers.{l}.ffn.linear2", l => $"{t}decoder.layers.{l}.ffn.norm");

        // OneFormer's own layers follow the Mask2Former network's: task MLP (2), class_input_proj, 2 class-transformer
        // layers (self Q/K/V/O + norm1, cross Q/K/V/O + norm2, FFN + norm3) and the class transformer's final norm.
        int k = layers.Count - 30;
        Assert.Same(decoder[decoder.Count - 1], layers[k - 1]);
        Dense(layers[k++], 77, d, "task_encoder.task_mlp.layers.0.0");
        Dense(layers[k++], d, d, "task_encoder.task_mlp.layers.1.0");
        Conv(layers[k++], new[] { d, d, 1, 1 }, t + "decoder.query_input_projection");
        for (int l = 0; l < 2; l++)
        {
            string n = $"{t}decoder.query_transformer.decoder.layers.{l}.";
            MultiheadAttention(layers, k, d, n + "self_attn");
            Norm(layers[k + 4], n + "norm1");
            MultiheadAttention(layers, k + 5, d, n + "multihead_attn");
            Norm(layers[k + 9], n + "norm2");
            Dense(layers[k + 10], d, c.FeedForward, n + "linear1");
            Dense(layers[k + 11], c.FeedForward, d, n + "linear2");
            Norm(layers[k + 12], n + "norm3");
            k += 13;
        }
        Norm(layers[k++], t + "decoder.query_transformer.decoder.norm");
        Assert.Equal(layers.Count, k);

        foreach (var layer in layers) layer.SetTrainingMode(false);
        long count = layers.Sum(l => (long)l.ParameterCount) + image.EncoderComponent.ParameterCount;
        Assert.Equal(data.GetProperty("parameter_count").GetInt64(), count);

        AssertPredictions(data, network.Forward(AnyImage(data), AiDotNet.ComputerVision.Segmentation.Foundation.OneFormerTask.Semantic), stride);
    }

    // ---------------------------------------------------------------- EoMT

    /// <summary>
    /// EoMT against the official tue-mps/eomt <c>EoMT</c> over a timm DINOv2-style ViT
    /// (tools/reference-data/eomt_forward_reference.py), loaded through the model's own checkpoint loader: with the
    /// query blocks' attention masks (<c>attn_mask_probs</c> 1, every block's prediction) and on the unmasked inference path.
    /// </summary>
    [Theory]
    [InlineData("Masked")]
    [InlineData("Unmasked")]
    public void EoMT_MatchesTheOfficialCode(string name)
    {
        var data = Load("eomt_forward_reference.json");
        int stride = data.GetProperty("sample_stride").GetInt32();
        int[] shape = data.GetProperty("image_shape").EnumerateArray().Select(v => v.GetInt32()).ToArray();
        var c = new AiDotNet.ComputerVision.Segmentation.Foundation.EoMTConfiguration
        {
            ImageHeight = shape[2], ImageWidth = shape[3], PatchSize = 16, EmbedDim = 32, Depth = 4, Heads = 4, MlpRatio = 4.0,
            RegisterTokens = 4, Queries = 5, Classes = 3, QueryBlocks = 2,
        };
        var layers = new List<LayerBase<double>>();
        var network = new AiDotNet.ComputerVision.Segmentation.Foundation.EoMTNetwork<double>(AiDotNetEngine.Current, layers, c);
        network.LoadTorchWeights(Source);
        foreach (var layer in layers) layer.SetTrainingMode(false);
        Assert.Equal(data.GetProperty("parameter_count").GetInt64(), layers.Sum(l => (long)l.ParameterCount));

        int count = shape.Aggregate(1, (a, b) => a * b);
        var image = new Tensor<double>(Enumerable.Range(0, count).Select(i => 0.5 + 0.5 * Math.Sin(0.05 * i + 0.2)).ToArray(), shape);
        var predictions = name == "Masked" ? network.Forward(image, new[] { 1.0, 1.0 }) : network.Forward(image);
        var expected = data.GetProperty("cases").GetProperty(name).EnumerateArray().ToArray();
        Assert.Equal(expected.Length, predictions.Count);
        for (int i = 0; i < predictions.Count; i++)
        {
            AssertMatches(expected[i].GetProperty("class_logits"), predictions[i].ClassLogits, $"{name} prediction {i} class logits", stride);
            AssertMatches(expected[i].GetProperty("mask_logits"), predictions[i].MaskLogits, $"{name} prediction {i} mask logits", stride);
        }
    }

    // ---------------------------------------------------------------- SAM-HQ

    /// <summary>
    /// SAM-HQ against the official SysCV/sam-hq modules (tools/reference-data/sam_hq_forward_reference.py), loaded through
    /// the network's own checkpoint loader: the image embedding and the first global block's early ViT features, and for
    /// four prompt sets with multimask output on and off the low-resolution logits (SAM's selected mask plus the HQ mask)
    /// and IoU predictions.
    /// </summary>
    [Fact]
    public void SamHq_MatchesTheOfficialCode()
    {
        var data = Load("sam_hq_forward_reference.json");
        int stride = data.GetProperty("sample_stride").GetInt32();
        var engine = AiDotNetEngine.Current;
        var configuration = new AiDotNet.ComputerVision.Segmentation.Foundation.SamConfiguration
        {
            ImageSize = 96, PatchSize = 16, EncoderDim = 32, EncoderDepth = 3, EncoderHeads = 2, WindowSize = 4,
            GlobalAttention = new[] { 1 }, OutChannels = 16, MaskInChannels = 8, DecoderDepth = 2, DecoderHeads = 2,
            DecoderMlp = 32, IouHidden = 16, HighQuality = true,
        };
        var layers = new List<LayerBase<double>>();
        var net = new AiDotNet.ComputerVision.Segmentation.Foundation.SamNetwork<double>(engine, layers, configuration);
        net.LoadTorchWeights(Source);
        foreach (var layer in layers) layer.SetTrainingMode(false);
        Assert.Equal(data.GetProperty("parameter_count").GetInt64(), layers.Sum(l => (long)l.ParameterCount));

        var image = new Tensor<double>(Enumerable.Range(0, 3 * 80 * 72).Select(i => 127.5 + 127.5 * Math.Sin(0.013 * i + 0.4)).ToArray(), new[] { 1, 3, 80, 72 });
        var lowMask = new Tensor<double>(Enumerable.Range(0, 24 * 24).Select(i => 2 * Math.Sin(0.37 * i)).ToArray(), new[] { 1, 1, 24, 24 });
        var embedding = net.EncodeImage(net.Preprocess(image));                                   // [1, 16 + 32, 6, 6]
        AssertMatches(data.GetProperty("embedding"), engine.TensorSlice(embedding, new[] { 0, 0, 0, 0 }, new[] { 1, 16, 6, 6 }), "image embedding", stride);
        AssertMatches(data.GetProperty("early_features"), engine.TensorPermute(
            engine.TensorSlice(embedding, new[] { 0, 16, 0, 0 }, new[] { 1, 32, 6, 6 }), new[] { 0, 2, 3, 1 }), "early ViT features", stride);

        var positional = net.DensePositional();
        var results = data.GetProperty("results").EnumerateArray().ToArray();
        int r = 0;
        foreach (var p in data.GetProperty("prompts").EnumerateArray())
        {
            Tensor<double>? points = null, labels = null, boxes = null;
            if (p.TryGetProperty("points", out var pts))
            {
                var list = pts.EnumerateArray().Select(x => x.EnumerateArray().Select(v => v.GetDouble()).ToArray()).ToArray();
                points = new Tensor<double>(list.SelectMany(x => x).ToArray(), new[] { 1, list.Length, 2 });
                labels = new Tensor<double>(p.GetProperty("labels").EnumerateArray().Select(v => v.GetDouble()).ToArray(), new[] { 1, list.Length });
            }
            if (p.TryGetProperty("box", out var box)) boxes = new Tensor<double>(box.EnumerateArray().Select(v => v.GetDouble()).ToArray(), new[] { 1, 4 });
            var (sparse, dense) = net.EncodePrompts(points, labels, boxes, p.TryGetProperty("mask", out _) ? lowMask : null);
            foreach (bool multi in new[] { true, false })
            {
                var expected = results[r++];
                string what = $"{expected.GetProperty("prompt").GetString()} multimask={multi}";
                Assert.Equal(multi, expected.GetProperty("multimask").GetBoolean());
                var (logits, iou) = net.DecodeMasks(embedding, positional, sparse, dense, multi);
                AssertMatches(expected.GetProperty("logits"), logits, what + " logits", stride);
                AssertMatches(expected.GetProperty("iou"), iou, what + " iou", 1);
            }
        }
        Assert.Equal(results.Length, r);
    }

    // ---------------------------------------------------------------- UPerHead and SegFormer's head

    /// <summary>
    /// mmseg's UPerHead (the decode head of InternImage, ViT-Adapter and ViT-CoMer) against transformers'
    /// <c>UperNetHead</c> (tools/reference-data/decode_heads_forward_reference.py), loaded through the head's mmseg
    /// loader, BatchNorm in eval mode: the class logits at the finest map's resolution.
    /// </summary>
    [Fact]
    public void UPerHead_MatchesTransformersUperNetHead()
    {
        var data = Load("decode_heads_forward_reference.json");
        int stride = data.GetProperty("sample_stride").GetInt32();
        var features = new GivenFeatures(data);
        var layers = new List<LayerBase<double>>();
        var head = new UPerNetHead<double>(AiDotNetEngine.Current, layers, features.Channels.ToArray(), 16, 5, new[] { 1, 2, 3, 6 });
        head.Load(Source, "decode_head");
        foreach (var layer in layers) layer.SetTrainingMode(false);
        // The library's BatchNorm keeps its running statistics in the parameter vector (PyTorch buffers).
        Assert.Equal(data.GetProperty("uper").GetProperty("parameter_count").GetInt64(),
            layers.Sum(l => l is BatchNormalizationLayer<double> ? (long)l.ParameterCount / 2 : l.ParameterCount));
        AssertMatches(data.GetProperty("uper").GetProperty("logits"), head.Forward(features.Forward(AnyImage(data)), false, new Random(0)),
            "UPerHead logits", stride);
    }

    /// <summary>
    /// SegFormer's All-MLP decode head against transformers' <c>SegformerDecodeHead</c>
    /// (tools/reference-data/decode_heads_forward_reference.py), BatchNorm in eval mode: the class logits at 1/4.
    /// </summary>
    [Fact]
    public void SegFormerHead_MatchesTransformersSegformerDecodeHead()
    {
        var data = Load("decode_heads_forward_reference.json");
        int stride = data.GetProperty("sample_stride").GetInt32();
        var features = new GivenFeatures(data);
        var channels = features.Channels;
        const int d = 16, classes = 5;
        var layers = new List<LayerBase<double>>();
        var head = new SegFormerHead<double>(AiDotNetEngine.Current, layers, channels.ToArray(), d, classes);
        for (int i = 0; i < 4; i++)
            Conv(head.Linears[i], new[] { d, channels[i], 1, 1 }, $"linear_projections.{i}.proj");
        TorchParameters.Conv2d(head.Fuse.Conv, Source, "linear_fuse.weight", new[] { d, 4 * d, 1, 1 }, null);
        TorchParameters.BatchNorm(head.Fuse.Norm, Source, "batch_norm.", d);
        Conv(head.Classifier.Conv, new[] { classes, d, 1, 1 }, "classifier");
        foreach (var layer in layers) layer.SetTrainingMode(false);
        Assert.Equal(data.GetProperty("segformer").GetProperty("parameter_count").GetInt64(),
            layers.Sum(l => l is BatchNormalizationLayer<double> ? (long)l.ParameterCount / 2 : l.ParameterCount));
        Assert.Equal(SegFormerHead<double>.ParameterCount(channels.ToArray(), d, classes),
            data.GetProperty("segformer").GetProperty("parameter_count").GetInt64());
        AssertMatches(data.GetProperty("segformer").GetProperty("logits"), head.Forward(features.Forward(AnyImage(data)), false, new Random(0)),
            "SegFormer head logits", stride);
    }

    // ---------------------------------------------------------------- kMaX-DeepLab

    /// <summary>A bias-free dense layer from a stored <c>[out, in, ...]</c> 1x1 convolution kernel.</summary>
    private static void Projection(ILayer<double> layer, int[] shape, string name)
    {
        var dense = (DenseLayer<double>)layer;
        int outputs = shape[0], inputs = shape.Skip(1).Aggregate(1, (a, b) => a * b);
        var w = dense.GetWeights();
        Assert.Equal(inputs * outputs, w.Length);
        Source.CopyTransposedTo(name, shape, outputs, inputs, w);
        AiDotNetEngine.Current.InvalidatePersistentTensor(w);
    }

    private static void BatchNorm(ILayer<double> layer, string prefix, int channels)
        => TorchParameters.BatchNorm((BatchNormalizationLayer<double>)layer, Source, prefix, channels);

    /// <summary>
    /// kMaX-DeepLab's transformer decoder (three k-means stages, one per pixel-decoder scale, and the final predictor on
    /// the stride-4 features) against a faithful re-implementation of the official PyTorch port's modules
    /// (tools/reference-data/kmax_forward_reference.py; bytedance/kmax-deeplab needs detectron2), BatchNorm in eval mode:
    /// every prediction's class logits, cluster (mask) logits and normalized pixel features.
    /// </summary>
    [Fact]
    public void KMaX_TransformerDecoder_MatchesTheOfficialPort()
    {
        var data = Load("kmax_forward_reference.json");
        int stride = data.GetProperty("sample_stride").GetInt32();
        var features = new GivenFeatures(data);
        var channels = features.Channels;
        var engine = AiDotNetEngine.Current;
        const int q = 16, n = 6, classes = 4, pixelHead = 12, pixel = 8, ffn = 24;
        var shape = new KMaXDecoderShape(pixel, q, 2, ffn, classes, pixelHead, 0.9);
        var layers = KMaXTransformerDecoder.CreateLayers<double>(shape, 3, channels[3]).ToList();
        foreach (var layer in layers) layer.SetTrainingMode(false);

        var maps = features.Forward(AnyImage(data));
        var flat = maps.Select(m => (engine.Reshape(m, new[] { m.Shape[0], m.Shape[1], m.Shape[2] * m.Shape[3] }), m.Shape[2], m.Shape[3])).ToList();
        IReadOnlyList<KMaXPrediction<double>> Run() => KMaXTransformerDecoder.Run(layers, 0, shape, flat.Take(3).ToList(), 3,
            flat[3].Item1, flat[3].Item2, flat[3].Item3, n);
        Run(); // materializes the lazily sized layers

        void Predictor(int at, int input, string p)
        {
            Conv(layers[at], new[] { input, 1, 5, 5 }, p + "_pixel_space_head_conv0bnact.conv", bias: false);
            BatchNorm(layers[at + 1], p + "_pixel_space_head_conv0bnact.norm.", input);
            Conv(layers[at + 2], new[] { pixelHead, input, 1, 1 }, p + "_pixel_space_head_conv1bnact.conv", bias: false);
            BatchNorm(layers[at + 3], p + "_pixel_space_head_conv1bnact.norm.", pixelHead);
            TorchParameters.Linear(engine, (DenseLayer<double>)layers[at + 4], pixelHead, pixel, Source,
                p + "_pixel_space_head_last_convbn.conv.weight", p + "_pixel_space_head_last_convbn.conv.bias", new[] { pixel, pixelHead, 1, 1 });
            BatchNorm(layers[at + 5], p + "_pixel_space_head_last_convbn.norm.", pixel);
            Projection(layers[at + 6], new[] { pixel, q, 1 }, p + "_transformer_mask_head.conv.weight");
            BatchNorm(layers[at + 7], p + "_transformer_mask_head.norm.", pixel);
            BatchNorm(layers[at + 8], p + "_pixel_space_mask_batch_norm.", 1);
            TorchParameters.Linear(engine, (DenseLayer<double>)layers[at + 9], q, classes, Source,
                p + "_transformer_class_head.conv.weight", p + "_transformer_class_head.conv.bias", new[] { classes, q, 1 });
        }
        void ConvBn(int at, int[] kernel, string p)
        {
            Projection(layers[at], kernel, p + ".conv.weight");
            BatchNorm(layers[at + 1], p + ".norm.", kernel[0]);
        }

        var centers = (DenseLayer<double>)layers[0];
        Source.CopyTransposedTo("_cluster_centers.weight", new[] { q, n }, q, n, centers.GetWeights());
        engine.InvalidatePersistentTensor(centers.GetWeights());
        for (int t = 0; t < 3; t++)
        {
            int s = 1 + t * KMaXTransformerDecoder.StageLayerCount;
            string l = $"_kmax_transformer_layers.{t}.";
            ConvBn(s, new[] { q, channels[t], 1, 1 }, l + "_pixel_conv1_bn_act");
            ConvBn(s + 2, new[] { q, q, 1 }, l + "_query_conv1_bn_act");
            ConvBn(s + 4, new[] { q, q, 1, 1 }, l + "_pixel_v_conv_bn");
            Predictor(s + 6, q, l + "_predcitor.");
            int p = s + 6 + KMaXTransformerDecoder.PredictorLayerCount;
            BatchNorm(layers[p], l + "_kmeans_query_batch_norm_retrieved_value.", q);
            ConvBn(p + 1, new[] { q, q, 1 }, l + "_kmeans_query_conv3_bn");
            ConvBn(p + 3, new[] { 2 * (q / 2) + q, q, 1 }, l + "_query_qkv_conv_bn");
            BatchNorm(layers[p + 5], l + "_query_self_attention._batch_norm_similarity.", 2);
            BatchNorm(layers[p + 6], l + "_query_self_attention._batch_norm_retrieved_value.", q);
            ConvBn(p + 7, new[] { q, q, 1 }, l + "_query_conv3_bn");
            ConvBn(p + 9, new[] { ffn, q, 1 }, l + "_query_ffn_conv1_bn_act");
            ConvBn(p + 11, new[] { q, ffn, 1 }, l + "_query_ffn_conv2_bn");
        }
        int f = 1 + 3 * KMaXTransformerDecoder.StageLayerCount;
        ConvBn(f, new[] { q, q, 1 }, "_class_embedding_projection");
        ConvBn(f + 2, new[] { q, q, 1 }, "_mask_embedding_projection");
        Predictor(f + 4, channels[3], "_predcitor.");
        Assert.Equal(layers.Count, f + 4 + KMaXTransformerDecoder.PredictorLayerCount);

        long count = layers.Sum(x => x is BatchNormalizationLayer<double> ? (long)x.ParameterCount / 2 : x.ParameterCount);
        Assert.Equal(data.GetProperty("parameter_count").GetInt64(), count);
        Assert.Equal(KMaXTransformerDecoder.ParameterCount(shape, n, channels.Take(3).ToList(), channels[3]), count);

        var predictions = Run();
        var expected = data.GetProperty("predictions").EnumerateArray().ToArray();
        Assert.Equal(expected.Length, predictions.Count);
        for (int i = 0; i < predictions.Count; i++)
        {
            AssertMatches(expected[i].GetProperty("class_logits"), predictions[i].ClassLogits, $"prediction {i} class logits", stride);
            AssertMatches(expected[i].GetProperty("mask_logits"), Spatial(predictions[i].MaskLogits, predictions[i].Height, predictions[i].Width),
                $"prediction {i} mask logits", stride);
            var pixelFeatures = predictions[i].PixelFeatures ?? throw new InvalidOperationException("No pixel features.");
            AssertMatches(expected[i].GetProperty("pixel_feature"), Spatial(pixelFeatures, predictions[i].Height, predictions[i].Width),
                $"prediction {i} pixel features", stride);
        }
    }

    // ---------------------------------------------------------------- Mask DINO

    /// <summary>
    /// Mask DINO's decoder (two-stage query selection, mask-to-box initialization, the shared box MLP with look-forward-twice
    /// boxes, denoising off) against a faithful re-implementation of the official MaskDINODecoder forward in eval mode
    /// (tools/reference-data/maskdino_forward_reference.py; IDEA-Research/MaskDINO needs detectron2 and compiled ops):
    /// the encoder (interm) prediction, the initial prediction and every decoder layer's class logits, mask logits and boxes.
    /// </summary>
    [Fact]
    public void MaskDino_Decoder_MatchesTheOfficialForward()
    {
        var data = Load("maskdino_forward_reference.json");
        int stride = data.GetProperty("sample_stride").GetInt32();
        var engine = AiDotNetEngine.Current;
        const int d = 32, ffn = 48, heads = 4, points = 4, classes = 3;
        var pixel = new Mask2FormerNetworkConfiguration
        {
            Backbone = MultiScaleBackboneConfiguration.ResNet(new[] { 2, 2, 2, 2 }, bottleneck: false),
            Dim = d, EncoderLayers = 1, EncoderFeedForward = 48, EncoderHeads = heads, EncoderPoints = points, ExtraLevels = 1,
            Classes = classes,
        };
        var c = new MaskDinoNetworkConfiguration(pixel, DecoderLayers: 3, DecoderFeedForward: ffn, DecoderHeads: heads,
            DecoderPoints: points, SelectedQueries: 5, LearnableQueries: 0, Classes: classes, PerLayerBoxHeads: false,
            DenoisingQueries: 100, LookForwardTwice: true, MaskBoxInitialization: true);
        Assert.Equal(data.GetProperty("parameter_count").GetInt64(), c.DecoderParameterCount());
        var network = new MaskDinoNetwork<double>(engine, new List<LayerBase<double>>(), c, new Random(0));
        var h = network.HeadLayers;
        Dense(h[0], d, d, "enc_output");
        Norm(h[1], "enc_output_norm");
        Dense(h[2], d, classes, "class_embed");
        for (int i = 0; i < 3; i++) Dense(h[3 + i], d, d, $"mask_embed.layers.{i}");
        Norm(h[6], "decoder_norm");
        Dense(h[7], 2 * d, d, "decoder.ref_point_head.layers.0");
        Dense(h[8], d, d, "decoder.ref_point_head.layers.1");
        Dense(h[9], d, d, "decoder.bbox_embed.0.layers.0");
        Dense(h[10], d, d, "decoder.bbox_embed.0.layers.1");
        Dense(h[11], d, 4, "decoder.bbox_embed.0.layers.2");
        Table(h[12], classes, d, "label_enc.weight");
        Assert.Equal(13, h.Count);
        int samples = heads * c.Levels * points;
        for (int l = 0; l < c.DecoderLayers; l++)
        {
            string p = $"decoder.layers.{l}.";
            var values = new List<double>();
            void Linear(string name, int inputs, int outputs, string? row = null)
            {
                values.AddRange(Transposed(name + (row is null ? ".weight" : "_weight" + row), outputs, inputs));
                values.AddRange(Source.Read(name + (row is null ? ".bias" : "_bias" + row), new[] { outputs }));
            }
            void LayerNorm(string name)
            {
                values.AddRange(Source.Read(name + ".weight", new[] { d }));
                values.AddRange(Source.Read(name + ".bias", new[] { d }));
            }
            for (int j = 0; j < 3; j++) Linear(p + "self_attn.in_proj", d, d, $"#{j}/3");
            Linear(p + "self_attn.out_proj", d, d);
            LayerNorm(p + "norm2");
            Linear(p + "cross_attn.sampling_offsets", d, 2 * samples);
            Linear(p + "cross_attn.attention_weights", d, samples);
            Linear(p + "cross_attn.value_proj", d, d);
            Linear(p + "cross_attn.output_proj", d, d);
            LayerNorm(p + "norm1");
            Linear(p + "linear1", d, ffn);
            Linear(p + "linear2", ffn, d);
            LayerNorm(p + "norm3");
            Assert.Equal(network.DecoderLayers[l].ParameterCount, values.Count);
            network.DecoderLayers[l].SetParameters(new Vector<double>(values.ToArray()));
        }

        // mask2former_forward_reference.py's features() for the four levels (coarse first) and the mask features.
        int batch = data.GetProperty("batch").GetInt32();
        Tensor<double> Map(int[] size) => Inputs(new[] { batch, d, size[0], size[1] },
            (i, ch) => 0.5 * Math.Sin(0.07 * i + 0.11 * ch) + 0.25 * Math.Cos(0.13 * i));
        var levels = data.GetProperty("sizes").EnumerateArray().Select(s => s.EnumerateArray().Select(v => v.GetInt32()).ToArray())
            .Select(s => new Mask2FormerMemoryLevel<double>(engine.Reshape(Map(s), new[] { batch, d, s[0] * s[1] }), s[0], s[1])).ToList();
        var maskFeatures = Map(data.GetProperty("mask_size").EnumerateArray().Select(v => v.GetInt32()).ToArray());

        var predictions = network.Decode(maskFeatures, levels, encoderOutput: true);
        var expected = data.GetProperty("predictions").EnumerateArray().ToArray();
        Assert.Equal(expected.Length, predictions.Count);
        for (int i = 0; i < predictions.Count; i++)
        {
            AssertMatches(expected[i].GetProperty("class_logits"), predictions[i].ClassLogits, $"prediction {i} class logits", stride);
            AssertMatches(expected[i].GetProperty("mask_logits"), Spatial(predictions[i].MaskLogits, predictions[i].Height, predictions[i].Width),
                $"prediction {i} mask logits", stride);
            AssertMatches(expected[i].GetProperty("boxes"), predictions[i].Boxes, $"prediction {i} boxes", 1);
        }
    }
}
