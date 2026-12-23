using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.VisionLanguage.Encoders;
using AiDotNet.VisionLanguage.Foundational;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.VisionLanguage;

/// <summary>
/// METER's forward pass against a plain re-implementation of the authors' code (zdou0830/METER): CLIP's ViT
/// (<c>clip_model.py</c>), the BERT text encoder and <c>BertCrossLayer</c> (<c>bert_model.py</c>), and
/// <c>METERTransformerSS.infer</c> (<c>meter_module.py</c>), with the model's own weights, on the same image and
/// token ids. The merged-attention variant follows the paper's Sec. 3.3 and Fig. 2(a).
/// </summary>
public class METERReferenceTests
{
    private const int Patch = 16;

    private static METEROptions TinyOptions(FusionType fusion) => new()
    {
        ImageSize = 32, VisionDim = 8, TextDim = 8, FusionDim = 8, NumHeads = 2, NumVisionLayers = 1, NumTextLayers = 1,
        NumFusionLayers = 2, VocabSize = 11, MaxSequenceLength = 5, DropoutRate = 0.0, Seed = 7, FusionType = fusion,
    };

    private static NeuralNetworkArchitecture<double> Architecture() => new(
        inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.Regression,
        inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 16);

    [Theory]
    [InlineData(FusionType.CoAttention)]
    [InlineData(FusionType.SingleStream)]
    public void Fuse_MatchesTheAuthorsComputation(FusionType fusion)
    {
        var options = TinyOptions(fusion);
        var model = new METER<double>(Architecture(), options);
        var image = new double[3 * 32 * 32];
        for (int i = 0; i < image.Length; i++) image[i] = Math.Sin(0.37 * i) * 0.8;
        int[] ids = { 2, 5, 7 };
        var imageTensor = new Tensor<double>(new[] { 1, 3, 32, 32 }, new Vector<double>(image));
        var idTensor = new Tensor<double>(new[] { 1, ids.Length }, new Vector<double>(ids.Select(i => (double)i).ToArray()));

        var actual = model.Fuse(imageTensor, idTensor).Pooled.ToArray();
        var expected = Reference(model.Parts, options, image, ids);

        Assert.Equal(2 * options.FusionDim, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-6, $"pooled[{i}]: expected {expected[i]:R}, got {actual[i]:R}");
    }

    /// <summary>
    /// The pooled features against the authors' own PyTorch modules, run in float64 by
    /// tools/reference-data/meter_reference.py on the same weights, image and token ids.
    /// </summary>
    [Theory]
    [InlineData(FusionType.CoAttention)]
    [InlineData(FusionType.SingleStream)]
    public void Fuse_MatchesTheAuthorsPyTorchModules(FusionType fusion)
    {
        string path = Path.Combine(AppContext.BaseDirectory, "UnitTests", "VisionLanguage", "ReferenceData", "meter_reference.json");
        var root = JObject.Parse(File.ReadAllText(path));
        var cases = root["cases"] as JArray ?? throw new InvalidDataException("The fixture has no cases.");
        var c = cases.OfType<JObject>().Single(x => (string?)x["fusion"] == fusion.ToString());
        var parameters = c["parameters"] as JObject ?? throw new InvalidDataException("The case has no parameters.");
        var used = new HashSet<string>(StringComparer.Ordinal);
        double[] Values(string name)
        {
            var entry = parameters[name] as JObject ?? throw new InvalidDataException("No parameter " + name + ".");
            used.Add(name);
            return (entry["values"] as JArray ?? new JArray()).Select(v => (double)v).ToArray();
        }

        var options = TinyOptions(fusion);
        var model = new METER<double>(Architecture(), options);
        var image = (c["image"] as JArray ?? new JArray()).Select(v => (double)v).ToArray();
        var ids = (c["ids"] as JArray ?? new JArray()).Select(v => (int)v).ToArray();
        var imageTensor = new Tensor<double>(new[] { 1, 3, 32, 32 }, new Vector<double>(image));
        var idTensor = new Tensor<double>(new[] { 1, ids.Length }, new Vector<double>(ids.Select(i => (double)i).ToArray()));
        model.Fuse(imageTensor, idTensor); // allocates every layer's weights before they are replaced
        var parts = model.Parts;

        static void Set(LayerBase<double> layer, IEnumerable<double> values)
        {
            var array = values.ToArray();
            Assert.Equal(layer.ParameterCount, array.Length);
            layer.SetParameters(new Vector<double>(array));
        }
        // nn.Linear keeps [out, in]; the layer keeps [in, out].
        static double[] Transposed(double[] weight, int outputs, int inputs)
            => Enumerable.Range(0, inputs * outputs).Select(k => weight[(k % outputs) * inputs + k / outputs]).ToArray();
        void Linear(LayerBase<double> layer, string name, int inputs, int outputs)
            => Set(layer, Transposed(Values(name + ".weight"), outputs, inputs).Concat(Values(name + ".bias")));
        void Norm(LayerBase<double> layer, string name) => Set(layer, Values(name + ".weight").Concat(Values(name + ".bias")));
        void Attention(METER<double>.Attention a, string name, int w)
        {
            Linear(a.Query, name + ".self.query", w, w);
            Linear(a.Key, name + ".self.key", w, w);
            Linear(a.Value, name + ".self.value", w, w);
            Linear(a.Output, name + ".output.dense", w, w);
            Norm(a.Norm, name + ".output.LayerNorm");
        }
        void FeedForward(METER<double>.FeedForward f, string name, int w)
        {
            Linear(f.Intermediate, name + ".intermediate.dense", w, 4 * w);
            Linear(f.Output, name + ".output.dense", 4 * w, w);
            Norm(f.Norm, name + ".output.LayerNorm");
        }

        int vw = options.VisionDim, tw = options.TextDim, fw = options.FusionDim;
        Set(parts.Vision.PatchEmbedding, Values("vit_model.conv1.weight"));
        Set(parts.Vision.ClassEmbedding, Values("vit_model.class_embedding"));
        Set(parts.Vision.PositionalEmbedding, Values("vit_model.positional_embedding"));
        Norm(parts.Vision.PreNorm, "vit_model.ln_pre");
        for (int i = 0; i < parts.Vision.Blocks.Count; i++)
        {
            var b = parts.Vision.Blocks[i];
            string p = $"vit_model.transformer.resblocks.{i}.";
            var packed = Values(p + "attn.in_proj_weight");
            var packedBias = Values(p + "attn.in_proj_bias");
            var projections = new LayerBase<double>[] { b.Query, b.Key, b.Value };
            for (int j = 0; j < 3; j++)
                Set(projections[j], Transposed(packed.Skip(j * vw * vw).Take(vw * vw).ToArray(), vw, vw).Concat(packedBias.Skip(j * vw).Take(vw)));
            Linear(b.Output, p + "attn.out_proj", vw, vw);
            Norm(b.Norm1, p + "ln_1");
            Norm(b.Norm2, p + "ln_2");
            Linear(b.Fc, p + "mlp.c_fc", vw, 4 * vw);
            Linear(b.Projection, p + "mlp.c_proj", 4 * vw, vw);
        }
        Norm(parts.Vision.PostNorm, "vit_model.ln_post");

        Set(parts.WordEmbeddings, Values("text_embeddings.word_embeddings.weight"));
        // BERT adds token type 0 to every text position; as a constant row it is part of the position table here.
        var typeRow = Values("text_embeddings.token_type_embeddings.weight").Take(tw).ToArray();
        Set(parts.TextPositions, Values("text_embeddings.position_embeddings.weight").Select((v, k) => v + typeRow[k % tw]));
        Norm(parts.TextEmbeddingNorm, "text_embeddings.LayerNorm");
        for (int i = 0; i < parts.TextBlocks.Count; i++)
        {
            Attention(parts.TextBlocks[i].SelfAttention, $"text_layers.{i}.attention", tw);
            FeedForward(parts.TextBlocks[i].FeedForward, $"text_layers.{i}", tw);
        }
        Linear(parts.TextTransform, "cross_modal_text_transform", tw, fw);
        Linear(parts.ImageTransform, "cross_modal_image_transform", vw, fw);
        Set(parts.TokenTypes, Values("token_type_embeddings.weight"));
        for (int i = 0; i < parts.TextFusion.Count; i++)
        {
            foreach (var (block, stream) in new[] { (parts.TextFusion[i], "text"), (parts.ImageFusion[i], "image") })
            {
                string p = $"cross_modal_{stream}_layers.{i}";
                Attention(block.SelfAttention, p + ".attention", fw);
                Attention(block.CrossAttention, p + ".crossattention", fw);
                FeedForward(block.FeedForward, p, fw);
            }
        }
        for (int i = 0; i < parts.MergedFusion.Count; i++)
        {
            Attention(parts.MergedFusion[i].SelfAttention, $"merged_layers.{i}.attention", fw);
            FeedForward(parts.MergedFusion[i].FeedForward, $"merged_layers.{i}", fw);
        }
        Linear(parts.TextPooler, "cross_modal_text_pooler.dense", fw, fw);
        Linear(parts.ImagePooler, "cross_modal_image_pooler.dense", fw, fw);
        Assert.Empty(parameters.Properties().Select(x => x.Name).Where(name => !used.Contains(name)));

        var actual = model.Fuse(imageTensor, idTensor).Pooled.ToArray();
        var expected = (c["pooled"] as JArray ?? new JArray()).Select(v => (double)v).ToArray();
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-6, $"pooled[{i}]: PyTorch {expected[i]:R}, METER {actual[i]:R}");
    }

    [Fact]
    public void FusionLayerSettings_AreOneSetting()
    {
        var options = new METEROptions { NumCrossAttentionLayers = 3 };
        Assert.Equal(3, options.NumFusionLayers);
        options.NumFusionLayers = 4;
        Assert.Equal(4, options.NumCrossAttentionLayers);
    }

    [Fact]
    public void AFusionTheModelDoesNotHave_IsRefused()
    {
        var options = TinyOptions(FusionType.BridgeLayers);
        Assert.Throws<ArgumentException>(() => new METER<double>(Architecture(), options));
    }

    // ---- The reference: the authors' code, written out on plain arrays. ----

    private static double[] P(LayerBase<double> layer) => layer.GetParameters().ToArray();

    private sealed class Linear
    {
        internal Linear(LayerBase<double> layer, int inputs, int outputs)
        {
            var p = P(layer);
            Assert.Equal(inputs * outputs + outputs, p.Length);
            In = inputs; Out = outputs; W = p.Take(inputs * outputs).ToArray(); B = p.Skip(inputs * outputs).ToArray();
        }

        internal int In { get; }
        internal int Out { get; }
        internal double[] W { get; }
        internal double[] B { get; }

        /// <summary><c>x W + b</c> for each row of <paramref name="x"/>.</summary>
        internal double[][] Apply(double[][] x) => x.Select(row =>
        {
            var y = (double[])B.Clone();
            for (int i = 0; i < In; i++)
                for (int o = 0; o < Out; o++) y[o] += row[i] * W[i * Out + o];
            return y;
        }).ToArray();
    }

    private static double[][] Norm(LayerBase<double> layer, double[][] x, double eps)
    {
        var p = P(layer);
        int n = p.Length / 2;
        return x.Select(row =>
        {
            double mean = row.Average();
            double variance = row.Select(v => (v - mean) * (v - mean)).Average();
            return row.Select((v, i) => p[i] * (v - mean) / Math.Sqrt(variance + eps) + p[n + i]).ToArray();
        }).ToArray();
    }

    private static double[][] Add(double[][] a, double[][] b) => a.Select((row, r) => row.Select((v, i) => v + b[r][i]).ToArray()).ToArray();

    private static double[][] Map(double[][] x, Func<double, double> f) => x.Select(row => row.Select(f).ToArray()).ToArray();

    private static double[][] Attend(double[][] q, double[][] k, double[][] v, int heads)
    {
        int width = q[0].Length, hd = width / heads;
        var output = q.Select(_ => new double[width]).ToArray();
        for (int h = 0; h < heads; h++)
        {
            for (int i = 0; i < q.Length; i++)
            {
                var scores = k.Select(key => Enumerable.Range(h * hd, hd).Sum(d => q[i][d] * key[d]) / Math.Sqrt(hd)).ToArray();
                double max = scores.Max();
                var weights = scores.Select(s => Math.Exp(s - max)).ToArray();
                double total = weights.Sum();
                for (int j = 0; j < k.Length; j++)
                    for (int d = h * hd; d < (h + 1) * hd; d++) output[i][d] += weights[j] / total * v[j][d];
            }
        }
        return output;
    }

    /// <summary>The error function to double precision: its Maclaurin series near 0, Laplace's continued fraction beyond.</summary>
    private static double Erf(double x)
    {
        double a = Math.Abs(x);
        double value;
        if (a <= 2.5)
        {
            double sum = 0, term = a;
            for (int n = 0; n < 80; n++)
            {
                sum += term / (2 * n + 1);
                term *= -a * a / (n + 1);
            }
            value = 2 / Math.Sqrt(Math.PI) * sum;
        }
        else
        {
            double fraction = a;
            for (int k = 120; k >= 1; k--) fraction = a + k / 2.0 / fraction;
            value = 1 - Math.Exp(-a * a) / (Math.Sqrt(Math.PI) * fraction);
        }
        return x < 0 ? -value : value;
    }

    private static double Gelu(double x) => 0.5 * x * (1 + Erf(x / Math.Sqrt(2)));

    private static double QuickGelu(double x) => x / (1 + Math.Exp(-1.702 * x));

    /// <summary><c>BertAttention</c>: <c>LayerNorm(x + W_o attention(W_q x, W_k c, W_v c))</c>.</summary>
    private static double[][] BertAttention(METER<double>.Attention a, double[][] x, double[][] c, int width, int heads)
    {
        var attended = Attend(new Linear(a.Query, width, width).Apply(x), new Linear(a.Key, width, width).Apply(c),
            new Linear(a.Value, width, width).Apply(c), heads);
        return Norm(a.Norm, Add(x, new Linear(a.Output, width, width).Apply(attended)), 1e-12);
    }

    /// <summary><c>BertIntermediate</c> and <c>BertOutput</c>.</summary>
    private static double[][] BertFeedForward(METER<double>.FeedForward f, double[][] x, int width)
    {
        var hidden = Map(new Linear(f.Intermediate, width, 4 * width).Apply(x), Gelu);
        return Norm(f.Norm, Add(x, new Linear(f.Output, 4 * width, width).Apply(hidden)), 1e-12);
    }

    private static double[][] Rows(double[] values, int rows, int width)
        => Enumerable.Range(0, rows).Select(r => values.Skip(r * width).Take(width).ToArray()).ToArray();

    private static double[] Reference(METER<double>.Network parts, METEROptions o, double[] image, int[] ids)
    {
        int vw = o.VisionDim, tw = o.TextDim, fw = o.FusionDim, heads = o.NumHeads, grid = 32 / Patch;

        // CLIP VisualTransformer: conv1 (no bias), class token, positions, ln_pre, blocks, ln_post on every token.
        var conv = P(parts.Vision.PatchEmbedding);
        Assert.Equal(vw * 3 * Patch * Patch, conv.Length);
        var tokens = new List<double[]> { P(parts.Vision.ClassEmbedding) };
        for (int gy = 0; gy < grid; gy++)
            for (int gx = 0; gx < grid; gx++)
            {
                var token = new double[vw];
                for (int oc = 0; oc < vw; oc++)
                    for (int c = 0; c < 3; c++)
                        for (int ky = 0; ky < Patch; ky++)
                            for (int kx = 0; kx < Patch; kx++)
                                token[oc] += conv[((oc * 3 + c) * Patch + ky) * Patch + kx]
                                    * image[(c * 32 + gy * Patch + ky) * 32 + gx * Patch + kx];
                tokens.Add(token);
            }
        var y = Add(tokens.ToArray(), Rows(P(parts.Vision.PositionalEmbedding), tokens.Count, vw));
        y = Norm(parts.Vision.PreNorm, y, 1e-5);
        foreach (var block in parts.Vision.Blocks)
        {
            var h = Norm(block.Norm1, y, 1e-5);
            var attended = Attend(new Linear(block.Query, vw, vw).Apply(h), new Linear(block.Key, vw, vw).Apply(h),
                new Linear(block.Value, vw, vw).Apply(h), heads);
            y = Add(y, new Linear(block.Output, vw, vw).Apply(attended));
            var mlp = new Linear(block.Projection, 4 * vw, vw).Apply(
                Map(new Linear(block.Fc, vw, 4 * vw).Apply(Norm(block.Norm2, y, 1e-5)), QuickGelu));
            y = Add(y, mlp);
        }
        y = new Linear(parts.ImageTransform, vw, fw).Apply(Norm(parts.Vision.PostNorm, y, 1e-5));

        // The text encoder: word and position embeddings, LayerNorm, post-norm BERT layers.
        var words = Rows(P(parts.WordEmbeddings), o.VocabSize, tw);
        var positions = Rows(P(parts.TextPositions), o.MaxSequenceLength, tw);
        var x = Norm(parts.TextEmbeddingNorm, ids.Select((id, i) => words[id].Select((v, d) => v + positions[i][d]).ToArray()).ToArray(), 1e-12);
        foreach (var block in parts.TextBlocks) x = BertFeedForward(block.FeedForward, BertAttention(block.SelfAttention, x, x, tw, heads), tw);
        x = new Linear(parts.TextTransform, tw, fw).Apply(x);

        // infer(): token types 0 (text) and 1 (image), then the fusion layers.
        var types = Rows(P(parts.TokenTypes), 2, fw);
        x = x.Select(row => row.Select((v, d) => v + types[0][d]).ToArray()).ToArray();
        y = y.Select(row => row.Select((v, d) => v + types[1][d]).ToArray()).ToArray();
        if (o.FusionType == FusionType.CoAttention)
        {
            for (int i = 0; i < parts.TextFusion.Count; i++)
            {
                double[][] Cross(METER<double>.CrossBlock block, double[][] hidden, double[][] other)
                    => BertFeedForward(block.FeedForward,
                        BertAttention(block.CrossAttention, BertAttention(block.SelfAttention, hidden, hidden, fw, heads), other, fw, heads), fw);
                var x1 = Cross(parts.TextFusion[i], x, y);
                var y1 = Cross(parts.ImageFusion[i], y, x);
                x = x1;
                y = y1;
            }
        }
        else
        {
            var joint = x.Concat(y).ToArray();
            foreach (var block in parts.MergedFusion) joint = BertFeedForward(block.FeedForward, BertAttention(block.SelfAttention, joint, joint, fw, heads), fw);
            x = joint.Take(x.Length).ToArray();
            y = joint.Skip(x.Length).ToArray();
        }

        // heads.Pooler on the first token of each stream; cls_feats = cat([text, image]).
        double[] Pool(LayerBase<double> pooler, double[][] stream) => new Linear(pooler, fw, fw).Apply(new[] { stream[0] })[0].Select(Math.Tanh).ToArray();
        return Pool(parts.TextPooler, x).Concat(Pool(parts.ImagePooler, y)).ToArray();
    }
}
