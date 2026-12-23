using AiDotNet.ModelLoading;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.VisionLanguage.Grounding;

internal sealed partial class GroundingDinoNetwork<T>
{
    /// <summary>
    /// Loads a Hugging Face <c>GroundingDinoForObjectDetection</c> state dict (as converted from the official checkpoints),
    /// given a reader of a named tensor of a given shape.
    /// </summary>
    public void LoadTorchWeights(Func<string, int[], double[]> read) => LoadTorchWeights(TorchTensorSource.From(read));

    /// <summary>Loads a Hugging Face <c>GroundingDinoForObjectDetection</c> state dict straight from
    /// <paramref name="source"/> into the layers.</summary>
    internal void LoadTorchWeights(TorchTensorSource source)
    {
        var c = Configuration;
        int d = c.Dim, half = c.EncoderFfn / 2;
        void Linear(DenseLayer<T> layer, string name, int inputs, int outputs)
            => TorchParameters.Linear(_engine, layer, inputs, outputs, source, $"{name}.weight", $"{name}.bias");
        void Norm(LayerNormalizationLayer<T> norm, string name, int dim)
            => TorchParameters.LayerNorm(_engine, norm, source, $"{name}.weight", $"{name}.bias");
        void Attention(Attention a, string name)
        {
            Linear(a.Query, $"{name}.query", d, d);
            Linear(a.Key, $"{name}.key", d, d);
            Linear(a.Value, $"{name}.value", d, d);
            Linear(a.Output, $"{name}.out_proj", d, d);
        }
        void Deform(Deformable a, string name)
        {
            Linear(a.Offsets, $"{name}.sampling_offsets", d, a.Heads * c.Levels * a.Points * 2);
            Linear(a.Weights, $"{name}.attention_weights", d, a.Heads * c.Levels * a.Points);
            Linear(a.Value, $"{name}.value_proj", d, d);
            Linear(a.Output, $"{name}.output_proj", d, d);
        }
        void Mlp(DenseLayer<T>[] layers, string name, int inputs)
        {
            for (int i = 0; i < layers.Length; i++)
                Linear(layers[i], $"{name}.layers.{i}", i == 0 ? inputs : d, i == layers.Length - 1 && layers.Length == 3 ? 4 : d);
        }

        Backbone.LoadTorchWeights(source, "model.backbone.conv_encoder.model.");
        if (c.Text is not null)
        {
            Text.LoadTorchWeights(source, "model.text_backbone.");
            Linear(TextProjection, "model.text_projection", c.Text.Hidden, d);
        }
        var outChannels = LevelChannels;
        for (int level = 0; level < c.Levels; level++)
        {
            int k = InputKernel[level];
            int inputs = level < outChannels.Length ? outChannels[level] : level == outChannels.Length ? outChannels[^1] : d;
            TorchParameters.Linear(_engine, InputProjections[level], inputs * k * k, d, source, $"model.input_proj_vision.{level}.0.weight",
                $"model.input_proj_vision.{level}.0.bias", new[] { d, inputs, k, k });
            InputNorms[level].LoadAffine(source, $"model.input_proj_vision.{level}.1.weight", $"model.input_proj_vision.{level}.1.bias");
        }
        if (LevelEmbedding is not null)
            TorchParameters.Linear(LevelEmbedding, 1, c.Levels * d, source, "model.level_embed", new[] { c.Levels, d });
        // The part of Grounding DINO 1.5 Edge without a public counterpart has names of its own.
        ScaleFusion?.LoadTorchWeights(source, "model.scale_fusion.");
        TorchParameters.Linear(QueryEmbedding, 1, c.Queries * d, source, "model.query_position_embeddings.weight", new[] { c.Queries, d });
        for (int i = 0; i < EncoderLayers.Count; i++)
        {
            var e = EncoderLayers[i];
            string n = $"model.encoder.layers.{i}";
            var f = e.Fusion;
            Norm(f.VisionNorm, $"{n}.fusion_layer.layer_norm_vision", d);
            Norm(f.TextNorm, $"{n}.fusion_layer.layer_norm_text", d);
            Linear(f.VisionProj, $"{n}.fusion_layer.attn.vision_proj", d, half);
            Linear(f.TextProj, $"{n}.fusion_layer.attn.text_proj", d, half);
            Linear(f.VisionValue, $"{n}.fusion_layer.attn.values_vision_proj", d, half);
            Linear(f.TextValue, $"{n}.fusion_layer.attn.values_text_proj", d, half);
            Linear(f.VisionOut, $"{n}.fusion_layer.attn.out_vision_proj", half, d);
            Linear(f.TextOut, $"{n}.fusion_layer.attn.out_text_proj", half, d);
            TorchParameters.Linear(f.VisionGamma, 1, d, source, $"{n}.fusion_layer.vision_param", new[] { d });
            TorchParameters.Linear(f.TextGamma, 1, d, source, $"{n}.fusion_layer.text_param", new[] { d });
            Attention(e.TextAttention, $"{n}.text_enhancer_layer.self_attn");
            Linear(e.TextFc1, $"{n}.text_enhancer_layer.fc1", d, half);
            Linear(e.TextFc2, $"{n}.text_enhancer_layer.fc2", half, d);
            Norm(e.TextNormBefore, $"{n}.text_enhancer_layer.layer_norm_before", d);
            Norm(e.TextNormAfter, $"{n}.text_enhancer_layer.layer_norm_after", d);
            if (e.ImageAttention is not null) Deform(e.ImageAttention, $"{n}.deformable_layer.self_attn");
            if (e.ImageSelfAttention is not null) Attention(e.ImageSelfAttention, $"{n}.image_layer.self_attn");
            Norm(e.ImageNorm, $"{n}.deformable_layer.self_attn_layer_norm", d);
            Linear(e.ImageFc1, $"{n}.deformable_layer.fc1", d, c.EncoderFfn);
            Linear(e.ImageFc2, $"{n}.deformable_layer.fc2", c.EncoderFfn, d);
            Norm(e.ImageFinalNorm, $"{n}.deformable_layer.final_layer_norm", d);
        }
        Linear(EncoderOutput, "model.enc_output", d, d);
        Norm(EncoderOutputNorm, "model.enc_output_norm", d);
        Mlp(EncoderBoxHead, "model.encoder_output_bbox_embed", d);
        for (int i = 0; i < DecoderLayers.Count; i++)
        {
            var layer = DecoderLayers[i];
            string n = $"model.decoder.layers.{i}";
            Attention(layer.SelfAttention, $"{n}.self_attn");
            Norm(layer.SelfNorm, $"{n}.self_attn_layer_norm", d);
            Attention(layer.TextAttention, $"{n}.encoder_attn_text");
            Norm(layer.TextNorm, $"{n}.encoder_attn_text_layer_norm", d);
            Deform(layer.ImageAttention, $"{n}.encoder_attn");
            Norm(layer.ImageNorm, $"{n}.encoder_attn_layer_norm", d);
            Linear(layer.Fc1, $"{n}.fc1", d, c.DecoderFfn);
            Linear(layer.Fc2, $"{n}.fc2", c.DecoderFfn, d);
            Norm(layer.FinalNorm, $"{n}.final_layer_norm", d);
        }
        Norm(DecoderNorm, "model.decoder.layer_norm", d);
        Mlp(ReferenceHead, "model.decoder.reference_points_head", 2 * d);
        Mlp(BoxHead, "bbox_embed.0", d);
    }

    /// <summary>
    /// The reference initialization (Hugging Face <c>GroundingDinoPreTrainedModel._init_weights</c> and the Swin/BERT
    /// ones): linear layers N(0, 0.02²) with zero bias; LayerNorm and GroupNorm unit; deformable offsets zero with the
    /// per-head ray bias, attention weights zero, value/output projections Xavier-uniform; the fusion projections
    /// Xavier-uniform and its gates 1e-4; every box head's last layer zero; the level embedding N(0, 1); embeddings
    /// N(0, 0.02²); the input projections' convolutions Xavier-uniform with zero bias (the official DINO init). An
    /// EfficientViT backbone and the cross-scale fusion start as their official code leaves them: PyTorch's default
    /// convolutions, U(±1/√fan-in), and unit batch norms.
    /// </summary>
    public void InitializeLikeReference(Random random)
    {
        var c = Configuration;
        double Normal() => Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());
        double[] Xavier(int[] shape)
        {
            int count = shape.Aggregate(1, (a, s) => a * s), receptive = shape.Skip(2).Aggregate(1, (a, s) => a * s);
            double bound = Math.Sqrt(6.0 / ((double)shape[1] * receptive + (double)shape[0] * receptive));
            return Enumerable.Range(0, count).Select(_ => (2 * random.NextDouble() - 1) * bound).ToArray();
        }
        double convolutionBound = 0;
        LoadTorchWeights((name, shape) =>
        {
            int count = shape.Aggregate(1, (a, s) => a * s);
            var values = new double[count];
            bool weight = name.EndsWith(".weight", StringComparison.Ordinal);
            if (name.StartsWith("model.scale_fusion.", StringComparison.Ordinal)
                || (c.EfficientVit is not null && name.StartsWith("model.backbone.", StringComparison.Ordinal)))
            {
                if (name.Contains(".norm."))
                    return weight || name.EndsWith("running_var", StringComparison.Ordinal) ? Enumerable.Repeat(1.0, count).ToArray() : values;
                // A convolution's bias is read right after its weight, whose fan-in it shares.
                if (weight) convolutionBound = 1.0 / Math.Sqrt(shape[1] * shape[2] * shape[3]);
                for (int i = 0; i < count; i++) values[i] = (2 * random.NextDouble() - 1) * convolutionBound;
                return values;
            }
            if (name.Contains("norm") || name.Contains("LayerNorm") || Regex(name, "input_proj_vision.", ".1."))
            {
                if (weight) for (int i = 0; i < count; i++) values[i] = 1.0;
                return values;
            }
            if (name.EndsWith("vision_param", StringComparison.Ordinal) || name.EndsWith("text_param", StringComparison.Ordinal))
                return Enumerable.Repeat(1e-4, count).ToArray();
            if (name == "model.level_embed") return Enumerable.Range(0, count).Select(_ => Normal()).ToArray();
            if (name.Contains("sampling_offsets"))
                return weight ? values : Rays(shape[0]);
            if (name.Contains(".attention_weights")) return values;
            if (name.Contains("value_proj") || name.Contains("output_proj") || name.Contains("fusion_layer.attn.") || Regex(name, "input_proj_vision.", ".0."))
                return weight ? Xavier(shape) : values;
            bool lastBoxLayer = (name.Contains("bbox_embed") && name.Contains(".layers.2."));
            if (lastBoxLayer) return values;
            if (weight || name.Contains("embeddings") || name.Contains("relative_position_bias_table"))
                for (int i = 0; i < count; i++) values[i] = 0.02 * Normal();
            return values;
        });

        double[] Rays(int length) => length == c.EncoderHeads * c.Levels * c.EncoderPoints * 2
            ? RayBias(c.EncoderHeads, c.Levels, c.EncoderPoints)
            : RayBias(c.DecoderHeads, c.Levels, c.DecoderPoints);

        static bool Regex(string name, string prefix, string part) => name.Contains(prefix) && name.Substring(name.IndexOf(prefix, StringComparison.Ordinal) + prefix.Length).Contains(part);
    }

    /// <summary>The start of a deformable attention's sampling-offset bias [heads, levels, points, 2]: head m on the ray at angle
    /// 2πm/heads, normalized to the unit square's edge, point p at (p + 1) times that.</summary>
    internal static double[] RayBias(int heads, int levels, int points)
    {
        var bias = new double[heads * levels * points * 2];
        for (int m = 0; m < heads; m++)
        {
            double theta = m * (2.0 * Math.PI / heads), cx = Math.Cos(theta), cy = Math.Sin(theta);
            double scale = Math.Max(Math.Abs(cx), Math.Abs(cy));
            for (int l = 0; l < levels; l++)
                for (int p = 0; p < points; p++)
                {
                    int at = ((m * levels + l) * points + p) * 2;
                    bias[at] = cx / scale * (p + 1);
                    bias[at + 1] = cy / scale * (p + 1);
                }
        }
        return bias;
    }
}
