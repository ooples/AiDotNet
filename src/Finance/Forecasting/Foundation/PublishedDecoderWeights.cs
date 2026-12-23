using AiDotNet.ModelLoading;

namespace AiDotNet.Finance.Forecasting.Foundation;

/// <summary>
/// The tensor names of the released checkpoints of the rotary decoders, in the order of the layers' <c>ReferenceParameters</c>.
/// </summary>
/// <remarks>PyTorch stores a projection as [outputs, inputs] and these layers as [inputs, outputs], so those are transposed.</remarks>
internal static class PublishedDecoderWeights
{
    /// <summary>Refuses a source of released weights: these models cannot read one through their options yet.</summary>
    public static void RefuseSource(ModelLoading.Pretrained.PretrainedSource? source, string model)
    {
        if (source is not null)
            throw new NotSupportedException(
                $"{model} cannot load released weights through Pretrained yet. Leave Pretrained null to start from random weights.");
    }

    /// <summary>Position tables that the checkpoints carry and these models compute.</summary>
    public static bool IsBuffer(string name)
        => name.EndsWith("inv_freq", StringComparison.Ordinal) || name.StartsWith("tokenizer.bsq.", StringComparison.Ordinal);

    public static IEnumerable<(string Name, bool Transposed)> Sundial(int layers, int flowBlocks)
    {
        foreach (var part in new[] { "hidden_layer", "output_layer", "residual_layer" })
            foreach (var entry in Linear("model.embed_layer." + part)) yield return entry;
        foreach (var entry in PatchDecoder(layers)) yield return entry;
        const string net = "flow_loss.net.";
        foreach (var part in new[] { "time_embed.mlp.0", "time_embed.mlp.2", "cond_embed", "input_proj" })
            foreach (var entry in Linear(net + part)) yield return entry;
        for (int i = 0; i < flowBlocks; i++)
            foreach (var part in new[] { "mlp.0", "mlp.2", "adaLN_modulation.1" })
                foreach (var entry in Linear($"{net}res_blocks.{i}.{part}")) yield return entry;
        foreach (var part in new[] { "linear", "adaLN_modulation.1" })
            foreach (var entry in Linear(net + "final_layer." + part)) yield return entry;
        for (int i = 0; i < flowBlocks; i++)
        {
            yield return ($"{net}res_blocks.{i}.in_ln.weight", false);
            yield return ($"{net}res_blocks.{i}.in_ln.bias", false);
        }
    }

    public static IEnumerable<(string Name, bool Transposed)> Timer(int layers, int heads)
        => new[] { ("model.embed_layer.emb.weight", true) }.Concat(PatchDecoder(layers))
            .Concat(Enumerable.Range(0, heads).Select(i => ($"lm_heads.{i}.weight", true)));

    // The blocks and the final norm, which Sundial's checkpoint and Timer's name alike.
    private static IEnumerable<(string Name, bool Transposed)> PatchDecoder(int layers)
    {
        for (int i = 0; i < layers; i++)
        {
            string layer = $"model.layers.{i}.";
            foreach (var part in new[] { "q_proj", "k_proj", "v_proj" })
                foreach (var entry in Linear(layer + "self_attn." + part)) yield return entry;
            yield return (layer + "self_attn.o_proj.weight", true);
            foreach (var part in new[] { "gate_proj", "up_proj", "down_proj" }) yield return (layer + $"ffn_layer.{part}.weight", true);
            foreach (var part in new[] { "norm1", "norm2" })
            {
                yield return (layer + part + ".weight", false);
                yield return (layer + part + ".bias", false);
            }
        }

        yield return ("model.norm.weight", false);
        yield return ("model.norm.bias", false);
    }

    public static IEnumerable<(string Name, bool Transposed)> KronosTokenizer(int encoderBlocks, int decoderBlocks)
        => new[] { "embed", "quant_embed", "post_quant_embed_pre", "post_quant_embed", "head" }.SelectMany(Linear)
            .Concat(Enumerable.Range(0, encoderBlocks).SelectMany(i => KronosBlock($"encoder.{i}.")))
            .Concat(Enumerable.Range(0, decoderBlocks).SelectMany(i => KronosBlock($"decoder.{i}.")));

    public static IEnumerable<(string Name, bool Transposed)> KronosForecaster(int blocks, bool timeFeatures)
    {
        // Tables and heads keep one row per code in both layouts.
        yield return ("embedding.emb_s1.weight", false);
        yield return ("embedding.emb_s2.weight", false);
        foreach (var entry in Linear("embedding.fusion_proj")) yield return entry;
        if (timeFeatures)
            foreach (var part in new[] { "minute", "hour", "weekday", "day", "month" }) yield return ($"time_emb.{part}_embed.weight", false);
        for (int i = 0; i < blocks; i++)
            foreach (var entry in KronosBlock($"transformer.{i}.")) yield return entry;
        yield return ("norm.weight", false);
        yield return ("head.proj_s1.weight", false);
        yield return ("head.proj_s1.bias", false);
        foreach (var part in new[] { "q_proj", "k_proj", "v_proj", "out_proj" })
            foreach (var entry in Linear("dep_layer.cross_attn." + part)) yield return entry;
        yield return ("dep_layer.norm.weight", false);
        yield return ("head.proj_s2.weight", false);
        yield return ("head.proj_s2.bias", false);
    }

    /// <summary>Copies the named tensors into the parameters, which must match them in number and shape.</summary>
    public static void Load<T>(
        TorchTensorSource source, IEnumerable<(string Name, bool Transposed)> names, IEnumerable<Tensor<T>> parameters)
    {
        var entries = names.ToArray();
        var targets = parameters.ToArray();
        if (entries.Length != targets.Length)
            throw new InvalidOperationException(
                $"The released checkpoint names {entries.Length} tensors and this model has {targets.Length}; layers given by the caller cannot be loaded.");
        for (int i = 0; i < entries.Length; i++)
        {
            var (name, transposed) = entries[i];
            var target = targets[i];
            if (transposed)
            {
                source.CopyTransposedTo(name, target.Shape[1], target.Shape[0], target);
            }
            else
            {
                // A head's bias is [codes, 1] here and [codes] in the checkpoint.
                bool column = target.Rank == 2 && target.Shape[1] == 1;
                source.CopyTo(name, column ? new[] { target.Length } : target.Shape.ToArray(), target);
            }

            AiDotNetEngine.Current.InvalidatePersistentTensor(target);
        }
    }

    private static IEnumerable<(string Name, bool Transposed)> Linear(string prefix)
        => new[] { (prefix + ".weight", true), (prefix + ".bias", false) };

    // w1 is the gated side, w3 the other one, w2 the projection back.
    private static IEnumerable<(string Name, bool Transposed)> KronosBlock(string prefix)
        => new[] { "q_proj", "k_proj", "v_proj", "out_proj" }.SelectMany(part => Linear(prefix + "self_attn." + part))
            .Concat(new[] { "w1", "w3", "w2" }.Select(part => (prefix + $"ffn.{part}.weight", true)))
            .Concat(new[] { "norm1", "norm2" }.Select(part => (prefix + part + ".weight", false)));
}
