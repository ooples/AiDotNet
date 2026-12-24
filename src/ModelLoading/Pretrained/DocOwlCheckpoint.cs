using AiDotNet.Agentic.Models.Local;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.VisionLanguage.Document;
using Newtonsoft.Json.Linq;

namespace AiDotNet.ModelLoading.Pretrained;

/// <summary>
/// Reader for the LLaMA variants of MplugOwlForConditionalGeneration. See
/// MAGAer13/mplug-owl-llama-7b 057b5231 and Mizukiluke/ureader-v1 98c86812.
/// Both declare mplug-owl. Only the UReader weights contain learned crop positions.
/// </summary>
internal static class DocOwlCheckpoint<T>
{
    private static bool Matches(string? name) =>
        string.Equals(name, "mplug-owl", StringComparison.OrdinalIgnoreCase)
        || string.Equals(name, "MplugOwlForConditionalGeneration", StringComparison.OrdinalIgnoreCase);

    internal static (NeuralNetworkBase<T> Model, HuggingFaceConfig Config)? TryLoad(string json,
        string? architectureOverride, Func<ShardedSafetensorsSource> open)
    {
        // Leave unrelated decoders and explicit overrides on their original loader.
        bool requireCrops = string.Equals(architectureOverride, "UReader", StringComparison.OrdinalIgnoreCase);
        if (architectureOverride is null
            ? json.IndexOf("mplug-owl", StringComparison.OrdinalIgnoreCase) < 0 &&
              json.IndexOf("MplugOwlForConditionalGeneration", StringComparison.OrdinalIgnoreCase) < 0
            : !requireCrops && !Matches(architectureOverride)) return null;
        JObject root;
        try { root = JObject.Parse(json); }
        catch (Newtonsoft.Json.JsonException ex) { throw new InvalidDataException("Invalid checkpoint config.json.", ex); }
        string? type = (string?)root["model_type"];
        var names = (root["architectures"] as JArray)?.Values<string>().ToArray() ?? Array.Empty<string>();
        if (architectureOverride is null && !Matches(type) && !names.Any(Matches)) return null;
        if ((!string.IsNullOrEmpty(type) && !Matches(type)) || names.Any(n => !Matches(n)))
            throw new NotSupportedException("The checkpoint must declare an mplug-owl architecture.");

        JObject Block(string name) => root[name] as JObject
            ?? throw new InvalidDataException($"The mplug-owl config is missing {name}.");
        var vision = Block("vision_config");
        var bridge = Block("visual_abstractor_config");
        var text = Block("text_config");
        var decoder = HuggingFaceConfig.Parse(text.ToString());
        static int Read(JObject o, string key)
        {
            if (o[key] is not JValue { Type: JTokenType.Integer } number || (long)number is <= 0 or > int.MaxValue)
                throw new InvalidDataException($"Expected a positive integer for {o.Path}.{key}.");
            return (int)number;
        }

        static void Check(JObject o, string key, double expected)
        {
            if (o[key] is not null && (double?)o[key] != expected)
                throw new NotSupportedException($"mPLUG-DocOwl requires {o.Path}.{key} = {expected}.");
        }

        var options = new MPLUGDocOwlOptions
        {
            ImageSize = Read(vision, "image_size"),
            VisionDim = Read(vision, "hidden_size"),
            NumVisionLayers = Read(vision, "num_hidden_layers"),
            AbstractorDim = Read(bridge, "hidden_size"),
            AbstractorIntermediate = Read(bridge, "intermediate_size"),
            NumAbstractorLayers = Read(bridge, "num_hidden_layers"),
            DecoderDim = decoder.HiddenSize,
            NumDecoderLayers = decoder.NumHiddenLayers,
            NumHeads = decoder.NumAttentionHeads,
            VocabSize = decoder.VocabSize,
            MaxSequenceLength = decoder.MaxPositionEmbeddings,
            DropoutRate = (double?)text["attention_dropout"] ?? 0,
        };
        options.ValidateNative();
        if (decoder.ModelType != "llama" || decoder.NumKeyValueHeads != options.NumHeads ||
            decoder.HeadDim != options.DecoderDim / options.NumHeads || decoder.HiddenActivation != "silu" ||
            decoder.IntermediateSize != options.DecoderIntermediate || decoder.RmsNormEps != 1e-6 ||
            decoder.RopeTheta != 10000 || decoder.RopeScaling is not null || decoder.TieWordEmbeddings ||
            decoder.BosTokenId is not (null or 1) || decoder.EosTokenIds.Any(id => id != 2) ||
            (bool?)text["attention_bias"] == true || (bool?)text["mlp_bias"] == true)
            throw new NotSupportedException("The checkpoint must use mPLUG-Owl's untied LLaMA decoder with BOS 1 and EOS 2.");
        if (options.AbstractorDim != options.VisionDim || (string?)vision["hidden_act"] is not (null or "quick_gelu"))
            throw new NotSupportedException("The mPLUG-Owl vision tower uses QuickGELU and the same width as its abstractor.");
        Check(root, "num_query_tokens", DocOwlNetwork<T>.QueryCount);
        Check(vision, "patch_size", DocOwlNetwork<T>.PatchSize);
        Check(vision, "num_channels", 3);
        Check(vision, "layer_norm_eps", 1e-6);
        Check(vision, "intermediate_size", 4L * options.VisionDim);
        Check(vision, "num_attention_heads", options.VisualHeads);
        Check(bridge, "num_attention_heads", options.VisualHeads);
        Check(bridge, "encoder_hidden_size", options.VisionDim);
        Check(bridge, "layer_norm_eps", 1e-6);

        using var weights = open();
        var source = new Weights(weights, options.VisualHeads);
        bool rows = source.Contains(UReaderGrid.RowWeight);
        bool columns = source.Contains(UReaderGrid.ColumnWeight);
        if (rows != columns || (requireCrops && !rows))
            throw new InvalidDataException($"UReader requires both '{UReaderGrid.RowWeight}' and '{UReaderGrid.ColumnWeight}'.");
        if (rows) source.ValidateRotaryFrequencies(decoder);
        var architecture = new NeuralNetworkArchitecture<T>(inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.TextGeneration, inputHeight: options.ImageSize,
            inputWidth: options.ImageSize, inputDepth: 3, outputSize: options.VocabSize);
        MPLUGDocOwl<T> model = rows
            ? new UReader<T>(architecture, new UReaderOptions(options), source)
            : new MPLUGDocOwl<T>(architecture, options, optimizer: null, weights: source);
        try
        {
            source.RequireAllUsed();
            return (model, decoder);
        }
        catch
        {
            model.Dispose();
            throw;
        }
    }

    // The vision encoder stores CLIP's layers under different names and combines all
    // three projections *within* each head. No names change on the abstractor or LLaMA.
    private sealed class Weights : TorchTensorSource
    {
        private readonly ShardedSafetensorsSource _source;
        private readonly HashSet<string> _remaining;
        private readonly int _heads;

        internal Weights(ShardedSafetensorsSource source, int heads)
        {
            _source = source;
            _heads = heads;
            _remaining = new HashSet<string>(source.TensorNames, StringComparer.Ordinal);
        }

        private static (string Key, int Part) Map(string name)
        {
            if (!name.StartsWith("vision_model.", StringComparison.Ordinal)) return (name, -1);
            for (int i = 0; i < 3; i++)
            {
                string projection = ".self_attn." + "qkv"[i] + "_proj.";
                if (name.Contains(projection))
                    return (name.Replace(projection, ".self_attn.query_key_value."), i);
            }
            return (name.Replace(".embeddings.patch_embedding.", ".embeddings.patch_embed.")
                .Replace(".embeddings.class_embedding", ".embeddings.cls_token")
                .Replace(".embeddings.position_embedding.weight", ".embeddings.position_embedding")
                .Replace(".pre_layrnorm.", ".embeddings.pre_layernorm.")
                .Replace(".layer_norm1.", ".input_layernorm.")
                .Replace(".layer_norm2.", ".post_attention_layernorm.")
                .Replace(".self_attn.out_proj.", ".self_attn.dense."), -1);
        }

        public override bool Contains(string name) => _source.FileOf(Map(name).Key) is not null;
        protected override string Description => "the mPLUG-DocOwl checkpoint";

        protected override long Decode(string name, int[] shape, SafetensorsFile.DecodedChunk sink)
        {
            var (key, part) = Map(name);
            var file = _source.FileOf(key) ?? throw new InvalidDataException($"Missing '{key}' in {Description}.");
            var expected = shape.Select(axis => (long)axis).ToArray();
            if (part >= 0) expected[0] *= 3;
            if (key == "vision_model.embeddings.cls_token") expected = new[] { 1L, 1L, expected[0] };
            if (key == "vision_model.embeddings.position_embedding") expected = new[] { 1L, expected[0], expected[1] };
            if (file.Get(key) is not { } tensor || !tensor.Shape.SequenceEqual(expected))
                throw new InvalidDataException($"Expected '{key}' with shape [{string.Join(", ", expected)}] in {Description}.");
            _remaining.Remove(key);
            if (part < 0)
            {
                file.Decode(key, sink);
                return tensor.ElementCount;
            }
            int perHead = checked((int)(tensor.ElementCount / (3 * _heads)));
            for (int head = 0; head < _heads; head++)
                sink(head * perHead, file.ReadAsDouble(key, (3L * head + part) * perHead, perHead));
            return (long)perHead * _heads;
        }

        // UReader's archive stores LLaMA's derived RoPE buffers. Modern conversions may omit
        // them. Check any supplied vectors before relying on the decoder's generated table.
        internal void ValidateRotaryFrequencies(HuggingFaceConfig decoder)
        {
            int width = decoder.HeadDim / 2;
            for (int layer = 0; layer < decoder.NumHiddenLayers; layer++)
            {
                string key = $"language_model.model.layers.{layer}.self_attn.rotary_emb.inv_freq";
                if (_source.FileOf(key) is not { } file) continue;
                if (file.Get(key) is not { } tensor || !tensor.Shape.SequenceEqual(new[] { (long)width }))
                    throw new InvalidDataException($"Expected '{key}' with shape [{width}].");
                var values = file.ReadAsDouble(key, 0, width);
                // Buffers originate in float32 and may have been rounded to the model's dtype.
                double relative = tensor.DataType switch { "BF16" => 0.004, "F16" => 0.0005, _ => 2e-7 };
                for (int i = 0; i < width; i++)
                {
                    double expected = Math.Pow(decoder.RopeTheta, -(double)i / width);
                    if (!(Math.Abs(values[i] - expected) <= relative * expected))
                        throw new InvalidDataException($"Unexpected rotary frequency in '{key}' at index {i}.");
                }
                _remaining.Remove(key);
            }
        }

        internal void RequireAllUsed()
        {
            if (_remaining.Count > 0)
                throw new InvalidDataException($"Unrecognized mPLUG-DocOwl weight '{_remaining.First()}'. Check the model variant.");
        }
    }
}
