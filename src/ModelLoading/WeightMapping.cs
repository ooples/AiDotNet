using System.Text.RegularExpressions;

namespace AiDotNet.ModelLoading;

/// <summary>
/// Maps weight names between different model formats.
/// </summary>
/// <remarks>
/// <para>
/// Different ML frameworks and model releases use different naming conventions.
/// This class provides mappings to translate between them.
/// </para>
/// <para>
/// <b>For Beginners:</b> Model weights have names like paths in a file system.
///
/// For example, in Stable Diffusion:
/// - HuggingFace: "model.diffusion_model.input_blocks.0.0.weight"
/// - Our model: "unet.inputConv.weight"
///
/// This class translates between these naming conventions so we can
/// load weights from any source into our models.
/// </para>
/// </remarks>
public class WeightMapping
{
    /// <summary>
    /// Direct name-to-name mappings.
    /// </summary>
    private readonly Dictionary<string, string> _mappings;

    /// <summary>
    /// Pattern-based mappings (regex -> replacement).
    /// </summary>
    private readonly List<(Regex Pattern, string Replacement)> _patternMappings;

    /// <summary>
    /// Initializes a new instance with custom mappings.
    /// </summary>
    /// <param name="mappings">Direct name mappings.</param>
    public WeightMapping(Dictionary<string, string>? mappings = null)
    {
        _mappings = mappings ?? new Dictionary<string, string>();
        _patternMappings = new List<(Regex, string)>();
    }

    /// <summary>
    /// Adds a direct name mapping.
    /// </summary>
    /// <param name="sourceName">Source weight name.</param>
    /// <param name="targetName">Target weight name.</param>
    public void AddMapping(string sourceName, string targetName)
    {
        _mappings[sourceName] = targetName;
    }

    /// <summary>
    /// Adds a pattern-based mapping.
    /// </summary>
    /// <param name="pattern">Regex pattern to match.</param>
    /// <param name="replacement">Replacement pattern.</param>
    public void AddPatternMapping(string pattern, string replacement)
    {
        _patternMappings.Add((new Regex(pattern, RegexOptions.Compiled, TimeSpan.FromSeconds(1)), replacement));
    }

    /// <summary>
    /// Maps a source weight name to the target name.
    /// </summary>
    /// <param name="sourceName">The source weight name.</param>
    /// <returns>The mapped target name, or null if no mapping exists.</returns>
    public string? Map(string sourceName)
    {
        // Try direct mapping first
        if (_mappings.TryGetValue(sourceName, out var mapped))
        {
            return mapped;
        }

        // Try pattern mappings
        foreach (var (pattern, replacement) in _patternMappings)
        {
            if (pattern.IsMatch(sourceName))
            {
                return pattern.Replace(sourceName, replacement);
            }
        }

        return null;
    }

    /// <summary>
    /// Creates weight mapping for Stable Diffusion v1.x VAE.
    /// </summary>
    /// <returns>Weight mapping configured for SD v1.x VAE.</returns>
    /// <remarks>
    /// <para>
    /// Maps the original latent-diffusion (CompVis) autoencoder names - the <c>first_stage_model.*</c> part of an SD
    /// v1 <c>.ckpt</c>, with or without that prefix, e.g. <c>encoder.down.0.block.0.norm1.weight</c> - and the older
    /// diffusers attention names (<c>query</c>, <c>key</c>, <c>value</c>, <c>proj_attn</c>) to the diffusers
    /// <c>AutoencoderKL</c> state-dict names (<c>encoder.down_blocks.0.resnets.0.norm1.weight</c>), which is what
    /// <see cref="AiDotNet.Diffusion.VAE.VAEEncoder{T}"/> registers and what every diffusers repository ships.
    /// Diffusers names are not mapped (<see cref="Map"/> returns null), so callers use them as they are.
    /// </para>
    /// <para>
    /// The decoder's up blocks are numbered in opposite directions by the two formats (latent diffusion counts from
    /// the full-resolution block, diffusers from the bottleneck); the translation assumes SD v1's four levels.
    /// </para>
    /// </remarks>
    public static WeightMapping CreateStableDiffusionV1VAE()
    {
        const int levels = 4;
        var mapping = new WeightMapping();

        // An SD v1 .ckpt nests the autoencoder under first_stage_model.
        const string p = @"^(?:first_stage_model\.)?";
        const string param = @"\.(weight|bias)$";

        // Latent projections and the convolutions in and out.
        mapping.AddPatternMapping(p + @"(quant_conv|post_quant_conv)" + param, "$1.$2");
        mapping.AddPatternMapping(p + @"(encoder|decoder)\.(conv_in|conv_out)" + param, "$1.$2.$3");
        mapping.AddPatternMapping(p + @"(encoder|decoder)\.norm_out" + param, "$1.conv_norm_out.$2");

        // Encoder stages: residual blocks and the stride-2 downsampling convolution.
        mapping.AddPatternMapping(
            p + @"encoder\.down\.(\d+)\.block\.(\d+)\.(norm1|norm2|conv1|conv2)" + param,
            "encoder.down_blocks.$1.resnets.$2.$3.$4");
        mapping.AddPatternMapping(
            p + @"encoder\.down\.(\d+)\.block\.(\d+)\.nin_shortcut" + param,
            "encoder.down_blocks.$1.resnets.$2.conv_shortcut.$3");
        mapping.AddPatternMapping(
            p + @"encoder\.down\.(\d+)\.downsample\.conv" + param,
            "encoder.down_blocks.$1.downsamplers.0.conv.$2");

        // Decoder stages, numbered from the other end.
        for (int level = 0; level < levels; level++)
        {
            int block = levels - 1 - level;
            mapping.AddPatternMapping(
                p + $@"decoder\.up\.{level}\.block\.(\d+)\.(norm1|norm2|conv1|conv2)" + param,
                $"decoder.up_blocks.{block}.resnets.$1.$2.$3");
            mapping.AddPatternMapping(
                p + $@"decoder\.up\.{level}\.block\.(\d+)\.nin_shortcut" + param,
                $"decoder.up_blocks.{block}.resnets.$1.conv_shortcut.$2");
            mapping.AddPatternMapping(
                p + $@"decoder\.up\.{level}\.upsample\.conv" + param,
                $"decoder.up_blocks.{block}.upsamplers.0.conv.$1");
        }

        // Middle blocks: two residual blocks around a single-head self-attention.
        mapping.AddPatternMapping(
            p + @"(encoder|decoder)\.mid\.block_1\.(norm1|norm2|conv1|conv2)" + param,
            "$1.mid_block.resnets.0.$2.$3");
        mapping.AddPatternMapping(
            p + @"(encoder|decoder)\.mid\.block_2\.(norm1|norm2|conv1|conv2)" + param,
            "$1.mid_block.resnets.1.$2.$3");
        mapping.AddPatternMapping(p + @"(encoder|decoder)\.mid\.attn_1\.norm" + param, "$1.mid_block.attentions.0.group_norm.$2");
        mapping.AddPatternMapping(p + @"(encoder|decoder)\.mid\.attn_1\.q" + param, "$1.mid_block.attentions.0.to_q.$2");
        mapping.AddPatternMapping(p + @"(encoder|decoder)\.mid\.attn_1\.k" + param, "$1.mid_block.attentions.0.to_k.$2");
        mapping.AddPatternMapping(p + @"(encoder|decoder)\.mid\.attn_1\.v" + param, "$1.mid_block.attentions.0.to_v.$2");
        mapping.AddPatternMapping(p + @"(encoder|decoder)\.mid\.attn_1\.proj_out" + param, "$1.mid_block.attentions.0.to_out.0.$2");

        // diffusers before 0.14 named the middle attention's projections query/key/value/proj_attn.
        const string attention = @"^(encoder|decoder)\.mid_block\.attentions\.0\.";
        mapping.AddPatternMapping(attention + "query" + param, "$1.mid_block.attentions.0.to_q.$2");
        mapping.AddPatternMapping(attention + "key" + param, "$1.mid_block.attentions.0.to_k.$2");
        mapping.AddPatternMapping(attention + "value" + param, "$1.mid_block.attentions.0.to_v.$2");
        mapping.AddPatternMapping(attention + "proj_attn" + param, "$1.mid_block.attentions.0.to_out.0.$2");

        return mapping;
    }

    /// <summary>
    /// Creates weight mapping for Stable Diffusion v1.x UNet.
    /// </summary>
    /// <returns>Weight mapping configured for SD v1.x UNet.</returns>
    public static WeightMapping CreateStableDiffusionV1UNet()
    {
        var mapping = new WeightMapping();

        // Time embedding
        mapping.AddMapping("time_embed.0.weight", "unet.timeEmbed.linear1.weight");
        mapping.AddMapping("time_embed.0.bias", "unet.timeEmbed.linear1.bias");
        mapping.AddMapping("time_embed.2.weight", "unet.timeEmbed.linear2.weight");
        mapping.AddMapping("time_embed.2.bias", "unet.timeEmbed.linear2.bias");

        // Input blocks pattern mappings
        mapping.AddPatternMapping(
            @"input_blocks\.(\d+)\.0\.in_layers\.0\.weight",
            "unet.down$1.norm1.gamma");
        mapping.AddPatternMapping(
            @"input_blocks\.(\d+)\.0\.in_layers\.0\.bias",
            "unet.down$1.norm1.beta");
        mapping.AddPatternMapping(
            @"input_blocks\.(\d+)\.0\.in_layers\.2\.weight",
            "unet.down$1.conv1.weight");
        mapping.AddPatternMapping(
            @"input_blocks\.(\d+)\.0\.in_layers\.2\.bias",
            "unet.down$1.conv1.bias");

        // Output blocks pattern mappings
        mapping.AddPatternMapping(
            @"output_blocks\.(\d+)\.0\.in_layers\.0\.weight",
            "unet.up$1.norm1.gamma");
        mapping.AddPatternMapping(
            @"output_blocks\.(\d+)\.0\.in_layers\.0\.bias",
            "unet.up$1.norm1.beta");

        // Middle block
        mapping.AddMapping("middle_block.0.in_layers.0.weight", "unet.mid.block1.norm1.gamma");
        mapping.AddMapping("middle_block.0.in_layers.0.bias", "unet.mid.block1.norm1.beta");
        mapping.AddMapping("middle_block.2.in_layers.0.weight", "unet.mid.block2.norm1.gamma");
        mapping.AddMapping("middle_block.2.in_layers.0.bias", "unet.mid.block2.norm1.beta");

        return mapping;
    }

    /// <summary>
    /// Creates weight mapping for SDXL VAE.
    /// </summary>
    /// <returns>Weight mapping configured for SDXL VAE.</returns>
    public static WeightMapping CreateSDXLVAE()
    {
        // SDXL VAE uses similar structure to SD v1.x but with some differences
        var mapping = CreateStableDiffusionV1VAE();

        // Add any SDXL-specific overrides here
        // SDXL uses fp16 by default and has some additional layers

        return mapping;
    }

    /// <summary>
    /// Creates weight mapping for CLIP text encoder.
    /// </summary>
    /// <returns>Weight mapping configured for CLIP text encoder.</returns>
    public static WeightMapping CreateCLIPTextEncoder()
    {
        var mapping = new WeightMapping();

        // Token embedding
        mapping.AddMapping(
            "text_model.embeddings.token_embedding.weight",
            "textEncoder.tokenEmbedding.weight");

        // Position embedding
        mapping.AddMapping(
            "text_model.embeddings.position_embedding.weight",
            "textEncoder.positionEmbedding.weight");

        // Transformer blocks
        mapping.AddPatternMapping(
            @"text_model\.encoder\.layers\.(\d+)\.self_attn\.q_proj\.weight",
            "textEncoder.layers.$1.selfAttn.toQ.weight");
        mapping.AddPatternMapping(
            @"text_model\.encoder\.layers\.(\d+)\.self_attn\.k_proj\.weight",
            "textEncoder.layers.$1.selfAttn.toK.weight");
        mapping.AddPatternMapping(
            @"text_model\.encoder\.layers\.(\d+)\.self_attn\.v_proj\.weight",
            "textEncoder.layers.$1.selfAttn.toV.weight");
        mapping.AddPatternMapping(
            @"text_model\.encoder\.layers\.(\d+)\.self_attn\.out_proj\.weight",
            "textEncoder.layers.$1.selfAttn.toOut.weight");

        // Layer norms
        mapping.AddPatternMapping(
            @"text_model\.encoder\.layers\.(\d+)\.layer_norm1\.weight",
            "textEncoder.layers.$1.norm1.gamma");
        mapping.AddPatternMapping(
            @"text_model\.encoder\.layers\.(\d+)\.layer_norm1\.bias",
            "textEncoder.layers.$1.norm1.beta");
        mapping.AddPatternMapping(
            @"text_model\.encoder\.layers\.(\d+)\.layer_norm2\.weight",
            "textEncoder.layers.$1.norm2.gamma");
        mapping.AddPatternMapping(
            @"text_model\.encoder\.layers\.(\d+)\.layer_norm2\.bias",
            "textEncoder.layers.$1.norm2.beta");

        // MLP layers
        mapping.AddPatternMapping(
            @"text_model\.encoder\.layers\.(\d+)\.mlp\.fc1\.weight",
            "textEncoder.layers.$1.mlp.fc1.weight");
        mapping.AddPatternMapping(
            @"text_model\.encoder\.layers\.(\d+)\.mlp\.fc1\.bias",
            "textEncoder.layers.$1.mlp.fc1.bias");
        mapping.AddPatternMapping(
            @"text_model\.encoder\.layers\.(\d+)\.mlp\.fc2\.weight",
            "textEncoder.layers.$1.mlp.fc2.weight");
        mapping.AddPatternMapping(
            @"text_model\.encoder\.layers\.(\d+)\.mlp\.fc2\.bias",
            "textEncoder.layers.$1.mlp.fc2.bias");

        // Final layer norm
        mapping.AddMapping("text_model.final_layer_norm.weight", "textEncoder.finalNorm.gamma");
        mapping.AddMapping("text_model.final_layer_norm.bias", "textEncoder.finalNorm.beta");

        return mapping;
    }

    /// <summary>
    /// Gets all direct mappings.
    /// </summary>
    public IReadOnlyDictionary<string, string> DirectMappings => _mappings;

    /// <summary>
    /// Gets the count of direct mappings.
    /// </summary>
    public int DirectMappingCount => _mappings.Count;

    /// <summary>
    /// Gets the count of pattern mappings.
    /// </summary>
    public int PatternMappingCount => _patternMappings.Count;
}
