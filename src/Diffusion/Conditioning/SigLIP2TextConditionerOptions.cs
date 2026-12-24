using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Models.Options;

namespace AiDotNet.Diffusion.Conditioning;

/// <summary>
/// Configuration options for the SigLIP2TextConditioner text conditioner.
/// </summary>
/// <remarks>
/// <para>
/// Introduced by issue #2090: the variant was a constructor parameter, so the conditioner
/// advertised no configuration surface and nothing could be set through an options object.
/// </para>
/// </remarks>
public class SigLIP2TextConditionerOptions : TextConditionerOptions, IClipTextOptions
{
    /// <summary>
    /// Gets or sets which published size of the model to build. Default: <c>SigLIP2Variant.So400M</c>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The same architecture is usually published at several sizes. A bigger
    /// one is more accurate and slower; a smaller one fits where the big one will not. Picking a
    /// variant selects the widths and depths the paper reports for it - it changes the network that
    /// gets built, not merely how it is labelled.
    /// </para>
    /// </remarks>
    [PaperDefault(SigLIP2Variant.So400M, Source = "google-research/big_vision, configs/proj/image_text/SigLIP2_demo.ipynb: the selected model is So400m/16. The paper names no default.")]
    public SigLIP2Variant Variant { get; set; } = SigLIP2Variant.So400M;

    /// <summary>
    /// The published encoder to load: its configuration, weights and, unless the constructor gets one, tokenizer. Null, the
    /// default, starts from random weights.
    /// </summary>
    /// <remarks>
    /// <para>The checkpoint's configuration then replaces the sizes <see cref="Variant"/> stands for. A size set here still
    /// wins, and must fit the stored weights.</para>
    /// <para><b>For Beginners:</b> A new encoder knows nothing and its output is noise. Set this to use one that is already
    /// trained, for example <c>PretrainedSource.HuggingFace("google/siglip2-base-patch16-224")</c>.</para>
    /// </remarks>
    public PretrainedSource? Pretrained { get; set; }

    /// <summary>The feed-forward width. Null keeps the published ratio to the hidden width.</summary>
    public int? IntermediateSize { get; set; }

    /// <summary>The width of the pooled embedding. Null keeps the hidden width.</summary>
    public int? ProjectionSize { get; set; }

    /// <summary>Rows of the token table; at least the tokenizer's vocabulary. Null keeps the published 256000.</summary>
    public int? VocabularySize { get; set; }

    /// <summary>The number of positions, which every prompt is padded or cut to. Null keeps the published 64.</summary>
    public int? MaxSequenceLength { get; set; }

    /// <summary>The LayerNorm epsilon. Null keeps the published 1e-6.</summary>
    public double? LayerNormEpsilon { get; set; }

    /// <summary>Dropout on the attention weights while training. Null keeps the published 0.</summary>
    public double? AttentionDropout { get; set; }

    bool IPretrainedTextOptions.FromCheckpoint => HasCheckpoint;

    /// <summary>
    /// Throws when a value on this instance cannot produce a working conditioner.
    /// </summary>
    /// <remarks>
    /// <para>Every size that is set must be positive, and a dropout rate must lie in [0, 1).</para>
    /// </remarks>
    public void Validate()
    {
        ValidateDimensionOverrides();
        RequireIfSet(IntermediateSize, nameof(IntermediateSize));
        RequireIfSet(ProjectionSize, nameof(ProjectionSize));
        RequireIfSet(VocabularySize, nameof(VocabularySize));
        RequireIfSet(MaxSequenceLength, nameof(MaxSequenceLength));
        if (LayerNormEpsilon is double epsilon) Require(epsilon, nameof(LayerNormEpsilon));
        if (AttentionDropout is double dropout) RequireDecayCoefficient(dropout, nameof(AttentionDropout));
    }
}
