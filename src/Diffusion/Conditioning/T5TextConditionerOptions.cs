using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Models.Options;

namespace AiDotNet.Diffusion.Conditioning;

/// <summary>
/// Configuration options for the T5TextConditioner text conditioner.
/// </summary>
/// <remarks>
/// <para>
/// Introduced by issue #2090: the variant was a constructor parameter, so the conditioner
/// advertised no configuration surface and nothing could be set through an options object.
/// </para>
/// </remarks>
public class T5TextConditionerOptions : TextConditionerOptions, IT5TextOptions
{
    /// <summary>
    /// Gets or sets which published size of the model to build. Default: <c>T5Variant.Base</c>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The same architecture is usually published at several sizes. A bigger
    /// one is more accurate and slower; a smaller one fits where the big one will not. Picking a
    /// variant selects the widths and depths the paper reports for it - it changes the network that
    /// gets built, not merely how it is labelled.
    /// </para>
    /// </remarks>
    public T5Variant Variant { get; set; } = T5Variant.Base;

    /// <summary>
    /// The published encoder to load: its configuration, weights and, unless the constructor gets one, tokenizer. Null, the
    /// default, starts from random weights.
    /// </summary>
    /// <remarks>
    /// <para>The checkpoint's configuration then replaces the sizes <see cref="Variant"/> stands for. A size set here still
    /// wins, and must fit the stored weights.</para>
    /// <para><b>For Beginners:</b> A new encoder knows nothing and its output is noise. Set this to use one that is already
    /// trained, for example <c>PretrainedSource.HuggingFace("google/t5-v1_1-base")</c>.</para>
    /// </remarks>
    public PretrainedSource? Pretrained { get; set; }

    /// <summary>The feed-forward width. Null keeps the published ratio to the hidden width.</summary>
    public int? FeedForwardSize { get; set; }

    /// <summary>The width of one attention head. Null keeps the published 64.</summary>
    public int? KeyValueSize { get; set; }

    /// <summary>Rows of the token table; at least the tokenizer's vocabulary. Null keeps the published 32128.</summary>
    public int? VocabularySize { get; set; }

    /// <summary>The length every prompt is padded or cut to. T5 has no position table, so any length works.</summary>
    [PaperDefault(512, Source = "Raffel et al. 2020, Sec. 3.1.2: a maximum sequence length of 512.")]
    public int MaxSequenceLength { get; set; } = 512;

    /// <summary>The number of relative position buckets, an even count of at least 4. Null keeps the published 32.</summary>
    public int? RelativeAttentionBuckets { get; set; }

    /// <summary>The distance from which every offset shares the last bucket. Null keeps the published 128.</summary>
    public int? RelativeAttentionMaxDistance { get; set; }

    /// <summary>The RMSNorm epsilon. Null keeps the published 1e-6.</summary>
    public double? LayerNormEpsilon { get; set; }

    /// <summary>The dropout rate while training. Null keeps the published 0.1.</summary>
    public double? DropoutRate { get; set; }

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
        RequireIfSet(FeedForwardSize, nameof(FeedForwardSize));
        RequireIfSet(KeyValueSize, nameof(KeyValueSize));
        RequireIfSet(VocabularySize, nameof(VocabularySize));
        Require(MaxSequenceLength, nameof(MaxSequenceLength));
        RequireIfSet(RelativeAttentionBuckets, nameof(RelativeAttentionBuckets));
        RequireIfSet(RelativeAttentionMaxDistance, nameof(RelativeAttentionMaxDistance));
        if (LayerNormEpsilon is double epsilon) Require(epsilon, nameof(LayerNormEpsilon));
        if (DropoutRate is double dropout) RequireDecayCoefficient(dropout, nameof(DropoutRate));
    }
}
