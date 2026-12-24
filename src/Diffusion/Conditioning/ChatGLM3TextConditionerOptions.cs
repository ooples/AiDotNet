using AiDotNet.Enums;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Models.Options;

namespace AiDotNet.Diffusion.Conditioning;

/// <summary>
/// Configuration options for the ChatGLM3TextConditioner text conditioner.
/// </summary>
/// <remarks>
/// <para>
/// Introduced by issue #2090: the variant was a constructor parameter, so the conditioner
/// advertised no configuration surface and nothing could be set through an options object.
/// </para>
/// </remarks>
public class ChatGLM3TextConditionerOptions : TextConditionerOptions, IDecoderTextOptions
{
    /// <summary>
    /// Gets or sets which published size of the model to build. Default: <c>ChatGLM3Variant.SixB</c>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The same architecture is usually published at several sizes. A bigger
    /// one is more accurate and slower; a smaller one fits where the big one will not. Picking a
    /// variant selects the widths and depths the paper reports for it - it changes the network that
    /// gets built, not merely how it is labelled.
    /// </para>
    /// </remarks>
    public ChatGLM3Variant Variant { get; set; } = ChatGLM3Variant.SixB;

    /// <summary>
    /// Key/value heads for grouped-query attention; must divide <see cref="TextConditionerOptions.NumHeads"/>.
    /// Null keeps the variant's value.
    /// </summary>
    public int? NumKvHeads { get; set; }

    /// <summary>
    /// The published encoder to load: its configuration, weights and, unless the constructor gets one, tokenizer. Null, the
    /// default, starts from random weights.
    /// </summary>
    /// <remarks>
    /// <para>The checkpoint's configuration then replaces the sizes <see cref="Variant"/> stands for. Setting a size, a
    /// number of heads or a vocabulary to another value than the checkpoint has is an error, as is a
    /// <see cref="MaxSequenceLength"/> above its context. <see cref="RopeTheta"/>, <see cref="LayerNormEpsilon"/> and
    /// <see cref="AttentionDropout"/> may differ from it.</para>
    /// <para><b>Files:</b> a folder in Hugging Face's layout, local or on the hub: <c>config.json</c>, the weights as
    /// <c>.safetensors</c> or PyTorch <c>.bin</c> files, in one part or several, and the tokenizer's files. GGUF and ONNX
    /// files are refused.</para>
    /// <para><b>Licence:</b> the library contains no copy of these weights and downloads nothing unless this is set. The
    /// ChatGLM3-6B weights have a licence of their own (the repository's MODEL_LICENSE): research use is free, and commercial use
    /// needs a registration with the publisher.</para>
    /// <para><b>For Beginners:</b> A new encoder knows nothing and its output is noise. Set this to use one that is already
    /// trained, for example <c>PretrainedSource.HuggingFace("THUDM/chatglm3-6b")</c>.</para>
    /// </remarks>
    public PretrainedSource? Pretrained { get; set; }

    /// <summary>The feed-forward width. Null keeps the published ratio to the hidden width.</summary>
    public int? IntermediateSize { get; set; }

    /// <summary>The width of one attention head. Null keeps the published 128, or divides the width by the heads
    /// when either differs from the published one.</summary>
    public int? HeadSize { get; set; }

    /// <summary>Rows of the token table; at least the tokenizer's vocabulary. Null keeps the published 65024.</summary>
    public int? VocabularySize { get; set; }

    /// <summary>The length every prompt is padded or cut to. Null uses 256, as Kolors passes it; the model accepts up to 8192.</summary>
    public int? MaxSequenceLength { get; set; }

    /// <summary>The base of the rotary position encoding's wavelengths. Null keeps the published 10000.</summary>
    public double? RopeTheta { get; set; }

    /// <summary>The RMSNorm epsilon. Null keeps the published 1e-5.</summary>
    public double? LayerNormEpsilon { get; set; }

    /// <summary>The dropout rate on attention weights while training. Null keeps the published 0.</summary>
    public double? AttentionDropout { get; set; }

    bool IPretrainedTextOptions.FromCheckpoint => HasCheckpoint;

    /// <summary>
    /// Throws when a value on this instance cannot produce a working conditioner.
    /// </summary>
    /// <remarks>
    /// <para>Every size that is set must be positive, and a dropout rate must lie in [0, 1). Whether the sizes match a
    /// <see cref="Pretrained"/> source is checked when the conditioner reads the source's configuration.</para>
    /// </remarks>
    public void Validate()
    {
        ValidateDimensionOverrides();
        RequireIfSet(NumKvHeads, nameof(NumKvHeads));
        RequireIfSet(IntermediateSize, nameof(IntermediateSize));
        RequireIfSet(HeadSize, nameof(HeadSize));
        RequireIfSet(VocabularySize, nameof(VocabularySize));
        RequireIfSet(MaxSequenceLength, nameof(MaxSequenceLength));
        if (RopeTheta is double theta) Require(theta, nameof(RopeTheta));
        if (LayerNormEpsilon is double epsilon) Require(epsilon, nameof(LayerNormEpsilon));
        if (AttentionDropout is double dropout) RequireDecayCoefficient(dropout, nameof(AttentionDropout));
    }
}
