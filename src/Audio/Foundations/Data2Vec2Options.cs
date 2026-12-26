using AiDotNet.Models.Options;
using AiDotNet.Onnx;

namespace AiDotNet.Audio.Foundations;

/// <summary>
/// Configuration options for the data2vec 2.0 self-supervised audio foundation model.
/// </summary>
/// <remarks>
/// <para>
/// data2vec 2.0 (Baevski et al., 2023, Meta) is a self-supervised learning framework that
/// predicts contextualized latent representations rather than modality-specific targets.
/// Version 2.0 is 16x faster than v1 through efficient data encoding and a novel self-distillation
/// objective. It achieves strong results on speech, vision, and language tasks with the same method.
/// </para>
/// <para>
/// <b>For Beginners:</b> data2vec 2.0 is a foundation model that learns by predicting its own
/// hidden representations - like studying by explaining things to yourself. Unlike HuBERT which
/// predicts discrete labels, data2vec predicts rich continuous features. Version 2.0 is much
/// faster to train while maintaining quality. It works for audio, images, and text.
/// </para>
/// </remarks>
public class Data2Vec2Options : ModelOptions
{
    #region Audio Settings

    /// <summary>Gets or sets whether every waveform is brought to mean 0 and variance 1 first, as the published models expect.</summary>
    public bool NormalizeWaveform { get; set; } = true;

    #endregion

    #region Architecture

    /// <summary>Gets or sets the model hidden dimension.</summary>
    [AiDotNet.Attributes.PaperDefault(768, Source = "fairseq's base_audio_only_task.yaml.")]
    public int HiddenDim { get; set; } = 768;

    /// <summary>Gets or sets the number of transformer layers.</summary>
    [AiDotNet.Attributes.PaperDefault(12, Source = "fairseq's base_audio_only_task.yaml.")]
    public int NumLayers { get; set; } = 12;

    /// <summary>Gets or sets the number of attention heads.</summary>
    public int NumHeads { get; set; } = 12;

    /// <summary>Gets or sets the feed-forward inner dimension.</summary>
    public int FeedForwardDim { get; set; } = 3072;

    /// <summary>Gets or sets the model variant ("base" or "large").</summary>
    public string Variant { get; set; } = "base";

    /// <summary>Gets or sets the convolutional feature extractor channels.</summary>
    public int[] ConvChannels { get; set; } = [512, 512, 512, 512, 512, 512, 512];

    /// <summary>Gets or sets the convolutional feature extractor kernel sizes.</summary>
    public int[] ConvKernels { get; set; } = [10, 3, 3, 3, 3, 2, 2];

    /// <summary>Gets or sets the convolutional feature extractor strides.</summary>
    public int[] ConvStrides { get; set; } = [5, 2, 2, 2, 2, 2, 2];

    #endregion

    #region Self-Distillation

    /// <summary>Gets or sets the teacher EMA decay rate at the start of training.</summary>
    [AiDotNet.Attributes.PaperDefault(0.999, Source = "fairseq's base_audio_only_task.yaml.")]
    public double EMADecay { get; set; } = 0.999;

    /// <summary>Gets or sets the teacher EMA decay rate after <see cref="EMADecaySteps"/> steps.</summary>
    public double EMAEndDecay { get; set; } = 0.99999;

    /// <summary>Gets or sets the number of steps over which the decay rate moves from <see cref="EMADecay"/> to <see cref="EMAEndDecay"/>.</summary>
    public int EMADecaySteps { get; set; } = 75000;

    /// <summary>Gets or sets the share of the frames that masked spans cover, before overlaps.</summary>
    [AiDotNet.Attributes.PaperDefault(0.5, Source = "fairseq's base_audio_only_task.yaml.")]
    public double MaskProbability { get; set; } = 0.5;

    /// <summary>Gets or sets the mask span length in frames.</summary>
    [AiDotNet.Attributes.PaperDefault(5, Source = "fairseq's base_audio_only_task.yaml.")]
    public int MaskSpanLength { get; set; } = 5;

    /// <summary>Gets or sets how many differently masked copies of a clip one training step uses.</summary>
    /// <remarks>
    /// <para>The teacher and the convolutions run once for all of them, which is much of what makes version 2.0 fast.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(8, Source = "fairseq's base_audio_only_task.yaml.")]
    public int MaskedCopies { get; set; } = 8;

    /// <summary>Gets or sets the number of top-k layers averaged for teacher targets.</summary>
    public int TopKLayers { get; set; } = 8;

    /// <summary>Gets or sets the channels of the decoder that predicts the masked frames.</summary>
    public int DecoderDim { get; set; } = 384;

    /// <summary>Gets or sets the number of the decoder's convolutions.</summary>
    public int NumDecoderLayers { get; set; } = 4;

    /// <summary>Gets or sets the kernel size of the decoder's convolutions.</summary>
    public int DecoderKernelSize { get; set; } = 7;

    #endregion

    #region Model Loading

    /// <summary>Gets or sets the path to the ONNX model file.</summary>
    public string? ModelPath { get; set; }

    /// <summary>Gets or sets the ONNX runtime options.</summary>
    public OnnxModelOptions OnnxOptions { get; set; } = new();

    #endregion

    #region Training

    /// <summary>Gets or sets the learning rate.</summary>
    [AiDotNet.Attributes.PaperDefault(7.5e-4, Source = "fairseq's base_audio_only_task.yaml.")]
    public double LearningRate { get; set; } = 7.5e-4;

    /// <summary>Gets or sets the dropout rate, for the attention's shares as well.</summary>
    public double DropoutRate { get; set; } = 0.1;

    /// <summary>Gets or sets how often training skips a transformer layer.</summary>
    [AiDotNet.Attributes.PaperDefault(0.05, Source = "fairseq's base_audio_only_task.yaml.")]
    public double LayerDropRate { get; set; } = 0.05;

    #endregion

    internal Wav2Vec2Configuration ToConfiguration() => new()
    {
        ConvDims = ConvChannels,
        ConvKernels = ConvKernels,
        ConvStrides = ConvStrides,
        LayerNormFeatureEncoder = true,
        HiddenSize = HiddenDim,
        Layers = NumLayers,
        Heads = NumHeads,
        IntermediateSize = FeedForwardDim,
        PositionalConvLayers = 5,
        PositionalConvKernel = 19,
        DistanceBias = true,
        HiddenDropout = DropoutRate,
        AttentionDropout = DropoutRate,
        ActivationDropout = 0,
        LayerDrop = LayerDropRate,
        MaskTimeProbability = 0,
    };

    internal Data2Vec2PretrainingConfiguration ToPretrainingConfiguration() => new()
    {
        MaskProbability = MaskProbability,
        MaskSpan = MaskSpanLength,
        Copies = MaskedCopies,
        TopLayers = TopKLayers,
        Decay = EMADecay,
        FinalDecay = EMAEndDecay,
        DecaySteps = EMADecaySteps,
        DecoderWidth = DecoderDim,
        DecoderLayers = NumDecoderLayers,
        DecoderKernel = DecoderKernelSize,
        DecoderDropout = DropoutRate,
    };
}
