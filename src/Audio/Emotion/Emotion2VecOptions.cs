using AiDotNet.Models.Options;
using AiDotNet.Onnx;

namespace AiDotNet.Audio.Emotion;

/// <summary>
/// Configuration options for the emotion2vec speech emotion recognition model.
/// </summary>
/// <remarks>
/// <para>
/// emotion2vec (Ma et al., 2023) is a universal speech emotion representation model that
/// uses self-supervised pre-training on unlabeled speech data followed by fine-tuning.
/// It achieves state-of-the-art results across multiple SER benchmarks with a single model,
/// outperforming task-specific models.
/// </para>
/// <para>
/// <b>For Beginners:</b> emotion2vec is a model that "reads" emotions from speech.
/// It was trained on millions of speech samples to understand emotional patterns, then
/// fine-tuned to classify specific emotions like happy, sad, angry, etc.
/// </para>
/// </remarks>
public class Emotion2VecOptions : ModelOptions
{
    #region Audio Preprocessing

    /// <summary>
    /// Gets or sets the expected audio sample rate in Hz.
    /// </summary>
    public int SampleRate { get; set; } = 16000;

    /// <summary>
    /// Gets or sets whether every waveform is brought to mean 0 and variance 1 first, as the published models expect.
    /// </summary>
    public bool NormalizeWaveform { get; set; } = true;

    /// <summary>
    /// Gets or sets the number of mel filterbank channels.
    /// </summary>
    [Obsolete("emotion2vec reads the waveform itself. This value is ignored.")]
    public int NumMels { get; set; } = 80;

    /// <summary>
    /// Gets or sets the FFT window size in samples.
    /// </summary>
    [Obsolete("emotion2vec reads the waveform itself. This value is ignored.")]
    public int FftSize { get; set; } = 400;

    /// <summary>
    /// Gets or sets the hop length between frames in samples.
    /// </summary>
    [Obsolete("emotion2vec reads the waveform itself. This value is ignored.")]
    public int HopLength { get; set; } = 160;

    #endregion

    #region Transformer Architecture

    /// <summary>
    /// Gets or sets the Transformer encoder dimension.
    /// </summary>
    public int TransformerDim { get; set; } = 768;

    /// <summary>
    /// Gets or sets the number of Transformer layers.
    /// </summary>
    public int NumTransformerLayers { get; set; } = 12;

    /// <summary>
    /// Gets or sets the number of attention heads.
    /// </summary>
    public int NumAttentionHeads { get; set; } = 12;

    /// <summary>
    /// Gets or sets the feed-forward dimension.
    /// </summary>
    public int FeedForwardDim { get; set; } = 3072;

    /// <summary>
    /// Gets or sets the number of learned tokens before the frames, in which pre-training gathers what the whole utterance says.
    /// </summary>
    public int NumUtteranceTokens { get; set; } = 10;

    /// <summary>
    /// Gets or sets the channels of the convolutions that read the waveform.
    /// </summary>
    public int[] ConvChannels { get; set; } = [512, 512, 512, 512, 512, 512, 512];

    /// <summary>
    /// Gets or sets the kernel sizes of the convolutions that read the waveform.
    /// </summary>
    public int[] ConvKernels { get; set; } = [10, 3, 3, 3, 3, 2, 2];

    /// <summary>
    /// Gets or sets the strides of the convolutions that read the waveform.
    /// </summary>
    public int[] ConvStrides { get; set; } = [5, 2, 2, 2, 2, 2, 2];

    /// <summary>
    /// Gets or sets the kernel size of the five convolutions that give every frame its position.
    /// </summary>
    public int PositionalKernelSize { get; set; } = 19;

    /// <summary>
    /// Gets or sets the groups of those convolutions.
    /// </summary>
    public int PositionalGroups { get; set; } = 16;

    #endregion

    #region Classification

    /// <summary>
    /// Gets or sets the emotion labels.
    /// </summary>
    public string[] EmotionLabels { get; set; } = ["neutral", "happy", "sad", "angry", "fearful", "disgusted", "surprised"];

    /// <summary>
    /// Gets or sets the number of emotion classes.
    /// </summary>
    public int NumClasses { get; set; } = 7;

    /// <summary>
    /// Gets or sets whether to include arousal/valence regression heads.
    /// </summary>
    public bool IncludeArousalValence { get; set; } = true;

    #endregion

    #region Model Loading

    /// <summary>
    /// Gets or sets the path to the ONNX model file.
    /// </summary>
    public string? ModelPath { get; set; }

    /// <summary>
    /// Gets or sets the ONNX runtime options.
    /// </summary>
    public OnnxModelOptions OnnxOptions { get; set; } = new();

    #endregion

    #region Training

    /// <summary>
    /// Gets or sets the learning rate for training.
    /// </summary>
    public double LearningRate { get; set; } = 7.5e-5;

    /// <summary>
    /// Gets or sets the weight decay for regularization.
    /// </summary>
    public double WeightDecay { get; set; } = 0.01;

    /// <summary>
    /// Gets or sets the dropout rate.
    /// </summary>
    public double DropoutRate { get; set; } = 0.1;

    /// <summary>
    /// Gets or sets how often training skips a transformer layer.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("A few steps of a two-layer network rarely skip a layer. Emotion2VecPaperTests.Training_UpdatesEveryTensor trains with it.")]
    public double LayerDropRate { get; set; } = 0.05;

    #endregion

    internal AiDotNet.Audio.Foundations.Wav2Vec2Configuration ToConfiguration() => new()
    {
        ConvDims = ConvChannels, ConvKernels = ConvKernels, ConvStrides = ConvStrides, LayerNormFeatureEncoder = true, HiddenSize = TransformerDim,
        Layers = NumTransformerLayers, Heads = NumAttentionHeads, IntermediateSize = FeedForwardDim, PositionalConvLayers = 5,
        PositionalConvKernel = PositionalKernelSize, PositionalConvGroups = PositionalGroups, DistanceBias = true, LeadingTokens = NumUtteranceTokens,
        HiddenDropout = DropoutRate, AttentionDropout = DropoutRate, ActivationDropout = 0, LayerDrop = LayerDropRate, MaskTimeProbability = 0,
    };
}
