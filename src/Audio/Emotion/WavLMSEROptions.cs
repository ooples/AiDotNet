using AiDotNet.Models.Options;
using AiDotNet.Onnx;

namespace AiDotNet.Audio.Emotion;

/// <summary>
/// Configuration options for the WavLM-SER speech emotion recognition model.
/// </summary>
/// <remarks>
/// <para>
/// WavLM-SER fine-tunes the WavLM self-supervised model (Chen et al., 2022) for speech emotion
/// recognition. WavLM's pre-training on masked speech prediction and denoising produces robust
/// features that, when fine-tuned for SER, achieve state-of-the-art results on IEMOCAP
/// (weighted accuracy 71%+) and are robust to noise and recording conditions.
/// </para>
/// <para>
/// <b>For Beginners:</b> WavLM-SER takes a model that first learned to understand speech in
/// general, then teaches it to recognize emotions specifically. Because WavLM already understands
/// the deep patterns of human speech, it picks up on subtle emotional cues that simpler models
/// miss—like the slight tremor in a fearful voice or the rise in pitch when someone is excited.
/// </para>
/// </remarks>
public class WavLMSEROptions : ModelOptions
{
    /// <summary>Initializes WavLM-SER with the paper-scale base defaults.</summary>
    public WavLMSEROptions()
    {
    }

    /// <summary>Creates an independent copy of an existing option set.</summary>
    /// <param name="other">The options to copy.</param>
    public WavLMSEROptions(WavLMSEROptions other)
    {
        if (other is null)
        {
            throw new ArgumentNullException(nameof(other));
        }

        SampleRate = other.SampleRate;
#pragma warning disable CS0618 // copies keep retired values
#pragma warning restore CS0618
#pragma warning disable CS0618 // copies keep retired values
#pragma warning restore CS0618
#pragma warning disable CS0618 // copies keep retired values
#pragma warning restore CS0618
        Variant = other.Variant;
        HiddenDim = other.HiddenDim;
        NumLayers = other.NumLayers;
        NumAttentionHeads = other.NumAttentionHeads;
        FeedForwardDim = other.FeedForwardDim;
        FeatureEncoderDim = other.FeatureEncoderDim;
        NumClasses = other.NumClasses;
        EmotionLabels = (string[])other.EmotionLabels.Clone();
        IncludeArousalValence = other.IncludeArousalValence;
#pragma warning disable CS0618 // copies keep retired values
#pragma warning restore CS0618
        ModelPath = other.ModelPath;
        OnnxOptions = new OnnxModelOptions(other.OnnxOptions);
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
        DropoutRate = other.DropoutRate;
        ClassifierHiddenDim = other.ClassifierHiddenDim;
        LayerDropRate = other.LayerDropRate;
        MaskTimeProbability = other.MaskTimeProbability;
        Seed = other.Seed;
    }

    #region Audio Preprocessing

    /// <summary>Gets or sets the expected audio sample rate in Hz.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only the emotions over time read it; Predict and Train take samples. WavLMSERPaperTests.RecognitionOptions_ChangeTheResult checks it.")]
    public int SampleRate { get; set; } = 16000;

    #endregion

    #region WavLM Architecture

    /// <summary>Gets or sets the model variant ("base" or "large").</summary>
    public string Variant { get; set; } = "base";

    /// <summary>Gets or sets the Transformer hidden dimension.</summary>
    public int HiddenDim { get; set; } = 768;

    /// <summary>Gets or sets the number of Transformer layers.</summary>
    public int NumLayers { get; set; } = 12;

    /// <summary>Gets or sets the number of attention heads.</summary>
    public int NumAttentionHeads { get; set; } = 12;

    /// <summary>Gets or sets the feed-forward hidden dimension.</summary>
    public int FeedForwardDim { get; set; } = 3072;

    /// <summary>Gets or sets the CNN feature encoder output dimension.</summary>
    public int FeatureEncoderDim { get; set; } = 512;

    #endregion

    #region Emotion Classes

    /// <summary>Gets or sets the number of emotion classes.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("It has to match EmotionLabels, so it cannot change alone. WavLMSERPaperTests.RecognitionOptions_ChangeTheResult checks it.")]
    public int NumClasses { get; set; } = 7;

    /// <summary>Gets or sets the emotion label names.</summary>
    public string[] EmotionLabels { get; set; } = ["neutral", "happy", "sad", "angry", "fearful", "disgusted", "surprised"];

    /// <summary>Gets or sets whether to include arousal/valence estimation.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only the recognition result reads it. WavLMSERPaperTests.RecognitionOptions_ChangeTheResult checks it.")]
    public bool IncludeArousalValence { get; set; } = true;

    #endregion

    #region Model Loading

    /// <summary>Gets or sets the path to the ONNX model file.</summary>
    public string? ModelPath { get; set; }

    /// <summary>Gets or sets the ONNX runtime options.</summary>
    public OnnxModelOptions OnnxOptions { get; set; } = new();

    #endregion

    #region Training

    /// <summary>
    /// Gets or sets the downstream emotion-recognition learning rate.
    /// WavLM Table IX uses <c>1e-4</c> for the Base and Base+ ER models
    /// (the <c>1e-5</c> setting applies to WavLM Large).
    /// </summary>
    public double LearningRate { get; set; } = 1e-4;

    /// <summary>Gets or sets the decoupled AdamW weight decay.</summary>
    public double WeightDecay { get; set; } = 0.01;

    /// <summary>Gets or sets the dropout rate.</summary>
    public double DropoutRate { get; set; } = 0.1;

    /// <summary>
    /// Gets or sets the width of the projection before the frames' mean.
    /// </summary>
    public int ClassifierHiddenDim { get; set; } = 256;

    /// <summary>
    /// Gets or sets how often training skips a transformer layer.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("A few steps of a small network rarely show it. WavLMSERPaperTests.Training_UpdatesEveryTensor checks it.")]
    public double LayerDropRate { get; set; } = 0.05;

    /// <summary>
    /// Gets or sets the target fraction of frames hidden by SpecAugment during training.
    /// A positive value requests ten-frame spans, with a minimum of two spans when the clip
    /// allows it. Overlapping spans can reduce the number of distinct masked frames.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("A few steps of a small network rarely show it. WavLMSERPaperTests.Training_UpdatesEveryTensor checks it.")]
    public double MaskTimeProbability { get; set; } = 0.05;

    #endregion
}
