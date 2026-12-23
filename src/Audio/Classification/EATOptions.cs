using AiDotNet.Models.Options;
using AiDotNet.Onnx;

namespace AiDotNet.Audio.Classification;

/// <summary>
/// Configuration options for the EAT (Efficient Audio Transformer) model.
/// </summary>
/// <remarks>
/// <para>
/// EAT (Chen et al., 2024) is an efficient self-supervised audio pre-training model that
/// achieves competitive performance with significantly less compute than previous methods.
/// It reaches 49.7% mAP on AudioSet-2M using only 10% of the pre-training data and compute
/// of BEATs.
/// </para>
/// <para>
/// <b>For Beginners:</b> EAT is designed to be more efficient while maintaining accuracy.
/// It uses a teacher-student framework where a smaller student model learns from a larger
/// teacher, making training much faster. Think of it as a student who learns efficiently
/// by watching an expert rather than figuring everything out alone.
/// </para>
/// <para>
/// <b>References:</b>
/// <list type="bullet">
/// <item>Paper: "EAT: Self-Supervised Pre-Training with Efficient Audio Transformer" (Chen et al., 2024)</item>
/// </list>
/// </para>
/// </remarks>
public class EATOptions : ModelOptions
{
    #region Audio Preprocessing

    /// <summary>
    /// Gets or sets the audio sample rate in Hz.
    /// </summary>
    public int SampleRate { get; set; } = 16000;

    /// <summary>
    /// Gets or sets the hop length between FFT frames.
    /// </summary>
    public int HopLength { get; set; } = 160;

    /// <summary>
    /// Gets or sets the number of mel filterbank channels.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(128, Source = "The authors' released config.json (cwx-worst-one/EAT).")]
    public int NumMels { get; set; } = 128;

    /// <summary>
    /// Gets or sets the minimum frequency for mel filterbank.
    /// </summary>
    /// <remarks>
    /// <para>Kaldi's filterbanks, which EAT was trained on, start at 20 Hz.</para>
    /// </remarks>
    public int FMin { get; set; } = 20;

    /// <summary>
    /// Gets or sets the maximum frequency for mel filterbank.
    /// </summary>
    public int FMax { get; set; } = 8000;

    #endregion

    #region Transformer Architecture

    /// <summary>
    /// Gets or sets the embedding dimension.
    /// </summary>
    /// <remarks>
    /// <para>EAT uses 768 dimensions for the base model, matching ViT-Base.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(768, Source = "The authors' released config.json (cwx-worst-one/EAT).")]
    public int EmbeddingDim { get; set; } = 768;

    /// <summary>
    /// Gets or sets the number of Transformer encoder layers.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(12, Source = "The authors' released config.json (cwx-worst-one/EAT).")]
    public int NumEncoderLayers { get; set; } = 12;

    /// <summary>
    /// Gets or sets the number of attention heads.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(12, Source = "The authors' released config.json (cwx-worst-one/EAT).")]
    public int NumAttentionHeads { get; set; } = 12;

    /// <summary>
    /// Gets or sets the feed-forward network dimension.
    /// </summary>
    public int FeedForwardDim { get; set; } = 3072;

    /// <summary>
    /// Gets or sets the patch size.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(16, Source = "The authors' released config.json (cwx-worst-one/EAT).")]
    public int PatchSize { get; set; } = 16;

    /// <summary>
    /// Gets or sets the patch stride.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(16, Source = "The authors' released config.json (cwx-worst-one/EAT).")]
    public int PatchStride { get; set; } = 16;

    /// <summary>
    /// Gets or sets the dropout rate.
    /// </summary>
    /// <remarks>
    /// <para>The authors use none: they leave out whole branches instead, see <see cref="DropPathRate"/>.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(0.0, Source = "The authors' released config.json (cwx-worst-one/EAT).")]
    public double DropoutRate { get; set; } = 0.0;

    /// <summary>
    /// Gets or sets the attention dropout rate.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(0.0, Source = "The authors' released config.json (cwx-worst-one/EAT).")]
    public double AttentionDropoutRate { get; set; } = 0.0;

    /// <summary>
    /// Gets or sets how often training leaves a branch of the last transformer block out for a clip.
    /// </summary>
    /// <remarks>
    /// <para>The rate rises evenly from 0 in the first block to this value in the last.</para>
    /// </remarks>
    public double DropPathRate { get; set; } = 0.1;

    #endregion

    #region EAT-Specific: Teacher-Student

    #endregion

    #region Classification

    /// <summary>
    /// Gets or sets the confidence threshold for event detection.
    /// </summary>
    public double Threshold { get; set; } = 0.3;

    /// <summary>
    /// Gets or sets the window size in seconds.
    /// </summary>
    public double WindowSize { get; set; } = 10.0;

    /// <summary>
    /// Gets or sets the window overlap ratio.
    /// </summary>
    public double WindowOverlap { get; set; } = 0.5;

    /// <summary>
    /// Gets or sets custom event labels.
    /// </summary>
    public string[]? CustomLabels { get; set; }

    #endregion

    #region Model Loading

    /// <summary>
    /// Gets or sets the path to a pre-trained ONNX model file.
    /// </summary>
    public string? ModelPath { get; set; }

    /// <summary>
    /// Gets or sets ONNX runtime options.
    /// </summary>
    public OnnxModelOptions OnnxOptions { get; set; } = new();

    #endregion

    #region Training

    /// <summary>
    /// Gets or sets the initial learning rate.
    /// </summary>
    /// <remarks>
    /// <para>The authors fine-tune with 0.00005. Their 0.0005 is for pre-training without labels.</para>
    /// </remarks>
    public double LearningRate { get; set; } = 5e-5;

    /// <summary>
    /// Gets or sets how far labels move from 0 and 1 toward one half in training.
    /// </summary>
    /// <remarks>
    /// <para>The authors do not smooth their labels.</para>
    /// </remarks>
    public double LabelSmoothing { get; set; } = 0.0;

    #endregion
}
