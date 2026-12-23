using AiDotNet.Models.Options;
using AiDotNet.Onnx;

namespace AiDotNet.Audio.Speaker;

/// <summary>
/// Configuration options for the TitaNet speaker verification and embedding model.
/// </summary>
/// <remarks>
/// <para>
/// TitaNet (Koluguri et al., ICASSP 2022) is NVIDIA's speaker embedding model based on
/// 1D depth-wise separable convolutions with Squeeze-Excitation and global context. TitaNet-L
/// achieves 0.68% EER on VoxCeleb1-O, outperforming ECAPA-TDNN.
/// </para>
/// <para>
/// <b>For Beginners:</b> TitaNet is NVIDIA's advanced voice fingerprinting model. It uses
/// efficient convolutions to process speech and creates a compact embedding that uniquely
/// identifies a speaker. It comes in three sizes: Small (S), Medium (M), and Large (L).
/// </para>
/// </remarks>
public class TitaNetOptions : ModelOptions, IConfigurationCopyCompletion
{
    /// <summary>Keeps widths that follow the variant following it on a copy.</summary>
    void IConfigurationCopyCompletion.CompleteConfigurationCopy(object source)
    {
        if (source is not TitaNetOptions other) return;
        _encoderDim = other._encoderDim;
        _epilogDim = other._epilogDim;
    }

    #region Audio Preprocessing

    /// <summary>
    /// Gets or sets the expected audio sample rate in Hz.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only the features of a recording read it; Predict and Train take features. TitaNetPaperTests.AudioOptions_ChangeTheVoicePrint checks it.")]
    [AiDotNet.Attributes.PaperDefault(16000, Source = "NeMo's titanet-large.yaml.")]
    public int SampleRate { get; set; } = 16000;

    /// <summary>
    /// Gets or sets the number of mel filterbank channels.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(80, Source = "NeMo's titanet-large.yaml.")]
    public int NumMels { get; set; } = 80;

    /// <summary>
    /// Gets or sets the FFT window size in samples.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only the features of a recording read it; Predict and Train take features. TitaNetPaperTests.AudioOptions_ChangeTheVoicePrint checks it.")]
    [AiDotNet.Attributes.PaperDefault(512, Source = "NeMo's titanet-large.yaml.")]
    public int FftSize { get; set; } = 512;

    /// <summary>
    /// Gets or sets the hop length between frames in samples.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only the features of a recording read it; Predict and Train take features. TitaNetPaperTests.AudioOptions_ChangeTheVoicePrint checks it.")]
    public int HopLength { get; set; } = 160;

    #endregion

    #region Encoder Architecture

    /// <summary>
    /// Gets or sets the model variant (S, M, or L).
    /// </summary>
    /// <remarks>
    /// <para>
    /// The variant sets <see cref="EncoderDim"/> and <see cref="EpilogDim"/> unless they are set themselves:
    /// - "S" (Small): 256 and 1536
    /// - "M" (Medium): 512 and 3072
    /// - "L" (Large): 1024 and 3072
    /// </para>
    /// </remarks>
    public string Variant { get; set; } = "L";

    /// <summary>
    /// Gets or sets the filters of the prolog and the residual blocks. Follows <see cref="Variant"/> until it is set.
    /// </summary>
    public int EncoderDim
    {
        get => _encoderDim ?? (Variant switch { "S" => 256, "M" => 512, _ => 1024 });
        set => _encoderDim = value;
    }

    private int? _encoderDim;

    /// <summary>
    /// Gets or sets the filters of the epilog, whose output is pooled over time. Follows <see cref="Variant"/> until it
    /// is set.
    /// </summary>
    public int EpilogDim
    {
        get => _epilogDim ?? (Variant == "S" ? 1536 : 3072);
        set => _epilogDim = value;
    }

    private int? _epilogDim;

    /// <summary>
    /// Gets or sets the number of residual blocks between the prolog and the epilog (3 in the paper), each of
    /// three separable convolutions.
    /// </summary>
    public int NumEncoderBlocks { get; set; } = 3;

    /// <summary>
    /// Gets or sets the prolog's kernel size (3 in the paper). Each residual block's kernel is 4 wider than the one
    /// before: 7, 11 and 15.
    /// </summary>
    public int ConvKernelSize { get; set; } = 3;

    /// <summary>
    /// Gets or sets the SE (Squeeze-Excitation) reduction ratio.
    /// </summary>
    public int SEReductionRatio { get; set; } = 8;

    #endregion

    #region Embedding

    /// <summary>
    /// Gets or sets the output embedding dimension.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(192, Source = "NeMo's titanet-large.yaml.")]
    public int EmbeddingDim { get; set; } = 192;

    /// <summary>
    /// Gets or sets the attentive statistics pooling hidden dimension.
    /// </summary>
    public int AttentivePoolingDim { get; set; } = 128;

    #endregion

    #region Verification

    /// <summary>
    /// Gets or sets the default cosine similarity threshold for verification.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only verification reads it; Predict and Train stop at the embedding. TitaNetPaperTests.AudioOptions_ChangeTheVoicePrint checks it.")]
    public double DefaultThreshold { get; set; } = 0.6;

    /// <summary>
    /// Gets or sets the minimum audio duration in seconds for reliable embedding.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Reported to callers as MinimumDurationSeconds; no computation reads it. TitaNetPaperTests.AudioOptions_ChangeTheVoicePrint checks it.")]
    public double MinDurationSeconds { get; set; } = 0.5;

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
    /// Gets or sets the peak learning rate for training (0.08 in the paper).
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(0.08, Source = "NeMo's titanet-large.yaml.")]
    public double LearningRate { get; set; } = 0.08;

    /// <summary>
    /// Gets or sets the weight decay for regularization.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(2e-4, Source = "NeMo's titanet-large.yaml.")]
    public double WeightDecay { get; set; } = 2e-4;

    /// <summary>
    /// Gets or sets the dropout rate in the residual blocks (0.1 in NeMo's recipe).
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(0.1, Source = "NeMo's titanet-large.yaml.")]
    public double DropoutRate { get; set; } = 0.1;

    #endregion
}
