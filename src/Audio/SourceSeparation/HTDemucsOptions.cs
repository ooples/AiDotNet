using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Onnx;

namespace AiDotNet.Audio.SourceSeparation;

/// <summary>
/// Configuration options for the HTDemucs (Hybrid Transformer Demucs) model.
/// </summary>
/// <remarks>
/// <para>
/// HTDemucs (Rouard et al., ICASSP 2023) is Meta's hybrid architecture combining a temporal
/// convolutional encoder with cross-domain Transformer attention. It operates on both waveform
/// and spectrogram simultaneously, achieving 9.0 dB SDR on MUSDB18-HQ.
/// </para>
/// <para>
/// <b>For Beginners:</b> HTDemucs is Meta's best music separator. It works in two ways at once:
/// one path processes the raw audio waves, another processes the frequency picture (spectrogram).
/// A Transformer helps both paths share information, giving the best of both worlds.
/// </para>
/// </remarks>
public class HTDemucsOptions : ModelOptions, IConfigurationCopyCompletion
{
    /// <inheritdoc />
    void IConfigurationCopyCompletion.CompleteConfigurationCopy(object source)
    {
        // Follows FftSize until it is set.
        if (source is HTDemucsOptions other) _hopLength = other._hopLength;
    }

    #region Audio Preprocessing

    /// <summary>Gets or sets the sample rate, in Hz, that input audio is expected at.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only separating a recording reads it; Predict and Train take whole pieces. HTDemucsPaperTests.Separation_JoinsPieces checks it.")]
    public int SampleRate { get; set; } = 44100;
    /// <summary>Gets or sets the length of the spectrogram's frames in samples: a power of two.</summary>
    public int FftSize { get; set; } = 4096;
    /// <summary>Gets or sets the number of samples between frames. HTDemucs needs a quarter of <see cref="FftSize"/>, which is the default.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only a quarter of FftSize is valid. HTDemucsPaperTests.HopLength_IsAQuarterOfTheTransform checks it.")]
    public int HopLength
    {
        get => _hopLength ?? (FftSize / 4);
        set => _hopLength = value;
    }

    private int? _hopLength;
    /// <summary>Gets or sets the number of frequency bins per STFT frame (FftSize / 2 + 1).</summary>
    [Obsolete("The number of frequencies follows from FftSize. This value is ignored.")]
    public int NumFreqBins { get; set; } = 2049;
    /// <summary>Gets or sets the audio channels of a recording: 2 for stereo.</summary>
    public int NumChannels { get; set; } = 2;

    #endregion

    #region Encoder Architecture

    /// <summary>
    /// Gets or sets the channels of every encoder level, at most four. The decoder has the same in reverse.
    /// </summary>
    public int[] EncoderChannels { get; set; } = [48, 96, 192, 384];

    /// <summary>
    /// Gets or sets the kernel size of the levels of both branches: samples of the recording, or frequencies.
    /// </summary>
    public int TemporalKernelSize { get; set; } = 8;

    /// <summary>
    /// Gets or sets the stride of those levels.
    /// </summary>
    public int TemporalStride { get; set; } = 4;

    /// <summary>
    /// Gets or sets how many times fewer channels the residual branches have inside.
    /// </summary>
    public int ResidualCompression { get; set; } = 8;

    /// <summary>
    /// Gets or sets the number of residual branches in a level.
    /// </summary>
    public int ResidualDepth { get; set; } = 2;

    /// <summary>
    /// Gets or sets whether the decoder levels have residual branches too, as in the weights the authors released.
    /// </summary>
    public bool DecoderResidualBranches { get; set; }

    #endregion

    #region Transformer

    /// <summary>Gets or sets the number of transformer layers of each branch. Every second one attends to the other branch.</summary>
    public int NumTransformerLayers { get; set; } = 5;
    /// <summary>Gets or sets the width of the transformer. If it differs from the last encoder level, as in the released weights (512), linear layers convert between them.</summary>
    public int TransformerDim { get; set; } = 384;
    /// <summary>Gets or sets the number of heads in each attention layer.</summary>
    public int NumAttentionHeads { get; set; } = 8;
    /// <summary>Gets or sets the dropout probability of the native layers during training.</summary>
    public double DropoutRate { get; set; } = 0.0;

    #endregion

    #region Separation

    /// <summary>Gets or sets the names of the separated stems, in output order.</summary>
    public string[] Sources { get; set; } = ["drums", "bass", "other", "vocals"];
    /// <summary>Gets or sets the number of stems the model separates.</summary>
    public int NumStems { get; set; } = 4;

    /// <summary>Gets or sets the length of the pieces a recording is separated in, in seconds. The authors train on 7.8 seconds.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only separating a recording reads it; Predict and Train take whole pieces. HTDemucsPaperTests.Separation_JoinsPieces checks it.")]
    public double SegmentSeconds { get; set; } = 7.8;

    /// <summary>Gets or sets the share of a piece that the next one repeats, from 0 up to 1. Overlapping pieces fade into each other.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only separating a recording reads it; Predict and Train take whole pieces. HTDemucsPaperTests.Separation_JoinsPieces checks it.")]
    public double SegmentOverlap { get; set; } = 0.25;

    #endregion

    #region Model Loading

    /// <summary>Gets or sets the path of the pretrained ONNX model. The ONNX constructor sets it from its modelPath argument; setting it here does not load a model.</summary>
    public string? ModelPath { get; set; }
    /// <summary>Gets or sets the ONNX Runtime settings used when the model is loaded from an ONNX file.</summary>
    public OnnxModelOptions OnnxOptions { get; set; } = new();

    #endregion

    #region Training

    /// <summary>
    /// Gets or sets the learning rate. The paper trains with 3e-4 and fine-tunes with 1e-4.
    /// </summary>
    public double LearningRate { get; set; } = 3e-4;
    /// <summary>Gets or sets the weight decay. The paper trains without.</summary>
    public double WeightDecay { get; set; } = 0.0;

    #endregion
}
