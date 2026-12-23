using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Onnx;

namespace AiDotNet.Audio.Enhancement;

/// <summary>
/// Configuration options for the TF-GridNet (Time-Frequency GridNet) speech enhancement model.
/// </summary>
/// <remarks>
/// <para>
/// TF-GridNet (Wang et al., ICASSP 2023) applies alternating attention along the time and frequency
/// axes in a grid pattern, achieving state-of-the-art performance. On the WSJ0-2mix benchmark it
/// reaches 23.4 dB SI-SNRi, and on DNS Challenge 2020 it achieves PESQ 3.41.
/// </para>
/// <para>
/// <b>For Beginners:</b> TF-GridNet processes audio like reading a grid:
/// <list type="number">
/// <item>Audio is represented as a time-frequency grid (spectrogram)</item>
/// <item>The network looks across time (left-right) to track how sounds change</item>
/// <item>Then it looks across frequency (up-down) to understand the harmonic structure</item>
/// <item>By alternating these views, it builds a complete understanding of the audio</item>
/// </list>
/// Imagine cleaning a dirty photo by first cleaning each row, then each column,
/// and repeating - that is how TF-GridNet cleans audio.
/// </para>
/// <para>
/// <b>References:</b>
/// <list type="bullet">
/// <item>Paper: "TF-GridNet: Making Time-Frequency Domain Models Great Again" (Wang et al., ICASSP 2023)</item>
/// <item>Repository: https://github.com/espnet/espnet</item>
/// </list>
/// </para>
/// </remarks>
public class TFGridNetOptions : ModelOptions, IConfigurationCopyCompletion
{
    /// <inheritdoc />
    void IConfigurationCopyCompletion.CompleteConfigurationCopy(object source)
    {
        // Follows FftSize until it is set.
        if (source is TFGridNetOptions other) _numFreqBins = other._numFreqBins;
    }

    #region Audio Preprocessing

    /// <summary>
    /// Gets or sets the audio sample rate in Hz.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only a stream reads it: a chunk is enhanced with the second before it. TFGridNetPaperTests.SampleRate_SetsHowMuchAStreamRemembers checks it.")]
    public int SampleRate { get; set; } = 16000;

    /// <summary>
    /// Gets or sets the FFT window size.
    /// </summary>
    public int FftSize { get; set; } = 512;

    /// <summary>
    /// Gets or sets the hop length between frames.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only the training loss and enhancing a recording read it. TFGridNetPaperTests.AudioOptions_ChangeTheEnhancement checks it.")]
    public int HopLength { get; set; } = 128;

    /// <summary>
    /// Gets or sets the number of frequency bins.
    /// </summary>
    /// <remarks>It follows <see cref="FftSize"/> until it is set.</remarks>
    public int NumFreqBins
    {
        get => _numFreqBins ?? ((FftSize / 2) + 1);
        set => _numFreqBins = value;
    }

    private int? _numFreqBins;

    #endregion

    #region Grid Architecture

    /// <summary>
    /// Gets or sets the number of grid blocks. Each runs over the frequencies, over the frames, and compares whole frames.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(6, Source = "ESPnet's TFGridNet separator, by the paper's authors.")]
    public int NumBlocks { get; set; } = 6;

    /// <summary>
    /// Gets or sets the number of attention heads.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(4, Source = "ESPnet's TFGridNet separator, by the paper's authors.")]
    public int NumAttentionHeads { get; set; } = 4;

    /// <summary>
    /// Gets or sets the LSTM hidden size for intra-frame (frequency) processing.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(192, Source = "ESPnet's TFGridNet separator, by the paper's authors.")]
    public int IntraFrameHiddenSize { get; set; } = 192;

    /// <summary>
    /// Gets or sets the LSTM hidden size for inter-frame (time) processing.
    /// </summary>
    public int InterFrameHiddenSize { get; set; } = 192;

    /// <summary>
    /// Gets or sets the embedding dimension for each T-F bin.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(48, Source = "ESPnet's TFGridNet separator, by the paper's authors.")]
    public int EmbeddingDim { get; set; } = 48;

    /// <summary>
    /// Gets or sets the approximate width of an attention head's queries and keys. Every frequency gets its share, rounded up.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(512, Source = "ESPnet's TFGridNet separator, by the paper's authors.")]
    public int AttentionDim { get; set; } = 512;

    /// <summary>
    /// Gets or sets how many neighboring frequencies, or frames, an LSTM reads at once.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(4, Source = "ESPnet's TFGridNet separator, by the paper's authors.")]
    public int WindowSize { get; set; } = 4;

    /// <summary>
    /// Gets or sets how far apart the LSTMs' windows are. Larger strides are faster and less accurate.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(1, Source = "ESPnet's TFGridNet separator, by the paper's authors.")]
    public int WindowStride { get; set; } = 1;

    #endregion

    #region Enhancement

    /// <summary>
    /// Gets or sets the enhancement strength (0.0 = no enhancement, 1.0 = maximum).
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only enhancing a recording reads it; Predict takes spectrograms. TFGridNetPaperTests.EnhancementStrength_MixesTheRecordingIn checks it.")]
    public double EnhancementStrength { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets the number of sources (1 for enhancement, 2 to 6 for separation). Predictions hold the real and imaginary parts of each in turn; enhancing a recording returns the first.
    /// </summary>
    public int NumSources { get; set; } = 1;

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
    public double LearningRate { get; set; } = 1e-3;

    /// <summary>
    /// Gets or sets the weight decay for regularization.
    /// </summary>
    public double WeightDecay { get; set; } = 0.0;

    #endregion
}
