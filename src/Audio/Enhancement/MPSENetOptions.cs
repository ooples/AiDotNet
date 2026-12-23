using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Onnx;

namespace AiDotNet.Audio.Enhancement;

/// <summary>
/// Configuration options for the MP-SENet (Multi-Path Speech Enhancement Network) model.
/// </summary>
/// <remarks>
/// <para>
/// MP-SENet (Lu et al., 2023) predicts both magnitude and phase of the complex spectrogram
/// using parallel magnitude and phase estimation paths with a cross-domain fusion module.
/// It achieves PESQ 3.60 on VoiceBank+DEMAND, surpassing prior single-channel methods.
/// </para>
/// <para>
/// <b>For Beginners:</b> Sound has two components: loudness (magnitude) and timing (phase).
/// Most enhancers only fix loudness and leave timing alone, which limits quality.
/// MP-SENet fixes both simultaneously using two parallel paths that share information,
/// leading to cleaner and more natural-sounding audio.
/// </para>
/// </remarks>
public class MPSENetOptions : ModelOptions, IConfigurationCopyCompletion
{
    /// <inheritdoc />
    void IConfigurationCopyCompletion.CompleteConfigurationCopy(object source)
    {
        // Sizes that follow another option until they are set.
        if (source is MPSENetOptions other)
        {
            _numFreqBins = other._numFreqBins;
            _feedForwardDim = other._feedForwardDim;
        }
    }

    #region Audio

    /// <summary>Gets or sets the expected audio sample rate in Hz.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only enhancing a recording reads it; Predict takes spectrograms. MPSENetPaperTests.AudioOptions_ChangeTheEnhancement checks it.")]
    [AiDotNet.Attributes.PaperDefault(16000, Source = "The authors' config.json (yxlu-0102/MP-SENet).")]
    public int SampleRate { get; set; } = 16000;

    /// <summary>Gets or sets the FFT size for STFT computation.</summary>
    [AiDotNet.Attributes.PaperDefault(400, Source = "The authors' config.json (yxlu-0102/MP-SENet).")]
    public int FFTSize { get; set; } = 400;

    /// <summary>Gets or sets the hop length for STFT computation.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only the training loss and enhancing a recording read it. MPSENetPaperTests.AudioOptions_ChangeTheEnhancement checks it.")]
    [AiDotNet.Attributes.PaperDefault(100, Source = "The authors' config.json (yxlu-0102/MP-SENet).")]
    public int HopLength { get; set; } = 100;

    /// <summary>
    /// Gets or sets the power magnitudes are raised to before the network, 0.3 in the paper.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> A power below 1 brings loud and quiet sounds closer together, so the network does not neglect the quiet ones.</para>
    /// </remarks>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only the training loss and enhancing a recording read it. MPSENetPaperTests.AudioOptions_ChangeTheEnhancement checks it.")]
    [AiDotNet.Attributes.PaperDefault(0.3, Source = "The authors' config.json (yxlu-0102/MP-SENet).")]
    public double PowerLawCompressionExponent { get; set; } = 0.3;

    /// <summary>
    /// Gets or sets the most seconds the network sees at once. Longer recordings are cleaned in pieces of this length.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Memory grows with the square of this length, because every moment is compared with every other.</para>
    /// </remarks>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only enhancing a recording reads it; Predict takes spectrograms. MPSENetPaperTests.AudioOptions_ChangeTheEnhancement checks it.")]
    public double SegmentSeconds { get; set; } = 16;

    #endregion

    #region Architecture

    /// <summary>Gets or sets the model variant ("small" or "large").</summary>
    public string Variant { get; set; } = "large";

    /// <summary>
    /// Gets or sets the channels of every hidden layer.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(64, Source = "The authors' config.json (yxlu-0102/MP-SENet).")]
    public int HiddenDim { get; set; } = 64;

    /// <summary>
    /// Gets or sets the number of two-stage transformer blocks, each along time and along frequency.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(4, Source = "The authors' config.json (yxlu-0102/MP-SENet).")]
    public int NumLayers { get; set; } = 4;

    /// <summary>Gets or sets the number of attention heads.</summary>
    public int NumAttentionHeads { get; set; } = 4;

    /// <summary>
    /// Gets or sets the GRU units in each direction of a feed-forward network. It follows <see cref="HiddenDim"/> at twice its size until it is set.
    /// </summary>
    public int FeedForwardDim
    {
        get => _feedForwardDim ?? 2 * HiddenDim;
        set => _feedForwardDim = value;
    }

    private int? _feedForwardDim;

    /// <summary>
    /// Gets or sets the number of frequency bins. It follows <see cref="FFTSize"/> until it is set.
    /// </summary>
    public int NumFreqBins
    {
        get => _numFreqBins ?? ((FFTSize / 2) + 1);
        set => _numFreqBins = value;
    }

    private int? _numFreqBins;

    #endregion

    #region Model Loading

    /// <summary>Gets or sets the path to the ONNX model file.</summary>
    public string? ModelPath { get; set; }

    /// <summary>Gets or sets the ONNX runtime options.</summary>
    public OnnxModelOptions OnnxOptions { get; set; } = new();

    #endregion

    #region Training

    /// <summary>Gets or sets the learning rate.</summary>
    [AiDotNet.Attributes.PaperDefault(5e-4, Source = "The authors' config.json (yxlu-0102/MP-SENet).")]
    public double LearningRate { get; set; } = 5e-4;

    /// <summary>Gets or sets the dropout rate.</summary>
    public double DropoutRate { get; set; }

    #endregion
}
