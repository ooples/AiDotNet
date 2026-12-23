using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Onnx;

namespace AiDotNet.Audio.Enhancement;

/// <summary>
/// Configuration options for the FRCRN (Frequency Recurrence CRN) model.
/// </summary>
/// <remarks>
/// <para>
/// FRCRN (Zhao et al., ICASSP 2022, Alibaba DAMO Academy) uses frequency recurrence to
/// model spectral correlations and complex spectral mapping. It won 1st place in the
/// ICASSP 2022 DNS Challenge non-personalized track with superior noise suppression while
/// preserving speech quality.
/// </para>
/// <para>
/// <b>For Beginners:</b> FRCRN uses a clever trick: it processes audio frequencies in
/// sequence (low to high) like reading a book, so each frequency knows about its neighbors.
/// This helps it distinguish speech from noise because speech frequencies are correlated
/// (they appear together), while noise frequencies are more random.
/// </para>
/// </remarks>
public class FRCRNOptions : ModelOptions, IConfigurationCopyCompletion
{
    /// <inheritdoc />
    void IConfigurationCopyCompletion.CompleteConfigurationCopy(object source)
    {
        // Follows FFTSize until it is set.
        if (source is FRCRNOptions other) _numFreqBins = other._numFreqBins;
    }

    #region Audio

    /// <summary>Gets or sets the expected audio sample rate in Hz.</summary>
    [AiDotNet.Attributes.PaperDefault(16000, Source = "The released FRCRN_SE_16K configuration (modelscope/ClearerVoice-Studio).")]
    [AiDotNet.Attributes.OptionBehaviourExempt("Only a stream reads it: a chunk is enhanced with the second before it. FRCRNPaperTests.SampleRate_SetsHowMuchAStreamRemembers checks it.")]
    public int SampleRate { get; set; } = 16000;

    /// <summary>Gets or sets the FFT size.</summary>
    [AiDotNet.Attributes.PaperDefault(640, Source = "The released FRCRN_SE_16K configuration (modelscope/ClearerVoice-Studio).")]
    public int FFTSize { get; set; } = 640;

    /// <summary>Gets or sets the hop length.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only the training loss and enhancing a recording read it. FRCRNPaperTests.AudioOptions_ChangeTheEnhancement checks it.")]
    [AiDotNet.Attributes.PaperDefault(320, Source = "The released FRCRN_SE_16K configuration (modelscope/ClearerVoice-Studio).")]
    public int HopLength { get; set; } = 320;

    #endregion

    #region Architecture

    /// <summary>Gets or sets the model variant ("base" or "large").</summary>
    public string Variant { get; set; } = "base";

    /// <summary>Gets or sets the complex channels of every hidden layer.</summary>
    public int EncoderChannels { get; set; } = 128;

    /// <summary>Gets or sets the blocks in each encoder and decoder. Each halves the frequencies.</summary>
    public int NumStages { get; set; } = 7;

    /// <summary>Gets or sets the hidden units of the memory networks, which FRCRN has in place of LSTMs.</summary>
    public int LstmHiddenSize { get; set; } = 128;

    /// <summary>Gets or sets the number of frequency bins. It follows <see cref="FFTSize"/> until it is set.</summary>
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
    [AiDotNet.Attributes.PaperDefault(1e-3, Source = "The released FRCRN_SE_16K configuration (modelscope/ClearerVoice-Studio).")]
    public double LearningRate { get; set; } = 1e-3;

    #endregion
}
