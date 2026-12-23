using AiDotNet.Models.Options;
using AiDotNet.Onnx;

namespace AiDotNet.Audio.Classification;

/// <summary>
/// Configuration options for the FDY-SED (Frequency Dynamic Sound Event Detection) model.
/// </summary>
/// <remarks>
/// <para>
/// FDY-SED (Nam et al., ICASSP 2022) introduces frequency-dynamic convolutions for sound event
/// detection, where convolution kernels are dynamically generated based on the frequency band being
/// processed. This allows the model to apply different processing strategies to different frequency
/// ranges (e.g., bass frequencies need different patterns than treble). FDY-SED achieves DCASE
/// challenge-winning results on the DESED dataset for domestic sound event detection.
/// </para>
/// <para>
/// <b>For Beginners:</b> FDY-SED is like having a team of specialized listeners, where each
/// listener is an expert at hearing different pitch ranges:
///
/// - One listener is good at hearing low rumbles (bass) like washing machines or traffic
/// - Another is good at mid-range sounds like speech or dog barks
/// - Another specializes in high-pitched sounds like bird chirps or alarms
///
/// Instead of using the same "ear" for all frequencies (like a standard CNN), FDY-SED adapts
/// its filters based on which frequency range it's analyzing. This makes it more accurate at
/// detecting sounds that have very different spectral characteristics.
/// </para>
/// </remarks>
public class FDYSEDOptions : ModelOptions
{
    #region Audio Preprocessing

    /// <summary>Gets or sets the audio sample rate in Hz.</summary>
    public int SampleRate { get; set; } = 16000;

    /// <summary>Gets or sets the FFT window size.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only features of a recording read it. FDYSEDPaperTests.AudioOptions_ChangeTheFeatures checks it.")]
    [AiDotNet.Attributes.PaperDefault(2048, Source = "The authors' config.yaml (frednam93/FDY-SED).")]
    public int FftSize { get; set; } = 2048;

    /// <summary>Gets or sets the hop length between FFT frames.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only features of a recording read it. FDYSEDPaperTests.AudioOptions_ChangeTheFeatures checks it.")]
    [AiDotNet.Attributes.PaperDefault(256, Source = "The authors' config.yaml (frednam93/FDY-SED).")]
    public int HopLength { get; set; } = 256;

    /// <summary>Gets or sets the number of mel filterbank channels.</summary>
    [AiDotNet.Attributes.PaperDefault(128, Source = "The authors' config.yaml (frednam93/FDY-SED).")]
    public int NumMels { get; set; } = 128;

    /// <summary>Gets or sets the minimum frequency for mel filterbank.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only features of a recording read it. FDYSEDPaperTests.AudioOptions_ChangeTheFeatures checks it.")]
    [AiDotNet.Attributes.PaperDefault(0, Source = "The authors' config.yaml (frednam93/FDY-SED).")]
    public int FMin { get; set; } = 0;

    /// <summary>Gets or sets the maximum frequency for mel filterbank.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only features of a recording read it. FDYSEDPaperTests.AudioOptions_ChangeTheFeatures checks it.")]
    [AiDotNet.Attributes.PaperDefault(8000, Source = "The authors' config.yaml (frednam93/FDY-SED).")]
    public int FMax { get; set; } = 8000;

    #endregion

    #region FDY Architecture

    /// <summary>Gets or sets the model variant ("small", "base", "large").</summary>
    public string Variant { get; set; } = "base";

    /// <summary>Gets or sets the number of channels of each convolution block.</summary>
    /// <remarks>Every block halves the mel bands, so seven of them turn 128 bands into one.</remarks>
    public int[] CNNChannels { get; set; } = [32, 64, 128, 256, 256, 256, 256];

    /// <summary>Gets or sets how many blocks, from the first on, also halve the number of frames.</summary>
    public int NumTimePoolings { get; set; } = 2;

    /// <summary>Gets or sets the number of basis kernels in a frequency dynamic convolution.</summary>
    /// <remarks>
    /// <para>Every frequency mixes these kernels into one of its own.</para>
    /// </remarks>
    public int NumFrequencyGroups { get; set; } = 4;

    /// <summary>Gets or sets what the scores of the basis kernels are divided by before the softmax.</summary>
    /// <remarks>
    /// <para>A high temperature keeps the shares alike, so that every kernel trains.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(31.0, Source = "The authors' config.yaml (frednam93/FDY-SED).")]
    public double AttentionTemperature { get; set; } = 31;

    /// <summary>Gets or sets the number of units of the recurrent layers in each direction.</summary>
    [AiDotNet.Attributes.PaperDefault(256, Source = "The authors' config.yaml (frednam93/FDY-SED).")]
    public int RNNHiddenSize { get; set; } = 256;

    /// <summary>Gets or sets the number of RNN layers.</summary>
    [AiDotNet.Attributes.PaperDefault(2, Source = "The authors' config.yaml (frednam93/FDY-SED).")]
    public int NumRNNLayers { get; set; } = 2;

    #endregion

    #region Detection

    /// <summary>Gets or sets the confidence threshold for event detection.</summary>
    public double Threshold { get; set; } = 0.3;

    /// <summary>Gets or sets the window size in seconds for detection.</summary>
    public double DetectionWindowSize { get; set; } = 10.0;

    /// <summary>Gets or sets the window overlap ratio (0-1).</summary>
    public double WindowOverlap { get; set; } = 0.5;

    /// <summary>Gets or sets how many frames of the network's output the median filter reads that removes short gaps and short events.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only detecting events reads it. FDYSEDPaperTests.MedianFilter_IgnoresShortChanges checks it.")]
    public int MedianFilterFrames { get; set; } = 5;

    /// <summary>Gets or sets custom event labels. If null, uses AudioSet-527 labels.</summary>
    public string[]? CustomLabels { get; set; }

    #endregion

    #region Model Loading

    /// <summary>Gets or sets the path to a pre-trained ONNX model file.</summary>
    public string? ModelPath { get; set; }

    /// <summary>Gets or sets ONNX runtime options.</summary>
    public OnnxModelOptions OnnxOptions { get; set; } = new();

    #endregion

    #region Training

    /// <summary>Gets or sets the learning rate.</summary>
    public double LearningRate { get; set; } = 1e-3;

    /// <summary>Gets or sets the dropout rate.</summary>
    [AiDotNet.Attributes.PaperDefault(0.5, Source = "The authors' config.yaml (frednam93/FDY-SED).")]
    public double DropoutRate { get; set; } = 0.5;

    /// <summary>Gets or sets how far labels move from 0 and 1 toward one half in training.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("A rebuilt model keeps the loss it was given. FDYSEDPaperTests.LabelSmoothing_MovesTheLabels checks it.")]
    public double LabelSmoothing { get; set; } = 0.0;

    #endregion
}
