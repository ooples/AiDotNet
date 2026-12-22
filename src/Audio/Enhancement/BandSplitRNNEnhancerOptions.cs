using AiDotNet.Models.Options;
using AiDotNet.Onnx;

namespace AiDotNet.Audio.Enhancement;

/// <summary>
/// Configuration options for the Band-Split RNN enhancement model.
/// </summary>
/// <remarks>
/// <para>
/// Band-split RNN speech enhancement (Yu et al., 2023) splits the complex spectrogram of noisy speech into bands, narrow at low
/// frequencies and wide at high ones, models them with alternating LSTMs over time and over the bands, and writes a complex
/// mask and a spectrogram that is added to the masked one. The defaults are the paper's offline 16 kHz model.
/// </para>
/// <para>
/// <b>For Beginners:</b> Imagine you're in a noisy room trying to hear someone speak.
/// Band-Split RNN works like having multiple specialized listeners, each focused on a
/// different pitch range (bass, midrange, treble). Each listener cleans up their range,
/// and then they combine their results. This divide-and-conquer approach works very well
/// because different types of noise affect different frequency ranges.
/// </para>
/// </remarks>
public class BandSplitRNNEnhancerOptions : ModelOptions, IConfigurationCopyCompletion
{
    /// <summary>Initializes options with the published 16 kHz configuration.</summary>
    public BandSplitRNNEnhancerOptions()
    {
    }

    /// <summary>Initializes a new instance by deep-copying all enhancer settings.</summary>
    public BandSplitRNNEnhancerOptions(BandSplitRNNEnhancerOptions other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        SampleRate = other.SampleRate;
        FFTSize = other.FFTSize;
        HopLength = other.HopLength;
        SegmentSeconds = other.SegmentSeconds;
        SegmentOverlap = other.SegmentOverlap;
        Variant = other.Variant;
        FusionDim = other.FusionDim;
        BandRnnHiddenSize = other.BandRnnHiddenSize;
        NumRnnLayers = other.NumRnnLayers;
        MaskHiddenDim = other.MaskHiddenDim;
        ModelPath = other.ModelPath;
        OnnxOptions = new OnnxModelOptions(other.OnnxOptions);
        LearningRate = other.LearningRate;
        CopyFollowers(other);
#pragma warning disable CS0618 // Copied for callers that still read them.
        NumBands = other.NumBands;
        DropoutRate = other.DropoutRate;
#pragma warning restore CS0618
    }

    /// <summary>Keeps sizes that follow other options following them on a copy.</summary>
    void IConfigurationCopyCompletion.CompleteConfigurationCopy(object source)
    {
        if (source is BandSplitRNNEnhancerOptions other) CopyFollowers(other);
    }

    private void CopyFollowers(BandSplitRNNEnhancerOptions other)
    {
        _numFreqBins = other._numFreqBins;
        BandWidths = (int[]?)other.BandWidths?.Clone();
    }

    #region Audio

    /// <summary>Gets or sets the expected audio sample rate in Hz. It places the bands.</summary>
    public int SampleRate { get; set; } = 16000;

    /// <summary>Gets or sets the STFT window length in samples: 512, or 32 ms. The transform is the next power of two.</summary>
    public int FFTSize { get; set; } = 512;

    /// <summary>Gets or sets the number of samples between successive STFT frames: 128, or 8 ms.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only enhancing a recording reads it; Predict and Train take spectrograms. BandSplitRNNEnhancerPaperTests.AudioOptions_ChangeTheEnhancement checks it.")]
    public int HopLength { get; set; } = 128;

    /// <summary>Gets or sets the number of frequency bins. Follows <see cref="FFTSize"/> until it is set.</summary>
    public int NumFreqBins
    {
        get
        {
            if (_numFreqBins is int bins) return bins;
            int transform = 1;
            while (transform < FFTSize) transform *= 2;
            return (transform / 2) + 1;
        }
        set => _numFreqBins = value;
    }

    private int? _numFreqBins;

    /// <summary>Gets or sets the length, in seconds, of the pieces a recording is enhanced in: the paper's training length.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only enhancing a recording reads it; Predict and Train take spectrograms. BandSplitRNNEnhancerPaperTests.AudioOptions_ChangeTheEnhancement checks it.")]
    public double SegmentSeconds { get; set; } = 6;

    /// <summary>Gets or sets the share of a piece that the next one repeats, from 0 up to 1. Overlaps are averaged.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only enhancing a recording reads it; Predict and Train take spectrograms. BandSplitRNNEnhancerPaperTests.AudioOptions_ChangeTheEnhancement checks it.")]
    public double SegmentOverlap { get; set; } = 0.5;

    #endregion

    #region Architecture

    /// <summary>Gets or sets the size in the name of the ONNX model to download ("small", "medium", or "large"). It does not
    /// change the native network.</summary>
    public string Variant { get; set; } = "medium";

    /// <summary>Gets or sets how many frequencies each band has. Until it is set, the paper's bands: twenty of 200 Hz, six of
    /// 500 Hz and seven of 2 kHz, as many as the sample rate holds, and one for what is left.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("The widths must add up to the spectrogram's frequencies, which the harness does not know. BandSplitRNNEnhancerPaperTests.Spectrograms_MatchTheReference checks it.")]
    public int[]? BandWidths { get; set; }

    internal int[] ResolvedBandWidths => BandWidths
        ?? SourceSeparation.BandSplitRNNNetworkLayer<double>.WidthsFor(new[] { (200, 20), (500, 6), (2000, 7) }, SampleRate, NumFreqBins);

    /// <summary>Gets or sets a value the bands set.</summary>
    [Obsolete("The bands differ in width; use BandWidths. This value is ignored.")]
    public int NumBands { get; set; } = 24;

    /// <summary>Gets or sets the width of a band's vector (96 in the paper's 48 kHz model).</summary>
    public int FusionDim { get; set; } = 128;

    /// <summary>Gets or sets the units, in each direction, of the LSTMs over the frames and over the bands.</summary>
    public int BandRnnHiddenSize { get; set; } = 192;

    /// <summary>Gets or sets the number of LSTM pairs: one over the frames and one over the bands each.</summary>
    public int NumRnnLayers { get; set; } = 6;

    /// <summary>Gets or sets the hidden width of the networks that write the masks and the added spectrogram.</summary>
    public int MaskHiddenDim { get; set; } = 384;

    #endregion

    #region Model Loading

    /// <summary>Gets or sets the path to the ONNX model file.</summary>
    public string? ModelPath { get; set; }

    /// <summary>Gets or sets the ONNX runtime options.</summary>
    public OnnxModelOptions OnnxOptions { get; set; } = new();

    #endregion

    #region Training

    /// <summary>Gets or sets the learning rate.</summary>
    public double LearningRate { get; set; } = 1e-3;

    /// <summary>Gets or sets a value the published network does not have.</summary>
    [Obsolete("Band-split RNN has no dropout. This value is ignored.")]
    public double DropoutRate { get; set; } = 0.1;

    #endregion
}
