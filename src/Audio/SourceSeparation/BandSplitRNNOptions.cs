using AiDotNet.Models.Options;
using AiDotNet.Onnx;

namespace AiDotNet.Audio.SourceSeparation;

/// <summary>
/// Configuration options for the BandSplitRNN source separation model.
/// </summary>
/// <remarks>
/// <para>
/// BandSplitRNN (Luo and Yu, 2023) splits a complex spectrogram into bands of frequencies chosen for the wanted instrument,
/// models them with alternating LSTMs over time and over the bands, and writes a complex mask per band. As in the paper,
/// every source has a network of its own.
/// </para>
/// <para>
/// <b>For Beginners:</b> BandSplitRNN works like a team of specialists: each specialist listens to a
/// specific frequency range (e.g., bass frequencies, mid-range, treble), learns to identify what
/// belongs to each instrument in their range, and then they all compare notes to produce a consistent
/// separation across the full frequency spectrum. This "divide and share" approach works better than
/// trying to process all frequencies at once.
/// </para>
/// </remarks>
public class BandSplitRNNOptions : ModelOptions, IConfigurationCopyCompletion
{
    /// <summary>Initializes a new instance with the published defaults.</summary>
    public BandSplitRNNOptions()
    {
    }

    /// <summary>Initializes a new instance by copying from another.</summary>
    /// <param name="other">The options to copy.</param>
    public BandSplitRNNOptions(BandSplitRNNOptions other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        SampleRate = other.SampleRate;
        AudioChannels = other.AudioChannels;
        FftSize = other.FftSize;
        HopLength = other.HopLength;
        FusionDim = other.FusionDim;
        BandRnnHiddenSize = other.BandRnnHiddenSize;
        SequenceRnnHiddenSize = other.SequenceRnnHiddenSize;
        NumBandRnnLayers = other.NumBandRnnLayers;
        NumStems = other.NumStems;
        Sources = (string[])other.Sources.Clone();
        SegmentSeconds = other.SegmentSeconds;
        SegmentOverlap = other.SegmentOverlap;
        ModelPath = other.ModelPath;
        OnnxOptions = other.OnnxOptions;
        LearningRate = other.LearningRate;
        CopyFollowers(other);
#pragma warning disable CS0618 // Copied for callers that still read them.
        NumBands = other.NumBands;
        NumSequenceRnnLayers = other.NumSequenceRnnLayers;
        WeightDecay = other.WeightDecay;
        DropoutRate = other.DropoutRate;
#pragma warning restore CS0618
    }

    /// <summary>Keeps sizes that follow other options following them on a copy.</summary>
    void IConfigurationCopyCompletion.CompleteConfigurationCopy(object source)
    {
        if (source is BandSplitRNNOptions other) CopyFollowers(other);
    }

    private void CopyFollowers(BandSplitRNNOptions other)
    {
        _numFreqBins = other._numFreqBins;
        _maskHiddenDim = other._maskHiddenDim;
        BandWidths = (int[]?)other.BandWidths?.Clone();
    }

    #region Audio Preprocessing

    /// <summary>Gets or sets the sample rate, in Hz, that input audio is expected at. It places the bands.</summary>
    public int SampleRate { get; set; } = 44100;

    /// <summary>Gets or sets the number of audio channels the networks read and write (2 for stereo).</summary>
    public int AudioChannels { get; set; } = 2;

    /// <summary>Gets or sets the STFT window length in samples; the model rounds it up to a power of two.</summary>
    public int FftSize { get; set; } = 2048;

    /// <summary>Gets or sets the number of samples between successive STFT frames.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only separating a recording reads it; Predict and Train take spectrograms. BandSplitRNNPaperTests.AudioOptions_ChangeTheSeparation checks it.")]
    public int HopLength { get; set; } = 512;

    /// <summary>Gets or sets the number of frequency bins. Follows <see cref="FftSize"/> until it is set.</summary>
    public int NumFreqBins
    {
        get => _numFreqBins ?? ((AudioEngineOps.NextPowerOfTwo(FftSize) / 2) + 1);
        set => _numFreqBins = value;
    }

    private int? _numFreqBins;

    #endregion

    #region Bands

    /// <summary>Gets or sets how many frequencies each band has, for every source. Until it is set, each source has the
    /// paper's bands: 41 for vocals and other instruments, 30 for bass and 55 for drums.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("The widths must add up to the spectrogram's frequencies, which the harness does not know. BandSplitRNNPaperTests.Spectrograms_MatchTheReference checks it.")]
    public int[]? BandWidths { get; set; }

    /// <summary>The bands of a source: <see cref="BandWidths"/>, or the paper's at this sample rate and transform length.</summary>
    internal int[] BandWidthsFor(string source)
    {
        if (BandWidths is not null) return BandWidths;
        // Bandwidth in Hz and how many bands have it, from low to high; one more band takes what is left.
        var scheme = source.Trim().ToLowerInvariant() switch
        {
            "bass" => new[] { (50, 10), (100, 5), (500, 6), (1000, 4), (2000, 4) },
            "drums" or "drum" => new[] { (50, 20), (100, 10), (250, 8), (500, 8), (1000, 8) },
            _ => new[] { (100, 10), (250, 12), (500, 8), (1000, 8), (2000, 2) },
        };
        return BandSplitRNNNetworkLayer<double>.WidthsFor(scheme, SampleRate, NumFreqBins);
    }

    /// <summary>Gets or sets a value the bands set.</summary>
    [Obsolete("The bands differ in width and by source; use BandWidths. This value is ignored.")]
    public int NumBands { get; set; } = 24;

    #endregion

    #region Network

    /// <summary>Gets or sets the width of a band's vector.</summary>
    public int FusionDim { get; set; } = 128;

    /// <summary>Gets or sets the number of LSTM pairs: one over the frames and one over the bands each.</summary>
    public int NumBandRnnLayers { get; set; } = 12;

    /// <summary>Gets or sets the units, in each direction, of the LSTMs over the bands.</summary>
    public int BandRnnHiddenSize { get; set; } = 256;

    /// <summary>Gets or sets the units, in each direction, of the LSTMs over the frames.</summary>
    public int SequenceRnnHiddenSize { get; set; } = 256;

    /// <summary>Gets or sets a value <see cref="NumBandRnnLayers"/> sets.</summary>
    [Obsolete("The LSTMs over the frames and over the bands alternate, so there are as many of each; use NumBandRnnLayers. This value is ignored.")]
    public int NumSequenceRnnLayers { get; set; } = 6;

    /// <summary>Gets or sets the hidden width of the networks that write the masks. Four times <see cref="FusionDim"/> until it is set.</summary>
    public int MaskHiddenDim
    {
        get => _maskHiddenDim ?? (4 * FusionDim);
        set => _maskHiddenDim = value;
    }

    private int? _maskHiddenDim;

    #endregion

    #region Separation

    /// <summary>Gets or sets the names of the separated stems, in output order. A name also chooses its network's bands.</summary>
    public string[] Sources { get; set; } = ["vocals", "drums", "bass", "other"];

    /// <summary>Gets or sets the number of stems the model separates, each with a network of its own.</summary>
    public int NumStems { get; set; } = 4;

    /// <summary>Gets or sets the length, in seconds, of the pieces a recording is separated in.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only separating a recording reads it; Predict and Train take spectrograms. BandSplitRNNPaperTests.AudioOptions_ChangeTheSeparation checks it.")]
    public double SegmentSeconds { get; set; } = 3;

    /// <summary>Gets or sets the share of a piece that the next one repeats, from 0 up to 1. Overlaps are averaged. The paper
    /// starts a piece every half second.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only separating a recording reads it; Predict and Train take spectrograms. BandSplitRNNPaperTests.AudioOptions_ChangeTheSeparation checks it.")]
    public double SegmentOverlap { get; set; } = 5.0 / 6;

    #endregion

    #region Model Loading

    /// <summary>Gets or sets the path of the pretrained ONNX model. The ONNX constructor sets it from its modelPath argument; setting it here does not load a model.</summary>
    public string? ModelPath { get; set; }

    /// <summary>Gets or sets the ONNX Runtime settings used when the model is loaded from an ONNX file.</summary>
    public OnnxModelOptions OnnxOptions { get; set; } = new();

    #endregion

    #region Training

    /// <summary>Gets or sets the learning rate of the default optimizer.</summary>
    public double LearningRate { get; set; } = 1e-3;

    /// <summary>Gets or sets a value the published optimizer does not have.</summary>
    [Obsolete("Band-split RNN trains with Adam and no weight decay. This value is ignored; pass an optimizer to use one.")]
    public double WeightDecay { get; set; } = 1e-2;

    /// <summary>Gets or sets a value the published network does not have.</summary>
    [Obsolete("Band-split RNN has no dropout. This value is ignored.")]
    public double DropoutRate { get; set; } = 0.0;

    #endregion
}
