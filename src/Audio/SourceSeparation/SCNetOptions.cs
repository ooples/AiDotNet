using AiDotNet.Models.Options;
using AiDotNet.Onnx;

namespace AiDotNet.Audio.SourceSeparation;

/// <summary>
/// Configuration options for the SCNet (Sparse Compression Network) source separation model.
/// </summary>
/// <remarks>
/// <para>
/// SCNet (Tong et al., 2024) splits the spectrogram into three frequency bands, compresses the higher, sparser ones more,
/// and models what is left with dual-path LSTMs. It separates music better than much larger models at a fraction of their
/// running time.
/// </para>
/// <para>
/// <b>For Beginners:</b> SCNet is like a fast note-taker who summarizes a complex speech into
/// key points, processes just those points, and then expands them back to the full detail.
/// By compressing audio information before processing, it runs faster than methods that
/// process every frequency individually, while still producing high-quality separations.
/// </para>
/// </remarks>
public class SCNetOptions : ModelOptions, IConfigurationCopyCompletion
{
    /// <summary>Initializes a new instance with default values.</summary>
    public SCNetOptions()
    {
    }

    /// <summary>Initializes a new instance by copying every setting from another instance.</summary>
    /// <param name="other">The options to copy.</param>
    public SCNetOptions(SCNetOptions other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        SampleRate = other.SampleRate;
        AudioChannels = other.AudioChannels;
        FftSize = other.FftSize;
        HopLength = other.HopLength;
        _numFreqBins = other._numFreqBins;
        CompressionDim = other.CompressionDim;
        NumEncoderBlocks = other.NumEncoderBlocks;
        _channels = (int[]?)other._channels?.Clone();
        LowBandRatio = other.LowBandRatio;
        MidBandRatio = other.MidBandRatio;
        BandStrides = (int[])other.BandStrides.Clone();
        BandKernels = (int[])other.BandKernels.Clone();
        BandDepths = (int[])other.BandDepths.Clone();
        CompressionFactor = other.CompressionFactor;
        ConvKernelSize = other.ConvKernelSize;
        NumDualPathLayers = other.NumDualPathLayers;
        LstmExpansion = other.LstmExpansion;
        Sources = (string[])other.Sources.Clone();
        NumStems = other.NumStems;
        SegmentSeconds = other.SegmentSeconds;
        SegmentOverlap = other.SegmentOverlap;
        ModelPath = other.ModelPath;
        OnnxOptions = other.OnnxOptions;
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
#pragma warning disable CS0618 // Copied for callers that still read them.
        NumClusters = other.NumClusters;
        NumDecoderBlocks = other.NumDecoderBlocks;
        NumAttentionHeads = other.NumAttentionHeads;
        FeedForwardDim = other.FeedForwardDim;
        DropoutRate = other.DropoutRate;
#pragma warning restore CS0618
    }

    /// <summary>Keeps sizes that follow other options following them on a copy.</summary>
    void IConfigurationCopyCompletion.CompleteConfigurationCopy(object source)
    {
        if (source is not SCNetOptions other) return;
        _channels = (int[]?)other._channels?.Clone();
        _numFreqBins = other._numFreqBins;
    }

    #region Audio Preprocessing

    /// <summary>Gets or sets the expected audio sample rate in Hz.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only separating a recording reads it; Predict and Train take spectrograms. SCNetPaperTests.AudioOptions_ChangeTheSeparation checks it.")]
    public int SampleRate { get; set; } = 44100;

    /// <summary>Gets or sets the audio channels: 2 for the paper's stereo music. A mono recording is copied to all of them.</summary>
    public int AudioChannels { get; set; } = 2;

    /// <summary>Gets or sets the FFT window size (4096 in the paper).</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only separating a recording reads it; Predict and Train take spectrograms. SCNetPaperTests.AudioOptions_ChangeTheSeparation checks it.")]
    public int FftSize { get; set; } = 4096;

    /// <summary>Gets or sets the hop length between frames (1024 in the paper).</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only separating a recording reads it; Predict and Train take spectrograms. SCNetPaperTests.AudioOptions_ChangeTheSeparation checks it.")]
    public int HopLength { get; set; } = 1024;

    /// <summary>Gets or sets the number of frequency bins. Follows <see cref="FftSize"/> until it is set.</summary>
    public int NumFreqBins
    {
        get => _numFreqBins ?? ((FftSize / 2) + 1);
        set => _numFreqBins = value;
    }

    private int? _numFreqBins;

    #endregion

    #region Architecture

    /// <summary>Gets or sets the channels of the last encoder block (256 in SCNet-large). Each block before it has half as
    /// many as the next.</summary>
    public int CompressionDim { get; set; } = 128;

    /// <summary>Gets or sets the number of encoder blocks, mirrored by the decoder.</summary>
    public int NumEncoderBlocks { get; set; } = 3;

    /// <summary>Gets or sets the channels of each encoder block. Follows <see cref="CompressionDim"/> and
    /// <see cref="NumEncoderBlocks"/> until it is set: 32, 64 and 128.</summary>
    public int[] Channels
    {
        get => _channels ?? Enumerable.Range(1, NumEncoderBlocks).Select(b => Math.Max(1, CompressionDim >> (NumEncoderBlocks - b))).ToArray();
        set => _channels = value;
    }

    private int[]? _channels;

    /// <summary>Gets or sets the share of the frequencies in the low band, which keeps the most detail.</summary>
    public double LowBandRatio { get; set; } = 0.175;

    /// <summary>Gets or sets the share of the frequencies in the middle band. The high band has the rest.</summary>
    public double MidBandRatio { get; set; } = 0.392;

    /// <summary>Gets or sets how many times each block shrinks the low, middle and high bands.</summary>
    public int[] BandStrides { get; set; } = [1, 4, 16];

    /// <summary>Gets or sets the kernels that shrink the low, middle and high bands.</summary>
    public int[] BandKernels { get; set; } = [3, 4, 16];

    /// <summary>Gets or sets the residual branches of the low, middle and high bands' convolution modules.</summary>
    public int[] BandDepths { get; set; } = [3, 2, 1];

    /// <summary>Gets or sets how many times narrower the convolution modules are inside.</summary>
    public int CompressionFactor { get; set; } = 4;

    /// <summary>Gets or sets the kernel size of the convolution modules.</summary>
    public int ConvKernelSize { get; set; } = 3;

    /// <summary>Gets or sets the number of dual-path LSTM layers. It must be even.</summary>
    public int NumDualPathLayers { get; set; } = 6;

    /// <summary>Gets or sets the LSTM units in each direction per channel.</summary>
    public int LstmExpansion { get; set; } = 1;

    #endregion

    #region Retired

    /// <summary>Gets or sets a value SCNet does not have.</summary>
    [Obsolete("SCNet compresses frequencies in three bands; use CompressionDim, LowBandRatio, MidBandRatio and BandStrides. This value is ignored.")]
    public int NumClusters { get; set; } = 64;

    /// <summary>Gets or sets a value <see cref="NumEncoderBlocks"/> sets.</summary>
    [Obsolete("SCNet has a decoder block for each encoder block; use NumEncoderBlocks. This value is ignored.")]
    public int NumDecoderBlocks { get; set; } = 6;

    /// <summary>Gets or sets a value SCNet does not have.</summary>
    [Obsolete("SCNet has LSTMs instead of attention. This value is ignored.")]
    public int NumAttentionHeads { get; set; } = 8;

    /// <summary>Gets or sets a value SCNet does not have.</summary>
    [Obsolete("SCNet has no feed-forward layers. This value is ignored.")]
    public int FeedForwardDim { get; set; } = 1024;

    /// <summary>Gets or sets a value SCNet does not have.</summary>
    [Obsolete("SCNet applies no dropout. This value is ignored.")]
    public double DropoutRate { get; set; } = 0.0;

    #endregion

    #region Separation

    /// <summary>Gets or sets the names of the separated sources, in the order the network outputs them.</summary>
    public string[] Sources { get; set; } = ["drums", "bass", "other", "vocals"];

    /// <summary>Gets or sets the number of stems/sources.</summary>
    public int NumStems { get; set; } = 4;

    /// <summary>Gets or sets the length of the overlapping pieces a recording is separated in (11 seconds in the paper).</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only separating a recording reads it; Predict and Train take spectrograms. SCNetPaperTests.AudioOptions_ChangeTheSeparation checks it.")]
    public double SegmentSeconds { get; set; } = 11;

    /// <summary>Gets or sets the share of each piece that overlaps the next one, from 0 up to 1.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only separating a recording reads it; Predict and Train take spectrograms. SCNetPaperTests.AudioOptions_ChangeTheSeparation checks it.")]
    public double SegmentOverlap { get; set; } = 0.25;

    #endregion

    #region Model Loading

    /// <summary>Gets or sets the path to the ONNX model file.</summary>
    public string? ModelPath { get; set; }

    /// <summary>Gets or sets the ONNX runtime options.</summary>
    public OnnxModelOptions OnnxOptions { get; set; } = new();

    #endregion

    #region Training

    /// <summary>Gets or sets the Adam learning rate.</summary>
    public double LearningRate { get; set; } = 5e-4;

    /// <summary>Gets or sets the optional weight decay for custom optimizers.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("The harness keeps the optimizer built from the original options (issue #3176). SCNetPaperTests.WeightDecay_ChangesTraining checks it.")]
    public double WeightDecay { get; set; } = 0.0;

    #endregion
}
