using AiDotNet.Models.Options;
using AiDotNet.Onnx;

namespace AiDotNet.Audio.SourceSeparation;

/// <summary>
/// Configuration options for the BS-RoFormer (Band-Split RoPE Transformer) model.
/// </summary>
/// <remarks>
/// <para>
/// The defaults are the published model of Lu et al. (2023), separating four sources at once instead of one.
/// </para>
/// <para>
/// <b>For Beginners:</b> This model separates a song into its instruments. It cuts the sound into pitch ranges, narrow for the
/// low ones and wide for the high ones, and compares the ranges with each other and over time.
/// </para>
/// </remarks>
public class BSRoFormerOptions : ModelOptions, IConfigurationCopyCompletion
{
    /// <summary>Initializes a new instance with the published defaults.</summary>
    public BSRoFormerOptions()
    {
    }

    /// <summary>Initializes a new instance by copying from another.</summary>
    /// <param name="other">The options to copy.</param>
    public BSRoFormerOptions(BSRoFormerOptions other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        SampleRate = other.SampleRate;
        AudioChannels = other.AudioChannels;
        FftSize = other.FftSize;
        HopLength = other.HopLength;
        TransformerDim = other.TransformerDim;
        NumTransformerLayers = other.NumTransformerLayers;
        NumAttentionHeads = other.NumAttentionHeads;
        UseRotaryEmbedding = other.UseRotaryEmbedding;
        DropoutRate = other.DropoutRate;
        NumMaskHiddenLayers = other.NumMaskHiddenLayers;
        NumStems = other.NumStems;
        SegmentSeconds = other.SegmentSeconds;
        SegmentOverlap = other.SegmentOverlap;
        ModelPath = other.ModelPath;
        OnnxOptions = other.OnnxOptions;
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
        LossHopLength = other.LossHopLength;
        Sources = (string[])other.Sources.Clone();
        LossWindowSizes = (int[])other.LossWindowSizes.Clone();
        CopyFollowers(other);
#pragma warning disable CS0618 // Copied for callers that still read them.
#pragma warning restore CS0618
    }

    /// <summary>Keeps sizes that follow other options following them on a copy.</summary>
    void IConfigurationCopyCompletion.CompleteConfigurationCopy(object source)
    {
        if (source is BSRoFormerOptions other) CopyFollowers(other);
    }

    private void CopyFollowers(BSRoFormerOptions other)
    {
        _numFreqBins = other._numFreqBins;
        _headDim = other._headDim;
        _feedForwardDim = other._feedForwardDim;
        _maskHiddenDim = other._maskHiddenDim;
        _bandWidths = (int[]?)other._bandWidths?.Clone();
    }

    #region Audio Preprocessing

    /// <summary>Gets or sets the sample rate, in Hz, that input audio is expected at.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only separating a recording reads it; Predict and Train take spectrograms. BSRoFormerPaperTests.AudioOptions_ChangeTheSeparation checks it.")]
    public int SampleRate { get; set; } = 44100;

    /// <summary>Gets or sets the number of audio channels the network reads and writes (2 for stereo).</summary>
    public int AudioChannels { get; set; } = 2;

    /// <summary>Gets or sets the STFT window length in samples; the model rounds it up to a power of two.</summary>
    [AiDotNet.Attributes.PaperDefault(2048, Source = "Lu et al. 2023: 12 transformer blocks of width 384 with 8 heads, a 2048-sample window every 10 ms.")]
    public int FftSize { get; set; } = 2048;

    /// <summary>Gets or sets the number of samples between successive STFT frames: 441, or 10 ms.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only separating a recording reads it; Predict and Train take spectrograms. BSRoFormerPaperTests.AudioOptions_ChangeTheSeparation checks it.")]
    [AiDotNet.Attributes.PaperDefault(441, Source = "Lu et al. 2023: 12 transformer blocks of width 384 with 8 heads, a 2048-sample window every 10 ms.")]
    public int HopLength { get; set; } = 441;

    /// <summary>Gets or sets the number of frequency bins. Follows <see cref="FftSize"/> until it is set.</summary>
    public int NumFreqBins
    {
        get => _numFreqBins ?? ((AudioEngineOps.NextPowerOfTwo(FftSize) / 2) + 1);
        set => _numFreqBins = value;
    }

    private int? _numFreqBins;

    #endregion

    #region Bands

    /// <summary>Gets or sets how many frequencies each band has. Follows <see cref="FftSize"/> until it is set: the paper's 62
    /// bands for 1025 frequencies, wider in proportion for more, and as many of them as fit for fewer.</summary>
    public int[] BandWidths
    {
        get => _bandWidths ?? DefaultBandWidths(NumFreqBins);
        set => _bandWidths = value;
    }

    private int[]? _bandWidths;

    private static int[] DefaultBandWidths(int bins)
    {
        int factor = Math.Max(1, (bins - 1) / 1024), left = bins;
        var widths = new List<int>();
        foreach (var (width, count) in new[] { (2, 24), (4, 12), (12, 8), (24, 8), (48, 8), (128, 2) })
            for (int i = 0; i < count && left > 0; i++)
            {
                widths.Add(Math.Min(left, width * factor));
                left -= widths[widths.Count - 1];
            }

        // The last band takes what is left, one frequency at the paper's size.
        widths[widths.Count - 1] += left;
        return widths.ToArray();
    }

    #endregion

    #region Transformer Architecture

    /// <summary>Gets or sets the number of transformer pairs: one over the frames and one over the bands each.</summary>
    [AiDotNet.Attributes.PaperDefault(12, Source = "Lu et al. 2023: 12 transformer blocks of width 384 with 8 heads, a 2048-sample window every 10 ms.")]
    public int NumTransformerLayers { get; set; } = 12;

    /// <summary>Gets or sets the width of the transformers and of a band's vector.</summary>
    [AiDotNet.Attributes.PaperDefault(384, Source = "Lu et al. 2023: 12 transformer blocks of width 384 with 8 heads, a 2048-sample window every 10 ms.")]
    public int TransformerDim { get; set; } = 384;

    /// <summary>Gets or sets the number of heads in each attention layer.</summary>
    [AiDotNet.Attributes.PaperDefault(8, Source = "Lu et al. 2023: 12 transformer blocks of width 384 with 8 heads, a 2048-sample window every 10 ms.")]
    public int NumAttentionHeads { get; set; } = 8;

    /// <summary>Gets or sets the width of an attention head. Until it is set, the heads share <see cref="TransformerDim"/>: 48.</summary>
    public int HeadDim
    {
        get => _headDim ?? Math.Max(2, TransformerDim / NumAttentionHeads / 2 * 2);
        set => _headDim = value;
    }

    private int? _headDim;

    /// <summary>Gets or sets the inner width of the feed-forward networks. Four times <see cref="TransformerDim"/> until it is set.</summary>
    public int FeedForwardDim
    {
        get => _feedForwardDim ?? (4 * TransformerDim);
        set => _feedForwardDim = value;
    }

    private int? _feedForwardDim;

    /// <summary>Gets or sets whether attention uses rotary position embeddings, as published.</summary>
    public bool UseRotaryEmbedding { get; set; } = true;

    /// <summary>Gets or sets the dropout rate in the transformers during training.</summary>
    [AiDotNet.Attributes.PaperDefault(0.1, Source = "Lu et al. 2023: 12 transformer blocks of width 384 with 8 heads, a 2048-sample window every 10 ms.")]
    public double DropoutRate { get; set; } = 0.1;

    /// <summary>Gets or sets the hidden width of the networks that write the masks. Four times <see cref="TransformerDim"/> until it is set.</summary>
    public int MaskHiddenDim
    {
        get => _maskHiddenDim ?? (4 * TransformerDim);
        set => _maskHiddenDim = value;
    }

    private int? _maskHiddenDim;

    /// <summary>Gets or sets the number of hidden layers in the networks that write the masks.</summary>
    public int NumMaskHiddenLayers { get; set; } = 1;

    #endregion

    #region Separation

    /// <summary>Gets or sets the names of the separated stems, in output order.</summary>
    public string[] Sources { get; set; } = ["vocals", "drums", "bass", "other"];

    /// <summary>Gets or sets the number of stems the model separates.</summary>
    public int NumStems { get; set; } = 4;

    /// <summary>Gets or sets the length, in seconds, of the pieces a recording is separated in.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only separating a recording reads it; Predict and Train take spectrograms. BSRoFormerPaperTests.AudioOptions_ChangeTheSeparation checks it.")]
    public double SegmentSeconds { get; set; } = 8;

    /// <summary>Gets or sets the share of a piece that the next one repeats, from 0 up to 1. Overlaps are averaged.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only separating a recording reads it; Predict and Train take spectrograms. BSRoFormerPaperTests.AudioOptions_ChangeTheSeparation checks it.")]
    public double SegmentOverlap { get; set; } = 0.5;

    #endregion

    #region Model Loading

    /// <summary>Gets or sets the path of the pretrained ONNX model. The ONNX constructor sets it from its modelPath argument; setting it here does not load a model.</summary>
    public string? ModelPath { get; set; }

    /// <summary>Gets or sets the ONNX Runtime settings used when the model is loaded from an ONNX file.</summary>
    public OnnxModelOptions OnnxOptions { get; set; } = new();

    #endregion

    #region Training

    /// <summary>Gets or sets the learning rate of the default optimizer.</summary>
    [AiDotNet.Attributes.PaperDefault(5e-4, Source = "Lu et al. 2023: 12 transformer blocks of width 384 with 8 heads, a 2048-sample window every 10 ms.")]
    public double LearningRate { get; set; } = 5e-4;

    /// <summary>Gets or sets the weight decay of the default optimizer.</summary>
    public double WeightDecay { get; set; } = 1e-2;

    /// <summary>Gets or sets the window lengths, in samples, that the loss compares spectrograms at.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("The harness keeps the loss built from the original options (issue #3176). BSRoFormerPaperTests.LossOptions_ChangeTheLoss checks it.")]
    public int[] LossWindowSizes { get; set; } = [4096, 2048, 1024, 512, 256];

    /// <summary>Gets or sets the number of samples between the loss's windows.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("The harness keeps the loss built from the original options (issue #3176). BSRoFormerPaperTests.LossOptions_ChangeTheLoss checks it.")]
    public int LossHopLength { get; set; } = 147;

    #endregion
}
