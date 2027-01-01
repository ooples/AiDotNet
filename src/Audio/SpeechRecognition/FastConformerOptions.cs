using AiDotNet.Attributes;
using AiDotNet.Audio.Foundations;
using AiDotNet.Models.Options;
using AiDotNet.Onnx;

namespace AiDotNet.Audio.SpeechRecognition;

/// <summary>Options for Fast Conformer.</summary>
/// <remarks>
/// <para>The defaults are NeMo's Fast Conformer-CTC Large: 17 blocks, width 512, 8 heads, a 9-wide depthwise kernel, 8x subsampling and a CTC layer.</para>
/// <para><b>For Beginners:</b> These options set the size of the Conformer encoder, the feature front end and
/// the training augmentation.</para>
/// </remarks>
public class FastConformerOptions : ModelOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public FastConformerOptions() { }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public FastConformerOptions(FastConformerOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        SampleRate = other.SampleRate;
        NumMels = other.NumMels;
        EncoderDim = other.EncoderDim;
        NumLayers = other.NumLayers;
        NumHeads = other.NumHeads;
        FeedForwardDim = other.FeedForwardDim;
        ConvKernelSize = other.ConvKernelSize;
        DropoutRate = other.DropoutRate;
        DownsampleFactor = other.DownsampleFactor;
        LearningRate = other.LearningRate;
        FrequencyMasks = other.FrequencyMasks;
        FrequencyMaskWidth = other.FrequencyMaskWidth;
        TimeMasks = other.TimeMasks;
        TimeMaskRatio = other.TimeMaskRatio;
        _vocabSize = other._vocabSize;
        Vocabulary = (string[])other.Vocabulary.Clone();
        Language = other.Language;
        ModelPath = other.ModelPath;
        OnnxOptions = new OnnxModelOptions(other.OnnxOptions);
    }

    /// <summary>Audio sample rate in Hz.</summary>
    public int SampleRate { get; set; } = 16000;

    /// <summary>Log-mel bins (80, over 25 ms windows with a 10 ms stride).</summary>
    [PaperDefault(80, Source = "NeMo Fast Conformer-CTC Large")]
    public int NumMels { get; set; } = 80;

    /// <summary>Conformer width.</summary>
    [PaperDefault(512, Source = "NeMo Fast Conformer-CTC Large")]
    public int EncoderDim { get; set; } = 512;

    /// <summary>Conformer blocks.</summary>
    [PaperDefault(17, Source = "NeMo Fast Conformer-CTC Large")]
    public int NumLayers { get; set; } = 17;

    /// <summary>Attention heads per block.</summary>
    [PaperDefault(8, Source = "NeMo Fast Conformer-CTC Large")]
    public int NumHeads { get; set; } = 8;

    /// <summary>Hidden units of each half-step feed-forward module (four times the width).</summary>
    [PaperDefault(2048, Source = "NeMo Fast Conformer-CTC Large: ff_expansion_factor 4 at width 512")]
    public int FeedForwardDim { get; set; } = 2048;

    /// <summary>Depthwise convolution kernel (Fast Conformer, section 3.1: 9).</summary>
    [PaperDefault(9, Source = "Sec. 3.1: kernel size 9")]
    public int ConvKernelSize { get; set; } = 9;

    /// <summary>Dropout of the Conformer blocks in training: inside the feed-forward modules, on the attention weights and at the
    /// end of each module (0.1).</summary>
    public double DropoutRate { get; set; } = 0.1;

    /// <summary>How many times shorter than the 10 ms feature frames the encoder's sequence is (section 3.1: 8). The
    /// depthwise-separable striding halves it once per stage; 4 and 8 are supported.</summary>
    [PaperDefault(8, Source = "Sec. 3.1: 8x depthwise convolutional subsampling")]
    public int DownsampleFactor { get; set; } = 8;

    /// <summary>Peak learning rate of the default optimizer, reached after its warmup (section 4.1: 0.001 for CTC).</summary>
    public double LearningRate { get; set; } = 1e-3;

    /// <summary>SpecAugment frequency masks (Gulati et al. 2020, section 3.1: 2).</summary>
    public int FrequencyMasks { get; set; } = 2;

    /// <summary>Largest frequency mask, in mel bins (Gulati et al. 2020, section 3.1: F = 27).</summary>
    public int FrequencyMaskWidth { get; set; } = 27;

    /// <summary>SpecAugment time masks (Gulati et al. 2020, section 3.1: 10).</summary>
    public int TimeMasks { get; set; } = 10;

    /// <summary>Largest time mask as a fraction of the utterance (Gulati et al. 2020, section 3.1: pS = 0.05).</summary>
    public double TimeMaskRatio { get; set; } = 0.05;

    /// <summary>Output vocabulary size, blank (token 0) included. The published model has the blank and 1,024 subword tokens.</summary>
    /// <remarks>The length of <see cref="Vocabulary"/> unless set, so the network has one output for every token it can write.
    /// Set it only to train on token ids whose texts the list does not hold.</remarks>
    public int VocabSize
    {
        get => _vocabSize ?? Vocabulary.Length;
        set => _vocabSize = value;
    }

    private int? _vocabSize;

    /// <summary>The text of each token; a token past the list is written as SentencePiece's unknown sign "⁇", and tokens in angle brackets
    /// decode to nothing.</summary>
    public string[] Vocabulary { get; set; } = { "<blank>", "<pad>", "<s>", "</s>", "<unk>", "|", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z", "'", " " };

    /// <summary>Language reported for transcriptions.</summary>
    public string Language { get; set; } = "en";

    /// <summary>Path to an exported ONNX model, when one is used.</summary>
    public string? ModelPath { get; set; }

    /// <summary>ONNX runtime options.</summary>
    public OnnxModelOptions OnnxOptions { get; set; } = new();

    internal ConformerAsrConfiguration ToConfiguration() => new()
    {
        SampleRate = SampleRate, NumMels = NumMels, EncoderDim = EncoderDim, NumEncoderLayers = NumLayers,
        NumAttentionHeads = NumHeads, FeedForwardUnits = FeedForwardDim, ConvKernel = ConvKernelSize, RelativePositions = true, DropoutRate = DropoutRate,
        Subsampling = DownsampleFactor switch
        {
            4 => ConformerAsrSubsampling.DepthwiseStriding4x,
            8 => ConformerAsrSubsampling.DepthwiseStriding8x,
            _ => throw new ArgumentOutOfRangeException(nameof(DownsampleFactor), DownsampleFactor, "Fast Conformer's front end subsamples 4 or 8 times."),
        },
        FrequencyMasks = FrequencyMasks, FrequencyMaskWidth = FrequencyMaskWidth, TimeMasks = TimeMasks, TimeMaskRatio = TimeMaskRatio,
        VocabSize = VocabSize,
    };
}
