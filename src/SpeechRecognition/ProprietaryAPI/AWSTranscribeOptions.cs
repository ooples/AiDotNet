using AiDotNet.Audio.Foundations;
using AiDotNet.Models.Options;
using AiDotNet.Onnx;

namespace AiDotNet.SpeechRecognition.ProprietaryAPI;

/// <summary>Options for the Amazon Transcribe stand-in, a streaming Conformer transducer (Gulati et al. 2020; Amazon has not disclosed Transcribe's architecture).</summary>
/// <remarks>
/// <para>See <see cref="AWSTranscribe{T}"/> for which defaults the vendor or paper discloses and which the stand-in infers.</para>
/// <para><b>For Beginners:</b> These options set the size of the encoder and decoder, the feature front end and the training
/// augmentation.</para>
/// </remarks>
public class AWSTranscribeOptions : ModelOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public AWSTranscribeOptions() { }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public AWSTranscribeOptions(AWSTranscribeOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        SampleRate = other.SampleRate;
        MaxAudioLengthSeconds = other.MaxAudioLengthSeconds;
        NumMels = other.NumMels;
        EncoderDim = other.EncoderDim;
        NumEncoderLayers = other.NumEncoderLayers;
        NumAttentionHeads = other.NumAttentionHeads;
        FeedForwardMultiplier = other.FeedForwardMultiplier;
        ConvKernel = other.ConvKernel;
        DropoutRate = other.DropoutRate;
        AttentionChunkSize = other.AttentionChunkSize;
        PredictionDim = other.PredictionDim;
        PredictionLayers = other.PredictionLayers;
        JointDim = other.JointDim;
        FrequencyMasks = other.FrequencyMasks;
        FrequencyMaskWidth = other.FrequencyMaskWidth;
        TimeMasks = other.TimeMasks;
        TimeMaskRatio = other.TimeMaskRatio;
        VocabSize = other.VocabSize;
        Vocabulary = (string[])other.Vocabulary.Clone();
        Language = other.Language;
        ModelPath = other.ModelPath;
        OnnxOptions = new OnnxModelOptions(other.OnnxOptions);
        Seed = other.Seed;
    }

    /// <summary>Audio sample rate in Hz.</summary>
    public int SampleRate { get; set; } = 16000;

    /// <summary>Longest audio a transcription covers, in seconds; longer input is truncated.</summary>
    public int MaxAudioLengthSeconds { get; set; } = 30;

    /// <summary>Log-mel bins (section 3.1: 80 over 25 ms windows with a 10 ms stride).</summary>
    public int NumMels { get; set; } = 80;

    /// <summary>Conformer width (Table 1, Conformer L: 512).</summary>
    public int EncoderDim { get; set; } = 512;

    /// <summary>Conformer blocks (Table 1: 17).</summary>
    public int NumEncoderLayers { get; set; } = 17;

    /// <summary>Attention heads per block (Table 1: 8).</summary>
    public int NumAttentionHeads { get; set; } = 8;

    /// <summary>Expansion of each half-step feed-forward module (section 2.3: 4).</summary>
    public int FeedForwardMultiplier { get; set; } = 4;

    /// <summary>Depthwise convolution kernel (Table 1: 32).</summary>
    public int ConvKernel { get; set; } = 32;

    /// <summary>Dropout of the Conformer blocks in training: inside the feed-forward modules, on the attention weights and at the
    /// end of each module (0.1).</summary>
    public double DropoutRate { get; set; } = 0.1;

    /// <summary>Encoder frames (40 ms each) per attention chunk, which bounds each output's context.</summary>
    public int AttentionChunkSize { get; set; } = 10;

    /// <summary>LSTM units of the prediction network (section 3.1: 640).</summary>
    public int PredictionDim { get; set; } = 640;

    /// <summary>LSTM layers of the prediction network (section 3.1: 1).</summary>
    public int PredictionLayers { get; set; } = 1;

    /// <summary>Width of the joint network.</summary>
    public int JointDim { get; set; } = 640;

    /// <summary>SpecAugment frequency masks (Park et al. 2019; Gulati et al. 2020, section 3.1: 2).</summary>
    public int FrequencyMasks { get; set; } = 2;

    /// <summary>Largest frequency mask, in mel bins (F = 27).</summary>
    public int FrequencyMaskWidth { get; set; } = 27;

    /// <summary>SpecAugment time masks (10).</summary>
    public int TimeMasks { get; set; } = 10;

    /// <summary>Largest time mask as a fraction of the utterance (pS = 0.05).</summary>
    public double TimeMaskRatio { get; set; } = 0.05;

    /// <summary>Output vocabulary size, blank (token 0) included.</summary>
    public int VocabSize { get; set; } = 34;

    /// <summary>The text of each token; a token past the list is written as SentencePiece's unknown sign "⁇", and tokens in angle brackets decode to nothing.</summary>
    public string[] Vocabulary { get; set; } = { "<blank>", "<pad>", "<s>", "</s>", "<unk>", "|", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z", "'", " " };

    /// <summary>Language reported for transcriptions.</summary>
    public string Language { get; set; } = "en";

    /// <summary>Path to an exported ONNX model, when one is used.</summary>
    public string? ModelPath { get; set; }

    /// <summary>ONNX runtime options.</summary>
    public OnnxModelOptions OnnxOptions { get; set; } = new();

    internal ConformerAsrConfiguration ToConfiguration() => new()
    {
        SampleRate = SampleRate, NumMels = NumMels, EncoderDim = EncoderDim, NumEncoderLayers = NumEncoderLayers, NumAttentionHeads = NumAttentionHeads,
        Decoder = ConformerAsrDecoder.Transducer, FeedForwardMultiplier = FeedForwardMultiplier, AttentionChunkSize = AttentionChunkSize, PredictionDim = PredictionDim, PredictionLayers = PredictionLayers, JointDim = JointDim, ConvKernel = ConvKernel, RelativePositions = true, DropoutRate = DropoutRate,
        FrequencyMasks = FrequencyMasks, FrequencyMaskWidth = FrequencyMaskWidth, TimeMasks = TimeMasks, TimeMaskRatio = TimeMaskRatio, VocabSize = VocabSize,
    };
}
