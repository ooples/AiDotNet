namespace AiDotNet.TextToSpeech.VoiceCloning;

/// <summary>Options for the MetaVoice-1B multi-stage voice-cloning TTS model.</summary>
/// <remarks>
/// <para><b>For Beginners:</b> These options configure the MetaVoice-1B model. The defaults reproduce
/// the released first-stage causal GPT, second-stage noncausal GPT, speaker encoder,
/// eight-codebook EnCodec and four-band diffusion decoder.</para>
/// </remarks>
public class MetaVoice1BOptions : AiDotNet.Models.Options.ModelOptions
{
    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public MetaVoice1BOptions(MetaVoice1BOptions other)
        : base(other ?? throw new ArgumentNullException(nameof(other)))
    {
        ModelPath = other.ModelPath;
        OnnxOptions = new AiDotNet.Onnx.OnnxModelOptions(other.OnnxOptions);
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
        SpeakerEmbeddingDim = other.SpeakerEmbeddingDim;
        MinReferenceDurationSec = other.MinReferenceDurationSec;
        FirstStageDim = other.FirstStageDim;
        NumFirstStageLayers = other.NumFirstStageLayers;
        SecondStageDim = other.SecondStageDim;
        NumSecondStageLayers = other.NumSecondStageLayers;
        SwiGLUMultipleOf = other.SwiGLUMultipleOf;
        NumHeads = other.NumHeads;
        SecondStageHeads = other.SecondStageHeads;
        FirstStageContext = other.FirstStageContext;
        SecondStageContext = other.SecondStageContext;
        MaximumNewTokens = other.MaximumNewTokens;
        FirstStageTopK = other.FirstStageTopK;
        FirstStageTopP = other.FirstStageTopP;
        FirstStageTemperature = other.FirstStageTemperature;
        SecondStageTopK = other.SecondStageTopK;
        SecondStageTemperature = other.SecondStageTemperature;
        SpeakerGuidance = other.SpeakerGuidance;
        PromptGuidance = other.PromptGuidance;
        ReferenceSampleRate = other.ReferenceSampleRate;
        SpeakerHiddenDim = other.SpeakerHiddenDim;
        SpeakerMelChannels = other.SpeakerMelChannels;
        SpeakerEncoderLayers = other.SpeakerEncoderLayers;
        FineTuneLastBlocks = other.FineTuneLastBlocks;
        TrainingDropout = other.TrainingDropout;
        RawDecoderOutput = other.RawDecoderOutput;
        EnhanceOutput = other.EnhanceOutput;
        SynthesisSeed = other.SynthesisSeed;
    }

    /// <summary>Initializes a new instance with default values.</summary>
    public MetaVoice1BOptions()
    {
    }

    private double _minReferenceDurationSec = 30.0;

    /// <summary>Gets or sets the path of an exported ONNX graph.</summary>
    public string? ModelPath { get; set; }

    /// <summary>Gets or sets the ONNX runtime options.</summary>
    public AiDotNet.Onnx.OnnxModelOptions OnnxOptions { get; set; } = new();

    /// <summary>Gets or sets the learning rate of the default optimizer (the released fine-tuning's 3e-5).</summary>
    public double LearningRate { get; set; } = 3e-5;

    /// <summary>Gets or sets the default optimizer's decoupled weight decay, applied to the matrices (0.1).</summary>
    public double WeightDecay { get; set; } = 0.1;

    /// <summary>Gets or sets the first stage's attention heads.</summary>
    public int NumHeads { get; set; } = 16;

    /// <summary>Gets or sets the speaker embedding's width.</summary>
    public int SpeakerEmbeddingDim { get; set; } = 256;

    /// <summary>Gets or sets the shortest reference recording, in seconds, that voice cloning accepts (30).</summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is negative or not finite.</exception>
    public double MinReferenceDurationSec
    {
        get => _minReferenceDurationSec;
        set => _minReferenceDurationSec = ReferenceRecording.MinimumSeconds(value, nameof(MinReferenceDurationSec));
    }

    /// <summary>First-stage causal GPT width, divisible by the first-stage head count.</summary>
    public int FirstStageDim { get; set; } = 2048;

    /// <summary>Number of first-stage causal transformer blocks.</summary>
    public int NumFirstStageLayers { get; set; } = 24;

    /// <summary>Released noncausal GPT width.</summary>
    public int SecondStageDim { get; set; } = 384;

    /// <summary>Number of second-stage non-causal transformer blocks.</summary>
    public int NumSecondStageLayers { get; set; } = 6;

    /// <summary>Rounds SwiGLU FFN hidden dimensions to this multiple.</summary>
    public int SwiGLUMultipleOf { get; set; } = 256;

    /// <summary>Released noncausal GPT head count.</summary>
    public int SecondStageHeads { get; set; } = 6;
    /// <summary>First-stage learned-position context.</summary>
    public int FirstStageContext { get; set; } = 2048;
    /// <summary>Second-stage fixed padded context.</summary>
    public int SecondStageContext { get; set; } = 1024;
    /// <summary>Original canonical generation budget.</summary>
    public int MaximumNewTokens { get; set; } = 864;
    /// <summary>Optional first-stage top-k; choose either this or top-p.</summary>
    public int? FirstStageTopK { get; set; }
    /// <summary>First-stage nucleus probability.</summary>
    public double? FirstStageTopP { get; set; } = .95;
    /// <summary>First-stage logit temperature.</summary>
    public double FirstStageTemperature { get; set; } = 1;
    /// <summary>Second-stage top-k filtering.</summary>
    public int? SecondStageTopK { get; set; } = 200;
    /// <summary>Second-stage logit temperature.</summary>
    public double SecondStageTemperature { get; set; } = 1;
    /// <summary>Speaker classifier-free guidance scale.</summary>
    public double SpeakerGuidance { get; set; } = 3;
    /// <summary>Text-prompt classifier-free guidance scale.</summary>
    public double PromptGuidance { get; set; } = 1;
    /// <summary>Sample rate of tensor-only reference recordings, before resampling to 16 kHz.</summary>
    public int ReferenceSampleRate { get; set; } = 16000;
    /// <summary>Released speaker LSTM width.</summary>
    public int SpeakerHiddenDim { get; set; } = 256;
    /// <summary>Released speaker power-mel channels.</summary>
    public int SpeakerMelChannels { get; set; } = 40;
    /// <summary>Released speaker LSTM depth.</summary>
    public int SpeakerEncoderLayers { get; set; } = 3;
    /// <summary>Original fine-tuning freezes everything except the final norm and these last blocks; zero selects all blocks.</summary>
    public int FineTuneLastBlocks { get; set; } = 1;
    /// <summary>Original fine-tuning embedding, attention and residual dropout.</summary>
    public double TrainingDropout { get; set; } = .1;
    /// <summary>Returns raw 24 kHz neural output when true; the default reproduces the release's loudness and PCM policy.</summary>
    public bool RawDecoderOutput { get; set; }
    /// <summary>Runs the release's DeepFilterNet3 stage and returns 48 kHz audio. Ignored for raw decoder output.</summary>
    public bool EnhanceOutput { get; set; } = true;

    /// <summary>Optional seed replayed for each synthesis. Null preserves the release's advancing random stream.</summary>
    public int? SynthesisSeed { get; set; }
}
