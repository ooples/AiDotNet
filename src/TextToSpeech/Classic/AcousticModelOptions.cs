namespace AiDotNet.TextToSpeech.Classic;

/// <summary>
/// Base configuration options for classic acoustic TTS models.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> These options configure the AcousticModel model. Default values follow the original paper settings.</para>
/// </remarks>
public class AcousticModelOptions : TtsModelOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public AcousticModelOptions() { }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public AcousticModelOptions(AcousticModelOptions other)
        : base(other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        EncoderDim = other.EncoderDim;
        DecoderDim = other.DecoderDim;
        OutputsPerStep = other.OutputsPerStep;
        UsePostnet = other.UsePostnet;
        PostnetDim = other.PostnetDim;
        PostnetLayers = other.PostnetLayers;
        TextSymbols = other.TextSymbols is null ? null : (string[])other.TextSymbols.Clone();
    }

    /// <summary>Gets or sets the encoder embedding dimension.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Tacotron (Wang et al. 2017) sizes its parts with TacotronOptions' own fields (EmbeddingDim, CbhgChannels); the inherited encoder width has no part to size.", ModelType = typeof(Tacotron<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("SpeedySpeech's encoder and decoder share one channel width, HiddenDim (Vainer and Dusek 2020, section 3.2).", ModelType = typeof(SpeedySpeech<>))]
    public virtual int EncoderDim { get; set; } = 256;

    /// <summary>Ordered symbol inventory used to train the text embedding. Null selects this model's English inventory.</summary>
    public string[]? TextSymbols { get; set; }

    /// <summary>Gets or sets the decoder output dimension (mel channels).</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Tacotron (Wang et al. 2017) sizes its parts with TacotronOptions' own fields (DecoderRnnDim, AttentionDim); the inherited decoder width has no part to size.", ModelType = typeof(Tacotron<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("SpeedySpeech's encoder and decoder share one channel width, HiddenDim, and project to MelChannels (Vainer and Dusek 2020, section 3.2).", ModelType = typeof(SpeedySpeech<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("ProDiff's decoder is its diffusion denoiser, whose width is DenoiserChannels (Huang et al. 2022, section 3.3).", ModelType = typeof(ProDiff<>))]
    public virtual int DecoderDim { get; set; } = 80;

    /// <summary>Gets or sets the number of mel frames generated per decoder step (reduction factor).</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("PromptTTS's acoustic model is FastSpeech 2's (Guo et al. 2023): non-autoregressive, it emits every frame at once, so there is no reduction factor.", ModelType = typeof(DescriptionBased.PromptTTS<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("AdaSpeech is non-autoregressive (Chen et al. 2021) and emits all mel frames in parallel without a reduction factor.", ModelType = typeof(AdaSpeech<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("AdaSpeech 2 is non-autoregressive (Yan et al. 2021) and emits all mel frames in parallel without a reduction factor.", ModelType = typeof(AdaSpeech2<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("AlignTTS is non-autoregressive (Zeng et al. 2020) and emits all mel frames in parallel without a reduction factor.", ModelType = typeof(AlignTTS<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("FastSpeech is non-autoregressive (Ren et al. 2019) and emits all mel frames in parallel without a reduction factor.", ModelType = typeof(FastSpeech<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("FastSpeech 2 is non-autoregressive (Ren et al. 2021) and emits all mel frames in parallel without a reduction factor.", ModelType = typeof(FastSpeech2<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("Glow-TTS is a non-autoregressive normalizing flow (Kim et al. 2020) and has no autoregressive reduction factor.", ModelType = typeof(GlowTTS<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("Grad-TTS is a non-autoregressive score-based diffusion model (Popov et al. 2021) and has no autoregressive reduction factor.", ModelType = typeof(GradTTS<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("PortaSpeech is a non-autoregressive VAE/flow acoustic model (Ren et al. 2021) and has no autoregressive reduction factor.", ModelType = typeof(PortaSpeech<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("ProDiff is a non-autoregressive progressive diffusion model (Huang et al. 2022) and has no autoregressive reduction factor.", ModelType = typeof(ProDiff<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("SpeedySpeech is non-autoregressive (Vainer and Dusek 2020) and emits all mel frames in parallel without a reduction factor.", ModelType = typeof(SpeedySpeech<>))]
    public int OutputsPerStep { get; set; } = 1;

    /// <summary>Gets or sets whether to use a postnet for mel refinement.</summary>
    public bool UsePostnet { get; set; } = true;

    /// <summary>Gets or sets the postnet embedding dimension.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("PromptTTS's acoustic model is FastSpeech 2's (Guo et al. 2023), which has no post-net (FastSpeech2Options sets UsePostnet = false).", ModelType = typeof(DescriptionBased.PromptTTS<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("AdaSpeech follows FastSpeech 2 and has no Tacotron-style convolutional post-net.", ModelType = typeof(AdaSpeech<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("AdaSpeech 2 follows FastSpeech 2 and has no Tacotron-style convolutional post-net.", ModelType = typeof(AdaSpeech2<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("AlignTTS projects decoder outputs directly to mel channels without a Tacotron-style post-net.", ModelType = typeof(AlignTTS<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("Deep Voice 3 uses a convolutional converter to linear spectrograms rather than a Tacotron-style mel post-net.", ModelType = typeof(DeepVoice3<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("FastSpeech has no Tacotron-style convolutional post-net (Ren et al. 2019).", ModelType = typeof(FastSpeech<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("FastSpeech 2 has no Tacotron-style convolutional post-net (Ren et al. 2021).", ModelType = typeof(FastSpeech2<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("Glow-TTS decodes mel spectrograms through its normalizing flow without a Tacotron-style post-net.", ModelType = typeof(GlowTTS<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("Grad-TTS decodes mel spectrograms through its diffusion U-Net without a Tacotron-style post-net.", ModelType = typeof(GradTTS<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("PortaSpeech uses a normalizing-flow post-net rather than a Tacotron-style convolutional post-net.", ModelType = typeof(PortaSpeech<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("ProDiff decodes mel spectrograms through its diffusion denoiser without a Tacotron-style post-net.", ModelType = typeof(ProDiff<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("SpeedySpeech has no Tacotron-style convolutional post-net (Vainer and Dusek 2020).", ModelType = typeof(SpeedySpeech<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("Tacotron 1 uses a CBHG post-processing net sized by CbhgChannels rather than a Tacotron 2 post-net.", ModelType = typeof(Tacotron<>))]
    public int PostnetDim { get; set; } = 512;

    /// <summary>Gets or sets the number of postnet convolution layers.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("PromptTTS's acoustic model is FastSpeech 2's (Guo et al. 2023), which has no post-net (FastSpeech2Options sets UsePostnet = false).", ModelType = typeof(DescriptionBased.PromptTTS<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("AdaSpeech follows FastSpeech 2 and has no Tacotron-style convolutional post-net.", ModelType = typeof(AdaSpeech<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("AdaSpeech 2 follows FastSpeech 2 and has no Tacotron-style convolutional post-net.", ModelType = typeof(AdaSpeech2<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("AlignTTS projects decoder outputs directly to mel channels without a Tacotron-style post-net.", ModelType = typeof(AlignTTS<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("Deep Voice 3 uses a convolutional converter to linear spectrograms rather than a Tacotron-style mel post-net.", ModelType = typeof(DeepVoice3<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("FastSpeech has no Tacotron-style convolutional post-net (Ren et al. 2019).", ModelType = typeof(FastSpeech<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("FastSpeech 2 has no Tacotron-style convolutional post-net (Ren et al. 2021).", ModelType = typeof(FastSpeech2<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("Glow-TTS decodes mel spectrograms through its normalizing flow without a Tacotron-style post-net.", ModelType = typeof(GlowTTS<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("Grad-TTS decodes mel spectrograms through its diffusion U-Net without a Tacotron-style post-net.", ModelType = typeof(GradTTS<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("PortaSpeech uses a normalizing-flow post-net rather than a Tacotron-style convolutional post-net.", ModelType = typeof(PortaSpeech<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("ProDiff decodes mel spectrograms through its diffusion denoiser without a Tacotron-style post-net.", ModelType = typeof(ProDiff<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("SpeedySpeech has no Tacotron-style convolutional post-net (Vainer and Dusek 2020).", ModelType = typeof(SpeedySpeech<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("Tacotron 1 uses a CBHG post-processing net rather than a Tacotron 2 post-net.", ModelType = typeof(Tacotron<>))]
    public int PostnetLayers { get; set; } = 5;
}
