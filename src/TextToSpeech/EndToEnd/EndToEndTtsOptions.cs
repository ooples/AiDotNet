namespace AiDotNet.TextToSpeech.EndToEnd;

/// <summary>Base options for end-to-end TTS models that generate waveforms directly from text.</summary>
/// <remarks>
/// <para><b>For Beginners:</b> These options configure the EndToEndTts model. Default values follow the original paper settings.</para>
/// </remarks>
public class EndToEndTtsOptions : TtsModelOptions
{
    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public EndToEndTtsOptions(EndToEndTtsOptions other)
        : base(other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        NumFlowSteps = other.NumFlowSteps;
        NumDiffusionSteps = other.NumDiffusionSteps;
        InterChannels = other.InterChannels;
        FilterChannels = other.FilterChannels;
        EncoderDim = other.EncoderDim;
        DecoderDim = other.DecoderDim;
    }

    /// <summary>Initializes a new instance with default values.</summary>
    public EndToEndTtsOptions()
    {
        SampleRate = 22050;
        MelChannels = 80;
        HopSize = 256;
        HiddenDim = 192;
    }

    /// <summary>Gets or sets the number of flow steps in the posterior encoder.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Kokoro's duration predictor and ISTFTNet decoder contain no normalizing flow.", ModelType = typeof(Kokoro<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("DiTTo-TTS configures its diffusion ODE step count through InferenceSteps.", ModelType = typeof(FlowDiffusion.DiTToTTS<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("E3 TTS uses a diffusion U-Net rather than a normalizing flow.", ModelType = typeof(FlowDiffusion.E3TTS<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("OpenVoice's released tone-color converter has a fixed normalizing-flow depth.", ModelType = typeof(VoiceCloning.OpenVoice<>))]
    public int NumFlowSteps { get; set; } = 4;

    /// <summary>Gets or sets the number of diffusion/denoising steps (if applicable).</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Kokoro selects released voice styles directly and contains no diffusion sampler.", ModelType = typeof(Kokoro<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("MeloTTS is a VITS-family normalizing-flow VAE and contains no diffusion sampler.", ModelType = typeof(MeloTTS<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("Piper is a VITS-family normalizing-flow VAE and contains no diffusion sampler.", ModelType = typeof(Piper<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("VITS is a conditional VAE with normalizing flows (Kim et al. 2021) and contains no diffusion sampler.", ModelType = typeof(VITS<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("VITS2 is a conditional VAE with normalizing flows (Kong et al. 2023) and contains no diffusion sampler.", ModelType = typeof(VITS2<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("YourTTS is a VITS-family normalizing-flow VAE (Casanova et al. 2022) and contains no diffusion sampler.", ModelType = typeof(YourTTS<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("Matcha-TTS uses conditional flow matching configured by NumFlowSteps rather than NumDiffusionSteps.", ModelType = typeof(FlowDiffusion.MatchaTTS<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("VoiceFlow uses rectified flow matching configured by NumFlowSteps rather than NumDiffusionSteps.", ModelType = typeof(FlowDiffusion.VoiceFlow<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("CoMoSpeech uses consistency flow sampling configured by NumFlowSteps rather than NumDiffusionSteps.", ModelType = typeof(FlowDiffusion.CoMoSpeech<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("DiTTo-TTS configures its diffusion sampling steps through InferenceSteps.", ModelType = typeof(FlowDiffusion.DiTToTTS<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("OpenVoice is a VITS-based tone-color converter and contains no diffusion sampler.", ModelType = typeof(VoiceCloning.OpenVoice<>))]
    public int NumDiffusionSteps { get; set; } = 50;

    /// <summary>Gets or sets the inter-channel dimension for the normalizing flow.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Kokoro contains no flow latent representation whose channels this inherited option configures.", ModelType = typeof(Kokoro<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("CoMoSpeech operates directly on mel channels without a VITS normalizing-flow InterChannels latent.", ModelType = typeof(FlowDiffusion.CoMoSpeech<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("DiTTo-TTS operates in codec latent space without a VITS normalizing-flow InterChannels latent.", ModelType = typeof(FlowDiffusion.DiTToTTS<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("E3 TTS operates directly on raw waveforms without a VITS normalizing-flow InterChannels latent.", ModelType = typeof(FlowDiffusion.E3TTS<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("Matcha-TTS operates directly on mel channels without a VITS normalizing-flow InterChannels latent.", ModelType = typeof(FlowDiffusion.MatchaTTS<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("VoiceFlow operates directly on mel channels without a VITS normalizing-flow InterChannels latent.", ModelType = typeof(FlowDiffusion.VoiceFlow<>))]
    public int InterChannels { get; set; } = 192;

    /// <summary>Gets or sets the filter channels for the text encoder.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("DiTTo-TTS uses a frozen SpeechT5 text encoder rather than a VITS FFN text encoder.", ModelType = typeof(FlowDiffusion.DiTToTTS<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("E3 TTS uses a BERT text encoder rather than a VITS FFN text encoder.", ModelType = typeof(FlowDiffusion.E3TTS<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("OpenVoice's tone-color converter operates on audio spectrograms without a text encoder.", ModelType = typeof(VoiceCloning.OpenVoice<>))]
    public int FilterChannels { get; set; } = 768;

    /// <summary>Gets or sets the shared encoder/decoder width through <see cref="TtsModelOptions.HiddenDim"/>.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("This aliases HiddenDim; Kokoro's released decoder interfaces require width 512, enforced by the native constructor.", ModelType = typeof(Kokoro<>))]
    public int EncoderDim { get => HiddenDim; set => HiddenDim = value; }

    /// <summary>Gets or sets the shared encoder/decoder width through <see cref="TtsModelOptions.HiddenDim"/>.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("This aliases HiddenDim; Kokoro's released decoder interfaces require width 512, enforced by the native constructor.", ModelType = typeof(Kokoro<>))]
    public virtual int DecoderDim { get => HiddenDim; set => HiddenDim = value; }
}
