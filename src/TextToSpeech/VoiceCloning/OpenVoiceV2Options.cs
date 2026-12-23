namespace AiDotNet.TextToSpeech.VoiceCloning;

/// <summary>Options for OpenVoiceV2 TTS model.</summary>
/// <remarks>
/// <para><b>For Beginners:</b> These options configure the OpenVoiceV2 model. Default values follow the original paper settings.</para>
/// </remarks>
public class OpenVoiceV2Options : VoiceCloningOptions
{
    [System.Runtime.Serialization.OnDeserialized]
    private void RestoreLegacyDecoderMetadata(System.Runtime.Serialization.StreamingContext context)
    {
        // Older options retained the generic depth of six although the released renderer had four stages.
        if (NumDecoderLayers == 6) NumDecoderLayers = 4;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public OpenVoiceV2Options(OpenVoiceV2Options other)
        : base(other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        EncoderDim = other.EncoderDim;
        DecoderDim = other.DecoderDim;
        LearningRate = other.LearningRate;
        Beta1 = other.Beta1;
        Beta2 = other.Beta2;
        Epsilon = other.Epsilon;
        WeightDecay = other.WeightDecay;
        Training = new OpenVoiceTrainingOptions(other.Training);
    }

    /// <summary>Initializes a new instance with default values.</summary>
    public OpenVoiceV2Options()
    {
        SampleRate = 22050;
        HiddenDim = 192;
        MinReferenceDurationSec = 3.0;
        NumEncoderLayers = 6;
        NumDecoderLayers = 4;
        NumLLMLayers = 12;
        NumHeads = 2;
        DropoutRate = 0.1;
        LearningRate = 3e-4;
        WeightDecay = 0.01;
    }

    /// <summary>Gets or sets the encoder width of the reference configuration. The native layers size themselves from DecoderDim and do not read it.</summary>
    public int EncoderDim { get; set; } = 512;
    /// <summary>Gets or sets the hidden width of the decoder.</summary>
    public int DecoderDim { get; set; } = 192;

    /// <summary>First AdamW moment coefficient used by the released recipe. Shares the setting with <see cref="Training"/>.</summary>
    [Newtonsoft.Json.JsonIgnore]
    public double Beta1
    {
        get => Training.Beta1;
        set => Training.Beta1 = value;
    }

    /// <summary>Second AdamW moment coefficient used by the released recipe. Shares the setting with <see cref="Training"/>.</summary>
    [Newtonsoft.Json.JsonIgnore]
    public double Beta2
    {
        get => Training.Beta2;
        set => Training.Beta2 = value;
    }

    /// <summary>AdamW numerical-stability epsilon used by the released recipe. Shares the setting with <see cref="Training"/>.</summary>
    [Newtonsoft.Json.JsonIgnore]
    public double Epsilon
    {
        get => Training.Epsilon;
        set => Training.Epsilon = value;
    }

    /// <summary>AdamW learning rate of the released recipe. Shares the setting with <see cref="Training"/>.</summary>
    [Newtonsoft.Json.JsonIgnore]
    public override double LearningRate
    {
        get => Training?.LearningRate ?? base.LearningRate;
        set
        {
            base.LearningRate = value;
            if (Training is not null) Training.LearningRate = value;
        }
    }

    /// <summary>AdamW weight decay of the released recipe. Shares the setting with <see cref="Training"/>.</summary>
    [Newtonsoft.Json.JsonIgnore]
    public override double WeightDecay
    {
        get => Training?.WeightDecay ?? base.WeightDecay;
        set
        {
            base.WeightDecay = value;
            if (Training is not null) Training.WeightDecay = value;
        }
    }

    /// <summary>Number of layers in the auxiliary IPA training encoder. Shares the setting with <see cref="Training"/>.</summary>
    public override int NumEncoderLayers
    {
        get => Training?.IpaLayers ?? base.NumEncoderLayers;
        set
        {
            base.NumEncoderLayers = value;
            if (Training is not null) Training.IpaLayers = value;
        }
    }

    /// <summary>Attention heads in the auxiliary IPA training encoder. Shares the setting with <see cref="Training"/>.</summary>
    public override int NumHeads
    {
        get => Training?.IpaHeads ?? base.NumHeads;
        set
        {
            base.NumHeads = value;
            if (Training is not null) Training.IpaHeads = value;
        }
    }

    /// <summary>Dropout probability in the auxiliary IPA training encoder. Shares the setting with <see cref="Training"/>.</summary>
    public override double DropoutRate
    {
        get => Training?.IpaDropout ?? base.DropoutRate;
        set
        {
            base.DropoutRate = value;
            if (Training is not null) Training.IpaDropout = value;
        }
    }

    /// <summary>Number of mel bands used by the waveform reconstruction objective. Shares the setting with <see cref="Training"/>.</summary>
    public override int MelChannels
    {
        get => Training?.MelChannels ?? base.MelChannels;
        set
        {
            base.MelChannels = value;
            if (Training is not null) Training.MelChannels = value;
        }
    }
    /// <summary>Auxiliary IPA prior, waveform reconstruction and adversarial training configuration.</summary>
    public OpenVoiceTrainingOptions Training { get; set; } = new() { LearningRate = 3e-4 };

}
