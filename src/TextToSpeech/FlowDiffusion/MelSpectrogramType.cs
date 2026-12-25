namespace AiDotNet.TextToSpeech.FlowDiffusion;

/// <summary>The mel spectrogram an infilling model is trained on, which decides the vocoder that can speak it (F5-TTS's
/// <c>mel_spec_type</c>).</summary>
/// <remarks><para><b>For Beginners:</b> Choose the vocoder you will use to turn the model's output into sound.</para></remarks>
public enum MelSpectrogramType
{
    /// <summary>Vocos's: centred frames and HTK mel bands without area normalization, up to half the sample rate.</summary>
    Vocos = 0,

    /// <summary>BigVGAN's: librosa's mel bands up to half the sample rate, with (FFT − hop) / 2 reflected samples.</summary>
    BigVgan = 1,
}
