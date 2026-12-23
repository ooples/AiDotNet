namespace AiDotNet.TextToSpeech.FromPapers;

/// <summary>The part of an XTTS-v2 model that a training step updates. Train them in this order.</summary>
/// <remarks>
/// <para><b>For Beginners:</b> XTTS is three networks. The first learns a small alphabet of sounds, the second learns to
/// write that alphabet for a text in a given voice, and the third turns the result into sound.</para>
/// </remarks>
public enum XTTSv2TrainingStage
{
    /// <summary>The autoencoder that turns a mel spectrogram into audio codes.</summary>
    AudioCodes = 0,

    /// <summary>The conditioning encoder and the GPT-2 decoder that write the codes for a text.</summary>
    LanguageModel = 1,

    /// <summary>The HiFi-GAN decoder that turns the GPT-2 decoder's activations into a waveform.</summary>
    Decoder = 2,
}
