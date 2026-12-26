using AiDotNet.Models.Options;
using AiDotNet.Onnx;

namespace AiDotNet.Audio.Whisper;

/// <summary>
/// Configuration options for the Whisper speech recognition model.
/// </summary>
/// <remarks>
/// <para>
/// Whisper is a speech recognition model developed by OpenAI that can
/// transcribe audio in multiple languages and perform translation.
/// </para>
/// <para><b>For Beginners:</b> Whisper comes in different sizes (tiny to large).
/// Smaller models are faster but less accurate. Larger models are more accurate but slower.
/// <list type="bullet">
/// <item><b>Tiny</b>: ~39M parameters, fastest, good for quick transcription</item>
/// <item><b>Base</b>: ~74M parameters, balanced speed/accuracy</item>
/// <item><b>Small</b>: ~244M parameters, good accuracy</item>
/// <item><b>Medium</b>: ~769M parameters, high accuracy</item>
/// <item><b>Large</b>: ~1.5B parameters, best accuracy, slow</item>
/// </list>
/// </para>
/// </remarks>
public class WhisperOptions : AudioNeuralNetworkOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public WhisperOptions()
    {
        ModelSize = WhisperModelSize.Base;
        Language = null;
        Translate = false;
        SampleRate = 16000;
        MaxAudioLengthSeconds = 30;
        MaxTokens = 224;
        BeamSize = 5;
        Temperature = 0.0;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public WhisperOptions(WhisperOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        MaxGradNorm = other.MaxGradNorm;
        MaxGradNormWasSet = other.MaxGradNormWasSet;
        Seed = other.Seed;
        ModelSize = other.ModelSize;
        Language = other.Language;
        Translate = other.Translate;
        SampleRate = other.SampleRate;
        _numMels = other._numMels;
        MaxAudioLengthSeconds = other.MaxAudioLengthSeconds;
        OnnxOptions = other.OnnxOptions;
        MaxTokens = other.MaxTokens;
        BeamSize = other.BeamSize;
        Temperature = other.Temperature;
        EncoderLayerCount = other.EncoderLayerCount;
    }

    /// <summary>
    /// Gets or sets how many of the supplied layers form the encoder, when Architecture.Layers supplies the whole network.
    /// Null (the default) finds the first decoder layer.
    /// </summary>
    /// <value>The number of encoder layers, or null (the default) to find the first decoder layer.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Only matters if you pass your own list of layers: the first this many listen to the audio,
    /// and the rest write the text.</para>
    /// </remarks>
    [AiDotNet.Attributes.OptionBehaviourExempt("Whisper's native network has its checkpoint's encoder and decoder; the option splits layers the caller supplies. Covered by WhisperModelPaperTests.")]
    public int? EncoderLayerCount { get; set; }

    /// <summary>
    /// Gets or sets the model size to use.
    /// </summary>
    public WhisperModelSize ModelSize { get; set; } = WhisperModelSize.Base;

    /// <summary>
    /// Gets or sets the language code for transcription (e.g., "en", "es", "fr").
    /// Null for auto-detection.
    /// </summary>
    public string? Language { get; set; }

    /// <summary>
    /// Gets or sets whether to translate to English.
    /// If true, non-English audio will be translated to English.
    /// </summary>
    public bool Translate { get; set; } = false;

    /// <summary>
    /// Gets or sets the sample rate of the audio passed to the model.
    /// </summary>
    /// <remarks>Whisper itself runs at 16 kHz; audio at any other rate is resampled to it first.</remarks>
    [AiDotNet.Attributes.PaperDefault(16000, Source = "Radford et al. 2022, Sec. 2.2: audio resampled to 16,000 Hz.")]
    public int SampleRate { get; set; } = 16000;

    private int? _numMels;

    /// <summary>
    /// Gets or sets the number of mel filterbank channels: 80, or 128.
    /// </summary>
    /// <remarks>Unless set, this follows <see cref="ModelSize"/>: 128 for large-v3 and 80 for every other checkpoint.</remarks>
    [AiDotNet.Attributes.PaperDefault(80, Source = "Radford et al. 2022, Sec. 2.2: an 80-channel log-magnitude mel spectrogram.")]
    public int NumMels
    {
        get => _numMels ?? (ModelSize == WhisperModelSize.LargeV3 ? 128 : 80);
        set => _numMels = value;
    }

    /// <summary>
    /// Gets or sets the length in seconds of the window the network reads at once.
    /// </summary>
    /// <remarks>
    /// Every released checkpoint reads 30 seconds. Transcription moves this window along the recording, so it does not
    /// limit the recording's length; training examples and predictions are padded or cut to one window.
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(30, Source = "Radford et al. 2022, Sec. 2.1: 30-second segments.")]
    public int MaxAudioLengthSeconds { get; set; } = 30;

    /// <summary>
    /// Gets or sets the ONNX execution options.
    /// </summary>
    public OnnxModelOptions OnnxOptions { get; set; } = new();

    /// <summary>
    /// Gets or sets the maximum number of tokens to generate per window: 224, half the text context, by default.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("MaxTokens bounds the text Transcribe decodes; Predict returns the start tokens' logits. Covered by WhisperModelPaperTests.")]
    public int MaxTokens { get; set; } = 224;

    /// <summary>
    /// Gets or sets the number of beams searched at temperature 0; 1 decodes greedily.
    /// Higher values give better results but are slower.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("BeamSize is how Transcribe searches for text; Predict returns the start tokens' logits. Covered by WhisperModelPaperTests.")]
    [AiDotNet.Attributes.PaperDefault(5, Source = "Radford et al. 2022, Sec. 4.5: beam search with 5 beams.")]
    public int BeamSize { get; set; } = 5;

    /// <summary>
    /// Gets or sets the first temperature a window is decoded at.
    /// </summary>
    /// <remarks>
    /// At 0 the most likely text is searched for; above 0 tokens are drawn at random. A window whose text is too
    /// repetitive or too unlikely is decoded again at temperatures raised in steps of 0.2, up to 1, as openai-whisper does.
    /// </remarks>
    [AiDotNet.Attributes.OptionBehaviourExempt("Temperature is how Transcribe draws text; Predict returns the start tokens' logits. Covered by WhisperModelPaperTests.")]
    [AiDotNet.Attributes.PaperDefault(0.0, Source = "Radford et al. 2022, Sec. 4.5: temperature 0 first, raised by 0.2 up to 1.0.")]
    public double Temperature { get; set; } = 0.0;

    /// <summary>
    /// Throws if a value this model requires has been left unset or is not positive.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when a required dimension is zero or negative.
    /// </exception>
    public void Validate()
    {
        ValidateCore();
        if (NumMels != 80 && NumMels != 128) throw new ArgumentException("Whisper reads 80 or 128 mel channels.", nameof(NumMels));
        if (SampleRate <= 0) throw new ArgumentException("The sample rate must be positive.", nameof(SampleRate));
        if (MaxAudioLengthSeconds < 1 || MaxAudioLengthSeconds > 30) throw new ArgumentException("The window must be 1 to 30 seconds.", nameof(MaxAudioLengthSeconds));
        if (MaxTokens < 1 || MaxTokens > 448) throw new ArgumentException("A window decodes 1 to 448 tokens.", nameof(MaxTokens));
        if (BeamSize < 1) throw new ArgumentException("Decoding needs at least one beam.", nameof(BeamSize));
        if (!(Temperature >= 0 && Temperature <= 1)) throw new ArgumentException("The temperature must be between 0 and 1.", nameof(Temperature));
    }
}
