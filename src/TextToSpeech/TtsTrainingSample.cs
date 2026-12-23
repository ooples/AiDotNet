namespace AiDotNet.TextToSpeech;

/// <summary>
/// One utterance of text-to-speech training data, with whatever supervision the model's paper trains on.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// A plain <c>Train(tokens, mel)</c> call carries the text and the target spectrogram and nothing else, but most
/// acoustic models are trained on more: FastSpeech 2 on forced-alignment durations and frame-level pitch and
/// energy (Ren et al. 2021, §2.3), codec language models on codec tokens and a speaker prompt, zero-shot models on
/// reference audio. This type carries all of it. Anything a paper derives from the recording itself — pitch with
/// WORLD, energy from the STFT, the mel spectrogram — the model derives from <see cref="Audio"/> when it is not
/// supplied; anything a paper takes from an external tool (FastSpeech 2's Montreal Forced Aligner durations)
/// must be supplied, and the model says so by name when it is missing.
/// </para>
/// <para><b>For Beginners:</b> Fill in the text tokens and either the recording or its mel spectrogram. Add
/// durations when your model needs an alignment; the error message tells you if it does.</para>
/// </remarks>
public sealed class TtsTrainingSample<T>
{
    /// <summary>Text (phoneme or character) token ids, <c>[tokens]</c>.</summary>
    public required Tensor<T> Tokens { get; init; }

    /// <summary>The recording, <c>[samples]</c>, at the model's sample rate.</summary>
    public Tensor<T>? Audio { get; init; }

    /// <summary>Target mel spectrogram, <c>[frames, melChannels]</c>. Derived from <see cref="Audio"/> when absent.</summary>
    public Tensor<T>? Mel { get; init; }

    /// <summary>
    /// Target log-magnitude linear spectrogram, <c>[frames, fftSize / 2 + 1]</c>, <c>ln(max(clip, |STFT|))</c>.
    /// Derived from <see cref="Audio"/> when absent.
    /// </summary>
    public Tensor<T>? LinearSpectrogram { get; init; }

    /// <summary>Frames per token from a forced alignment; the values sum to the number of mel frames.</summary>
    public int[]? Durations { get; init; }

    /// <summary>
    /// Tokens per word, in order, summing to the token count, for models that align at the word level (PortaSpeech).
    /// When absent such a model splits the tokens at spaces, each space its own boundary word.
    /// </summary>
    public int[]? WordLengths { get; init; }

    /// <summary>
    /// Codec frames per word, in order, summing to the frames of <see cref="CodecTokens"/>, for models that interleave
    /// text and speech at word boundaries (SPIRIT LM). Pairs with <see cref="WordLengths"/>, one entry per word in both.
    /// </summary>
    public int[]? WordFrames { get; init; }

    /// <summary>F0 per mel frame in Hz, 0 where unvoiced. Derived from <see cref="Audio"/> when absent.</summary>
    public Tensor<T>? Pitch { get; init; }

    /// <summary>Energy per mel frame. Derived from <see cref="Audio"/> when absent.</summary>
    public Tensor<T>? Energy { get; init; }

    /// <summary>Reference audio or embedding for the target speaker or style.</summary>
    public Tensor<T>? SpeakerReference { get; init; }

    /// <summary>Index of the speaker in a multi-speaker model's speaker table.</summary>
    public int? SpeakerId { get; init; }

    /// <summary>Index of the language in a multilingual model's language table.</summary>
    public int? LanguageId { get; init; }

    /// <summary>A global discrete label of the recording, such as the spoken word (DiffWave's class conditioner).</summary>
    public int? ClassLabel { get; init; }

    /// <summary>Discrete codec tokens of the recording, <c>[frames, codebooks]</c>.</summary>
    public Tensor<T>? CodecTokens { get; init; }

    /// <summary>
    /// Discrete codec tokens of another utterance of the same speaker, <c>[frames, codebooks]</c>, for models that train
    /// with an acoustic prompt from a different sentence (VALL-E X).
    /// </summary>
    public Tensor<T>? PromptCodecTokens { get; init; }

    /// <summary>
    /// The description of how the recording sounds (speaker, pitch, speed, recording quality), as the model's description
    /// token ids <c>[tokens]</c>, for models that synthesize from a description (Parler-TTS).
    /// </summary>
    public Tensor<T>? Description { get; init; }

    /// <summary>
    /// The utterance's text as the token ids <c>[tokens]</c> of the language model a model reads it through, for models
    /// that embed the text itself as well as its phonemes (EmotiVoice's SimBERT content embedding).
    /// </summary>
    public Tensor<T>? Transcript { get; init; }

    /// <summary>
    /// The utterance's text, for models that run their own front end and text encoders on it during training (MeloTTS
    /// reads its phonemes, tones and BERT features from the sentence). OuteTTS uses it as the lossless transcript
    /// when supplied; otherwise OuteTTS decodes Tokens.
    /// </summary>
    public string? Text { get; init; }
}
