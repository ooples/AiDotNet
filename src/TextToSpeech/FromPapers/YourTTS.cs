using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.TextToSpeech.EndToEnd;

namespace AiDotNet.TextToSpeech.FromPapers;

/// <summary>
/// YourTTS: speaks text in the voice of a short recording, in several languages, and converts one voice into another.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>Reference:</b> "YourTTS: Towards Zero-Shot Multi-Speaker TTS and Zero-Shot Voice Conversion for everyone" (Casanova et
/// al., ICML 2022, arXiv:2112.02418). It builds on VITS (Kim et al. 2021); the speaker encoder is H / ASP (Heo et al. 2020,
/// arXiv:2009.14153).</para>
/// <para><b>Verified against the paper only.</b> This class was written from the papers. It has not been compared with the authors'
/// program and doesn't load their text-to-speech weights.</para>
/// <para>
/// The text encoder reads characters, each joined to an embedding of the language. The embedding of a reference recording
/// conditions the posterior encoder, the flow, the vocoder and the duration predictor (§2). The speaker encoder is never trained
/// here. <see cref="YourTTSOptions.UseSpeakerConsistencyLoss"/> adds −α cos(φ(g), φ(h)) between the real and the generated
/// audio's speaker embeddings (Eq. 1) for fine-tuning.
/// </para>
/// <para>
/// To imitate voices the model hasn't heard, the speaker encoder must be a trained one: call <see cref="LoadSpeakerEncoder"/>
/// before training. A model trained without it learns with the encoder's random but fixed weights and can use the embeddings it
/// was trained on, but these say little about a new voice. The encoder is saved with the model. Loading another encoder after
/// training makes the voices wrong until the model is trained again.
/// </para>
/// <para><b>For Beginners:</b> give the model a few seconds of someone's speech and a text, and it reads the text in that voice.
/// Set <c>Voice</c> to a <see cref="TtsVoice{T}"/> with the recording and the language first.</para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression, inputSize: 100, outputSize: 1);
/// var model = new YourTTS&lt;double&gt;(architecture, new YourTTSOptions());
/// model.Voice = new TtsVoice&lt;double&gt; { ReferenceAudio = recording, LanguageId = 0 };
/// Tensor&lt;double&gt; audio = model.Predict(characterIds);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "YourTTS: Towards Zero-Shot Multi-Speaker TTS and Zero-Shot Voice Conversion for everyone",
    "https://arxiv.org/abs/2112.02418",
    Year = 2022,
    Authors = "Casanova et al."
)]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 2e-4, Beta1 = 0.8, Beta2 = 0.99, Epsilon = 1e-9, WeightDecay = 0.01,
                DecayRate = 0.999875, ReferenceBatchSize = 64,
                Source = "Casanova et al. 2022, Sec. 3.3: AdamW with betas 0.8 and 0.99, weight decay 0.01, an initial learning "
                        + "rate of 0.0002 decaying exponentially by 0.999875, batch size 64. Epsilon is that of VITS.")]
public partial class YourTTS<T> : StochasticDurationVitsBase<T>
{
    // Built by InitializeLayers, which the base constructor calls, so it must not have an initializer.
    private HaspSpeakerEncoder<T>? _speakerEncoder;

    /// <summary>Creates a trainable model.</summary>
    /// <param name="architecture">The network architecture. Custom layers aren't supported: the paper fixes the network.</param>
    /// <param name="options">The settings, or null for the paper's.</param>
    /// <param name="optimizer">The optimizer, or null for the paper's AdamW.</param>
    public YourTTS(NeuralNetworkArchitecture<T> architecture, YourTTSOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, Checked(options), optimizer)
    {
        if (Architecture.Layers is { Count: > 0 })
            throw new ArgumentException("YourTTS builds the paper's network and can't use custom layers.", nameof(architecture));
    }

    /// <summary>Creates a model that runs an exported ONNX graph.</summary>
    /// <param name="architecture">The network architecture.</param>
    /// <param name="modelPath">The ONNX file.</param>
    /// <param name="options">The settings, or null for the paper's.</param>
    public YourTTS(NeuralNetworkArchitecture<T> architecture, string modelPath, YourTTSOptions? options = null)
        : base(architecture, modelPath, Checked(options))
    {
    }

    private static YourTTSOptions Checked(YourTTSOptions? options)
    {
        var checkedOptions = options ?? new YourTTSOptions();
        checkedOptions.Validate();
        return checkedOptions;
    }

    private YourTTSOptions Settings => (YourTTSOptions)VitsOptions;

    private HaspSpeakerEncoder<T> SpeakerEncoder
        => _speakerEncoder ?? throw new NotSupportedException("The speaker encoder is part of the trainable model, not of an ONNX graph.");

    /// <inheritdoc />
    protected override int ExternalSpeakerChannels => Settings.SpeakerEncoderDim;

    /// <inheritdoc />
    protected override void InitializeLayers()
    {
        base.InitializeLayers();
        if (!HasPaperLayers) return;
        _speakerEncoder = new HaspSpeakerEncoder<T>(Engine, Settings.SpeakerEncoderDim, Settings.SpeakerEncoderFilters);
        // Saved with the model, but in none of the layer groups a training step updates.
        ComponentLayers.AddRange(_speakerEncoder.Layers);
    }

    /// <summary>Loads a trained H / ASP speaker encoder.</summary>
    /// <param name="state">Every tensor of the encoder by name.</param>
    /// <exception cref="ArgumentException">Thrown when a tensor is unknown, missing or has another shape.</exception>
    public void LoadSpeakerEncoder(IReadOnlyDictionary<string, Tensor<T>> state) => SpeakerEncoder.LoadState(state);

    /// <summary>The speaker embedding of a recording, with length 1.</summary>
    /// <param name="recording">The waveform <c>[samples]</c> at the model's sample rate.</param>
    /// <returns>The embedding <c>[SpeakerEncoderDim]</c>.</returns>
    public Tensor<T> ComputeSpeakerEmbedding(Tensor<T> recording)
    {
        Guard.NotNull(recording);
        ThrowIfDisposed();
        using var _ = new NoGradScope<T>();
        return Embed(recording);
    }

    // The whole recording's embedding; the encoder reads 16 kHz.
    private Tensor<T> Embed(Tensor<T> recording)
    {
        var samples = Engine.Reshape(recording, new[] { recording.Length });
        if (Settings.SampleRate != HaspSpeakerEncoder<T>.SampleRate)
            samples = HaspSpeakerEncoder<T>.Resample(Engine, samples, Settings.SampleRate, HaspSpeakerEncoder<T>.SampleRate);
        return SpeakerEncoder.Embed(samples);
    }

    /// <inheritdoc />
    protected override Tensor<T> ExternalSpeaker(Tensor<T> recording)
        => Engine.Reshape(ComputeSpeakerEmbedding(recording), new[] { 1, Settings.SpeakerEncoderDim, 1 });

    /// <inheritdoc />
    /// <remarks>The speaker consistency loss of one utterance, −α cos(φ(g), φ(h)) (Eq. 1). Both embeddings have length 1, so their
    /// product is the cosine. The gradient reaches the generator through the generated audio only.</remarks>
    protected override Tensor<T>? ExtraGeneratorLoss(VitsUtterance data, Tensor<T> realSegment, Tensor<T> generatedSegment)
    {
        if (!Settings.UseSpeakerConsistencyLoss) return null;
        var real = ComputeSpeakerEmbedding(realSegment);
        var cosine = Engine.ReduceSum(Engine.TensorMultiply(real, Embed(generatedSegment)), new[] { 0 }, keepDims: false);
        return Engine.TensorMultiplyScalar(cosine, NumOps.FromDouble(-Settings.SpeakerConsistencyLossWeight));
    }

    /// <summary>Says a recording again in another voice, with the same words and timing.</summary>
    /// <param name="source">The recording to convert <c>[samples]</c>, at the model's sample rate and at least one frame long.
    /// Samples after the last whole frame are left out.</param>
    /// <param name="target">A recording of the voice to use <c>[samples]</c>, at the model's sample rate.</param>
    /// <returns>The converted waveform <c>[samples]</c>.</returns>
    /// <remarks>The posterior encoder and the flow, conditioned on the recording's own speaker, take the speaker out of it; the
    /// inverted flow and the vocoder, conditioned on the target speaker, put the new one in. No text is needed.</remarks>
    public Tensor<T> ConvertVoice(Tensor<T> source, Tensor<T> target)
    {
        Guard.NotNull(source);
        Guard.NotNull(target);
        ThrowIfDisposed();
        if (!HasPaperLayers)
            throw new NotSupportedException("Voice conversion needs the trainable model; an ONNX graph only speaks text.");
        return PostprocessAudio(ConvertSpeaker(source, ExternalSpeaker(source), ExternalSpeaker(target)));
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var o = Settings;
        var metadata = new ModelMetadata<T>
        {
            Name = "YourTTS",
            Description = "YourTTS: zero-shot multi-speaker, multilingual text-to-speech and voice conversion (Casanova et al., 2022)",
            FeatureCount = o.HiddenDim,
            Complexity = o.NumEncoderLayers + o.NumFlowSteps,
        };
        metadata.AdditionalInfo["Architecture"] = "YourTTS";
        metadata.AdditionalInfo["Verification"] = "VerifiedAgainstPaperOnly";
        metadata.AdditionalInfo["SampleRate"] = o.SampleRate.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata.AdditionalInfo["Languages"] = o.NumLanguages.ToString(System.Globalization.CultureInfo.InvariantCulture);
        return metadata;
    }
}
