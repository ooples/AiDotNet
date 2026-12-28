using AiDotNet.Diffusion.Audio;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Diffusion.Schedulers;

namespace AiDotNet.Diffusion;

/// <summary>
/// Base class for audio diffusion models that generate sound and music.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// This abstract base class provides common functionality for all audio diffusion models,
/// including text-to-audio generation, text-to-music, text-to-speech, and audio transformation.
/// </para>
/// <para>
/// <b>For Beginners:</b> This is the foundation for audio generation models like AudioLDM.
/// It extends latent diffusion to work with audio by converting sound to spectrograms
/// (visual representations of sound) and back.
/// </para>
/// <para>
/// How audio diffusion works:
/// 1. Audio is converted to a mel spectrogram (frequency vs time image)
/// 2. The spectrogram is encoded to latent space (like images)
/// 3. Diffusion denoising happens in latent space
/// 4. The result is decoded to a spectrogram
/// 5. A vocoder converts the spectrogram back to audio
/// </para>
/// </remarks>
public abstract partial class AudioDiffusionModelBase<T> : LatentDiffusionModelBase<T>, IAudioDiffusionModel<T>
{
    /// <summary>
    /// Sample rate in Hz.
    /// </summary>
    private readonly int _sampleRate;

    /// <summary>
    /// Default audio duration in seconds.
    /// </summary>
    private readonly double _defaultDurationSeconds;

    /// <summary>
    /// Number of mel spectrogram channels.
    /// </summary>
    private readonly int _melChannels;

    /// <summary>
    /// GPU-accelerated mel spectrogram processor.
    /// </summary>
    private MelSpectrogram<T>? _melSpectrogramProcessor;

    /// <summary>
    /// GPU-accelerated Griffin-Lim audio reconstructor.
    /// </summary>
    private GriffinLim<T>? _griffinLimProcessor;

    /// <inheritdoc />
    public virtual int SampleRate => _sampleRate;

    /// <inheritdoc />
    public virtual double DefaultDurationSeconds => _defaultDurationSeconds;

    /// <inheritdoc />
    public abstract bool SupportsTextToAudio { get; }

    /// <inheritdoc />
    public abstract bool SupportsTextToMusic { get; }

    /// <inheritdoc />
    public abstract bool SupportsTextToSpeech { get; }

    /// <inheritdoc />
    public abstract bool SupportsAudioToAudio { get; }

    /// <inheritdoc />
    public virtual int MelChannels => _melChannels;

    /// <summary>
    /// Gets the hop length for spectrogram computation.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Hop length is the number of audio samples between successive frames.
    /// Lower values = higher time resolution but more computation.
    /// Typical values: 256, 512, 1024.
    /// </para>
    /// </remarks>
    public virtual int HopLength { get; protected set; } = 512;

    /// <summary>
    /// Gets the FFT window size.
    /// </summary>
    public virtual int FFTSize { get; protected set; } = 2048;

    /// <summary>
    /// Gets the minimum frequency for mel filterbank.
    /// </summary>
    public virtual double MinFrequency { get; protected set; } = 0.0;

    /// <summary>
    /// Gets the maximum frequency for mel filterbank.
    /// </summary>
    public virtual double MaxFrequency { get; protected set; } = 8000.0;

    /// <summary>
    /// Initializes a new instance of the AudioDiffusionModelBase class.
    /// </summary>
    /// <param name="options">Configuration options for the diffusion model.</param>
    /// <param name="scheduler">Optional custom scheduler.</param>
    /// <param name="sampleRate">Audio sample rate in Hz.</param>
    /// <param name="defaultDurationSeconds">Default audio duration.</param>
    /// <param name="melChannels">Number of mel spectrogram channels.</param>
    protected AudioDiffusionModelBase(
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        int sampleRate = 16000,
        double defaultDurationSeconds = 10.0,
        int melChannels = 64,
        NeuralNetworkArchitecture<T>? architecture = null)
        : base(options, scheduler, architecture)
    {
        _sampleRate = sampleRate;
        _defaultDurationSeconds = defaultDurationSeconds;
        _melChannels = melChannels;
    }

    #region IAudioDiffusionModel<T> Implementation

    /// <inheritdoc />
    protected override int PublishedInferenceSteps => 100;

    /// <inheritdoc />
    public virtual Tensor<T> GenerateFromText(
        string prompt,
        string? negativePrompt = null,
        double? durationSeconds = null,
        int? numInferenceSteps = null,
        double guidanceScale = 3.0,
        int? seed = null)
    {
        int steps = InferenceSteps(numInferenceSteps);
        if (!SupportsTextToAudio)
            throw new NotSupportedException("This model does not support text-to-audio generation.");

        if (Conditioner == null)
            throw new InvalidOperationException("Text-to-audio generation requires a conditioning module.");

        var effectiveDuration = durationSeconds ?? DefaultDurationSeconds;
        var useCFG = guidanceScale > 1.0 && NoisePredictor.SupportsCFG;

        // Encode text prompts
        var promptTokens = Conditioner.Tokenize(prompt);
        var promptEmbedding = Conditioner.EncodeText(promptTokens);

        Tensor<T>? negativeEmbedding = null;
        if (useCFG)
        {
            if (!string.IsNullOrEmpty(negativePrompt))
            {
                var negTokens = Conditioner.Tokenize(negativePrompt ?? string.Empty);
                negativeEmbedding = Conditioner.EncodeText(negTokens);
            }
            else
            {
                negativeEmbedding = Conditioner.GetUnconditionalEmbedding(1);
            }
        }

        // Calculate spectrogram dimensions
        var numSamples = (int)(effectiveDuration * SampleRate);
        var numFrames = numSamples / HopLength + 1;
        var latentTimeFrames = numFrames / VAE.DownsampleFactor;
        var latentShape = new[] { 1, LatentChannels, latentTimeFrames, MelChannels / VAE.DownsampleFactor };

        // Generate initial noise
        var rng = CreateInferenceRng(seed);
        var latents = DiffusionNoiseHelper<T>.SampleGaussian(latentShape, rng);

        // Set up scheduler; sigma-space schedulers start from noise of standard deviation sigma_max
        SetSchedulerTimesteps(steps, latentShape);
        latents = ScaleInitialNoise(latents);

        // Denoising loop
        foreach (var timestep in Scheduler.Timesteps)
        {
            BuildCancellation.ThrowIfRequested();
            latents = DenoiseStep(latents, timestep, modelInput =>
            {
                Tensor<T> noisePrediction;

                if (useCFG && negativeEmbedding != null)
                {
                    var condPred = NoisePredictor.PredictNoise(modelInput, timestep, promptEmbedding);
                    var uncondPred = NoisePredictor.PredictNoise(modelInput, timestep, negativeEmbedding);
                    noisePrediction = ApplyGuidance(uncondPred, condPred, guidanceScale);
                }
                else
                {
                    noisePrediction = NoisePredictor.PredictNoise(modelInput, timestep, promptEmbedding);
                }
                return noisePrediction;
            });
        }

        // Decode to mel spectrogram
        var melSpectrogram = DecodeFromLatent(latents);

        // Convert to waveform
        return MelSpectrogramToWaveform(melSpectrogram);
    }

    /// <inheritdoc />
    public virtual Tensor<T> GenerateMusic(
        string prompt,
        string? negativePrompt = null,
        double? durationSeconds = null,
        int? numInferenceSteps = null,
        double guidanceScale = 3.0,
        int? seed = null)
    {
        if (!SupportsTextToMusic)
            throw new NotSupportedException("This model does not support text-to-music generation.");

        // Music generation uses the same pipeline as audio generation
        // Derived classes may override for specialized music models
        return GenerateFromText(prompt, negativePrompt, durationSeconds, numInferenceSteps, guidanceScale, seed);
    }

    /// <inheritdoc />
    public virtual Tensor<T> TextToSpeech(
        string text,
        Tensor<T>? speakerEmbedding = null,
        double speakingRate = 1.0,
        int numInferenceSteps = 50,
        int? seed = null)
    {
        if (!SupportsTextToSpeech)
            throw new NotSupportedException("This model does not support text-to-speech generation.");

        if (Conditioner == null)
            throw new InvalidOperationException("Text-to-speech requires a conditioning module.");

        // Encode text
        var textTokens = Conditioner.Tokenize(text);
        var textEmbedding = Conditioner.EncodeText(textTokens);

        // Combine with speaker embedding if provided
        if (speakerEmbedding != null)
        {
            textEmbedding = CombineTextAndSpeakerEmbeddings(textEmbedding, speakerEmbedding);
        }

        // Estimate duration based on text length and speaking rate
        var estimatedDuration = EstimateSpeechDuration(text, speakingRate);
        var numSamples = (int)(estimatedDuration * SampleRate);
        var numFrames = numSamples / HopLength + 1;
        var latentTimeFrames = numFrames / VAE.DownsampleFactor;
        var latentShape = new[] { 1, LatentChannels, latentTimeFrames, MelChannels / VAE.DownsampleFactor };

        // Generate initial noise
        var rng = CreateInferenceRng(seed);
        var latents = DiffusionNoiseHelper<T>.SampleGaussian(latentShape, rng);

        // Set up scheduler; sigma-space schedulers start from noise of standard deviation sigma_max
        SetSchedulerTimesteps(numInferenceSteps, latentShape);
        latents = ScaleInitialNoise(latents);

        // Denoising loop
        foreach (var timestep in Scheduler.Timesteps)
        {
            BuildCancellation.ThrowIfRequested();
            latents = DenoiseStep(latents, timestep, modelInput =>
            {
                var noisePrediction = NoisePredictor.PredictNoise(modelInput, timestep, textEmbedding);
                return noisePrediction;
            });
        }

        // Decode to mel spectrogram
        var melSpectrogram = DecodeFromLatent(latents);

        // Convert to waveform
        return MelSpectrogramToWaveform(melSpectrogram);
    }

    /// <inheritdoc />
    public virtual Tensor<T> AudioToAudio(
        Tensor<T> inputAudio,
        string prompt,
        string? negativePrompt = null,
        double strength = 0.5,
        int numInferenceSteps = 100,
        double guidanceScale = 3.0,
        int? seed = null)
    {
        if (!SupportsAudioToAudio)
            throw new NotSupportedException("This model does not support audio-to-audio transformation.");

        if (Conditioner == null)
            throw new InvalidOperationException("Audio-to-audio transformation requires a conditioning module.");

        strength = MathPolyfill.Clamp(strength, 0.0, 1.0);
        var useCFG = guidanceScale > 1.0 && NoisePredictor.SupportsCFG;

        // Convert input audio to mel spectrogram
        var inputMel = WaveformToMelSpectrogram(inputAudio);

        // Encode to latent space
        var latents = EncodeToLatent(inputMel, sampleMode: false);
        var latentShape = latents._shape;

        // Encode text prompts
        var promptTokens = Conditioner.Tokenize(prompt);
        var promptEmbedding = Conditioner.EncodeText(promptTokens);

        Tensor<T>? negativeEmbedding = null;
        if (useCFG)
        {
            if (!string.IsNullOrEmpty(negativePrompt))
            {
                var negTokens = Conditioner.Tokenize(negativePrompt ?? string.Empty);
                negativeEmbedding = Conditioner.EncodeText(negTokens);
            }
            else
            {
                negativeEmbedding = Conditioner.GetUnconditionalEmbedding(1);
            }
        }

        // Calculate starting timestep based on strength
        SetSchedulerTimesteps(numInferenceSteps, latentShape);
        var startStep = (int)(numInferenceSteps * (1.0 - strength));
        var remainingTimesteps = Scheduler.Timesteps.Skip(startStep).ToArray();

        // Add noise to latents at starting timestep. Zero strength leaves no steps to run, so the input latent is kept
        // unchanged rather than noised with nothing to remove that noise.
        if (remainingTimesteps.Length > 0)
        {
            var rng = CreateInferenceRng(seed);
            var noise = DiffusionNoiseHelper<T>.SampleGaussian(latentShape, rng);
            latents = NoiseToTimestep(latents, noise, remainingTimesteps[0]);
        }

        // Denoising loop (starting from startStep)
        foreach (var timestep in remainingTimesteps)
        {
            BuildCancellation.ThrowIfRequested();
            latents = DenoiseStep(latents, timestep, modelInput =>
            {
                Tensor<T> noisePrediction;

                if (useCFG && negativeEmbedding != null)
                {
                    var condPred = NoisePredictor.PredictNoise(modelInput, timestep, promptEmbedding);
                    var uncondPred = NoisePredictor.PredictNoise(modelInput, timestep, negativeEmbedding);
                    noisePrediction = ApplyGuidance(uncondPred, condPred, guidanceScale);
                }
                else
                {
                    noisePrediction = NoisePredictor.PredictNoise(modelInput, timestep, promptEmbedding);
                }
                return noisePrediction;
            });
        }

        // Decode to mel spectrogram
        var melSpectrogram = DecodeFromLatent(latents);

        // Convert to waveform
        return MelSpectrogramToWaveform(melSpectrogram);
    }

    /// <inheritdoc />
    public virtual Tensor<T> ContinueAudio(
        Tensor<T> inputAudio,
        string? prompt = null,
        double extensionSeconds = 5.0,
        int numInferenceSteps = 100,
        int? seed = null)
    {
        // Convert input audio to mel spectrogram
        var inputMel = WaveformToMelSpectrogram(inputAudio);

        // Encode to latent
        var inputLatents = EncodeToLatent(inputMel, sampleMode: false);
        var inputShape = inputLatents._shape;

        // Calculate extension latent dimensions
        var extensionSamples = (int)(extensionSeconds * SampleRate);
        var extensionFrames = extensionSamples / HopLength + 1;
        var extensionLatentFrames = extensionFrames / VAE.DownsampleFactor;

        var extensionShape = new[] { inputShape[0], inputShape[1], extensionLatentFrames, inputShape[3] };

        // Generate noise for extension
        var rng = CreateInferenceRng(seed);
        var extensionLatents = DiffusionNoiseHelper<T>.SampleGaussian(extensionShape, rng);

        // Get conditioning from end of input
        var contextLatents = ExtractLatentContext(inputLatents);

        // Set up scheduler; sigma-space schedulers start from noise of standard deviation sigma_max
        SetSchedulerTimesteps(numInferenceSteps, extensionShape);
        extensionLatents = ScaleInitialNoise(extensionLatents);

        // Encode prompt if provided
        Tensor<T>? promptEmbedding = null;
        if (!string.IsNullOrEmpty(prompt) && Conditioner != null)
        {
            var promptTokens = Conditioner.Tokenize(prompt ?? string.Empty);
            promptEmbedding = Conditioner.EncodeText(promptTokens);
        }

        // Denoising loop for extension
        foreach (var timestep in Scheduler.Timesteps)
        {
            BuildCancellation.ThrowIfRequested();
            extensionLatents = DenoiseStep(extensionLatents, timestep, modelInput =>
            {
                // Predict noise (using context-aware prediction)
                var noisePrediction = PredictNoiseWithContext(
                    modelInput, timestep, contextLatents, promptEmbedding);
                return noisePrediction;
            });
        }

        // Decode extension to mel spectrogram
        var extensionMel = DecodeFromLatent(extensionLatents);

        // Convert to waveform
        var extensionWaveform = MelSpectrogramToWaveform(extensionMel);

        // Concatenate with input audio
        return ConcatenateAudio(inputAudio, extensionWaveform);
    }

    /// <inheritdoc />
    public virtual Tensor<T> WaveformToMelSpectrogram(Tensor<T> waveform)
    {
        if (waveform is null) throw new ArgumentNullException(nameof(waveform));
        EnsureMelSpectrogramProcessorInitialized();
        var processor = _melSpectrogramProcessor ?? throw new InvalidOperationException("Mel spectrogram processor not initialized.");
        var waveformShape = waveform._shape;
        int batchSize = waveformShape.Length == 1 ? 1 : waveformShape[0];
        int numSamples = waveformShape[^1];

        // The processor returns [time frames, mel bins], which is the spectrogram's layout: [batch, 1, frames, mel bins].
        Tensor<T>? melSpectrogram = null;
        for (int b = 0; b < batchSize; b++)
        {
            var singleMel = processor.Forward(ExtractBatchWaveform(waveform, b, numSamples));
            int numFrames = singleMel.Shape[0];
            melSpectrogram ??= new Tensor<T>(new[] { batchSize, 1, numFrames, MelChannels });
            var source = singleMel.AsSpan();
            var target = melSpectrogram.AsWritableSpan();
            int offset = b * numFrames * MelChannels;
            for (int i = 0; i < numFrames * MelChannels && i < source.Length; i++) target[offset + i] = source[i];
        }
        return melSpectrogram ?? new Tensor<T>(new[] { 0, 1, 0, MelChannels });
    }

    private void EnsureMelSpectrogramProcessorInitialized()
    {
        if (_melSpectrogramProcessor == null)
        {
            _melSpectrogramProcessor = new MelSpectrogram<T>(
                sampleRate: SampleRate,
                nFft: FFTSize,
                hopLength: HopLength,
                nMels: MelChannels,
                fMin: MinFrequency,
                fMax: MaxFrequency,
                logMel: true);
        }
    }

    /// <summary>
    /// Extracts a single waveform from a batch tensor.
    /// </summary>
    private Tensor<T> ExtractBatchWaveform(Tensor<T> waveform, int batchIndex, int numSamples)
    {
        var singleWaveform = new Tensor<T>(new[] { numSamples });
        var srcSpan = waveform.AsSpan();
        var dstSpan = singleWaveform.AsWritableSpan();
        var offset = batchIndex * numSamples;

        for (int i = 0; i < numSamples; i++)
        {
            dstSpan[i] = srcSpan[offset + i];
        }

        return singleWaveform;
    }

    /// <summary>
    /// Copies a mel spectrogram to a specific batch position.
    /// </summary>
    public virtual Tensor<T> MelSpectrogramToWaveform(Tensor<T> melSpectrogram)
    {
        // Ensure processors are initialized
        EnsureMelSpectrogramProcessorInitialized();
        EnsureGriffinLimProcessorInitialized();

        var melShape = melSpectrogram._shape;
        if (melShape.Length != 4 || melShape[1] != 1)
            throw new ArgumentException("Expected a spectrogram of [batch, 1, time frames, mel bins].", nameof(melSpectrogram));
        var batchSize = melShape[0];
        var numFrames = melShape[2];
        var numSamples = (numFrames - 1) * HopLength;

        // Output shape: [batch, numSamples]
        var waveformShape = new[] { batchSize, numSamples };
        var waveform = new Tensor<T>(waveformShape);
        var waveSpan = waveform.AsWritableSpan();

        // Process each batch item using GPU-accelerated Griffin-Lim
        for (int b = 0; b < batchSize; b++)
        {
            // Extract single mel spectrogram from batch
            var singleMel = ExtractBatchMel(melSpectrogram, b, numFrames, melShape[3]);

            // Invert mel spectrogram to linear magnitude using the filterbank
            var magnitude = (_melSpectrogramProcessor ?? throw new InvalidOperationException("Mel spectrogram processor not initialized.")).InvertMelToMagnitude(singleMel);

            // Reconstruct audio using Griffin-Lim
            var singleAudio = (_griffinLimProcessor ?? throw new InvalidOperationException("Griffin-Lim processor not initialized.")).Reconstruct(magnitude, numSamples);

            // Copy result to batch output
            CopyAudioToBatch(waveSpan, singleAudio, b, numSamples);
        }

        return waveform;
    }

    /// <summary>
    /// Ensures the Griffin-Lim processor is initialized.
    /// </summary>
    private void EnsureGriffinLimProcessorInitialized()
    {
        if (_griffinLimProcessor == null)
        {
            _griffinLimProcessor = new GriffinLim<T>(
                nFft: FFTSize,
                hopLength: HopLength,
                iterations: 32,
                momentum: 0.99);
        }
    }

    /// <summary>
    /// Extracts a single mel spectrogram from a batch tensor.
    /// </summary>
    // One item's [time frames, mel bins], the layout InvertMelToMagnitude reads.
    private Tensor<T> ExtractBatchMel(Tensor<T> melSpectrogram, int batchIndex, int numFrames, int melChannels)
    {
        var singleMel = new Tensor<T>(new[] { numFrames, melChannels });
        var srcSpan = melSpectrogram.AsSpan();
        var dstSpan = singleMel.AsWritableSpan();
        var offset = batchIndex * melChannels * numFrames;

        for (int i = 0; i < melChannels * numFrames; i++)
        {
            dstSpan[i] = srcSpan[offset + i];
        }

        return singleMel;
    }

    /// <summary>
    /// Copies audio samples to a specific batch position.
    /// </summary>
    private void CopyAudioToBatch(Span<T> batchSpan, Tensor<T> singleAudio, int batchIndex, int numSamples)
    {
        var srcSpan = singleAudio.AsSpan();
        var batchOffset = batchIndex * numSamples;
        var srcLen = Math.Min(srcSpan.Length, numSamples);

        for (int i = 0; i < srcLen; i++)
        {
            batchSpan[batchOffset + i] = srcSpan[i];
        }
    }

    /// <inheritdoc />
    public virtual Tensor<T> ExtractSpeakerEmbedding(Tensor<T> referenceAudio)
    {
        // Ensure mel spectrogram processor is initialized
        EnsureMelSpectrogramProcessorInitialized();

        // Extract mel spectrogram features from the reference audio
        var audioShape = referenceAudio._shape;
        var numSamples = audioShape[^1];

        // Get single channel waveform for processing
        Tensor<T> waveform;
        if (audioShape.Length > 1 && audioShape[0] > 1)
        {
            // Multi-channel: extract first channel
            waveform = ExtractBatchWaveform(referenceAudio, 0, numSamples);
        }
        else
        {
            waveform = referenceAudio;
        }

        // Compute mel spectrogram using GPU-accelerated processor
        var melSpectrogram = (_melSpectrogramProcessor ?? throw new InvalidOperationException("Mel spectrogram processor not initialized.")).Forward(waveform);
        // Compute statistical embedding from mel spectrogram
        // Using mel-frequency cepstral statistics as speaker embedding features
        return SpeakerStatisticsEmbedding(melSpectrogram, 256);
    }

    /// <summary>
    /// Speaker embedding from mel statistics: per mel channel the mean, std, delta mean and delta std over the
    /// [time frames, mel bins] spectrogram (as many statistics as fit), zero-padded to
    /// <paramref name="embeddingDim"/> and L2-normalized, as [1, embeddingDim].
    /// </summary>
    /// <remarks>
    /// Half accumulates reductions in Half, whose sums over ordinary clip lengths lose whole units past 2048; it
    /// is reduced in double like the loop this replaced and returned as Half.
    /// </remarks>
    internal static Tensor<T> SpeakerStatisticsEmbedding(Tensor<T> melSpectrogram, int embeddingDim)
    {
#if NET5_0_OR_GREATER
        if (typeof(T) == typeof(Half))
            return AudioDiffusionModelBase<double>.SpeakerStatisticsEmbedding(melSpectrogram.Cast<double>(), embeddingDim).Cast<T>();
#endif
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();

        // The processor returns [time frames, mel bins].
        var melFrames = melSpectrogram.Shape[0];
        var melChannels = melSpectrogram.Shape[1];
        var mel = engine.Reshape(
            engine.TensorNarrow(engine.Reshape(melSpectrogram, new[] { melSpectrogram.Length }), 0, 0, melFrames * melChannels),
            new[] { melFrames, melChannels });

        // Compute per-channel statistics (mean, variance, delta mean, delta variance)
        var statsPerChannel = Math.Min(4, embeddingDim / melChannels);
        var channelShape = new[] { 1, melChannels };
        var frames = ops.FromDouble(melFrames);
        var channelMean = engine.TensorDivideScalar(engine.ReduceSum(mel, new[] { 0 }, true), frames);
        var centered = engine.TensorSubtract(mel, engine.TensorBroadcastTo(channelMean, mel._shape));
        var channelVar = engine.TensorDivideScalar(engine.ReduceSum(engine.TensorSquare(centered), new[] { 0 }, true), frames);

        // Delta statistics (temporal dynamics): mean and mean square of frame-to-frame differences
        Tensor<T> deltaMean;
        Tensor<T> deltaVar;
        if (melFrames > 1)
        {
            var delta = engine.TensorSubtract(
                engine.TensorNarrow(mel, 0, 1, melFrames - 1), engine.TensorNarrow(mel, 0, 0, melFrames - 1));
            var deltaCount = ops.FromDouble(melFrames - 1);
            deltaMean = engine.TensorDivideScalar(engine.ReduceSum(delta, new[] { 0 }, true), deltaCount);
            deltaVar = engine.TensorDivideScalar(engine.ReduceSum(engine.TensorSquare(delta), new[] { 0 }, true), deltaCount);
        }
        else
        {
            deltaMean = new Tensor<T>(channelShape);
            deltaVar = new Tensor<T>(channelShape);
        }

        // Store statistics as embedding features, channel by channel: mean, std, then delta mean and delta std
        // when there is room for 3 and 4 statistics per channel
        var epsilon = ops.FromDouble(1e-6);
        var columns = new List<Tensor<T>>
        {
            channelMean,
            engine.TensorSqrt(engine.TensorAddScalar(channelVar, epsilon))
        };
        if (statsPerChannel > 2)
            columns.Add(deltaMean);
        if (statsPerChannel > 3)
            columns.Add(engine.TensorSqrt(engine.TensorAddScalar(deltaVar, epsilon)));
        var features = engine.Reshape(
            engine.TensorConcatenate(columns.Select(c => engine.Reshape(c, new[] { melChannels, 1 })).ToArray(), 1),
            new[] { melChannels * columns.Count });

        // Truncate to the embedding size, filling remaining dimensions with zero padding
        int used = Math.Min(embeddingDim, features.Length);
        var embedding = engine.TensorNarrow(features, 0, 0, used);
        if (used < embeddingDim)
            embedding = engine.TensorConcatenate(new[] { embedding, new Tensor<T>(new[] { embeddingDim - used }) }, 0);

        // L2 normalize the embedding
        var norm = ops.Sqrt(ops.Add(engine.TensorSum(engine.TensorSquare(embedding)), ops.FromDouble(1e-8)));
        return engine.Reshape(engine.TensorDivideScalar(embedding, norm), new[] { 1, embeddingDim }).Contiguous();
    }

    #endregion

    #region Protected Helper Methods

    /// <summary>
    /// Combines text embedding with speaker embedding for TTS.
    /// </summary>
    protected virtual Tensor<T> CombineTextAndSpeakerEmbeddings(Tensor<T> textEmbedding, Tensor<T> speakerEmbedding)
    {
        // Concatenate along feature (last) dimension. Tensors NuGet rejects axis=-1.
        return Engine.TensorConcatenate<T>(new[] { textEmbedding, speakerEmbedding }, axis: textEmbedding._shape.Length - 1);
    }

    /// <summary>
    /// Estimates speech duration based on text length and speaking rate.
    /// </summary>
    protected virtual double EstimateSpeechDuration(string text, double speakingRate)
    {
        // Rough estimate: ~150 words per minute at normal speed
        var wordCount = text.Split(new[] { ' ', '\t', '\n' }, StringSplitOptions.RemoveEmptyEntries).Length;
        var wordsPerSecond = 150.0 / 60.0 * speakingRate;
        return Math.Max(1.0, wordCount / wordsPerSecond);
    }

    /// <summary>
    /// Extracts context from the end of latent representation for continuation.
    /// </summary>
    protected virtual Tensor<T> ExtractLatentContext(Tensor<T> latents)
    {
        // The last (at most 16) latent frames along the time axis of [batch, channels, frames, mel bins].
        var shape = latents._shape;
        int contextFrames = Math.Min(shape[2], 16);
        return Engine.TensorSlice(latents, new[] { 0, 0, shape[2] - contextFrames, 0 },
            new[] { shape[0], shape[1], contextFrames, shape[3] });
    }

    /// <summary>
    /// Predicts noise with context from previous audio.
    /// </summary>
    protected virtual Tensor<T> PredictNoiseWithContext(
        Tensor<T> latents,
        int timestep,
        Tensor<T> context,
        Tensor<T>? promptEmbedding)
    {
        // Default: use noise predictor directly
        // Derived classes may implement cross-attention to context
        return NoisePredictor.PredictNoise(latents, timestep, promptEmbedding);
    }

    /// <summary>
    /// Concatenates two latent tensors along the time dimension.
    /// </summary>
    protected virtual Tensor<T> ConcatenateLatents(Tensor<T> a, Tensor<T> b)
    {
        // Latents are [batch, channels, time frames, mel bins]: time is axis 2.
        return Engine.TensorConcatenate<T>(new[] { a, b }, axis: 2);
    }

    /// <summary>
    /// Concatenates two audio waveforms.
    /// </summary>
    protected virtual Tensor<T> ConcatenateAudio(Tensor<T> a, Tensor<T> b)
    {
        return Engine.TensorConcatenate<T>(new[] { a, b }, axis: a._shape.Length - 1);
    }

    #endregion
}
