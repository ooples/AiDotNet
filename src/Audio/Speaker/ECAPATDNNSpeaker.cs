using AiDotNet.LearningRateSchedulers;
using System.Collections.Concurrent;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Audio.Speaker;

/// <summary>
/// ECAPA-TDNN speaker verification and embedding extraction model.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// ECAPA-TDNN (Desplanques et al., Interspeech 2020) is a state-of-the-art speaker embedding
/// architecture that extends x-vectors with Squeeze-Excitation blocks, multi-layer feature
/// aggregation, and channel- and context-dependent statistics pooling. Achieves 0.87% EER
/// on VoxCeleb1 test set.
/// </para>
/// <para>
/// <b>For Beginners:</b> ECAPA-TDNN creates a unique "voiceprint" for any speaker. Feed it
/// audio of someone speaking, and it returns a compact vector (embedding) that captures the
/// speaker's unique voice characteristics. You can compare two embeddings to check if they
/// are the same person (verification) or find the closest match among enrolled speakers
/// (identification).
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 80, outputSize: 192);
/// var model = new ECAPATDNNSpeaker&lt;float&gt;(arch, "ecapa_tdnn.onnx");
/// var embedding = ((ISpeakerEmbeddingExtractor&lt;float&gt;)model).ExtractEmbedding(audio);
/// var result = model.Verify(testAudio, enrolledEmbedding);
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Embedding)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[PreprocessesInput("The ECAPA-TDNN forward converts the caller's time-major [frames, features] (or [batch, frames, features]) input to channel-first [batch, features, frames] before the first 1-D convolution.")]
[StackInputLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Time)]
[ResearchPaper("ECAPA-TDNN: Emphasized Channel Attention, Propagation and Aggregation in TDNN Based Speaker Verification", "https://arxiv.org/abs/2005.07143", Year = 2020, Authors = "Brecht Desplanques, Jenthe Thienpondt, Kris Demuynck")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-3, MinLearningRate = 1e-8,
                WeightDecay = 2e-5, Schedule = LearningRateSchedulerType.Cyclic,
                StepSize = 65000, CyclicPolicy = CyclicLRScheduler.CyclicMode.Triangular2,
                Source = "Desplanques et al. 2020, Sec. 3: Adam with a cyclical learning rate between 1e-8 and 1e-3 under the triangular2 policy, one cycle lasting 130k iterations so the half-cycle is 65k, and weight decay 2e-5 on all weights except the AAM-softmax weights, which use 2e-4.")]
public partial class ECAPATDNNSpeaker<T> : SpeakerRecognitionBase<T>, ISpeakerVerifier<T>, ISpeakerEmbeddingExtractor<T>
{
    #region Fields

    private readonly ECAPATDNNSpeakerOptions _options;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;

    // The ECAPA-TDNN encoder that runs the default topology; null when the caller supplied layers.
    private EcapaTdnnBackbone<T>? _backbone;

    #endregion

    #region Properties

    /// <inheritdoc />
    public T DefaultThreshold { get; }
    /// <inheritdoc />
    public ISpeakerEmbeddingExtractor<T> EmbeddingExtractor => this;
    /// <inheritdoc />
    public new bool IsOnnxMode => !_useNativeMode && OnnxEncoder is not null;
    /// <inheritdoc />
    public double MinimumDurationSeconds => _options.MinDurationSeconds;
    public double VerificationThreshold => NumOps.ToDouble(DefaultThreshold);

    #endregion

    #region Constructors

    /// <summary>
    /// Creates an ECAPA-TDNN speaker model in ONNX inference mode.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="modelPath">Path to the ONNX model file.</param>
    /// <param name="options">Model options. If null, defaults are used.</param>
    public ECAPATDNNSpeaker(NeuralNetworkArchitecture<T> architecture, string modelPath, ECAPATDNNSpeakerOptions? options = null)
        : base(architecture)
    {
        _options = options ?? new ECAPATDNNSpeakerOptions();
        Options = _options;
        _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        EmbeddingDimension = _options.EmbeddingDim;
        DefaultThreshold = NumOps.FromDouble(_options.DefaultThreshold);
        _options.ModelPath = modelPath;
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    /// <summary>
    /// Creates an ECAPA-TDNN speaker model in native training mode.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="options">Model options. If null, defaults are used.</param>
    /// <param name="optimizer">Optimizer for training. If null, AdamW is used.</param>
    public ECAPATDNNSpeaker(NeuralNetworkArchitecture<T> architecture, ECAPATDNNSpeakerOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new ECAPATDNNSpeakerOptions();
        Options = _options;
        _useNativeMode = true;
        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        _optimizer = optimizer
    ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
    ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this,
        new AiDotNet.Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
        { InitialLearningRate = _options.LearningRate });
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        base.SampleRate = _options.SampleRate;
        EmbeddingDimension = _options.EmbeddingDim;
        DefaultThreshold = NumOps.FromDouble(_options.DefaultThreshold);
        InitializeLayers();
    }

    internal static async Task<ECAPATDNNSpeaker<T>> CreateAsync(ECAPATDNNSpeakerOptions? options = null, IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new ECAPATDNNSpeakerOptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("ecapa_tdnn", "ecapa_tdnn.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: options.NumMels, outputSize: options.EmbeddingDim);
        return new ECAPATDNNSpeaker<T>(arch, mp, options);
    }

    #endregion

    #region ISpeakerVerifier

    /// <inheritdoc />
    public SpeakerVerificationResult<T> Verify(Tensor<T> audio, Tensor<T> referenceEmbedding)
        => Verify(audio, referenceEmbedding, DefaultThreshold);

    /// <inheritdoc />
    public SpeakerVerificationResult<T> Verify(Tensor<T> audio, Tensor<T> referenceEmbedding, T threshold)
    {
        ThrowIfDisposed();
        var testEmbedding = ExtractEmbedding(audio);
        var score = ComputeCosineSimilarity(testEmbedding, referenceEmbedding);
        bool isAccepted = NumOps.GreaterThanOrEquals(score, threshold);
        var confidence = NumOps.Abs(NumOps.Subtract(score, threshold));
        return new SpeakerVerificationResult<T> { IsAccepted = isAccepted, Score = score, Threshold = threshold, Confidence = confidence };
    }

    /// <inheritdoc />
    public SpeakerVerificationResult<T> VerifyWithReferenceAudio(Tensor<T> audio, Tensor<T> referenceAudio)
    {
        ThrowIfDisposed();
        var refEmb = ExtractEmbedding(referenceAudio);
        return Verify(audio, refEmb);
    }

    /// <inheritdoc />
    public Task<SpeakerVerificationResult<T>> VerifyAsync(Tensor<T> audio, Tensor<T> referenceEmbedding, CancellationToken cancellationToken = default)
        => Task.Run(() => Verify(audio, referenceEmbedding), cancellationToken);

    /// <inheritdoc />
    public SpeakerProfile<T> Enroll(IReadOnlyList<Tensor<T>> enrollmentAudio)
    {
        ThrowIfDisposed();
        if (enrollmentAudio.Count == 0) throw new ArgumentException("At least one audio sample required for enrollment.");
        var embeddings = enrollmentAudio.Select(a => ExtractEmbedding(a)).ToList();
        var aggregated = AggregateEmbeddings(embeddings);
        double totalDuration = enrollmentAudio.Sum(a => (double)a.Length / SampleRate);
        return new SpeakerProfile<T>
        {
            SpeakerId = Guid.NewGuid().ToString(),
            Embedding = aggregated,
            NumEnrollmentSamples = enrollmentAudio.Count,
            TotalEnrollmentDuration = totalDuration,
            CreatedAt = DateTime.UtcNow,
            UpdatedAt = DateTime.UtcNow
        };
    }

    /// <inheritdoc />
    public SpeakerProfile<T> Enroll(Tensor<T> enrollmentAudio) => Enroll([enrollmentAudio]);

    /// <inheritdoc />
    public SpeakerProfile<T> UpdateProfile(SpeakerProfile<T> existingProfile, Tensor<T> newAudio)
    {
        ThrowIfDisposed();
        var newEmb = ExtractEmbedding(newAudio);
        var aggregated = AggregateEmbeddings([existingProfile.Embedding, newEmb]);
        return new SpeakerProfile<T>
        {
            SpeakerId = existingProfile.SpeakerId,
            Embedding = aggregated,
            NumEnrollmentSamples = existingProfile.NumEnrollmentSamples + 1,
            TotalEnrollmentDuration = existingProfile.TotalEnrollmentDuration + ((double)newAudio.Length / SampleRate),
            CreatedAt = existingProfile.CreatedAt,
            UpdatedAt = DateTime.UtcNow
        };
    }

    /// <inheritdoc />
    public T ComputeScore(Tensor<T> audio, Tensor<T> referenceEmbedding)
    {
        ThrowIfDisposed();
        var testEmb = ExtractEmbedding(audio);
        return ComputeCosineSimilarity(testEmb, referenceEmbedding);
    }

    /// <inheritdoc />
    public T GetThresholdForFAR(double targetFAR)
    {
        double threshold = 0.85 - Math.Log10(1.0 / targetFAR) * 0.1;
        threshold = Math.Max(0.3, Math.Min(0.95, threshold));
        return NumOps.FromDouble(threshold);
    }

    #endregion

    #region ISpeakerEmbeddingExtractor

    /// <inheritdoc />
    public Tensor<T> ExtractEmbedding(Tensor<T> audio)
    {
        ThrowIfDisposed();
        var features = PreprocessAudio(audio);
        Tensor<T> raw = IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(features) : Predict(features);
        return NormalizeEmbedding(raw);
    }

    /// <inheritdoc />
    public Task<Tensor<T>> ExtractEmbeddingAsync(Tensor<T> audio, CancellationToken cancellationToken = default)
        => Task.Run(() => ExtractEmbedding(audio), cancellationToken);

    /// <inheritdoc />
    public IReadOnlyList<Tensor<T>> ExtractEmbeddings(IReadOnlyList<Tensor<T>> audioSegments)
        => audioSegments.Select(a => ExtractEmbedding(a)).ToList();

    /// <inheritdoc />
    public T ComputeSimilarity(Tensor<T> embedding1, Tensor<T> embedding2)
        => ComputeCosineSimilarity(embedding1, embedding2);

    Tensor<T> ISpeakerEmbeddingExtractor<T>.AggregateEmbeddings(IReadOnlyList<Tensor<T>> embeddings)
        => AggregateEmbeddings(embeddings);

    Tensor<T> ISpeakerEmbeddingExtractor<T>.NormalizeEmbedding(Tensor<T> embedding)
        => NormalizeEmbedding(embedding);

    #endregion

    #region NeuralNetworkBase

    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            _backbone = TryBindSuppliedLayers(Architecture.Layers);
            return;
        }

        // Channels holds one width per stage, the MFA convolution last; the backbone validates the
        // rest of the stage lists against it.
        if (_options.Channels is null || _options.Channels.Length == 0)
            throw new ArgumentException("ECAPATDNNSpeakerOptions.Channels must list at least one stage width.");

        // Real 1-D convolutions over time with the paper's SE-Res2Blocks, MFA and attentive
        // statistics pooling. Its layers are published through Layers, so training, serialization and
        // clone walk the instances the forward runs.
        _backbone = new EcapaTdnnBackbone<T>(
            _options.Channels, _options.KernelSizes, _options.Dilations, _options.Res2NetScale,
            _options.SEBottleneckDim, _options.AttentionChannels, _options.EmbeddingDim);
        Layers.AddRange(_backbone.Layers);
    }

    /// <summary>
    /// Routes a supplied stack that has the ECAPA-TDNN layout of these options, such as the one
    /// <c>LayerHelper.CreateDefaultECAPATDNNSpeakerLayers</c> builds, through the encoder graph.
    /// </summary>
    /// <remarks>
    /// Those layers are not a sequential chain: run one after another they would skip the
    /// channel-first conversion, the Res2Net splits, the MFA concatenation and the attentive pooling.
    /// The stack binds only when it is exactly that layout, so a stack with extra layers, or a
    /// genuinely custom one, keeps running as the sequential chain it was written as.
    /// </remarks>
    private EcapaTdnnBackbone<T>? TryBindSuppliedLayers(IReadOnlyList<ILayer<T>> supplied)
    {
        if (_options.Channels is null || _options.Channels.Length < 2) return null;

        EcapaTdnnBackbone<T> backbone;
        try
        {
            backbone = new EcapaTdnnBackbone<T>(
                _options.Channels, _options.KernelSizes, _options.Dilations, _options.Res2NetScale,
                _options.SEBottleneckDim, _options.AttentionChannels, _options.EmbeddingDim);
        }
        catch (ArgumentException)
        {
            // Options that cannot describe an ECAPA-TDNN layout cannot match the stack either.
            return null;
        }

        if (backbone.Layers.Count != supplied.Count) return null;
        try
        {
            backbone.BindTo(supplied);
        }
        catch (InvalidOperationException)
        {
            // A layer type or convolution contract differs, so this is not the layout.
            return null;
        }

        return backbone;
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxEncoder is not null) return OnnxEncoder.Run(input);
        return ForwardNative(input);
    }

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => ForwardNative(input);

    private bool _lazyShapesProbed;

    // True while the probe runs: entering or leaving training mode builds the parameter layout, which calls
    // back into ResolveLazyLayerShapes, and that re-entry must not start a second probe.
    private bool _lazyShapesProbing;

    /// <inheritdoc/>
    /// <remarks>
    /// ECAPA-TDNN is not a sequential chain (Res2Net splits, the MFA concatenation, pooling over
    /// time), so the base walk would mis-size its convolutions. Resolve through the real topology
    /// with a short [frames, NumMels] feature matrix.
    /// </remarks>
    protected override void ResolveLazyLayerShapes()
    {
        if (!_useNativeMode) return;
        if (_backbone is null)
        {
            // A caller-supplied stack is an ordinary sequential chain, which the base walk resolves.
            base.ResolveLazyLayerShapes();
            return;
        }

        if (_lazyShapesProbed || _lazyShapesProbing) return;

        _lazyShapesProbing = true;
        bool wasTraining = IsTrainingMode;
        try
        {
            if (wasTraining) SetTrainingMode(false);
            // Reflection padding needs more frames than the widest dilated convolution pads.
            int frames = Math.Max(8, EcapaTdnnBackbone<T>.MinimumFrames(_options.KernelSizes, _options.Dilations));
            _ = ForwardNative(new Tensor<T>(new[] { frames, _options.NumMels }));

            // Only a probe that completed resolved the shapes; a failed one must run, and fail, again.
            _lazyShapesProbed = true;
        }
        finally
        {
            try
            {
                if (wasTraining) SetTrainingMode(true);
            }
            finally
            {
                _lazyShapesProbing = false;
            }
        }
    }

    /// <summary>
    /// Runs time-major features <c>[T, F]</c> (or <c>[B, T, F]</c>) through the encoder to an
    /// embedding <c>[EmbeddingDim]</c> (or <c>[B, EmbeddingDim]</c>).
    /// </summary>
    private Tensor<T> ForwardNative(Tensor<T> input)
    {
        if (_backbone is null)
        {
            var c = input;
            foreach (var l in Layers) c = l.Forward(c);
            return c;
        }

        _backbone.BindTo(Layers);
        var embedding = _backbone.Forward(EcapaTdnnBackbone<T>.ToChannelFirst(input));
        return input.Shape.Length == 2
            ? Engine.Reshape(embedding, new[] { embedding.Shape[embedding.Shape.Length - 1] })
            : embedding;
    }

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    /// <inheritdoc />
    /// <remarks>
    /// A waveform <c>[samples]</c> or <c>[batch, samples]</c> becomes speechbrain's ECAPA input: its <c>Fbank</c>
    /// (25 ms Hamming STFT every 10 ms, <see cref="ECAPATDNNSpeakerOptions.NumMels"/> HTK-mel bands, 10 log10 floored
    /// 80 dB below the maximum, sentence mean removed), <c>[frames, NumMels]</c> or <c>[batch, frames, NumMels]</c>.
    /// No front end was ever assigned, so the raw waveform reached the encoder and every
    /// <c>ExtractEmbedding(waveform)</c> threw. Input that is already time-major features (rank 3, or rank 2 whose
    /// last axis is <c>NumMels</c>) passes through unchanged.
    /// </remarks>
    protected override Tensor<T> PreprocessAudio(Tensor<T> rawAudio)
    {
        if (MfccExtractor is not null) return MfccExtractor.Extract(rawAudio);
        if (rawAudio.Rank >= 3 || (rawAudio.Rank == 2 && rawAudio.Shape[1] == _options.NumMels)) return rawAudio;

        var filters = _fbankFilters ??= SpeechBrainFbank.Filters(_options.NumMels, _options.SampleRate);
        var all = rawAudio.Cast<double>().ToArray();
        if (rawAudio.Rank == 1) return FbankTensor(all, filters);
        if (rawAudio.Rank != 2)
            throw new ArgumentException(
                $"ECAPA-TDNN audio must be [samples] or [batch, samples]; got rank {rawAudio.Rank}.", nameof(rawAudio));

        int batch = rawAudio.Shape[0], samples = rawAudio.Shape[1];
        var items = new Tensor<T>[batch];
        for (int b = 0; b < batch; b++)
        {
            var wave = new double[samples];
            Array.Copy(all, b * samples, wave, 0, samples);
            items[b] = FbankTensor(wave, filters);
        }
        return Engine.TensorStack(items, 0);
    }

    private double[,]? _fbankFilters;

    private static Tensor<T> FbankTensor(double[] wave, double[,] filters)
    {
        var features = SpeechBrainFbank.Features(wave, filters);
        int frames = features.GetLength(0), mels = features.GetLength(1);
        var flat = new double[frames * mels];
        Buffer.BlockCopy(features, 0, flat, 0, flat.Length * sizeof(double));
        return new Tensor<double>(flat, [frames, mels]).Cast<T>();
    }

    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> o) => NormalizeEmbedding(o);

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "ECAPA-TDNN-Native" : "ECAPA-TDNN-ONNX",
            Description = "ECAPA-TDNN Speaker Embedding (Desplanques et al., Interspeech 2020)",
            Complexity = _options.Channels.Length
        };
        m.AdditionalInfo["EmbeddingDim"] = _options.EmbeddingDim.ToString();
        m.AdditionalInfo["Res2NetScale"] = _options.Res2NetScale.ToString();
        return m;
    }





    #endregion

    #region Disposal

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(ECAPATDNNSpeaker<T>)); }

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        if (_disposed) return;
        if (disposing) OnnxEncoder?.Dispose();
        _disposed = true;
        base.Dispose(disposing);
    }

    #endregion
}
