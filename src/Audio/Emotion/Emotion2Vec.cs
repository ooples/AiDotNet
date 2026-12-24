using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.NeuralNetworks;
using AiDotNet.ActivationFunctions;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Audio.Classification;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.Audio.Emotion;

/// <summary>
/// emotion2vec universal speech emotion recognition model.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// emotion2vec (Ma et al., 2023) is a universal speech emotion representation model using
/// self-supervised pre-training on unlabeled speech followed by fine-tuning. It achieves
/// state-of-the-art results across multiple SER benchmarks with a single model.
/// </para>
/// <para>
/// <b>For Beginners:</b> emotion2vec detects emotions from speech. Feed it audio of someone
/// talking and it tells you what emotion they're expressing (happy, sad, angry, etc.) along
/// with a confidence score. It can also measure arousal (calm vs excited) and valence
/// (negative vs positive).
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 80, outputSize: 7);
/// var model = new Emotion2Vec&lt;float&gt;(arch, "emotion2vec.onnx");
/// var result = model.RecognizeEmotion(speechAudio);
/// // Result is available in the returned value
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.EmbeddingModel)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("emotion2vec: Self-Supervised Pre-Training for Speech Emotion Representation", "https://arxiv.org/abs/2312.15185", Year = 2023, Authors = "Ziyang Ma, Zhisheng Zheng, Jiaxin Ye, Jinchao Li, Zhifu Gao, Shiliang Zhang, Xie Chen")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 7.5e-5, WeightDecay = 0.01,
                WarmupFraction = 0.05,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Source = "Ma et al. 2023, Sec. 3.1: Adam with a learning rate of 7.5e-5 and a weight "
                        + "decay of 1e-2, under a cosine learning rate scheduler with a linear warm-up "
                        + "over 5 percent of training.")]
public partial class Emotion2Vec<T> : AudioClassifierBase<T>, IEmotionRecognizer<T>
{
    #region Fields

    private readonly Emotion2VecOptions _options;
    private AiDotNet.Audio.Foundations.Wav2Vec2Network<T>? _network;
    private DenseLayer<T>? _head;
    private Random _random = Tensors.Helpers.RandomHelper.CreateSeededRandom(43);
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;

    #endregion

    #region IEmotionRecognizer Properties

    /// <inheritdoc />
    public IReadOnlyList<string> SupportedEmotions => _options.EmotionLabels;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates an emotion2vec model in ONNX inference mode.
    /// </summary>
    public Emotion2Vec(NeuralNetworkArchitecture<T> architecture, string modelPath, Emotion2VecOptions? options = null)
        : base(architecture, new CrossEntropyWithLogitsLoss<T>())
    {
        _options = options ?? new Emotion2VecOptions();
        Options = _options;
        _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        _options.ModelPath = modelPath;
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    /// <summary>
    /// Creates an emotion2vec model in native training mode.
    /// </summary>
    public Emotion2Vec(NeuralNetworkArchitecture<T> architecture, Emotion2VecOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, new CrossEntropyWithLogitsLoss<T>())
    {
        _options = options ?? new Emotion2VecOptions();
        Options = _options;
        _useNativeMode = true;
        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        _optimizer = optimizer ?? WithoutClipping(PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this, learningRateOverride: _options.LearningRate, weightDecayOverride: _options.WeightDecay)
    ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this,
        new AiDotNet.Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
        { InitialLearningRate = _options.LearningRate }));
        // Neither the paper nor released training code gives a clipping norm, so the gradients are not clipped.
        MaxGradNorm = NumOps.Zero;
        base.SampleRate = _options.SampleRate;
        InitializeLayers();
    }

    // The optimizer clips on its own, by default at norm 1, whatever the model's own limit is.
    private static IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> WithoutClipping(IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer)
    {
        if (optimizer.GetOptions() is AiDotNet.Models.Options.GradientBasedOptimizerOptions<T, Tensor<T>, Tensor<T>> options)
            options.EnableGradientClipping = false;
        return optimizer;
    }

    internal static async Task<Emotion2Vec<T>> CreateAsync(Emotion2VecOptions? options = null, IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new Emotion2VecOptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("emotion2vec", "emotion2vec.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: 1, outputSize: options.NumClasses);
        return new Emotion2Vec<T>(arch, mp, options);
    }

    #endregion

    #region IEmotionRecognizer

    /// <inheritdoc />
    public EmotionResult<T> RecognizeEmotion(Tensor<T> audio)
    {
        ThrowIfDisposed();
        var probs = GetEmotionProbabilities(audio);
        var entries = probs.ToList();
        var sorted = (entries.Count == 0
                ? Array.Empty<int>()
                : AudioEngineOps.StableDescendingOrder(Engine, new Tensor<T>(entries.Select(p => p.Value).ToArray(), [entries.Count])))
            .Select(i => entries[i]).ToList();
        string primary = sorted[0].Key;
        T confidence = sorted[0].Value;
        string? secondary = sorted.Count > 1 && NumOps.GreaterThan(sorted[1].Value, NumOps.FromDouble(0.1)) ? sorted[1].Key : null;

        return new EmotionResult<T>
        {
            Emotion = primary,
            Confidence = confidence,
            SecondaryEmotion = secondary,
            Arousal = _options.IncludeArousalValence ? ComputeArousalFromProbs(probs) : default,
            Valence = _options.IncludeArousalValence ? ComputeValenceFromProbs(probs) : default
        };
    }

    /// <inheritdoc />
    public IReadOnlyDictionary<string, T> GetEmotionProbabilities(Tensor<T> audio)
    {
        ThrowIfDisposed();
        var features = PreprocessAudio(audio);
        Tensor<T> logits = IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(features) : Predict(features);

        // Softmax
        var probs = new Dictionary<string, T>();
        T[] values = AudioEngineOps.SoftmaxOrUniform(Engine, logits, _options.NumClasses);
        for (int i = 0; i < _options.NumClasses && i < _options.EmotionLabels.Length; i++)
            probs[_options.EmotionLabels[i]] = values[i];

        return probs;
    }

    /// <inheritdoc />
    public IReadOnlyList<TimedEmotionResult<T>> RecognizeEmotionTimeSeries(Tensor<T> audio, int windowSizeMs = 1000, int hopSizeMs = 500)
    {
        ThrowIfDisposed();
        var results = new List<TimedEmotionResult<T>>();
        int windowSamples = _options.SampleRate * windowSizeMs / 1000;
        int hopSamples = _options.SampleRate * hopSizeMs / 1000;

        for (int start = 0; start + windowSamples <= audio.Length; start += hopSamples)
        {
            var chunk = Engine.TensorSlice(AudioEngineOps.Flatten(Engine, audio), [start], [windowSamples]);
            var result = RecognizeEmotion(chunk);
            results.Add(new TimedEmotionResult<T>
            {
                Emotion = result.Emotion,
                Confidence = result.Confidence,
                SecondaryEmotion = result.SecondaryEmotion,
                Arousal = result.Arousal,
                Valence = result.Valence,
                StartTime = start / (double)_options.SampleRate,
                EndTime = (start + windowSamples) / (double)_options.SampleRate
            });
        }
        return results;
    }

    /// <inheritdoc />
    public T GetArousal(Tensor<T> audio)
    {
        ThrowIfDisposed();
        return ComputeArousalFromProbs(GetEmotionProbabilities(audio));
    }

    /// <inheritdoc />
    public T GetValence(Tensor<T> audio)
    {
        ThrowIfDisposed();
        return ComputeValenceFromProbs(GetEmotionProbabilities(audio));
    }

    private T ComputeArousalFromProbs(IReadOnlyDictionary<string, T> probs)
    {
        double arousal = 0;
        if (probs.TryGetValue("angry", out var angry)) arousal += NumOps.ToDouble(angry) * 0.8;
        if (probs.TryGetValue("happy", out var happy)) arousal += NumOps.ToDouble(happy) * 0.6;
        if (probs.TryGetValue("fearful", out var fear)) arousal += NumOps.ToDouble(fear) * 0.5;
        if (probs.TryGetValue("surprised", out var surprised)) arousal += NumOps.ToDouble(surprised) * 0.7;
        if (probs.TryGetValue("sad", out var sad)) arousal -= NumOps.ToDouble(sad) * 0.4;
        if (probs.TryGetValue("neutral", out var neutral)) arousal -= NumOps.ToDouble(neutral) * 0.2;
        return NumOps.FromDouble(Math.Max(-1, Math.Min(1, arousal)));
    }

    private T ComputeValenceFromProbs(IReadOnlyDictionary<string, T> probs)
    {
        double valence = 0;
        if (probs.TryGetValue("happy", out var happy)) valence += NumOps.ToDouble(happy) * 0.9;
        if (probs.TryGetValue("surprised", out var surprised)) valence += NumOps.ToDouble(surprised) * 0.3;
        if (probs.TryGetValue("angry", out var angry)) valence -= NumOps.ToDouble(angry) * 0.7;
        if (probs.TryGetValue("sad", out var sad)) valence -= NumOps.ToDouble(sad) * 0.8;
        if (probs.TryGetValue("fearful", out var fear)) valence -= NumOps.ToDouble(fear) * 0.6;
        if (probs.TryGetValue("disgusted", out var disgusted)) valence -= NumOps.ToDouble(disgusted) * 0.7;
        return NumOps.FromDouble(Math.Max(-1, Math.Min(1, valence)));
    }

    /// <inheritdoc />
    /// <remarks>The mean of the encoder's frames, <c>[TransformerDim]</c>; what the graph returns in ONNX mode.</remarks>
    public Vector<T> ExtractEmotionFeatures(Tensor<T> audio)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxEncoder is not null) return OnnxEncoder.Run(audio).ToVector();
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return Utterances(Engine.Reshape(audio, new[] { 1, audio.Length }), training: false).ToVector();
    }

    #endregion

    #region NeuralNetworkBase

    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        var native = BuildNativeLayers(Architecture, _options, Engine);
        _network = native.Network;
        _head = native.Head;
        _random = Tensors.Helpers.RandomHelper.CreateSeededRandom(unchecked(ResolveWaveformSeed(Architecture, _options.Seed) + 1));
        Layers.AddRange(native.Layers);
    }

    /// <summary>Constructs the native encoder and head in parameter order for the model and its layer factory.</summary>
    internal static (List<LayerBase<T>> Layers, AiDotNet.Audio.Foundations.Wav2Vec2Network<T> Network, DenseLayer<T> Head) BuildNativeLayers(
        NeuralNetworkArchitecture<T> architecture, Emotion2VecOptions options, IEngine engine)
    {
        if (architecture is null) throw new ArgumentNullException(nameof(architecture));
        if (architecture.Layers is not null && architecture.Layers.Count > 0)
            throw new ArgumentException("Emotion2Vec builds the emotion2vec network; custom layers in the architecture are not supported.");
        var layers = new List<LayerBase<T>>();
        // Extract waveform features and encode their context across the clip.
        var network = new AiDotNet.Audio.Foundations.Wav2Vec2Network<T>(engine, layers, options.ToConfiguration());

        // Project the pooled recording into emotion logits.
        var head = new DenseLayer<T>(options.NumClasses, (IActivationFunction<T>)new IdentityActivation<T>());
        var seed = Tensors.Helpers.RandomHelper.CreateSeededRandom(ResolveWaveformSeed(architecture, options.Seed));
        network.InitializeLikeReference(seed);
        double bound = 1 / Math.Sqrt(options.TransformerDim);
        double Even() => bound * ((2 * seed.NextDouble()) - 1);
        AiDotNet.TextToSpeech.CodecBased.TorchParameters.Linear(engine, head, options.TransformerDim, options.NumClasses, Even, Even);
        layers.Add(head);
        return (layers, network, head);
    }

    internal AiDotNet.Audio.Foundations.Wav2Vec2Network<T> Network => _network ?? throw new InvalidOperationException("The native network is not initialized.");
    private DenseLayer<T> Head => _head ?? throw new InvalidOperationException("The native network is not initialized.");

    /// <inheritdoc />
    /// <remarks>Steps may skip layers, so no two have the same graph.</remarks>
    private protected override bool TrainingForwardSkipsLayersPerStep => true;

    /// <summary>Loads the weights of FunASR's emotion2vec, the format the authors publish.</summary>
    /// <param name="read">Gives a tensor's values by its name (without <c>d2v_model.</c>) and shape.</param>
    /// <param name="audioEncoderLayers">How many of the transformer layers the checkpoint keeps in its audio encoder; the published models keep 4.</param>
    /// <param name="head">Whether to load the emotion head. The models that were only pre-trained have none.</param>
    internal void LoadTorchWeights(Func<string, int[], double[]> read, int audioEncoderLayers = 4, bool head = true)
    {
        if (read is null) throw new ArgumentNullException(nameof(read));
        try
        {
            int width = _options.TransformerDim, classes = _options.NumClasses;
            AiDotNet.Audio.Foundations.Data2Vec2<T>.LoadTorchWeights(Engine, Network, null, read, audioEncoderLayers, decoder: false);
            if (head)
                AiDotNet.TextToSpeech.CodecBased.TorchParameters.Linear(Engine, Head, width, classes, read("proj.weight", new[] { classes, width }), read("proj.bias", new[] { classes }));
        }
        finally
        {
            // Loading writes tensors in place, including when a later checkpoint entry is invalid.
            InvalidateCachesAfterParameterWrite();
        }
    }

    // The mean of the encoder's frames, [B, H].
    private Tensor<T> Utterances(Tensor<T> audio, bool training)
    {
        var waveforms = AiDotNet.Audio.Foundations.Wav2Vec2Network<T>.Waveforms(Engine, audio, _options.NormalizeWaveform);
        return Engine.ReduceMean(Network.Contextualize(Network.LocalFeatures(waveforms), null, training, _random), new[] { 1 }, keepDims: false);
    }

    private Tensor<T> Scores(Tensor<T> audio, bool training)
    {
        var y = Head.Forward(Utterances(audio, training));
        return audio.Rank == 1 ? Engine.Reshape(y, new[] { _options.NumClasses }) : y;
    }

    /// <inheritdoc />
    /// <remarks>The scores of every emotion before the softmax, <c>[NumClasses]</c> for a waveform and <c>[B, NumClasses]</c> for several.</remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        return IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(input) : Scores(input, training: false);
    }

    /// <inheritdoc />
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        ThrowIfDisposed();
        return IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(input) : Scores(input, training: IsTrainingMode);
    }

    /// <inheritdoc />
    /// <remarks>The forward is not a fold of <c>Layers</c>; the activations are those the encoder computes.</remarks>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
        => _useNativeMode ? ObservedLayerActivations(input) : new Dictionary<string, Tensor<T>>();

    /// <inheritdoc />
    /// <remarks>The network reads the waveform itself.</remarks>
    protected override Tensor<T> PreprocessAudio(Tensor<T> rawAudio) => rawAudio;

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;

    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> o) => o;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "emotion2vec-Native" : "emotion2vec-ONNX",
            Description = "emotion2vec Universal Speech Emotion Representation (Ma et al., 2023)",
            Complexity = _options.NumTransformerLayers
        };
        m.AdditionalInfo["NumClasses"] = _options.NumClasses.ToString();
        m.AdditionalInfo["TransformerDim"] = _options.TransformerDim.ToString();
        return m;
    }





    #endregion

    #region Disposal

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(Emotion2Vec<T>)); }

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
