using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Audio.Foundations;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Audio.Classification;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Audio.Emotion;

/// <summary>
/// WavLM-SER speech emotion recognition model (fine-tuned WavLM, Chen et al., 2022).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// WavLM-SER fine-tunes the WavLM self-supervised model for speech emotion recognition.
/// WavLM's pre-training with masked prediction and denoising produces robust features that
/// achieve 71%+ weighted accuracy on IEMOCAP and are robust to noise and recording conditions.
/// </para>
/// <para>
/// <b>For Beginners:</b> WavLM-SER takes a model that already understands human speech deeply,
/// then teaches it to recognize emotions. Because it starts with such strong speech understanding,
/// it can pick up on subtle vocal cues—like slight tremors in fear, pitch changes in excitement,
/// or the flat tone of sadness—that simpler models miss entirely.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 1, outputSize: 7);
/// var model = new WavLMSER&lt;float&gt;(arch, "wavlm_ser.onnx");
/// var result = model.RecognizeEmotion(speechAudio);
/// // Result is available in the returned value
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing", "https://arxiv.org/abs/2110.13900", Year = 2022, Authors = "Sanyuan Chen, Chengyi Wang, Zhengyang Chen, Yu Wu, Shujie Liu, Zhuo Chen, Jinyu Li, Naoyuki Kanda, Takuya Yoshioka, Xiong Xiao, Jian Wu, Long Zhou, Shuo Ren, Yanmin Qian, Yao Qian, Jian Wu, Michael Zeng, Xiangzhan Yu, Furu Wei")]
internal partial class WavLMSER<T> : AudioClassifierBase<T>, IEmotionRecognizer<T>
{
    #region Fields

    private readonly WavLMSEROptions _options;
    private WavLmNetwork<T>? _network;
    private UtteranceHead<T>? _head;
    private Random _random = Tensors.Helpers.RandomHelper.CreateSeededRandom(43);
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;

    #endregion

    #region IEmotionRecognizer Properties

    public IReadOnlyList<string> SupportedEmotions => _options.EmotionLabels;

    #endregion

    #region Constructors

    public WavLMSER(NeuralNetworkArchitecture<T> architecture, string modelPath, WavLMSEROptions? options = null)
        : base(architecture, new CrossEntropyWithLogitsLoss<T>())
    {
        _options = options ?? new WavLMSEROptions();
        Options = _options;
        _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        _options.ModelPath = modelPath;
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    public WavLMSER(NeuralNetworkArchitecture<T> architecture, WavLMSEROptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, new CrossEntropyWithLogitsLoss<T>())
    {
        _options = options ?? new WavLMSEROptions();
        Options = _options;
        _useNativeMode = true;
        // Train raw logits with the classifier objective and honor the public optimization options.
        // A caller-supplied optimizer remains the full-customization path for alternate schedules.
        _optimizer = optimizer ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = _options.LearningRate,
                WeightDecay = _options.WeightDecay,
                EnableGradientClipping = false,
            });
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        // Neither the paper nor released training code gives a clipping norm, so the gradients are not clipped.
        MaxGradNorm = NumOps.Zero;
        base.SampleRate = _options.SampleRate;
        InitializeLayers();
    }

    private static void ValidateOptions(WavLMSEROptions options)
    {
        if (options.HiddenDim <= 0) throw new ArgumentOutOfRangeException(nameof(options.HiddenDim));
        if (options.NumLayers <= 0) throw new ArgumentOutOfRangeException(nameof(options.NumLayers));
        if (options.NumAttentionHeads <= 0) throw new ArgumentOutOfRangeException(nameof(options.NumAttentionHeads));
        if (options.HiddenDim % options.NumAttentionHeads != 0)
            throw new ArgumentException("HiddenDim must be divisible by NumAttentionHeads.", nameof(options));
        if (options.FeedForwardDim <= 0) throw new ArgumentOutOfRangeException(nameof(options.FeedForwardDim));
        if (options.FeatureEncoderDim <= 0) throw new ArgumentOutOfRangeException(nameof(options.FeatureEncoderDim));
        if (options.NumClasses <= 0) throw new ArgumentOutOfRangeException(nameof(options.NumClasses));
        if (options.EmotionLabels is null || options.EmotionLabels.Length != options.NumClasses)
            throw new ArgumentException("EmotionLabels must contain exactly NumClasses labels.", nameof(options));
        if (options.LearningRate <= 0 || double.IsNaN(options.LearningRate) || double.IsInfinity(options.LearningRate))
            throw new ArgumentOutOfRangeException(nameof(options.LearningRate));
        if (options.WeightDecay < 0 || double.IsNaN(options.WeightDecay) || double.IsInfinity(options.WeightDecay))
            throw new ArgumentOutOfRangeException(nameof(options.WeightDecay));
        UtteranceHead<T>.ValidateDropout(options.DropoutRate, nameof(options.DropoutRate));
    }

    internal static async Task<WavLMSER<T>> CreateAsync(WavLMSEROptions? options = null, IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new WavLMSEROptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("wavlm_ser", $"wavlm_ser_{options.Variant}.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: 1, outputSize: options.NumClasses);
        return new WavLMSER<T>(arch, mp, options);
    }

    #endregion

    #region IEmotionRecognizer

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

    public IReadOnlyDictionary<string, T> GetEmotionProbabilities(Tensor<T> audio)
    {
        ThrowIfDisposed();
        var features = PreprocessAudio(audio);
        // PredictCore now applies the softmax head (PostprocessOutput) for BOTH native and ONNX modes,
        // so Predict already returns a normalized probability distribution. Route both modes through it
        // and read the probabilities directly — re-running softmax here (as the old native path did on
        // Predict's already-softmax'd output) would double-softmax and flatten the distribution.
        var probsTensor = Predict(features);

        if (_options.NumClasses <= 0)
            throw new InvalidOperationException("NumClasses must be positive.");
        if (_options.EmotionLabels is null || _options.EmotionLabels.Length == 0)
            throw new InvalidOperationException("EmotionLabels must be non-empty.");

        var probs = new Dictionary<string, T>();
        int numClasses = Math.Min(_options.NumClasses, Math.Min(_options.EmotionLabels.Length, probsTensor.Length));
        T[] values = AudioEngineOps.Head(Engine, probsTensor, numClasses);
        for (int i = 0; i < numClasses; i++)
            probs[_options.EmotionLabels[i]] = values[i];

        return probs;
    }

    public IReadOnlyList<TimedEmotionResult<T>> RecognizeEmotionTimeSeries(Tensor<T> audio, int windowSizeMs = 1000, int hopSizeMs = 500)
    {
        ThrowIfDisposed();
        if (_options.SampleRate <= 0)
            throw new InvalidOperationException("SampleRate must be positive.");
        if (windowSizeMs <= 0)
            throw new ArgumentOutOfRangeException(nameof(windowSizeMs), "Window size must be positive.");
        if (hopSizeMs <= 0)
            throw new ArgumentOutOfRangeException(nameof(hopSizeMs), "Hop size must be positive.");
        var results = new List<TimedEmotionResult<T>>();
        int windowSamples = _options.SampleRate * windowSizeMs / 1000;
        int hopSamples = _options.SampleRate * hopSizeMs / 1000;
        if (windowSamples <= 0 || hopSamples <= 0)
            throw new InvalidOperationException("Computed window or hop size in samples is non-positive. Check SampleRate and window/hop parameters.");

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

    public T GetArousal(Tensor<T> audio)
    {
        ThrowIfDisposed();
        return ComputeArousalFromProbs(GetEmotionProbabilities(audio));
    }

    public T GetValence(Tensor<T> audio)
    {
        ThrowIfDisposed();
        return ComputeValenceFromProbs(GetEmotionProbabilities(audio));
    }

    private static double GetProbValue(IReadOnlyDictionary<string, T> probs, string key, INumericOperations<T> numOps)
    {
        // Case-insensitive lookup to handle different label conventions
        // Find the first matching key, then convert that single probability.
        T value = numOps.Zero;
        bool found = false;
        foreach (var kvp in probs)
        {
            if (string.Equals(kvp.Key, key, StringComparison.OrdinalIgnoreCase))
            {
                value = kvp.Value;
                found = true;
                break;
            }
        }
        return found ? numOps.ToDouble(value) : 0.0;
    }

    private T ComputeArousalFromProbs(IReadOnlyDictionary<string, T> probs)
    {
        double arousal = 0;
        arousal += GetProbValue(probs, "angry", NumOps) * 0.8;
        arousal += GetProbValue(probs, "happy", NumOps) * 0.6;
        arousal += GetProbValue(probs, "fearful", NumOps) * 0.5;
        arousal += GetProbValue(probs, "surprised", NumOps) * 0.7;
        arousal -= GetProbValue(probs, "sad", NumOps) * 0.4;
        arousal -= GetProbValue(probs, "neutral", NumOps) * 0.2;
        return NumOps.FromDouble(Math.Max(-1, Math.Min(1, arousal)));
    }

    private T ComputeValenceFromProbs(IReadOnlyDictionary<string, T> probs)
    {
        double valence = 0;
        valence += GetProbValue(probs, "happy", NumOps) * 0.9;
        valence += GetProbValue(probs, "surprised", NumOps) * 0.3;
        valence -= GetProbValue(probs, "angry", NumOps) * 0.7;
        valence -= GetProbValue(probs, "sad", NumOps) * 0.8;
        valence -= GetProbValue(probs, "fearful", NumOps) * 0.6;
        valence -= GetProbValue(probs, "disgusted", NumOps) * 0.7;
        return NumOps.FromDouble(Math.Max(-1, Math.Min(1, valence)));
    }

    /// <remarks>The utterance in one vector, <c>[ClassifierHiddenDim]</c>: what the classifier reads. In ONNX mode, what the graph returns.</remarks>
    public Vector<T> ExtractEmotionFeatures(Tensor<T> audio)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxEncoder is not null) return OnnxEncoder.Run(audio).ToVector();
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return Described(Engine.Reshape(audio, new[] { audio.Length }), training: false, pooled: true).ToVector();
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
    internal static (List<LayerBase<T>> Layers, WavLmNetwork<T> Network, UtteranceHead<T> Head) BuildNativeLayers(
        NeuralNetworkArchitecture<T> architecture, WavLMSEROptions options, IEngine engine)
    {
        if (architecture is null) throw new ArgumentNullException(nameof(architecture));
        ValidateOptions(options);
        UtteranceHead<T>.ValidateProbability(options.LayerDropRate, nameof(options.LayerDropRate));
        UtteranceHead<T>.ValidateProbability(options.MaskTimeProbability, nameof(options.MaskTimeProbability));
        if (architecture.Layers is not null && architecture.Layers.Count > 0)
            throw new ArgumentException("WavLMForSequenceClassification builds its published network; custom layers in the architecture are not supported.");
        var layers = new List<LayerBase<T>>();
        // Extract waveform features and encode their context across the clip.
        var network = new WavLmNetwork<T>(engine, layers, new WavLmConfiguration
        {
            ConvDims = Enumerable.Repeat(options.FeatureEncoderDim, 7).ToArray(),
            HiddenSize = options.HiddenDim,
            Layers = options.NumLayers,
            Heads = options.NumAttentionHeads,
            IntermediateSize = options.FeedForwardDim,
            UseMaskEmbedding = true,
        });

        // Combine encoder states and classify the pooled utterance.
        var head = new UtteranceHead<T>(engine, layers, options.NumLayers + 1, options.HiddenDim, options.ClassifierHiddenDim, options.NumClasses);
        var seed = Tensors.Helpers.RandomHelper.CreateSeededRandom(ResolveWaveformSeed(architecture, options.Seed));
        network.InitializeLikeReference(seed);
        head.InitializeLikeReference(seed);
        return (layers, network, head);
    }

    internal WavLmNetwork<T> Network => _network ?? throw new InvalidOperationException("The native network is not initialized.");
    internal UtteranceHead<T> Head => _head ?? throw new InvalidOperationException("The native network is not initialized.");

    /// <summary>Loads WavLMForSequenceClassification weights using the parametrized positional convolution names
    /// <c>parametrizations.weight.original0</c> and <c>parametrizations.weight.original1</c>.</summary>
    /// <remarks>Use the overload accepting a key lookup for checkpoints storing <c>weight_g</c> and <c>weight_v</c>.</remarks>
    /// <param name="read">Gives a tensor's values by its name and shape.</param>
    public void LoadTorchWeights(Func<string, int[], double[]> read)
        => LoadTorchWeights(read, null);

    /// <summary>Loads a WavLM checkpoint with either legacy or parametrized weight normalization.</summary>
    /// <param name="read">Reads a tensor by its full checkpoint key and expected shape.</param>
    /// <param name="has">Tests a full checkpoint key for existence. Omit for modern parametrized checkpoints.</param>
    public void LoadTorchWeights(Func<string, int[], double[]> read, Func<string, bool>? has)
    {
        if (read is null) throw new ArgumentNullException(nameof(read));
        const string prefix = "wavlm.encoder.pos_conv_embed.conv.";
        bool modern = has is null || has(prefix + "parametrizations.weight.original0");
        if (has is not null && (modern
            ? !has(prefix + "parametrizations.weight.original1")
            : !has(prefix + "weight_g") || !has(prefix + "weight_v")))
            throw new ArgumentException("The positional convolution weight normalization pair is incomplete.", nameof(has));

        try
        {
            Network.LoadTorchWeights((name, shape) => read("wavlm." + name, shape),
                name => has?.Invoke("wavlm." + name) ?? true);
            Head.LoadTorchWeights(read);
        }
        finally
        {
            // A later invalid tensor can interrupt the import after earlier weights were already replaced.
            InvalidateCachesAfterParameterWrite();
        }
    }

    // Every waveform's hidden states, [1 or B, L, H] each.
    private IEnumerable<IReadOnlyList<Tensor<T>>> States(Tensor<T> audio, bool training)
    {
        var (rows, samples) = MonoWaveformDimensions(audio);
        var clips = Engine.Reshape(audio, new[] { rows, samples });
        double dropout = _options.DropoutRate;
        if (training) UtteranceHead<T>.ValidateDropout(dropout, nameof(_options.DropoutRate));
        var regularization = training ? new WavLmRegularization(_random, dropout, dropout, 0, dropout, _options.LayerDropRate, _options.MaskTimeProbability) : null;
        for (int r = 0; r < rows; r++)
        {
            var clip = Engine.Reshape(Engine.TensorSlice(clips, new[] { r, 0 }, new[] { 1, samples }), new[] { samples });
            yield return Network.HiddenStates(clip, regularization).Select(h => Engine.Reshape(h, new[] { 1, h.Shape[0], h.Shape[1] })).ToArray();
        }
    }

    private Tensor<T> Described(Tensor<T> audio, bool training, bool pooled = false)
    {
        var clips = States(audio, training).Select(s => pooled ? Head.Pool(s) : Head.Forward(s)).ToArray();
        return audio.Rank == 1 ? Engine.Reshape(clips[0], new[] { clips[0].Length }) : Engine.TensorConcatenate(clips, 0);
    }


    /// <inheritdoc />
    /// <remarks>The emotions' probabilities, <c>[NumClasses]</c> for a waveform and <c>[B, NumClasses]</c> for several.</remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        return PostprocessOutput(IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(input) : Described(input, training: false));
    }

    /// <inheritdoc />
    /// <remarks>True when LayerDrop is positive: a skipped layer is not stepped that step.</remarks>
    private protected override bool TrainingForwardSkipsLayersPerStep => _options.LayerDropRate > 0;

    /// <summary>The emotions' scores before the softmax, which the loss applies itself.</summary>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        ThrowIfDisposed();
        return IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(input) : Described(input, training: IsTrainingMode);
    }

    /// <inheritdoc />
    /// <remarks>The forward is not a fold of <c>Layers</c>; the activations are those the network computes.</remarks>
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

    protected override Tensor<T> PostprocessOutput(Tensor<T> o) => Engine.Softmax(o, axis: -1);

    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "WavLM-SER-Native" : "WavLM-SER-ONNX",
            Description = $"WavLM-SER {_options.Variant} Speech Emotion Recognition (Chen et al., 2022)",
        };
        m.AdditionalInfo["Variant"] = _options.Variant;
        m.AdditionalInfo["NumClasses"] = _options.NumClasses.ToString();
        return m;
    }





    #endregion

    #region Disposal

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(WavLMSER<T>)); }
    protected override void Dispose(bool disposing) { if (_disposed) return; if (disposing) OnnxEncoder?.Dispose(); _disposed = true; base.Dispose(disposing); }

    #endregion
}
