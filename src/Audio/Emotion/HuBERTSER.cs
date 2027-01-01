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
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Audio.Emotion;

/// <summary>
/// HuBERT-SER (HuBERT for Speech Emotion Recognition) model.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// HuBERT-SER fine-tunes the HuBERT (Hsu et al., 2021) self-supervised speech model for
/// emotion recognition. HuBERT learns speech representations through masked prediction
/// of discrete speech units, achieving 69.7% weighted accuracy on IEMOCAP when fine-tuned.
/// </para>
/// <para>
/// <b>For Beginners:</b> HuBERT-SER uses a model that first learned to understand speech
/// patterns from millions of hours of audio (HuBERT), then was specialized to detect
/// emotions in voice. It combines deep speech understanding with emotion classification.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 1, outputSize: 7);
/// var model = new HuBERTSER&lt;float&gt;(arch, "hubert_ser.onnx");
/// var result = model.RecognizeEmotion(speechAudio);
/// // Result is available in the returned value
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units", "https://arxiv.org/abs/2106.07447", Year = 2021, Authors = "Wei-Ning Hsu, Benjamin Bolte, Yao-Hung Hubert Tsai, Kushal Lakhotia, Ruslan Salakhutdinov, Abdelrahman Mohamed")]
public partial class HuBERTSER<T> : AudioClassifierBase<T>, IEmotionRecognizer<T>
{
    #region Fields

    private readonly HuBERTSEROptions _options;
    private Wav2Vec2Network<T>? _network;
    private UtteranceHead<T>? _head;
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
    /// Creates a HuBERT-SER model in ONNX inference mode.
    /// </summary>
    public HuBERTSER(NeuralNetworkArchitecture<T> architecture, string modelPath, HuBERTSEROptions? options = null)
        : base(architecture, new CrossEntropyWithLogitsLoss<T>())
    {
        _options = options ?? new HuBERTSEROptions();
        Options = _options;
        _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        _options.ModelPath = modelPath;
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    /// <summary>
    /// Creates a HuBERT-SER model in native training mode.
    /// </summary>
    public HuBERTSER(NeuralNetworkArchitecture<T> architecture, HuBERTSEROptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, new CrossEntropyWithLogitsLoss<T>())
    {
        _options = options ?? new HuBERTSEROptions();
        Options = _options;
        _useNativeMode = true;
        _optimizer = optimizer ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this, new AiDotNet.Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
        { InitialLearningRate = _options.LearningRate, WeightDecay = _options.WeightDecay, EnableGradientClipping = true, MaxGradientNorm = 1.0 });
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        base.SampleRate = _options.SampleRate;
        InitializeLayers();
    }

    internal static async Task<HuBERTSER<T>> CreateAsync(HuBERTSEROptions? options = null, IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new HuBERTSEROptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("hubert_ser", "hubert_ser.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: 1, outputSize: options.NumClasses);
        return new HuBERTSER<T>(arch, mp, options);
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

        var probs = new Dictionary<string, T>();
        if (IsOnnxMode && OnnxEncoder is not null)
        {
            // The ONNX encoder emits RAW logits, so softmax them here.
            var logits = OnnxEncoder.Run(features);
            T[] values = AudioEngineOps.SoftmaxOrUniform(Engine, logits, _options.NumClasses);
            for (int i = 0; i < _options.NumClasses && i < _options.EmotionLabels.Length; i++)
                probs[_options.EmotionLabels[i]] = values[i];
        }
        else
        {
            // Native PredictCore ALREADY returns softmax probabilities (see PredictCore). Re-softmaxing
            // them would distort the distribution (softmax of a probability vector is not that vector),
            // so use the probabilities directly.
            T[] p = AudioEngineOps.Head(Engine, Predict(features), Math.Min(_options.NumClasses, _options.EmotionLabels.Length));
            for (int i = 0; i < p.Length; i++)
                probs[_options.EmotionLabels[i]] = p[i];
        }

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
    internal static (List<LayerBase<T>> Layers, Wav2Vec2Network<T> Network, UtteranceHead<T> Head) BuildNativeLayers(
        NeuralNetworkArchitecture<T> architecture, HuBERTSEROptions options, IEngine engine)
    {
        if (architecture is null) throw new ArgumentNullException(nameof(architecture));
        UtteranceHead<T>.ValidateProbability(options.LayerDropRate, nameof(options.LayerDropRate));
        UtteranceHead<T>.ValidateProbability(options.MaskTimeProbability, nameof(options.MaskTimeProbability));
        if (architecture.Layers is not null && architecture.Layers.Count > 0)
            throw new ArgumentException("HubertForSequenceClassification builds its published network; custom layers in the architecture are not supported.");
        var layers = new List<LayerBase<T>>();
        // Extract waveform features and encode their context across the clip.
        var network = new Wav2Vec2Network<T>(engine, layers, new Wav2Vec2Configuration
        {
            ConvDims = Enumerable.Repeat(options.FeatureEncoderDim, 7).ToArray(),
            HiddenSize = options.TransformerDim,
            Layers = options.NumTransformerLayers,
            Heads = options.NumAttentionHeads,
            IntermediateSize = options.FeedForwardDim,
            FeatureProjectionDropout = options.DropoutRate,
            HiddenDropout = options.DropoutRate,
            AttentionDropout = options.DropoutRate,
            ActivationDropout = options.DropoutRate,
            LayerDrop = options.LayerDropRate,
            MaskTimeProbability = options.MaskTimeProbability,
        });

        // Combine encoder states and classify the pooled utterance.
        var head = new UtteranceHead<T>(engine, layers, options.NumTransformerLayers + 1, options.TransformerDim, options.ClassifierHiddenDim, options.NumClasses);
        var seed = Tensors.Helpers.RandomHelper.CreateSeededRandom(ResolveWaveformSeed(architecture, options.Seed));
        network.InitializeLikeReference(seed);
        head.InitializeLikeReference(seed);
        return (layers, network, head);
    }

    internal Wav2Vec2Network<T> Network => _network ?? throw new InvalidOperationException("The native network is not initialized.");
    internal UtteranceHead<T> Head => _head ?? throw new InvalidOperationException("The native network is not initialized.");

    /// <inheritdoc />
    /// <remarks>Steps may skip layers, so no two have the same graph.</remarks>
    private protected override bool TrainingForwardSkipsLayersPerStep => _network is not null && _network.Configuration.LayerDrop > 0;

    /// <summary>Loads the weights of transformers' HubertForSequenceClassification, the format the published models use.</summary>
    /// <param name="read">Gives a tensor's values by its name and shape.</param>
    internal void LoadTorchWeights(Func<string, int[], double[]> read)
    {
        if (read is null) throw new ArgumentNullException(nameof(read));
        try
        {
            Network.LoadTorchWeights((name, shape) => read("hubert." + name, shape));
            Head.LoadTorchWeights(read);
        }
        finally
        {
            // Loading writes tensors in place, including when a later checkpoint entry is invalid.
            InvalidateCachesAfterParameterWrite();
        }
    }

    // Every waveform's hidden states, [1 or B, L, H] each.
    private IReadOnlyList<Tensor<T>> States(Tensor<T> audio, bool training)
        => Network.Forward(audio.Rank == 1 ? audio : Engine.Reshape(audio, new[] { audio.Shape[0], audio.Length / audio.Shape[0] }), training, _random).LayerStates;

    private Tensor<T> Described(Tensor<T> audio, bool training, bool pooled = false)
    {
        var states = States(audio, training);
        var y = pooled ? Head.Pool(states) : Head.Forward(states);
        return audio.Rank == 1 ? Engine.Reshape(y, new[] { y.Length }) : y;
    }


    /// <inheritdoc />
    /// <remarks>The emotions' probabilities, <c>[NumClasses]</c> for a waveform and <c>[B, NumClasses]</c> for several. An ONNX graph's output is returned as it is.</remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        return IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(input) : Engine.Softmax(Described(input, training: false), axis: -1);
    }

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

    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> o) => o;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "HuBERT-SER-Native" : "HuBERT-SER-ONNX",
            Description = "HuBERT Speech Emotion Recognition (Hsu et al., 2021)",
            Complexity = _options.NumTransformerLayers
        };
        m.AdditionalInfo["NumClasses"] = _options.NumClasses.ToString();
        m.AdditionalInfo["ClassifierHiddenDim"] = _options.ClassifierHiddenDim.ToString();
        return m;
    }





    #endregion

    #region Disposal

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(HuBERTSER<T>)); }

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
