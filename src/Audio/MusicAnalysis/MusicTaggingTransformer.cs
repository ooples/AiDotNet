using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;

namespace AiDotNet.Audio.MusicAnalysis;

/// <summary>
/// Music Tagging Transformer for multi-label music tag prediction (genre, mood, instrument, era).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The Music Tagging Transformer (Won et al., 2021) uses a Transformer encoder on mel spectrogram
/// features to predict music tags (genre, mood, instrument, era). It achieves state-of-the-art
/// results on the MagnaTagATune and Million Song Dataset benchmarks.
/// </para>
/// <para>
/// <b>For Beginners:</b> This model listens to music and automatically tags it with descriptive
/// labels - like "rock", "upbeat", "guitar", "1980s", or "relaxing". It's the technology behind
/// automatic music categorization in streaming services like Spotify's genre detection.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 128, outputSize: 50);
/// var model = new MusicTaggingTransformer&lt;float&gt;(arch, "music_tagging.onnx");
/// var tags = model.PredictTags(audioTensor);
/// foreach (var (tag, confidence) in tags)
///     Console.WriteLine($"{tag}: {confidence:P0}");
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Embedding)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Transformer-based Tag Prediction for Music Auto-tagging", "https://doi.org/10.48550/arXiv.2106.02072", Year = 2021, Authors = "Minz Won, Keunwoo Choi, Xavier Serra")]
public partial class MusicTaggingTransformer<T> : AudioNeuralNetworkBase<T>
{
    /// <inheritdoc />
    /// <remarks>
    /// Traced from output construction: PredictCore folds over Layers, and the last layer
    /// CreateDefaultMusicTaggingTransformerLayers emits is the multi-label classification head
    /// <c>DenseLayer&lt;T&gt;(numTags)</c>, wired from <c>_options.NumTags</c> (50). A tag count -
    /// not FeedForwardDim (1024) or HiddenDim (256), both of which are interior widths.
    /// </remarks>
    protected override int OutputFeatureWidth => _options.NumTags;

    #region Fields

    private readonly MusicTaggingTransformerOptions _options;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a Music Tagging Transformer in ONNX inference mode.
    /// </summary>
    public MusicTaggingTransformer(NeuralNetworkArchitecture<T> architecture, string modelPath, MusicTaggingTransformerOptions? options = null)
        : base(architecture)
    {
        _options = options ?? new MusicTaggingTransformerOptions();
        Options = _options;
        _useNativeMode = false;
        base.SampleRate = _options.SampleRate;
        _options.ModelPath = modelPath;
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    /// <summary>
    /// Creates a Music Tagging Transformer in native training mode.
    /// </summary>
    public MusicTaggingTransformer(NeuralNetworkArchitecture<T> architecture, MusicTaggingTransformerOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new MusicTaggingTransformerOptions();
        Options = _options;
        _useNativeMode = true;
        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        _optimizer = optimizer ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AiDotNet.Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
            { InitialLearningRate = _options.LearningRate });
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        base.SampleRate = _options.SampleRate;
        InitializeLayers();
    }

    internal static async Task<MusicTaggingTransformer<T>> CreateAsync(MusicTaggingTransformerOptions? options = null, IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new MusicTaggingTransformerOptions();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("music_tagging_transformer", "music_tagging_transformer.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: options.NumMels, outputSize: options.NumTags);
        return new MusicTaggingTransformer<T>(arch, mp, options);
    }

    #endregion

    #region Public API

    /// <summary>
    /// Predicts music tags for the given audio.
    /// </summary>
    /// <param name="audio">Audio waveform tensor.</param>
    /// <param name="threshold">Confidence threshold for including a tag (0.0-1.0).</param>
    /// <returns>List of (tag label, confidence) pairs above the threshold.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Pass in audio and get back a list of tags with confidence scores.
    /// For example: [("rock", 0.92), ("guitar", 0.87), ("energetic", 0.75)].
    /// Higher confidence means the model is more sure about that tag.
    /// </para>
    /// </remarks>
    public IReadOnlyList<(string Tag, T Confidence)> PredictTags(Tensor<T> audio, double threshold = 0.5)
    {
        ThrowIfDisposed();
        var probs = GetTagProbabilities(audio);

        // Tags whose probability is at least the threshold, by descending probability
        int numTags = Math.Min(_options.NumTags, Math.Min(probs.Length, _options.TagLabels.Length));
        return RankTags(probs, numTags, threshold);
    }

    /// <summary>
    /// Predicts music tags asynchronously.
    /// </summary>
    public Task<IReadOnlyList<(string Tag, T Confidence)>> PredictTagsAsync(Tensor<T> audio, double threshold = 0.5, CancellationToken cancellationToken = default)
    {
        return Task.Run(() => PredictTags(audio, threshold), cancellationToken);
    }

    /// <summary>
    /// Gets raw tag probabilities for all tags.
    /// </summary>
    /// <param name="audio">Audio waveform tensor.</param>
    /// <returns>Tensor of tag probabilities [numTags].</returns>
    public Tensor<T> GetTagProbabilities(Tensor<T> audio)
    {
        ThrowIfDisposed();
        var features = PreprocessAudio(audio);
        Tensor<T> output = IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(features) : Predict(features);

        // Apply sigmoid (multi-label, not softmax); a fresh tensor
        int numTags = Math.Min(_options.NumTags, output.Length);
        return AudioEngineOps.SigmoidSegment(Engine, output, 0, numTags);
    }

    /// <summary>
    /// Gets the top-K tags by confidence.
    /// </summary>
    /// <param name="audio">Audio waveform tensor.</param>
    /// <param name="k">Number of top tags to return.</param>
    /// <returns>List of (tag label, confidence) pairs, sorted by confidence descending.</returns>
    public IReadOnlyList<(string Tag, T Confidence)> GetTopKTags(Tensor<T> audio, int k = 10)
    {
        ThrowIfDisposed();
        var probs = GetTagProbabilities(audio);

        int numTags = Math.Min(_options.NumTags, Math.Min(probs.Length, _options.TagLabels.Length));
        var allTags = RankTags(probs, numTags, null);
        return allTags.GetRange(0, Math.Min(k, allTags.Count));
    }

    /// <summary>
    /// The first <paramref name="numTags"/> tags with their probabilities, keeping those at least
    /// <paramref name="threshold"/> when one is given, ordered by descending probability (stable: the
    /// lower tag index first on ties, NaN last).
    /// </summary>
    private List<(string Tag, T Confidence)> RankTags(Tensor<T> probs, int numTags, double? threshold)
    {
        var ranked = new List<(string Tag, T Confidence)>();
        if (numTags <= 0) return ranked;

        var values = AudioEngineOps.FitLength(Engine, probs, numTags);
        int[] kept;
        if (threshold.HasValue)
        {
            var atLeast = Engine.TensorGreaterEqual(values, Tensor<T>.CreateDefault([numTags], NumOps.FromDouble(threshold.Value)));
            kept = Engine.TensorNonzero(atLeast).ToArray();
        }
        else
        {
            kept = new int[numTags];
            for (int i = 0; i < numTags; i++) kept[i] = i;
        }
        if (kept.Length == 0) return ranked;

        var keptValues = Engine.TensorIndexSelect(values, new Tensor<int>(kept, [kept.Length]), 0);
        int[] order = AudioEngineOps.StableDescendingOrder(Engine, keptValues);
        T[] confidences = keptValues.ToArray();
        foreach (int o in order)
            ranked.Add((_options.TagLabels[kept[o]], confidences[o]));
        return ranked;
    }

    /// <summary>
    /// Gets the tag labels this model can predict.
    /// </summary>
    public string[] TagLabels => _options.TagLabels;

    /// <summary>
    /// Gets the number of tags.
    /// </summary>
    public int NumTags => _options.NumTags;

    #endregion

    #region NeuralNetworkBase

    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0) Layers.AddRange(Architecture.Layers);
        else Layers.AddRange(LayerHelper<T>.CreateDefaultMusicTaggingTransformerLayers(
            numMels: _options.NumMels, hiddenDim: _options.HiddenDim,
            numLayers: _options.NumLayers, numAttentionHeads: _options.NumAttentionHeads,
            feedForwardDim: _options.FeedForwardDim, numTags: _options.NumTags,
            dropoutRate: _options.DropoutRate));
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxEncoder is not null) return OnnxEncoder.Run(input);
        var c = input; foreach (var l in Layers) c = l.Forward(c); return c;
    }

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
            Name = _useNativeMode ? "MusicTaggingTransformer-Native" : "MusicTaggingTransformer-ONNX",
            Description = "Music Tagging Transformer (Won et al., 2021)",
            Complexity = _options.NumLayers
        };
        m.AdditionalInfo["NumTags"] = _options.NumTags.ToString();
        m.AdditionalInfo["HiddenDim"] = _options.HiddenDim.ToString();
        return m;
    }





    #endregion

    #region Disposal

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(MusicTaggingTransformer<T>)); }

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
