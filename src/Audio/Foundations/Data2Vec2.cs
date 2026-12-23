using AiDotNet.LearningRateSchedulers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;

namespace AiDotNet.Audio.Foundations;

/// <summary>
/// data2vec 2.0 self-supervised audio representation model.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// data2vec 2.0 (Baevski et al., 2023, Meta) is a self-supervised framework that predicts
/// contextualized latent representations rather than modality-specific targets. Version 2.0 is
/// 16x faster than v1 through efficient data encoding and self-distillation. It achieves strong
/// results on speech, vision, and language tasks with the same method.
/// </para>
/// <para>
/// <b>For Beginners:</b> data2vec 2.0 learns audio features by predicting its own hidden
/// representations - like learning by explaining things to yourself. Unlike HuBERT which
/// predicts discrete labels, data2vec predicts rich continuous features. It can be used as a
/// powerful feature extractor for any downstream audio task.
///
/// <b>Usage:</b>
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 1, outputSize: 768);
/// var model = new Data2Vec2&lt;float&gt;(arch, "data2vec2_base.onnx");
/// var embeddings = model.ExtractEmbeddings(audioWaveform);
/// </code>
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Audio)]
[ModelDomain(ModelDomain.Multimodal)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelTask(ModelTask.Embedding)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("data2vec 2.0: Highly Efficient Self-Supervised Learning for Vision, Speech and Text", "https://arxiv.org/abs/2212.07525", Year = 2023, Authors = "Alexei Baevski, Arun Babu, Wei-Ning Hsu, Michael Auli")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 7.5e-4, Beta1 = 0.9, Beta2 = 0.98,
                WeightDecay = 0.01, WarmupSteps = 8000,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Phase = TrainingPhase.PreTraining,
                Source = "Baevski et al. 2023, Table 9, Base Librispeech speech pre-training: Adam with "
                        + "beta1 0.9 and beta2 0.98, a learning rate of 7.5e-4, weight decay 0.01, a "
                        + "cosine schedule and 8,000 warmup updates over 400,000 updates. No reference "
                        + "batch size is declared because the paper gives the batch in seconds of audio "
                        + "(62.5 per GPU, 1,000 total) rather than in examples, and the linear scaling "
                        + "rule compares example counts.")]
public partial class Data2Vec2<T> : AudioNeuralNetworkBase<T>, IAudioFoundationModel<T>, ITrainingObjectiveProvider<T>
{
    /// <inheritdoc />
    /// <remarks>Predict returns the encoder's contextual representations, <c>[frames, HiddenDim]</c>.</remarks>
    protected override int OutputFeatureWidth => _options.HiddenDim;

    #region Fields

    private readonly Data2Vec2Options _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;
    private Wav2Vec2Network<T>? _network;
    private Data2Vec2Pretraining<T>? _pretraining;
    private Random _random = Tensors.Helpers.RandomHelper.CreateSeededRandom(43);

    /// <inheritdoc />
    /// <remarks>Every step removes other frames and may skip layers, so no two steps have the same graph.</remarks>
    private protected override bool TrainingForwardSkipsLayersPerStep => true;

    #endregion

    #region IAudioFoundationModel Properties

    /// <inheritdoc />
    public int EmbeddingDimension => _options.HiddenDim;

    /// <inheritdoc />
    public int NumLayers => _options.NumLayers;

    #endregion

    #region Constructors

    /// <summary>Creates a data2vec 2.0 model in ONNX inference mode.</summary>
    public Data2Vec2(NeuralNetworkArchitecture<T> architecture, string modelPath, Data2Vec2Options? options = null)
        : base(architecture)
    {
        if (string.IsNullOrWhiteSpace(modelPath))
            throw new ArgumentException("Model path cannot be null or empty.", nameof(modelPath));
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"ONNX model not found: {modelPath}", modelPath);
        _options = options ?? new Data2Vec2Options();
        Options = _options;
        _useNativeMode = false;
        base.SampleRate = 16000; // the rate the published models read
        _options.ModelPath = modelPath;
        OnnxEncoder = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    /// <summary>Creates a data2vec 2.0 model in native training mode.</summary>
    public Data2Vec2(NeuralNetworkArchitecture<T> architecture, Data2Vec2Options? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new Data2Vec2Options();
        Options = _options;
        _useNativeMode = true;
        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        _optimizer = optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this, learningRateOverride: _options.LearningRate)
    ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this,
        new AiDotNet.Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
        { InitialLearningRate = _options.LearningRate });
        base.SampleRate = 16000; // the rate the published models read
        InitializeLayers();
    }

    internal static async Task<Data2Vec2<T>> CreateAsync(Data2Vec2Options? options = null, IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        options ??= new Data2Vec2Options();
        string mp = options.ModelPath ?? string.Empty;
        if (string.IsNullOrEmpty(mp))
        {
            var dl = new OnnxModelDownloader();
            mp = await dl.DownloadAsync("data2vec2", $"data2vec2_{options.Variant}.onnx", progress: progress, cancellationToken).ConfigureAwait(false);
            options.ModelPath = mp;
        }
        var arch = new NeuralNetworkArchitecture<T>(inputFeatures: 1, outputSize: options.HiddenDim);
        return new Data2Vec2<T>(arch, mp, options);
    }

    #endregion

    #region IAudioFoundationModel

    /// <inheritdoc />
    public Tensor<T> ExtractEmbeddings(Tensor<T> audio)
    {
        ThrowIfDisposed();
        return IsOnnxMode && OnnxEncoder is not null ? OnnxEncoder.Run(audio) : Predict(audio);
    }

    /// <inheritdoc />
    public Task<Tensor<T>> ExtractEmbeddingsAsync(Tensor<T> audio, CancellationToken cancellationToken = default)
    {
        return Task.Run(() => ExtractEmbeddings(audio), cancellationToken);
    }

    /// <inheritdoc />
    /// <remarks>Layer <c>i</c>'s output (negative indices count from the last).</remarks>
    public Tensor<T> ExtractLayerFeatures(Tensor<T> audio, int layerIndex = -1)
    {
        ThrowIfDisposed();
        if (IsOnnxMode) return ExtractEmbeddings(audio);
        int target = layerIndex < 0 ? _options.NumLayers + layerIndex : layerIndex;
        if (target < 0 || target >= _options.NumLayers)
            throw new ArgumentOutOfRangeException(nameof(layerIndex),
                $"Layer index {layerIndex} is out of range. Valid range: [{-_options.NumLayers}, {_options.NumLayers - 1}].");
        return Unbatch(audio, LayerOutputs(audio)[target]);
    }

    /// <inheritdoc />
    /// <remarks>The sum of all layers' outputs with the given weights, scaled to a sum of one if that is positive; the mean without weights.</remarks>
    public Tensor<T> ExtractWeightedFeatures(Tensor<T> audio, T[]? layerWeights = null)
    {
        ThrowIfDisposed();
        if (IsOnnxMode)
        {
            if (layerWeights is not null)
                throw new NotSupportedException("Layer weights are not supported in ONNX mode. Use native mode for weighted feature extraction.");
            return ExtractEmbeddings(audio);
        }

        int count = _options.NumLayers;
        if (layerWeights is not null && layerWeights.Length != count)
            throw new ArgumentException($"layerWeights length ({layerWeights.Length}) must match the number of transformer layers ({count}).", nameof(layerWeights));
        var given = layerWeights is null ? Enumerable.Repeat(1.0, count).ToArray() : new Tensor<T>(layerWeights, new[] { count }).Cast<double>().ToArray();
        double total = given.Sum();
        var weights = new Tensor<double>(given.Select(w => total > 0 ? w / total : w).ToArray(), new[] { count }).Cast<T>().ToArray();
        var outputs = LayerOutputs(audio);
        Tensor<T>? sum = null;
        for (int i = 0; i < count; i++)
        {
            var term = Engine.TensorMultiplyScalar(outputs[i], weights[i]);
            sum = sum is null ? term : Engine.TensorAdd(sum, term);
        }

        return Unbatch(audio, sum ?? throw new InvalidOperationException("The network has no transformer layer."));
    }

    #endregion

    #region NeuralNetworkBase

    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
            throw new ArgumentException("Data2Vec2 builds the data2vec 2.0 network; custom layers in the architecture are not supported.");
        var layers = new List<LayerBase<T>>();
        _network = new Wav2Vec2Network<T>(Engine, layers, _options.ToConfiguration());
        _pretraining = new Data2Vec2Pretraining<T>(Engine, layers, _options.ToPretrainingConfiguration(), _network);
        var seed = Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42);
        _random = Tensors.Helpers.RandomHelper.CreateSeededRandom((_options.Seed ?? 42) + 1);
        _network.InitializeLikeReference(seed);
        _pretraining.Initialize(seed);
        Layers.AddRange(layers);
    }

    /// <inheritdoc />
    /// <remarks>Training goes on with a copy of the loaded weights as its teacher.</remarks>
    private protected override void OnDeserialized() => _pretraining?.ForgetTeacher();

    /// <summary>Training steps since the teacher started.</summary>
    internal int TeacherUpdates => Pretraining.Updates;

    private Wav2Vec2Network<T> Network => _network ?? throw new InvalidOperationException("The native network is not initialized.");
    private Data2Vec2Pretraining<T> Pretraining => _pretraining ?? throw new InvalidOperationException("The native network is not initialized.");

    /// <summary>Loads the weights of a fairseq <c>data2vec_multi</c> audio model, the format the authors publish.</summary>
    /// <param name="read">Gives a tensor's values by its name and shape.</param>
    /// <param name="audioEncoderLayers">How many of the transformer layers the checkpoint keeps in its audio encoder; the published models keep 4.</param>
    /// <param name="decoder">Whether to load the decoder, which only further training without labels needs. Fine-tuned checkpoints have none.</param>
    public void LoadTorchWeights(Func<string, int[], double[]> read, int audioEncoderLayers = 4, bool decoder = true)
    {
        LoadTorchWeights(Engine, Network, Pretraining, read, audioEncoderLayers, decoder);
    }

    internal static void LoadTorchWeights(IEngine engine, Wav2Vec2Network<T> network, Data2Vec2Pretraining<T> pretraining, Func<string, int[], double[]> read,
        int audioEncoderLayers, bool decoder)
    {
        const string Audio = "modality_encoders.AUDIO.";
        int width = network.Configuration.HiddenSize, heads = network.Configuration.Heads, inner = pretraining.Configuration.DecoderWidth;
        string Block(string index)
        {
            int i = int.Parse(index, System.Globalization.CultureInfo.InvariantCulture);
            return i < audioEncoderLayers ? $"{Audio}context_encoder.blocks.{i}" : $"blocks.{i - audioEncoderLayers}";
        }

        string joinedName = string.Empty;
        var joined = Array.Empty<double>();
        double[] Read(string name, int[] shape)
        {
            string[] part = name.Split('.');
            string last = part[^1];
            if (part[0] == "masked_spec_embed") return new double[width];
            if (part[0] == "feature_extractor") return read($"{Audio}local_encoder.conv_layers.{part[2]}.{(part[3] == "conv" ? "0" : "2.1")}.{last}", shape);
            if (part[0] == "feature_projection") return read($"{Audio}project_features.{(part[1] == "layer_norm" ? 1 : 2)}.{last}", shape);
            if (part[1] == "layer_norm") return read($"{Audio}context_encoder.norm.{last}", shape);
            if (part[1] == "pos_conv_embed") return read($"{Audio}relative_positional_encoder.{int.Parse(part[3], System.Globalization.CultureInfo.InvariantCulture) + 1}.0.{last}", shape);
            string block = Block(part[2]);
            int third = part[^2] switch { "q_proj" => 0, "k_proj" => 1, "v_proj" => 2, _ => -1 };
            if (third < 0)
                return read($"{block}.{part[^2] switch { "out_proj" => "attn.proj", "layer_norm" => "norm1", "intermediate_dense" => "mlp.fc1", "output_dense" => "mlp.fc2", _ => "norm2" }}.{last}", shape);
            // One matrix holds query, key and value.
            if (joinedName != $"{block}.{last}")
            {
                joined = read($"{block}.attn.qkv.{last}", last == "weight" ? new[] { 3 * width, width } : new[] { 3 * width });
                joinedName = $"{block}.{last}";
            }

            return joined.Skip(third * joined.Length / 3).Take(joined.Length / 3).ToArray();
        }

        network.LoadTorchWeights(Read);
        void Copy(double[] values, Tensor<T> to)
        {
            new Tensor<double>(values, to._shape).Cast<T>().AsSpan().CopyTo(to.AsWritableSpan());
            engine.InvalidatePersistentTensor(to);
        }

        if (network.DistanceScale is { } scale)
            AiDotNet.TextToSpeech.CodecBased.TorchParameters.Linear(scale, 1, heads, read($"{Audio}alibi_scale", new[] { 1, 1, heads, 1, 1 }));
        for (int i = 0; decoder && i < pretraining.Decoder.Count; i++)
        {
            var parameters = pretraining.Decoder[i].GetTrainableParameters();
            Copy(read($"{Audio}decoder.blocks.{i}.0.weight", new[] { parameters[0].Shape[0], parameters[0].Shape[1], parameters[0].Shape[3] }), parameters[0]);
            Copy(read($"{Audio}decoder.blocks.{i}.0.bias", parameters[1].Shape.ToArray()), parameters[1]);
        }

        if (decoder)
            AiDotNet.TextToSpeech.CodecBased.TorchParameters.Linear(engine, pretraining.Projection, inner, width,
                read($"{Audio}decoder.proj.weight", new[] { width, inner }), read($"{Audio}decoder.proj.bias", new[] { width }));
        pretraining.ForgetTeacher();
    }

    /// <summary>Waveforms <c>[B, S]</c>, each brought to mean 0 and variance 1 if the options say so.</summary>
    private Tensor<T> Waveforms(Tensor<T> audio)
    {
        int batch = audio.Rank == 1 ? 1 : audio.Shape[0];
        var x = Engine.Reshape(audio, new[] { batch, audio.Length / batch });
        if (!_options.NormalizeWaveform) return x;
        Tensor<T> Wide(Tensor<T> value) => Engine.TensorBroadcastTo(value, x._shape);
        var centered = Engine.TensorSubtract(x, Wide(Engine.ReduceMean(x, new[] { 1 }, keepDims: true)));
        var variance = Engine.ReduceMean(Engine.TensorMultiply(centered, centered), new[] { 1 }, keepDims: true);
        return Engine.TensorDivide(centered, Wide(Engine.TensorSqrt(Engine.TensorAddScalar(variance, NumOps.FromDouble(1e-5)))));
    }

    private Tensor<T> Encode(Tensor<T> audio, bool training, List<Tensor<T>>? states = null)
        => Network.Contextualize(Network.LocalFeatures(Waveforms(audio)), null, training, _random, states: states);

    private List<Tensor<T>> LayerOutputs(Tensor<T> audio)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var states = new List<Tensor<T>>();
        Encode(audio, training: false, states);
        states.RemoveAt(0);
        return states;
    }

    private Tensor<T> Unbatch(Tensor<T> audio, Tensor<T> x)
        => audio.Rank == 1 ? Engine.Reshape(x, new[] { x.Shape[1], x.Shape[2] }) : x;

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxEncoder is not null) return OnnxEncoder.Run(input);
        return Unbatch(input, Encode(input, training: false));
    }

    /// <inheritdoc />
    /// <remarks>The forward is not a fold of <c>Layers</c>; the activations are those the encoder computes.</remarks>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
        => _useNativeMode ? ObservedLayerActivations(input) : new Dictionary<string, Tensor<T>>();

    /// <inheritdoc />
    /// <remarks>The encoder's output with dropout, for all frames.</remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Unbatch(input, Encode(input, training: true));

    /// <summary>
    /// One training step without labels on waveforms <c>[B, S]</c> (or <c>[S]</c>): the model sees part of the frames and learns to predict
    /// what its slowly following teacher makes of the hidden ones (Sec. 3).
    /// </summary>
    /// <param name="input">The waveforms.</param>
    /// <param name="expected">Unused: the objective needs no labels.</param>
    protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expected)
    {
        if (IsOnnxMode) throw new NotSupportedException("Training not supported in ONNX mode.");
        var masks = Masks(input, _random);
        int skipped = _mixedPrecisionContext?.LossScaler.SkippedUpdates ?? 0;
        TrainWithCustomObjective(input, expected, (stepInput, _) => Pretraining.Loss(Waveforms(stepInput), masks, training: true, _random), _optimizer);
        // Gradients that overflowed in mixed precision leave the student as it was, and so the teacher too.
        if ((_mixedPrecisionContext?.LossScaler.SkippedUpdates ?? 0) == skipped) Pretraining.AfterUpdate();
        return true;
    }

    private bool[,] Masks(Tensor<T> input, Random random)
    {
        int batch = input.Rank == 1 ? 1 : input.Shape[0];
        return Pretraining.DrawMasks(batch, Network.Frames(input.Length / batch), random);
    }

    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.SelfSupervised;

    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    /// <inheritdoc />
    /// <remarks>The training loss of the input under masks from a fixed seed, without dropout. The target is not used.</remarks>
    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var random = Tensors.Helpers.RandomHelper.CreateSeededRandom((_options.Seed ?? 42) + 2);
        return Pretraining.Loss(Waveforms(input), Masks(input, random), training: false, random)[0];
    }

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    /// <inheritdoc />
    protected override Tensor<T> PreprocessAudio(Tensor<T> rawAudio) => rawAudio;
    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> o) => o;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "data2vec2-Native" : "data2vec2-ONNX",
            Description = $"data2vec 2.0 {_options.Variant} self-supervised audio model (Baevski et al., 2023, Meta)",
            Complexity = _options.NumLayers
        };
        m.AdditionalInfo["Variant"] = _options.Variant;
        m.AdditionalInfo["EMADecay"] = _options.EMADecay.ToString();
        return m;
    }





    #endregion

    #region Disposal

    private void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(Data2Vec2<T>)); }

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
