using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Initialization;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LinearAlgebra;
using AiDotNet.ModelLoading;
using AiDotNet.NER.Interfaces;
using AiDotNet.NER.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;

namespace AiDotNet.NER.TransformerBased;

/// <summary>
/// Base class for NER models that put a label classifier on a published BERT-like encoder.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// All of them compute the same thing (Devlin et al. 2019, Section 5.3):
/// <code>
///   [token ids] --&gt; [encoder] --&gt; [Dropout] --&gt; [Dense: hidden -&gt; labels] --&gt; [CRF?] --&gt; [labels]
/// </code>
/// The input is token ids <c>[L]</c> or <c>[B, L]</c>, and the output is one label id per token. A batch's shorter
/// sentences end in <see cref="TransformerNEROptions.PaddingTokenId"/>, which the encoder does not attend to and the
/// loss does not count. A target outside the label range, such as -100, is not counted either; that is how the word
/// pieces after a word's first are left out.
/// </para>
/// <para>
/// A derived class is one published encoder: its vocabulary, sizes and position rules. Fresh weights start as the
/// official code starts them; <see cref="TransformerNEROptions.PretrainedModelPath"/> loads a published checkpoint.
/// </para>
/// <para>
/// <b>For Beginners:</b> These models read a whole sentence at once and decide for every word whether it is part of a
/// name. The variants differ in the text they learned from, such as medical notes or legal documents.
/// </para>
/// </remarks>
[TensorLayout(TensorAxis.Time, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Time, Direction = TensorLayoutDirection.Output, Note = "One label id per token.")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, Direction = TensorLayoutDirection.Output)]
public abstract partial class TransformerNERBase<T> : SequenceLabeling.SequenceLabelingNERBase<T>, INERModel<T>
{
    #region Fields

    private readonly TransformerNEROptions _options;
    private bool _useNativeMode;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _disposed;
    private readonly string _modelName;
    private readonly string _paperCitation;
    private readonly PublishedEncoder _published;

    #endregion

    /// <inheritdoc />
    public override IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => inputRank switch
    {
        1 => [new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time))],
        2 =>
        [
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
        ],
        _ => null,
    };

    #region INERModel Properties

    /// <inheritdoc />
    public int[] ExpectedInputShape => [_options.MaxSequenceLength];

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a transformer NER model in ONNX inference mode.
    /// </summary>
    protected TransformerNERBase(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        TransformerNEROptions options,
        string modelName,
        string paperCitation)
        : this(architecture, modelPath, options, modelName, paperCitation, PublishedEncoder.Bert)
    {
    }

    /// <summary>Creates a published encoder's tagger in ONNX inference mode.</summary>
    private protected TransformerNERBase(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        TransformerNEROptions options,
        string modelName,
        string paperCitation,
        PublishedEncoder published)
        : base(architecture)
    {
        _published = published;
        _options = new TransformerNEROptions(options) { ModelPath = modelPath };
        _options.UsePublished(published);
        Options = _options;
        _useNativeMode = false;
        _modelName = modelName;
        _paperCitation = paperCitation;
        ValidateOptions();
        ApplyOptionsToBase();
        OnnxModel = new OnnxModel<T>(modelPath, _options.OnnxOptions);
    }

    /// <summary>
    /// Creates a transformer NER model in native training mode.
    /// </summary>
    protected TransformerNERBase(
        NeuralNetworkArchitecture<T> architecture,
        TransformerNEROptions options,
        string modelName,
        string paperCitation,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : this(architecture, options, modelName, paperCitation, PublishedEncoder.Bert, optimizer)
    {
    }

    /// <summary>Creates a published encoder's tagger in native mode.</summary>
    private protected TransformerNERBase(
        NeuralNetworkArchitecture<T> architecture,
        TransformerNEROptions options,
        string modelName,
        string paperCitation,
        PublishedEncoder published,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer)
        : base(architecture)
    {
        _published = published;
        _options = options;
        _options.UsePublished(published);
        Options = _options;
        _useNativeMode = string.IsNullOrWhiteSpace(_options.ModelPath);
        _modelName = modelName;
        _paperCitation = paperCitation;
        ValidateOptions();
        ApplyOptionsToBase();
        if (!_useNativeMode)
        {
            OnnxModel = LoadGraph(_options.ModelPath, _options.OnnxOptions, optimizer, "TransformerNEROptions.ModelPath");
            return;
        }

        _optimizer = optimizer ?? CreateDefaultOptimizer();

        InitializeLayers();
        if (_options.PretrainedModelPath is { Length: > 0 } directory) LoadPretrained(directory);
    }

    #endregion

    #region Properties

    /// <summary>
    /// Gets the options for this transformer NER model.
    /// </summary>
    protected TransformerNEROptions NEROptions => _options;

    /// <summary>
    /// Gets whether this model is in native training mode.
    /// </summary>
    protected bool UseNativeMode => _useNativeMode;

    #endregion

    #region Sequence Labeling

    /// <inheritdoc />
    public override Tensor<T> PredictLabels(Tensor<T> tokenEmbeddings)
    {
        ThrowIfDisposed();
        var preprocessed = PreprocessTokens(tokenEmbeddings);
        var output = IsOnnxMode ? RunOnnxInference(preprocessed) : Forward(preprocessed);
        return PostprocessOutput(output);
    }

    /// <summary>
    /// Runs an exported token classifier, which names its inputs as Hugging Face does: <c>input_ids</c>, and if the graph
    /// declares them <c>attention_mask</c> and <c>token_type_ids</c>. A graph with one input of another name gets the ids.
    /// </summary>
    protected override Tensor<T> RunOnnxInference(Tensor<T> input)
    {
        var graph = OnnxModel ?? throw new InvalidOperationException("No ONNX model is loaded.");
        var declared = graph.Metadata.Inputs.Select(i => i.Name).ToArray();
        bool batched = input.Rank == 2;
        int batch = batched ? input.Shape[0] : 1, length = input.Shape[input.Rank - 1];
        var ids = batched ? input : Engine.Reshape(input, new[] { 1, length });
        var inputs = new Dictionary<string, Tensor<T>>();
        foreach (string name in declared)
        {
            inputs[name] = name switch
            {
                "input_ids" => ids,
                "attention_mask" => Engine.TensorSubtract(Tensor<T>.CreateDefault(new[] { batch, length }, NumOps.One),
                    Engine.TensorEquals(ids, NumOps.FromDouble(_options.PaddingTokenId))),
                "token_type_ids" => Tensor<T>.CreateDefault(new[] { batch, length }, NumOps.Zero),
                _ when declared.Length == 1 => ids,
                _ => throw new NotSupportedException($"The graph asks for the input '{name}'. {_modelName} can give input_ids, "
                    + $"attention_mask and token_type_ids; the graph's inputs are {string.Join(", ", declared)}."),
            };
        }

        var outputs = graph.Run(inputs);
        if (!outputs.TryGetValue("logits", out var scores))
        {
            if (outputs.Count != 1)
                throw new NotSupportedException($"The graph has no output 'logits'; its outputs are {string.Join(", ", outputs.Keys)}.");
            scores = outputs.Values.First();
        }
        if (scores.Rank != 3 || scores.Shape[0] != batch || scores.Shape[1] != length || scores.Shape[2] != _options.NumLabels)
            throw new InvalidDataException($"The graph's scores are [{string.Join(", ", scores.Shape.ToArray())}]; "
                + $"{_options.NumLabels} labels for {batch} x {length} tokens need [{batch}, {length}, {_options.NumLabels}]. "
                + "Set NumLabels and LabelNames to the graph's labels.");
        return batched ? scores : Engine.Reshape(scores, new[] { length, _options.NumLabels });
    }

    /// <inheritdoc />
    protected override Tensor<T> ComputeEmissionScores(Tensor<T> tokenEmbeddings)
    {
        ThrowIfDisposed();
        if (IsOnnxMode)
        {
            return RunOnnxInference(PreprocessTokens(tokenEmbeddings));
        }

        Tensor<T> output = PreprocessTokens(tokenEmbeddings);
        foreach (var layer in Layers)
        {
            if (layer is ConditionalRandomFieldLayer<T>)
                break;
            output = layer.Forward(output);
        }

        return output;
    }

    #endregion

    #region INERModel Methods

    /// <inheritdoc />
    Task INERModel<T>.TrainAsync(
        Tensor<T> tokenEmbeddings,
        Tensor<T> labels,
        int epochs,
        IProgress<NERTrainingProgress>? progress,
        CancellationToken cancellationToken)
    {
        if (IsOnnxMode) throw new NotSupportedException("Training is not supported in ONNX mode.");
        if (_optimizer is null) throw new InvalidOperationException("Optimizer is not initialized.");

        return Task.Run(() =>
        {
            for (int epoch = 1; epoch <= epochs; epoch++)
            {
                cancellationToken.ThrowIfCancellationRequested();

                // One real training step per epoch, through the same Train the synchronous API uses:
                // it preprocesses tokens and labels, records the forward on the tape and steps the
                // configured optimizer. The previous loop computed a detached loss and then called
                // _optimizer.UpdateParameters(Layers) with no backward, so every epoch stepped on
                // stale (initially zero) gradients and async training never changed a weight.
                Train(tokenEmbeddings, labels);
                double loss = LastLoss is { } lastLoss ? NumOps.ToDouble(lastLoss) : 0.0;

                progress?.Report(new NERTrainingProgress
                {
                    CurrentEpoch = epoch,
                    TotalEpochs = epochs,
                    CurrentBatch = 1,
                    TotalBatches = 1,
                    Loss = loss
                });
            }
        }, cancellationToken);
    }

    /// <inheritdoc />
    IEnumerable<Tensor<T>> INERModel<T>.PredictBatch(IEnumerable<Tensor<T>> sequences)
    {
        foreach (var seq in sequences)
        {
            yield return PredictLabels(seq);
        }
    }

    /// <inheritdoc />
    void INERModel<T>.ValidateInputShape(Tensor<T> input)
    {
        RequireTokenIds(input);
    }

    /// <inheritdoc />
    string INERModel<T>.GetModelSummary()
    {
        var sb = new System.Text.StringBuilder();
        sb.AppendLine($"=== {_modelName} Model Summary ===");
        sb.AppendLine($"Variant: {_options.Variant}");
        sb.AppendLine($"Mode: {(IsOnnxMode ? "ONNX Inference" : "Native Training")}");
        sb.AppendLine($"Encoder: {_published.Checkpoint}");
        sb.AppendLine($"Vocabulary: {_options.VocabularySize}");
        sb.AppendLine($"Hidden Dimension: {_options.HiddenDimension}");
        sb.AppendLine($"Attention Heads: {_options.NumAttentionHeads}");
        sb.AppendLine($"Transformer Layers: {_options.NumTransformerLayers}");
        sb.AppendLine($"Intermediate Dimension: {_options.IntermediateDimension}");
        sb.AppendLine($"Num Labels: {_options.NumLabels}");
        sb.AppendLine($"Max Sequence Length: {_options.MaxSequenceLength}");
        sb.AppendLine($"Use CRF: {_options.UseCRF}");
        sb.AppendLine($"Dropout Rate: {_options.DropoutRate}");
        sb.AppendLine($"Learning Rate: {_options.LearningRate}");
        sb.AppendLine($"Warmup Steps: {_options.WarmupSteps}");
        sb.AppendLine($"Total Training Steps: {_options.TotalTrainingSteps}");
        sb.AppendLine($"Labels: {string.Join(", ", _options.LabelNames)}");
        sb.AppendLine($"Total Layers: {Layers.Count}");

        for (int i = 0; i < Layers.Count; i++)
        {
            sb.AppendLine($"  Layer {i}: {Layers[i].GetType().Name}");
        }

        return sb.ToString();
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc />
    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;

        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
        }
        else
        {
            Layers.AddRange(CreateDefaultLayers());
        }
    }

    private IEnumerable<ILayer<T>> CreateDefaultLayers()
    {
        yield return new BertTextEncoderLayer<T>(_options.VocabularySize, _options.MaxPositionEmbeddings, _options.HiddenDimension,
            _options.IntermediateDimension, _options.NumTransformerLayers, _options.NumAttentionHeads, _published.TypeVocabularySize,
            _options.EmbeddingDimension, _options.PaddingTokenId, _published.PositionsFollowPadding, _published.Disentangled,
            _published.LayerNormEpsilon, _options.DropoutRate, _options.AttentionDropoutRate);
        if (_options.DropoutRate > 0) yield return new DropoutLayer<T>(_options.DropoutRate);
        // The official code draws the classifier like the encoder: N(0, 0.02²) and zero biases.
        var classifier = new DenseLayer<T>(_options.NumLabels, (IActivationFunction<T>)new ActivationFunctions.IdentityActivation<T>(),
            new NormalInitializationStrategy<T>(0.0, 0.02));
        classifier.ResolveShapesOnly(new[] { _options.HiddenDimension });
        yield return classifier;
        if (_options.UseCRF)
            yield return new ConditionalRandomFieldLayer<T>(_options.NumLabels, _options.MaxSequenceLength,
                (IActivationFunction<T>)new ActivationFunctions.IdentityActivation<T>());
    }

    /// <summary>
    /// Takes one training step on token ids and one label id per token. Padding, and any label outside the label range,
    /// is not counted.
    /// </summary>
    public override void Train(Tensor<T> input, Tensor<T> expected)
    {
        // A model of this family that declares its own objective or learning rule takes its step through it.
        if (TryTrainDeclaredObjectives(input, expected)) return;
        if (IsOnnxMode) throw new NotSupportedException("Training is not supported in ONNX mode.");
        if (_optimizer is null) throw new InvalidOperationException("Optimizer is not initialized.");
        SetTrainingMode(true);
        try
        {
            var ids = PreprocessTokens(input);
            var labels = LabelsOfTokens(ids, expected);
            // The configured optimizer (AdamW at 5e-5); without it the base would take its default Adam, whose rate is
            // 20 times too high for these encoders.
            if (_options.UseCRF && FindCrfLayer() is { } crf)
                TrainWithCustomLoss(ids, emissions => crf.ComputeNegativeLogLikelihood(emissions, labels), _optimizer);
            else
                TrainWithTape(ids, labels, _optimizer);
        }
        finally { SetTrainingMode(false); }
    }

    /// <inheritdoc />
    // The step on labels aligned to the preprocessed tokens.
    private protected override bool TrainTakesOwnStep(Tensor<T> input, Tensor<T> expected) => true;

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    /// <inheritdoc />
    protected override Tensor<T> PreprocessTokens(Tensor<T> rawEmbeddings)
    {
        RequireTokenIds(rawEmbeddings);
        return rawEmbeddings;
    }

    private void RequireTokenIds(Tensor<T> ids)
    {
        if (ids is null) throw new ArgumentNullException(nameof(ids));
        if (ids.Rank is not (1 or 2))
            throw new ArgumentException(
                $"{_modelName} reads token ids [length] or [batch, length]; got [{string.Join(", ", ids.Shape.ToArray())}].", nameof(ids));
        int length = ids.Shape[ids.Rank - 1];
        if (length == 0 || length > _options.MaxSequenceLength)
            throw new ArgumentException(
                $"The text has {length} tokens; {_modelName} takes 1 to {_options.MaxSequenceLength} (MaxSequenceLength).", nameof(ids));
        double[] values = ids.Cast<double>().ToArray();
        if (Array.FindIndex(values, id => !(id >= 0 && id < _options.VocabularySize)) is int bad and >= 0)
            throw new ArgumentException(
                $"Token {bad} has id {values[bad]}; {_modelName} knows the ids 0 to {_options.VocabularySize - 1}.", nameof(ids));
    }

    // One label per token, with -100 where the token is padding, so the loss skips it.
    private Tensor<T> LabelsOfTokens(Tensor<T> ids, Tensor<T> labels)
    {
        if (labels is null) throw new ArgumentNullException(nameof(labels));
        if (labels.Length != ids.Length)
            throw new ArgumentException($"Expected one label for each of the {ids.Length} tokens; got {labels.Length}.", nameof(labels));
        double[] tokens = ids.Cast<double>().ToArray(), classes = labels.Cast<double>().ToArray();
        bool padded = false;
        for (int i = 0; i < tokens.Length; i++)
        {
            if (Math.Round(tokens[i]) != _options.PaddingTokenId) continue;
            classes[i] = -100.0;
            padded = true;
        }
        if (_options.UseCRF && Array.Exists(classes, c => c < 0 || c >= _options.NumLabels))
            throw new NotSupportedException(
                "The CRF scores a whole label sequence, so every token needs a label: train with sentences of one length and without skipped tokens, or set UseCRF to false.");
        return padded ? new Tensor<double>(classes, ids.Shape.ToArray()).Cast<T>() : Engine.Reshape(labels, ids.Shape.ToArray());
    }

    private void LoadPretrained(string directory)
    {
        if (Layers.Count == 0 || Layers[0] is not BertTextEncoderLayer<T> encoder)
            throw new InvalidOperationException("PretrainedModelPath loads into this model's own encoder; it cannot load into custom layers.");
        using var file = TorchCheckpointFile.OpenDirectory(directory);
        // A token classifier keeps its encoder under the model's name; a bare encoder checkpoint may not.
        string word = "embeddings.word_embeddings.weight";
        string prefix = file.Contains(_published.Prefix + word) ? _published.Prefix : file.Contains(word)
            ? "" : throw new InvalidDataException($"'{directory}' holds no {_modelName} encoder: it has neither '{_published.Prefix}{word}' nor '{word}'.");
        int stored = 0;
        string block = _published.Names == BertCheckpointNames.DistilBert ? "transformer.layer." : "encoder.layer.";
        while (file.Names.Any(name => name.StartsWith($"{prefix}{block}{stored}.", StringComparison.Ordinal))) stored++;
        if (stored != _options.NumTransformerLayers)
            throw new InvalidDataException($"The checkpoint has {stored} encoder layers; set NumTransformerLayers to {stored}.");
        // Checkpoints converted from TensorFlow name LayerNorm's weight and bias gamma and beta.
        var source = file.WithNames(name => file.Contains(prefix + name) ? prefix + name : prefix + OldName(name));
        encoder.LoadTorchWeights(source, _published.Names);
        if (file.ShapeOf("classifier.weight") is { Length: 2 } head && head[0] == _options.NumLabels && head[1] == _options.HiddenDimension
            && Layers.OfType<DenseLayer<T>>().LastOrDefault() is { } classifier)
            TextToSpeech.CodecBased.TorchParameters.Linear(Engine, classifier, _options.HiddenDimension, _options.NumLabels, file,
                "classifier.weight", "classifier.bias");
    }

    private static string OldName(string name) => name
        .Replace("LayerNorm.weight", "LayerNorm.gamma").Replace("LayerNorm.bias", "LayerNorm.beta");

    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> modelOutput)
    {
        if (modelOutput.Rank >= 2 && modelOutput.Shape[^1] == _options.NumLabels)
        {
            return ArgmaxDecode(modelOutput);
        }

        return modelOutput;
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? $"{_modelName}-Native" : $"{_modelName}-ONNX",
            Description = $"{_modelName} {_options.Variant} transformer NER ({_paperCitation})",
            Complexity = _options.NumTransformerLayers
        };
        m.AdditionalInfo["Variant"] = _options.Variant.ToString();
        m.AdditionalInfo["HiddenDimension"] = _options.HiddenDimension.ToString();
        m.AdditionalInfo["NumAttentionHeads"] = _options.NumAttentionHeads.ToString();
        m.AdditionalInfo["NumTransformerLayers"] = _options.NumTransformerLayers.ToString();
        m.AdditionalInfo["NumLabels"] = _options.NumLabels.ToString();
        m.AdditionalInfo["UseCRF"] = _options.UseCRF.ToString();
        return m;
    }

    /// <inheritdoc />


    /// <inheritdoc />


    #endregion

    #region Disposal

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        if (!_disposed)
        {
            if (disposing)
            {
                if (_optimizer is IDisposable disposableOptimizer)
                    disposableOptimizer.Dispose();
            }
            _disposed = true;
        }
        base.Dispose(disposing);
    }

    #endregion

    #region Private Helpers

    private void ThrowIfDisposed()
    {
        if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? _modelName);
    }

    private void ValidateOptions()
    {
        if (!string.IsNullOrWhiteSpace(_options.ModelPath) && !string.IsNullOrWhiteSpace(_options.PretrainedModelPath))
            throw new ArgumentException("Set either ModelPath (an ONNX graph that only predicts) or PretrainedModelPath (weights to train on), not both.");

        if (_options.NumLabels != _options.LabelNames.Length)
            throw new ArgumentException(
                $"NumLabels ({_options.NumLabels}) must match LabelNames length ({_options.LabelNames.Length}).");

        if (_options.NumAttentionHeads <= 0)
            throw new ArgumentException(
                $"NumAttentionHeads must be positive. Got: {_options.NumAttentionHeads}.");

        int positions = _published.PositionsFollowPadding ? _options.MaxPositionEmbeddings - _options.PaddingTokenId - 1 : _options.MaxPositionEmbeddings;
        if (!_published.Disentangled && _options.MaxSequenceLength > positions)
            throw new ArgumentException(
                $"MaxSequenceLength ({_options.MaxSequenceLength}) exceeds the encoder's {positions} positions.");
        if (_options.HiddenDimension % _options.NumAttentionHeads != 0)
            throw new ArgumentException(
                $"HiddenDimension ({_options.HiddenDimension}) must be divisible by NumAttentionHeads ({_options.NumAttentionHeads}).");

        if (_options.TotalTrainingSteps > 0 && _options.TotalTrainingSteps < _options.WarmupSteps)
            throw new ArgumentException(
                $"TotalTrainingSteps ({_options.TotalTrainingSteps}) must be zero or at least WarmupSteps ({_options.WarmupSteps}).");

        if (_options.EndLearningRate > _options.LearningRate)
            throw new ArgumentException(
                $"EndLearningRate ({_options.EndLearningRate}) cannot exceed LearningRate ({_options.LearningRate}).");

        if (_options.WarmupInitialLearningRate > _options.LearningRate)
            throw new ArgumentException(
                $"WarmupInitialLearningRate ({_options.WarmupInitialLearningRate}) cannot exceed LearningRate ({_options.LearningRate}).");
    }

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer()
    {
        var optimizerOptions = new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = _options.LearningRate,
            EnableGradientClipping = _options.MaxGradNorm > 0,
            MaxGradientNorm = _options.MaxGradNorm > 0 ? _options.MaxGradNorm : 1.0,
        };

        if (_options.WarmupSteps > 0 || _options.TotalTrainingSteps > 0)
        {
            optimizerOptions.SchedulerStepMode = SchedulerStepMode.StepPerBatch;
            optimizerOptions.LearningRateScheduler = new LinearWarmupScheduler(
                baseLearningRate: _options.LearningRate,
                warmupSteps: _options.WarmupSteps,
                totalSteps: _options.TotalTrainingSteps,
                // Zero is a valid, intentional first-update rate, not an unset sentinel.
                warmupInitLr: _options.WarmupInitialLearningRate,
                decayMode: _options.TotalTrainingSteps > _options.WarmupSteps
                    ? LinearWarmupScheduler.DecayMode.Linear
                    : LinearWarmupScheduler.DecayMode.Constant,
                endLr: _options.EndLearningRate);
        }

        return new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this, optimizerOptions);
    }

    private void ApplyOptionsToBase()
    {
        NumLabels = _options.NumLabels;
        EmbeddingDimension = _options.HiddenDimension;
        MaxSequenceLength = _options.MaxSequenceLength;
        UseCRF = _options.UseCRF;
        LabelNames = _options.LabelNames;
        MaxGradNorm = NumOps.FromDouble(_options.MaxGradNorm);
    }

    #endregion
}
