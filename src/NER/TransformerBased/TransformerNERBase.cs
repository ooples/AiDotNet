using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LinearAlgebra;
using AiDotNet.NER.Interfaces;
using AiDotNet.NER.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;

namespace AiDotNet.NER.TransformerBased;

/// <summary>
/// Base class for transformer-based NER models (BERT-NER, RoBERTa-NER, DeBERTa-NER, etc.).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// All transformer-based NER models share the same fine-tuning architecture:
///
/// <code>
///   [token embeddings] --&gt; [Transformer Encoder (N layers)] --&gt; [Dropout] --&gt; [Dense: hidden -&gt; labels] --&gt; [CRF?] --&gt; [labels]
/// </code>
///
/// The transformer encoder consists of N stacked layers, each containing:
/// 1. Multi-head self-attention: Each token attends to all other tokens
/// 2. Feed-forward network: Non-linear transformation of each token independently
/// 3. Layer normalization and residual connections: Stabilize training
///
/// The key differences between BERT, RoBERTa, DeBERTa, etc. are in the pre-training
/// (masked language model, replaced token detection, etc.) and attention mechanism
/// (absolute vs relative position encoding, disentangled attention, etc.). The NER
/// fine-tuning architecture is identical across all variants.
///
/// This base class provides the common implementation. Derived classes only need to:
/// 1. Pass their model-specific name to the base constructor
/// 2. Optionally override CreateDefaultLayers for architecture-specific layer configurations
/// </para>
/// <para>
/// <b>For Beginners:</b> Transformer models are the most accurate NER models available.
/// They use "self-attention" to understand each word by looking at all other words in the
/// sentence simultaneously. Different transformer variants (BERT, RoBERTa, etc.) are like
/// different editions of the same textbook - they have the same structure but were trained
/// slightly differently, leading to different strengths.
/// </para>
/// </remarks>
public abstract partial class TransformerNERBase<T> : SequenceLabeling.SequenceLabelingNERBase<T>, INERModel<T>
{
    #region Fields

    private readonly TransformerNEROptions _options;
    private bool _useNativeMode;
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly bool _optimizerExplicitlyConfigured;
    private double _optimizerLearningRate;
    private bool _disposed;
    private readonly string _modelName;
    private readonly string _paperCitation;

    #endregion

    #region INERModel Properties

    /// <inheritdoc />
    public int[] ExpectedInputShape => [_options.MaxSequenceLength, _options.HiddenDimension];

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
        : base(architecture)
    {
        _options = options;
        Options = _options;
        _options.ModelPath = modelPath;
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
        : base(architecture)
    {
        _options = options;
        Options = _options;
        _useNativeMode = true;
        _modelName = modelName;
        _paperCitation = paperCitation;
        ValidateOptions();
        ApplyOptionsToBase();

        _optimizerExplicitlyConfigured = optimizer is not null;
        _optimizerLearningRate = _options.LearningRate;
        _optimizer = optimizer ?? CreateDefaultOptimizer();

        InitializeLayers();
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

    /// <inheritdoc />
    protected override Tensor<T> ComputeEmissionScores(Tensor<T> tokenEmbeddings)
    {
        ThrowIfDisposed();
        if (IsOnnxMode)
        {
            return RunOnnxInference(tokenEmbeddings);
        }

        Tensor<T> output = tokenEmbeddings;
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
    async Task INERModel<T>.TrainAsync(
        Tensor<T> tokenEmbeddings,
        Tensor<T> labels,
        int epochs,
        IProgress<NERTrainingProgress>? progress,
        CancellationToken cancellationToken)
    {
        if (IsOnnxMode) throw new NotSupportedException("Training is not supported in ONNX mode.");
        EnsureDefaultOptimizerMatchesLearningRate();
        if (_optimizer is null) throw new InvalidOperationException("Optimizer is not initialized.");

        await Task.Run(() =>
        {
            for (int epoch = 1; epoch <= epochs; epoch++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                BuildCancellation.ThrowIfRequested();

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
        }, cancellationToken).ConfigureAwait(false);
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
        if (input.Rank < 2 || input.Rank > 3)
            throw new ArgumentException(
                $"Expected rank-2 [seqLen, hiddenDim] or rank-3 [batch, seqLen, hiddenDim] tensor. Got rank {input.Rank}.");

        int embDim = input.Rank == 2 ? input.Shape[1] : input.Shape[2];
        if (embDim != _options.HiddenDimension)
            throw new ArgumentException(
                $"Hidden dimension mismatch. Expected {_options.HiddenDimension}, got {embDim}.");

        int seqDim = input.Rank == 2 ? input.Shape[0] : input.Shape[1];
        if (seqDim > _options.MaxSequenceLength)
            throw new ArgumentException(
                $"Sequence length {seqDim} exceeds maximum {_options.MaxSequenceLength}.");
    }

    /// <inheritdoc />
    string INERModel<T>.GetModelSummary()
    {
        var sb = new System.Text.StringBuilder();
        sb.AppendLine($"=== {_modelName} Model Summary ===");
        sb.AppendLine($"Variant: {_options.Variant}");
        sb.AppendLine($"Mode: {(IsOnnxMode ? "ONNX Inference" : "Native Training")}");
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

    /// <summary>
    /// Creates the default layer stack for this transformer NER model.
    /// </summary>
    /// <returns>Ordered sequence of layers.</returns>
    /// <remarks>
    /// <para>
    /// Override this in derived classes to customize the layer architecture.
    /// The default implementation uses TransformerEncoderLayer + Dense + optional CRF.
    /// </para>
    /// </remarks>
    protected virtual IEnumerable<ILayer<T>> CreateDefaultLayers()
    {
        return LayerHelper<T>.CreateDefaultTransformerNERLayers(
            hiddenDimension: _options.HiddenDimension,
            numAttentionHeads: _options.NumAttentionHeads,
            numTransformerLayers: _options.NumTransformerLayers,
            intermediateDimension: _options.IntermediateDimension,
            numLabels: _options.NumLabels,
            maxSequenceLength: _options.MaxSequenceLength,
            dropoutRate: _options.DropoutRate,
            useCRF: _options.UseCRF);
    }

    /// <inheritdoc />
    /// <remarks>
    /// BERT-family NER models pad input sequences to <c>MaxSequenceLength</c>
    /// during both training and inference (Devlin et al. 2019 §3, Sanh et al.
    /// 2019 DistilBERT §3, Jiao et al. 2020 TinyBERT §3). Apply the same
    /// PreprocessTokens padding here that Predict / PredictLabels uses so the
    /// model's first layer (positional embedding sized [maxLen, hiddenDim])
    /// sees the shape it was constructed for, and the target tensor (sized
    /// per the model's actual padded output shape) matches the prediction.
    /// Without this, training input keeps its raw [8, hiddenDim] sequence
    /// length but the target was created against EffectiveOutputShape inferred
    /// from a padded Predict, causing a [256] vs [8, 9] mismatch in
    /// CrossEntropyLoss.
    /// </remarks>
    public override void Train(Tensor<T> input, Tensor<T> expected)
    {
        // A model of this family that declares its own objective or learning rule takes its step through it.
        if (TryTrainDeclaredObjectives(input, expected)) return;
        if (IsOnnxMode) throw new NotSupportedException("Training is not supported in ONNX mode.");
        EnsureDefaultOptimizerMatchesLearningRate();
        if (_optimizer is null) throw new InvalidOperationException("Optimizer is not initialized.");
        SetTrainingMode(true);
        try
        {
            var preprocessedInput = PreprocessTokens(input);
            int targetSeqLen = preprocessedInput.Rank == 3
                ? preprocessedInput.Shape[1]
                : preprocessedInput.Shape[0];
            var alignedExpected = PreprocessLabels(expected, targetSeqLen);
            // Pass the model's configured optimizer (AdamW at the transformer-appropriate 5e-5, built
            // in the ctor) — the 2-arg TrainWithTape resolves optimizer: null and falls back to the
            // base DEFAULT Adam (~1e-3), ~20x too high for a pre-trained-scale transformer, so a single
            // step overshot and training diverged (loss 2.84 -> 9.40 in one iteration). The ctor already
            // requires _optimizer non-null, so this always uses the intended AdamW/LearningRate.
            TrainWithTape(preprocessedInput, alignedExpected, _optimizer);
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
        int maxLen = _options.MaxSequenceLength;
        int hidDim = _options.HiddenDimension;

        if (rawEmbeddings.Rank < 2) return rawEmbeddings;

        // Handle rank-3 [batch, seqLen, hidDim]
        if (rawEmbeddings.Rank == 3)
        {
            int batch = rawEmbeddings.Shape[0];
            int seqLen3 = rawEmbeddings.Shape[1];
            if (seqLen3 == maxLen) return rawEmbeddings;

            return NERTensorOps.FitSequence(rawEmbeddings, maxLen, hidDim);
        }

        // Rank-2 [seqLen, hidDim]
        int seqLen = rawEmbeddings.Shape[0];
        if (seqLen == maxLen) return rawEmbeddings;

        return NERTensorOps.FitSequence(rawEmbeddings, maxLen, hidDim);
    }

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
        if (_options.NumLabels != _options.LabelNames.Length)
            throw new ArgumentException(
                $"NumLabels ({_options.NumLabels}) must match LabelNames length ({_options.LabelNames.Length}).");

        if (_options.NumAttentionHeads <= 0)
            throw new ArgumentException(
                $"NumAttentionHeads must be positive. Got: {_options.NumAttentionHeads}.");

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

    private void EnsureDefaultOptimizerMatchesLearningRate()
    {
        if (_optimizerExplicitlyConfigured || !_useNativeMode)
            return;

        if (_optimizer is not null && _optimizerLearningRate == _options.LearningRate)
            return;

        var created = CreateDefaultOptimizer();
        _optimizer = created;
        _optimizerLearningRate = _options.LearningRate;
    }

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer()
    {
        var optimizerOptions = new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = _options.LearningRate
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
    }

    #endregion
}
