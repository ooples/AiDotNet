using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.NER.Interfaces;
using AiDotNet.NER.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Onnx;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Optimizers;

namespace AiDotNet.NER.SpanBased;

/// <summary>
/// Base class for span-based NER models (SpERT, BiaffineNER, PURE).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Span-based NER models enumerate candidate entity spans (contiguous subsequences) and
/// classify each span as an entity type or non-entity. This approach differs fundamentally
/// from sequence labeling (BIO tagging):
///
/// <b>Sequence Labeling (BiLSTM-CRF):</b>
/// Labels each token independently: [B-PER, I-PER, O, O, B-ORG, I-ORG]
/// Cannot naturally handle nested entities (e.g., "New York" inside "New York University")
///
/// <b>Span-Based (SpERT, BiaffineNER, PURE):</b>
/// Enumerates spans: (0,1)="Barack", (0,2)="Barack Obama", (2,3)="was", ...
/// Classifies each span: (0,2)=PER, (4,6)=LOC, (0,6)=non-entity, ...
/// Naturally handles nested entities because different spans can have different labels
///
/// <b>Architecture:</b>
/// <code>
///   [token embeddings] --> [Encoder (Transformer/BiLSTM)] --> [Span Representation] --> [Span Classifier] --> [Entity Spans]
/// </code>
///
/// The span representation combines boundary tokens, span content, and span width features
/// into a fixed-size vector for classification.
/// </para>
/// </remarks>
public abstract partial class SpanBasedNERBase<T> : SequenceLabeling.SequenceLabelingNERBase<T>, INERModel<T>
{
    #region Fields

    private readonly SpanBasedNEROptions _options;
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
    /// Creates a span-based NER model in ONNX inference mode.
    /// </summary>
    protected SpanBasedNERBase(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        SpanBasedNEROptions options,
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
    /// Creates a span-based NER model in native training mode.
    /// </summary>
    protected SpanBasedNERBase(
        NeuralNetworkArchitecture<T> architecture,
        SpanBasedNEROptions options,
        string modelName,
        string paperCitation,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options;
        Options = _options;
        _useNativeMode = string.IsNullOrWhiteSpace(options.ModelPath);
        _modelName = modelName;
        _paperCitation = paperCitation;
        ValidateOptions();
        ApplyOptionsToBase();

        if (options.ModelPath is { } path && !_useNativeMode)
        {
            if (optimizer is not null)
                throw new ArgumentException("An ONNX model (ModelPath) cannot be trained, so it takes no optimizer.", nameof(optimizer));
            OnnxModel = new OnnxModel<T>(path, _options.OnnxOptions);
            return;
        }

        // Yu et al. 2020 (arXiv:2005.07150) Table 1 specifies Adam at 1e-3 for the biaffine span
        // scorer, and the sibling span architectures follow it. Constructing AdamW here applied a
        // decoupled weight decay of 0.01 -- AdamW's own default, since only the learning rate was
        // supplied -- to every parameter on every step, which no span-NER paper asks for. With the
        // biaffine tensor's large fan-in that decay drove the parameters to NaN in a single step
        // (measured: L2 42.2154 -> NaN), which is what OptimizerStep_ParamL2_DoesNotExplode reports
        // and its message predicted: "weight decay too aggressive".
        _optimizerExplicitlyConfigured = optimizer is not null;
        _optimizerLearningRate = _options.LearningRate;
        _optimizer = optimizer ?? CreateDefaultOptimizer();

        InitializeLayers();
    }

    #endregion

    #region Properties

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
        return new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = _options.LearningRate,
                // The reference decays the rate as training proceeds
                // (juntaoy/biaffine-ner, experiments.conf: decay_rate = 0.999 applied every
                // decay_frequency = 100 steps). The paper describes no schedule at all, so without
                // this the rate stayed at its initial value for the whole run.
                LearningRateScheduler = new StepLRScheduler(
                    _options.LearningRate, _options.DecayFrequency, _options.DecayRate),
                SchedulerStepMode = SchedulerStepMode.StepPerBatch
            });
    }

    /// <summary>
    /// Gets the options for this span-based NER model.
    /// </summary>
    protected SpanBasedNEROptions NEROptions => _options;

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
        SetTrainingMode(false);
        var preprocessed = PreprocessTokens(tokenEmbeddings);
        var output = IsOnnxMode ? RunOnnxInference(preprocessed) : Forward(preprocessed);
        return PostprocessOutput(output);
    }

    /// <summary>
    /// The entities the model's own head finds, nested and overlapping ones included: every scored span whose most likely
    /// category is not the non-entity class (0), with its probability.
    /// </summary>
    /// <param name="tokenEmbeddings">One sequence <c>[seqLen, hiddenDim]</c>.</param>
    /// <exception cref="NotSupportedException">The model runs custom layers or an ONNX graph, whose output is not the
    /// paper head's.</exception>
    public IReadOnlyList<NamedEntitySpan> PredictSpans(Tensor<T> tokenEmbeddings)
    {
        ThrowIfDisposed();
        SetTrainingMode(false);
        if (!_usesPaperHead) throw new NotSupportedException("Span predictions are defined for the paper's head; this model runs custom layers or ONNX.");
        var preprocessed = PreprocessTokens(tokenEmbeddings);
        if (preprocessed.Rank != 2) throw new ArgumentException("PredictSpans takes one sequence [seqLen, hiddenDim].", nameof(tokenEmbeddings));
        return DecodeSpans(Forward(preprocessed), preprocessed.Shape[0]);
    }

    /// <summary>
    /// The entities in the paper head's output for one sequence of <paramref name="seqLen"/> tokens. The default reads the
    /// span grid <c>[seqLen * seqLen, NumLabels]</c> (span start * seqLen + end): each candidate span (end not before start,
    /// at most <see cref="SpanBasedNEROptions.MaxSpanLength"/> tokens) whose most likely category is an entity.
    /// </summary>
    protected virtual IReadOnlyList<NamedEntitySpan> DecodeSpans(Tensor<T> output, int seqLen)
    {
        int classes = output.Shape[^1];
        if (output.Length != seqLen * seqLen * classes)
            throw new InvalidOperationException($"The span head emitted {output.Length} scores, not a {seqLen} x {seqLen} grid of {classes}.");
        var grid = Engine.Reshape(output, new[] { seqLen * seqLen, classes });
        int maxSpan = _options.MaxSpanLength > 0 ? _options.MaxSpanLength : seqLen;
        var spans = new List<NamedEntitySpan>();
        for (int start = 0; start < seqLen; start++)
            for (int end = start; end < seqLen && end - start < maxSpan; end++)
            {
                var (label, probability) = MostLikely(grid, start * seqLen + end, classes);
                if (label != 0) spans.Add(new NamedEntitySpan(start, end, label, probability));
            }
        return spans;
    }

    /// <summary>The most likely class of one row of scores <c>[rows, classes]</c> and its softmax probability.</summary>
    protected (int Label, double Probability) MostLikely(Tensor<T> rows, int row, int classes)
    {
        // The row's scores converted once; arg-max and the softmax probability of the winner.
        var scores = ConversionsHelper.ToDoubles<T>(rows.GetSlice(row).ToArray().AsSpan(0, classes));
        int best = 0;
        double max = double.NegativeInfinity;
        for (int c = 0; c < classes; c++) { double v = scores[c]; if (v > max) { max = v; best = c; } }
        double sum = 0;
        for (int c = 0; c < classes; c++) sum += Math.Exp(scores[c] - max);
        return (best, 1.0 / sum);
    }

    // One label per token from the decoded spans: the most probable spans first, each kept unless it overlaps one already
    // kept (flat decoding), its tokens taking its category; uncovered tokens are the non-entity class.
    private Tensor<T> TokenLabels(IReadOnlyList<NamedEntitySpan> spans, int seqLen)
    {
        // Greedy non-overlapping assignment by probability, written to a double buffer and converted once.
        var labels = new double[seqLen];
        var taken = new bool[seqLen];
        foreach (var span in spans.OrderByDescending(s => s.Probability))
        {
            bool free = true;
            for (int t = span.Start; t <= span.End && free; t++) free = !taken[t];
            if (!free) continue;
            for (int t = span.Start; t <= span.End; t++) { taken[t] = true; labels[t] = span.Label; }
        }
        return new Tensor<T>(ConversionsHelper.FromDoubles<T>(labels), new[] { seqLen });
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
        sb.AppendLine($"Type: Span-Based NER");
        sb.AppendLine($"Mode: {(IsOnnxMode ? "ONNX Inference" : "Native Training")}");
        sb.AppendLine($"Hidden Dimension: {_options.HiddenDimension}");
        sb.AppendLine($"Attention Heads: {_options.NumAttentionHeads}");
        sb.AppendLine($"Transformer Layers: {_options.NumTransformerLayers}");
        sb.AppendLine($"Max Span Length: {_options.MaxSpanLength}");
        sb.AppendLine($"Span Embedding Dim: {_options.SpanEmbeddingDimension}");
        sb.AppendLine($"Num Labels: {_options.NumLabels}");
        sb.AppendLine($"Max Sequence Length: {_options.MaxSequenceLength}");
        sb.AppendLine($"Dropout Rate: {_options.DropoutRate}");
        sb.AppendLine($"Learning Rate: {_options.LearningRate}");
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
            _usesPaperHead = false;
        }
        else
        {
            Layers.AddRange(CreateDefaultLayers());
            _usesPaperHead = true;
        }
    }

    // Whether the layers are this model's own (CreateDefaultLayers), whose head BuildTrainingTargets and DecodeSpans read;
    // custom layers are a per-token classifier trained on and decoded from per-token labels.
    private bool _usesPaperHead;

    /// <summary>
    /// Creates the default layer stack for this span-based NER model.
    /// </summary>
    protected abstract IEnumerable<ILayer<T>> CreateDefaultLayers();

    /// <inheritdoc />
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
            // Train on the input's NATURAL sequence length and align the labels
            // to it. The transformer encoder is length-agnostic, so there is no
            // need to pad up to MaxSequenceLength here (the way the inference
            // PreprocessTokens does). Two bugs are avoided by NOT padding:
            //   1. Shape contract: training previously fed the RAW [seqLen, hid]
            //      input to TrainWithTape -> [seqLen, numLabels] logits, while the
            //      label tensor was shaped from Predict's PADDED output
            //      [MaxSequenceLength]. CrossEntropyWithLogitsLoss then indexed
            //      past its one-hot buffer (IndexOutOfRange). Aligning the labels
            //      to the logits' natural length fixes this.
            //   2. Loss quality + cost: padding to MaxSequenceLength would make
            //      the forward process MaxSequenceLength positions whose
            //      (zero-input, arbitrary-label) pairs are unlearnable noise that
            //      pollutes the loss, and would multiply the per-step cost by
            //      ~MaxSequenceLength / seqLen. Training on the real tokens keeps
            //      the loss meaningful and the step cheap.

            // Canonicalize and validate input, matching the preprocessing path used
            // by PredictLabels. This ensures unsupported tensor ranks are rejected
            // and sequences are truncated to MaxSequenceLength before label alignment.
            var preprocessed = PreprocessTokens(input);
            int validatedSeqLen = preprocessed.Rank == 3 ? preprocessed.Shape[1] : preprocessed.Shape[0];
            var alignedExpected = _usesPaperHead ? SampleNegatives(BuildTrainingTargets(expected, validatedSeqLen), validatedSeqLen) : PreprocessLabels(expected, validatedSeqLen);
            // Use the model's configured optimizer. Falling back to NeuralNetworkBase's
            // default Adam step ignores SpanBasedNEROptions.LearningRate (5e-5 for
            // SpERT) and is large enough to make the generated memorization test diverge.
            TrainWithTape(preprocessed, alignedExpected, _optimizer);
        }
        finally { SetTrainingMode(false); }
    }

    /// <inheritdoc />
    // The step on labels turned into this head's training targets.
    private protected override bool TrainTakesOwnStep(Tensor<T> input, Tensor<T> expected) => true;

    /// <inheritdoc/>
    private protected override Tensor<T> HeldOutTargets(Tensor<T> labels, int tokens)
        => _usesPaperHead ? BuildTrainingTargets(labels, tokens) : base.HeldOutTargets(labels, tokens);

    /// <summary>
    /// Trains on span-level supervision: a category per candidate span, which is the annotation
    /// form these architectures are actually defined over.
    /// </summary>
    /// <param name="tokenEmbeddings">Token representations, <c>[seqLen, hidden]</c> or <c>[batch, seqLen, hidden]</c>.</param>
    /// <param name="spanTargets">
    /// Category indices per span, <c>[seqLen * seqLen]</c> or <c>[batch, seqLen * seqLen]</c>,
    /// indexed as <c>start * seqLen + end</c>. Use <c>0</c> for the non-entity class and <c>-1</c>
    /// for a position that is not a candidate at all (<c>end &lt; start</c>, or longer than the
    /// configured maximum span), which is ignored by the loss rather than taught as a negative.
    /// </param>
    /// <remarks>
    /// <para>
    /// <see cref="Train"/> takes per-TOKEN labels, which is the right interface for a
    /// sequence-labelling corpus but cannot express what a span model predicts: a token label
    /// only ever describes a single-token entity, so the derived supervision reaches the diagonal
    /// of the l x l grid and every multi-token span is taught as a non-entity. The standard span
    /// corpora (CoNLL-2003, ACE, GENIA) ship entity spans, and the reference implementations of
    /// these architectures read them directly.
    /// </para>
    /// <para>
    /// The signal is an explicit method rather than something inferred from the target's shape.
    /// Inference is not safe here: a span grid's trailing axis is <c>seqLen * seqLen</c>, which is
    /// exactly the shape of this model's own output, so a caller passing an output-shaped tensor
    /// for any other reason would be silently reinterpreted as span annotations.
    /// </para>
    /// </remarks>
    public void TrainWithSpanTargets(Tensor<T> tokenEmbeddings, Tensor<T> spanTargets)
    {
        ThrowIfDisposed();
        if (IsOnnxMode) throw new NotSupportedException("Training is not supported in ONNX mode.");

        SetTrainingMode(true);
        try
        {
            var preprocessed = PreprocessTokens(tokenEmbeddings);
            int seqLen = preprocessed.Rank == 3 ? preprocessed.Shape[1] : preprocessed.Shape[0];

            int trailing = spanTargets.Rank >= 1 ? spanTargets.Shape[spanTargets.Rank - 1] : 0;
            if (trailing != seqLen * seqLen)
            {
                throw new ArgumentException(
                    $"Span targets must carry one category per span: expected a trailing axis of " +
                    $"{seqLen * seqLen} ({seqLen} x {seqLen}) for a sequence of {seqLen} tokens, got {trailing}.",
                    nameof(spanTargets));
            }

            TrainWithTape(preprocessed, SampleNegatives(spanTargets, seqLen), _optimizer);
        }
        finally { SetTrainingMode(false); }
    }

    /// <summary>Whether this model's paper trains on a sample of the non-entity spans instead of all of them.</summary>
    private protected virtual bool PaperSamplesNegatives => false;

    // Keeps every entity span and NegativeSpansPerSentence random non-entity spans of each sentence in the loss; the other
    // spans become -1, which the loss ignores.
    internal Tensor<T> SampleNegatives(Tensor<T> targets, int seqLen)
    {
        bool samples = _options.UseNegativeSampling ?? PaperSamplesNegatives;
        int spans = seqLen * seqLen;
        if (!samples || targets.Shape[targets.Rank - 1] != spans) return targets;

        var isNegative = Engine.TensorEquals(targets, NumOps.Zero).Cast<int>().ToArray();
        var grid = targets.ToArray();
        T ignored = NumOps.FromDouble(-1.0);
        for (int sentence = 0; sentence < grid.Length; sentence += spans)
        {
            int left = 0;
            for (int i = 0; i < spans; i++) left += isNegative[sentence + i];
            int wanted = Math.Min(_options.NegativeSpansPerSentence, left);
            if (wanted == left) continue;
            // Selection sampling: each negative span stays with probability wanted / left.
            for (int i = sentence; i < sentence + spans; i++)
            {
                if (isNegative[i] == 0) continue;
                if (ModelRandom.Next(left--) < wanted) wanted--;
                else grid[i] = ignored;
            }
        }

        return new Tensor<T>(grid, targets.Shape.ToArray());
    }

    /// <summary>
    /// Shapes the supervision the model is trained against, given token-level labels.
    /// </summary>
    /// <remarks>
    /// The targets of the model's own head; custom layers always train on per-token labels.
    /// Defaults to per-token labels aligned to the encoder's sequence length, which is what a
    /// token-classification head consumes. Span-scoring heads that emit one score per candidate
    /// span override this to build span-level supervision instead.
    /// </remarks>
    /// <param name="labels">The caller's token-level labels.</param>
    /// <param name="seqLen">The encoder's validated sequence length.</param>
    /// <returns>The target tensor to pair with the model's output.</returns>
    protected virtual Tensor<T> BuildTrainingTargets(Tensor<T> labels, int seqLen)
        => PreprocessLabels(labels, seqLen);

    /// <summary>The token encoder every span model starts from: a stack of Transformer encoder layers (the paper's
    /// pre-trained BERT stands here as a trainable encoder of <see cref="SpanBasedNEROptions.NumTransformerLayers"/> layers).</summary>
    protected IEnumerable<ILayer<T>> CreateTokenEncoderLayers()
    {
        int heads = _options.NumAttentionHeads;
        while (heads > 1 && _options.HiddenDimension % heads != 0) heads--;
        for (int layer = 0; layer < _options.NumTransformerLayers; layer++)
        {
            yield return new TransformerEncoderLayer<T>(numHeads: heads, feedForwardDim: _options.IntermediateDimension);
            if (_options.DropoutRate > 0 && layer < _options.NumTransformerLayers - 1) yield return new DropoutLayer<T>(_options.DropoutRate);
        }
    }

    /// <summary>
    /// Span-grid training targets for a scorer that emits one score vector per span <c>[S * S, C]</c>: a token's label on
    /// the diagonal (single-token entity), the non-entity category for the other candidate spans up to
    /// <see cref="SpanBased_options.MaxSpanLength"/>, and -1 (ignored) for the rest.
    /// </summary>
    protected Tensor<T> BuildSpanGridTargets(Tensor<T> labels, int seqLen)
    {
        var tokenLabels = PreprocessLabels(labels, seqLen);

        // The scorer emits [batch, l*l, c] for a batched input and [l*l, c] unbatched, so the
        // target has to carry the same batch axis. Building a flat [l*l] regardless meant a
        // two-example batch produced a [26] target against a [2, 64, 9] prediction, which cannot
        // broadcast -- the failure DifferentInputs_AfterTraining reported, since that test is the
        // one that feeds two distinct inputs at once.
        int batch = tokenLabels.Rank >= 2 ? tokenLabels.Shape[0] : 1;

        // Build the [batch, seqLen²] grid in one array: -1 outside the candidate band, the token's category on the
        // diagonal and zero on the other candidate spans.
        var ignore = NumOps.FromDouble(-1.0);
        var zero = NumOps.Zero;
        int maxSpan = _options.MaxSpanLength > 0 ? _options.MaxSpanLength : seqLen;
        var categories = tokenLabels.ToArray();
        int labelStride = tokenLabels.Rank == 1 ? 0 : tokenLabels.Shape[1];
        var grid = new T[batch * seqLen * seqLen];

        for (int b = 0; b < batch; b++)
        {
            for (int start = 0; start < seqLen; start++)
            {
                var category = categories[(b * labelStride) + start];
                int rowBase = (b * seqLen * seqLen) + (start * seqLen);
                for (int end = 0; end < seqLen; end++)
                {
                    bool isCandidate = end >= start && (end - start + 1) <= maxSpan;
                    grid[rowBase + end] = !isCandidate ? ignore
                        : end == start ? category
                        : zero;
                }
            }
        }

        return new Tensor<T>(grid, batch > 1 ? new[] { batch, seqLen * seqLen } : new[] { seqLen * seqLen });
    }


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

        // Reject unsupported tensor ranks instead of falling through to rank-2 path
        if (rawEmbeddings.Rank < 2 || rawEmbeddings.Rank > 3)
            throw new ArgumentException(
                $"Expected rank-2 [seqLen, hiddenDim] or rank-3 [batch, seqLen, hiddenDim] tensor. Got rank {rawEmbeddings.Rank}.");

        // Process the input's NATURAL sequence length: the transformer encoder is
        // length-agnostic, so only TRUNCATE sequences that exceed the configured
        // MaxSequenceLength — never pad shorter ones UP to it. Padding a single
        // sequence up to MaxSequenceLength multiplies the per-forward cost by
        // ~MaxSequenceLength / seqLen (e.g. 256/8 = 32x) for zero benefit, and on
        // the training path it pollutes the loss with zero-input positions. The
        // Train() override above already operates on the natural length, so this
        // keeps inference and training on matching shapes.

        // Handle rank-3 [batch, seqLen, hidDim]
        if (rawEmbeddings.Rank == 3)
        {
            int batch = rawEmbeddings.Shape[0];
            int seqLen3 = rawEmbeddings.Shape[1];
            if (seqLen3 <= maxLen) return rawEmbeddings;

            return NERTensorOps.FitSequence(rawEmbeddings, maxLen, hidDim);
        }

        // Rank-2 [seqLen, hidDim]
        int seqLen = rawEmbeddings.Shape[0];
        if (seqLen <= maxLen) return rawEmbeddings;

        return NERTensorOps.FitSequence(rawEmbeddings, maxLen, hidDim);
    }

    /// <inheritdoc />
    /// <remarks>The paper head's output is decoded into spans (<see cref="DecodeSpans"/>) and then into one label per token,
    /// so <see cref="PredictLabels"/> keeps its per-token contract; <see cref="PredictSpans"/> returns the spans
    /// themselves.</remarks>
    protected override Tensor<T> PostprocessOutput(Tensor<T> modelOutput)
    {
        if (_usesPaperHead && modelOutput.Rank >= 2)
        {
            bool batched = modelOutput.Rank == 3;
            int batch = batched ? modelOutput.Shape[0] : 1, rows = batched ? modelOutput.Shape[1] : modelOutput.Shape[0];
            int classes = modelOutput.Shape[^1], seqLen = (int)Math.Round(Math.Sqrt(rows));
            if (seqLen * seqLen == rows)
            {
                var flat = Engine.Reshape(modelOutput, new[] { batch, rows * classes });
                var sequences = new Tensor<T>[batch];
                for (int b = 0; b < batch; b++)
                {
                    var one = Engine.Reshape(Engine.TensorSlice(flat, new[] { b, 0 }, new[] { 1, rows * classes }), new[] { rows, classes });
                    sequences[b] = TokenLabels(DecodeSpans(one, seqLen), seqLen);
                }
                return batched ? Engine.TensorStack(sequences, 0) : sequences[0];
            }
        }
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
            Description = $"{_modelName} span-based NER ({_paperCitation})",
            Complexity = _options.NumTransformerLayers
        };
        m.AdditionalInfo["HiddenDimension"] = _options.HiddenDimension.ToString();
        m.AdditionalInfo["MaxSpanLength"] = _options.MaxSpanLength.ToString();
        m.AdditionalInfo["SpanEmbeddingDimension"] = _options.SpanEmbeddingDimension.ToString();
        m.AdditionalInfo["NumLabels"] = _options.NumLabels.ToString();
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
    }

    private void ApplyOptionsToBase()
    {
        NumLabels = _options.NumLabels;
        EmbeddingDimension = _options.HiddenDimension;
        MaxSequenceLength = _options.MaxSequenceLength;
        UseCRF = false; // Span-based models don't use CRF
        LabelNames = _options.LabelNames;
    }

    #endregion
}
