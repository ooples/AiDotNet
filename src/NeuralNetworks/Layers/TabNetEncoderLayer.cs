using System;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Tabular;
using AiDotNet.Tensors.Engines;

using AiDotNet.Attributes;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// TabNet encoder (Arik &amp; Pfister 2019): a sequential-attention block that produces an
/// aggregated decision representation through several decision steps, each of which selects a
/// sparse subset of features via a learnable mask.
/// </summary>
/// <remarks>
/// <para>
/// TabNet is not a feed-forward stack, so the decision-step loop is encapsulated in this single
/// composite layer (held in a model's <c>Layers</c> list like any other layer). Each decision step:
/// </para>
/// <list type="number">
///   <item>An <see cref="AttentiveTransformerLayer{T}"/> turns the previous step's feature
///   representation into a sparsemax mask over the input features, scaled by prior usage.</item>
///   <item>The mask is applied to the (batch-normalized) input features.</item>
///   <item>A <see cref="FeatureTransformerLayer{T}"/> processes the masked features; its output is
///   split into a decision part (ReLU'd and accumulated into the output) and an attention part
///   (fed to the next step's attentive transformer).</item>
///   <item>The prior scales are relaxed by <c>prior * (gamma - mask)</c> so already-used features
///   are discouraged in later steps.</item>
/// </list>
/// <para>
/// The feature count is resolved lazily from the first forward input (like <see cref="DenseLayer{T}"/>),
/// so the layer adapts to the actual fed input width. All sub-layers are registered via
/// <see cref="LayerBase{T}.RegisterSubLayer"/> so the trainable-parameter walk reaches them and the
/// optimizer updates them; the forward pass is built entirely from tape-recorded Engine ops and
/// sub-layer Forward calls, so gradients flow end-to-end. The decision/attention split uses a
/// constant selection-matrix matmul (tape-safe) rather than a tensor slice. Output: <c>[batch, decisionDim]</c>.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
// Tabular encoder: a flat [Batch, Features] table in, one decision vector per sample out. Roles taken
// from ForwardTraced, which reads the feature width off the LAST axis and reshapes to
// [batch, _numFeatures].
//
// Rank 2 only, and batch is NOT optional even though a rank-1 input runs. The rank-1 path sets
// batch = 1 and still returns a rank-2 [1, decisionDim] - a rank-CHANGING case rather than the
// batch-elided form BatchOptional describes, so folding it in would have the contract promise a
// rank-1 output this layer never produces.
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class TabNetEncoderLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _decisionDim;
    private readonly int _attentionDim;
    private readonly int _numSteps;
    private readonly int _numSharedLayers;
    private readonly int _numStepSpecificLayers;
    private readonly double _relaxationFactor;
    private readonly int _virtualBatchSize;
    private readonly double _momentum;
    private readonly double _epsilon;

    private int _numFeatures = -1;
    private bool _built;

    // True only for a model saved before every decision step had its own normalization in the shared part.
    private bool _stepsShareNormalization;

    // Input normalization uses GhostBatchNormalization (tape-safe + running-stats fallback
    // for batch < 2) rather than BatchNormalizationLayer, whose batch-statistics path zeros
    // the signal on a single-sample batch (variance 0 -> output 0), which would make the whole
    // encoder input-independent and block gradients. It is not an ILayer<T>, so it is driven
    // directly (mode propagated in SetTrainingMode) rather than registered as a sub-layer.
    private GhostBatchNormalization<T>? _inputBatchNorm;
    private FeatureTransformerLayer<T>? _initialFeatureTransformer;
    private AttentiveTransformerLayer<T>[]? _attentiveTransformers;
    private FeatureTransformerLayer<T>[]? _stepFeatureTransformers;

    // The mask-sparsity term of the training forward that just ran, taken by the owning model's objective.
    private Tensor<T>? _pendingSparsityLoss;

    /// <summary>
    /// Initializes a new <see cref="TabNetEncoderLayer{T}"/>. Sub-layers are built eagerly for the
    /// given feature count so the optimizer collects their parameters on the first training step;
    /// if a later forward sees a different input width the components are rebuilt to match.
    /// </summary>
    /// <param name="numFeatures">Number of input features (mask dimension).</param>
    /// <param name="decisionDim">Decision (output) dimension n_d.</param>
    /// <param name="attentionDim">Attention dimension n_a fed to the attentive transformer.</param>
    /// <param name="numSteps">Number of sequential decision steps.</param>
    /// <param name="numSharedLayers">Shared feature-transformer layers (within each transformer).</param>
    /// <param name="numStepSpecificLayers">Step-specific feature-transformer layers.</param>
    /// <param name="relaxationFactor">Gamma — prior-scale relaxation across steps.</param>
    /// <param name="virtualBatchSize">Ghost batch-norm virtual batch size.</param>
    /// <param name="momentum">Batch-norm momentum.</param>
    /// <param name="epsilon">Batch-norm epsilon.</param>
    public TabNetEncoderLayer(
        [LayerState] int numFeatures,
        [LayerState] int decisionDim,
        [LayerState] int attentionDim,
        [LayerState] int numSteps,
        [LayerState] int numSharedLayers = 2,
        [LayerState] int numStepSpecificLayers = 2,
        [LayerState] double relaxationFactor = 1.5,
        [LayerState] int virtualBatchSize = 128,
        [LayerState] double momentum = 0.02,
        [LayerState] double epsilon = 1e-5)
        : base(new[] { numFeatures }, new[] { decisionDim })
    {
        if (numFeatures <= 0) throw new ArgumentOutOfRangeException(nameof(numFeatures));
        if (decisionDim <= 0) throw new ArgumentOutOfRangeException(nameof(decisionDim));
        if (attentionDim <= 0) throw new ArgumentOutOfRangeException(nameof(attentionDim));
        if (numSteps <= 0) throw new ArgumentOutOfRangeException(nameof(numSteps));

        _decisionDim = decisionDim;
        _attentionDim = attentionDim;
        _numSteps = numSteps;
        _numSharedLayers = numSharedLayers;
        _numStepSpecificLayers = numStepSpecificLayers;
        _relaxationFactor = relaxationFactor;
        _virtualBatchSize = virtualBatchSize;
        _momentum = momentum;
        _epsilon = epsilon;

        BuildComponents(numFeatures);
    }

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// Hand-written because the feature width is replaced rather than carried. From
    /// <c>BuildComponents</c>: <c>ResolveShapes(new[] { numFeatures }, new[] { _decisionDim })</c>.
    /// <c>ForwardTraced</c> confirms it - every step contributes
    /// <c>ReLU(ft[:, :n_d])</c>, shaped <c>[batch, n_d]</c> by that slice, and the steps are SUMMED into <c>aggregated</c> rather than
    /// concatenated, so the step count does not enter the output shape at all.
    /// </para>
    /// <para>
    /// <c>Fixed(_decisionDim)</c> is read off the constructor argument, and it survives the rebuild
    /// path: <c>BuildComponents</c> re-derives the internal widths when the first input has another
    /// width, but <c>_decisionDim</c> is readonly and is re-used unchanged. The input width is the
    /// only thing that adapts.
    /// </para>
    /// </remarks>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (inputRank != 2 || _decisionDim <= 0) return null;

        return new[]
        {
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_decisionDim)),
        };
    }

    private void BuildComponents(int numFeatures)
    {
        // On a rebuild (the fed input width differs from the eager ctor build), unregister the
        // previous sub-layers before creating new ones. RegisterSubLayer only appends, so without
        // this a width change would leave stale children in the registry — inflating ParameterCount
        // / GetParameters and making the optimizer step dead layers.
        if (_built)
        {
            if (_inputBatchNorm is not null) UnregisterSubLayer(_inputBatchNorm);
            if (_initialFeatureTransformer is not null) UnregisterSubLayer(_initialFeatureTransformer);
            if (_attentiveTransformers is not null)
                foreach (var l in _attentiveTransformers) UnregisterSubLayer(l);
            if (_stepFeatureTransformers is not null)
                foreach (var l in _stepFeatureTransformers) UnregisterSubLayer(l);
        }

        _numFeatures = numFeatures;
        int ftOut = _decisionDim + _attentionDim;

        _inputBatchNorm = new GhostBatchNormalization<T>(numFeatures, _virtualBatchSize, _momentum, _epsilon);
        _initialFeatureTransformer = new FeatureTransformerLayer<T>(
            numFeatures, ftOut, null, null, _numSharedLayers, _numStepSpecificLayers,
            _virtualBatchSize, _momentum, _epsilon);

        // The shared part of the feature transformer is ONE set of layers used by every decision step (Arik and
        // Pfister 2021, sec. 3 and Fig. 4: "shared across decision steps"; the authors' tabnet_model.py builds the
        // first transform blocks once and reuses them for every step). The initial transformer creates and owns them;
        // each step's transformer reuses them and adds only its own step-specific layers. Each step used to build its
        // own copy, which multiplied the shared weights by the step count and trained them separately.
        var sharedFC = _initialFeatureTransformer.SharedFCLayers;
        // Only the weights are shared: every step normalizes its own input (tabnet_model.py calls a new
        // batch_normalization after each reused dense layer; pytorch-tabnet's GLU_Layer always creates its own GBN).
        // One normalization for all steps mixes the statistics of differently masked inputs, so its running averages fit
        // no step and inference differs from training.
        var sharedBN = _stepsShareNormalization ? _initialFeatureTransformer.SharedBNLayers : null;
        _attentiveTransformers = new AttentiveTransformerLayer<T>[_numSteps];
        _stepFeatureTransformers = new FeatureTransformerLayer<T>[_numSteps];
        for (int i = 0; i < _numSteps; i++)
        {
            _attentiveTransformers[i] = new AttentiveTransformerLayer<T>(
                _attentionDim, numFeatures, _relaxationFactor, _virtualBatchSize, _momentum, _epsilon);
            _stepFeatureTransformers[i] = new FeatureTransformerLayer<T>(
                numFeatures, ftOut, sharedFC, sharedBN, _numSharedLayers, _numStepSpecificLayers,
                _virtualBatchSize, _momentum, _epsilon);
        }

        RegisterSubLayer(_initialFeatureTransformer);
        for (int i = 0; i < _numSteps; i++)
        {
            RegisterSubLayer(_attentiveTransformers[i]);
            RegisterSubLayer(_stepFeatureTransformers[i]);
        }

        ResolveShapes(new[] { numFeatures }, new[] { _decisionDim });
        _built = true;

        // Probe forward to materialize the lazy sub-layer shapes (the FeatureTransformers'
        // FullyConnectedLayers resolve their input size on first forward). Without this,
        // GetParameters/SetParameters and the serialize/deserialize (Clone) round-trip run
        // before any forward and the FC parameter buffers are unsized. Runs in eval mode on
        // a single dummy sample; the output is discarded.
        bool prevTraining = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            Forward(new Tensor<T>(new[] { 1, numFeatures }));
        }
        catch (Exception ex) when (ex is ArgumentException or InvalidOperationException)
        {
            // Shape probe is best-effort; a real forward will resolve shapes if this is skipped.
        }
        finally
        {
            // Always restore the prior training mode, even if the probe throws an
            // unexpected exception type — otherwise the layer is left in eval mode.
            SetTrainingMode(prevTraining);
        }

        // The probe answered zeros, not an input: the weights are still an untouched draw.
        WeightsInUse = false;
    }

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        int features = input.Shape[input.Rank - 1];
        if (MustBuildForWidth(_built, _numFeatures, features))
        {
            BuildComponents(features);
        }

        int batch = input.Rank == 1 ? 1 : input.Shape[0];
        var x = Engine.Reshape(input, new[] { batch, _numFeatures });

        // Initial batch norm + initial feature transformer to seed the attention input.
        var xbn = (_inputBatchNorm ?? throw new InvalidOperationException("_inputBatchNorm is null where it is required.")).Forward(x);
        var ft0 = (_initialFeatureTransformer ?? throw new InvalidOperationException("_initialFeatureTransformer is null where it is required.")).Forward(xbn);
        // The feature transformer's output splits into the decision part [:, :n_d] and the attention part [:, n_d:]
        // (Arik and Pfister 2021, sec. 3; pytorch-tabnet's FeatTransformer output split). These are tape-tracked
        // slices. They used to be products with constant identity-slice matrices registered as TRAINABLE
        // parameters, which occupied the head of the parameter vector: SetParameters or an optimizer step rewrote
        // the split itself.
        var att = AttentionPart(ft0); // [batch, n_a]

        var prior = Tensor<T>.CreateDefault(new[] { batch, _numFeatures }, NumOps.One);
        Tensor<T>? aggregated = null;
        Tensor<T>? sparsity = null;
        bool training = IsTrainingMode;

        for (int step = 0; step < _numSteps; step++)
        {
            var mask = (_attentiveTransformers ?? throw new InvalidOperationException("_attentiveTransformers is null where it is required."))[step].Forward(att, prior);      // [batch, D]
            if (training)
            {
                // Sum over features of -M log(M + eps), the mask's entropy (Arik and Pfister 2021, eq. for L_sparse).
                var entropy = Engine.ReduceSum(
                    Engine.TensorNegate(Engine.TensorMultiply(mask, Engine.TensorLog(Engine.TensorAddScalar(mask, NumOps.FromDouble(_epsilon))))),
                    new[] { 0, 1 }, keepDims: false);
                sparsity = sparsity is null ? entropy : Engine.TensorAdd(sparsity, entropy);
            }

            prior = _attentiveTransformers[step].UpdatePriorScales(prior, mask);
            var masked = Engine.TensorMultiply(mask, xbn);                     // [batch, D]
            var ft = (_stepFeatureTransformers ?? throw new InvalidOperationException("_stepFeatureTransformers is null where it is required."))[step].Forward(masked);          // [batch, ftOut]
            var decision = Engine.ReLU(DecisionPart(ft)); // [batch, n_d]
            aggregated = aggregated is null ? decision : Engine.TensorAdd(aggregated, decision);
            att = AttentionPart(ft);                                           // [batch, n_a]
        }

        // L_sparse is the entropy averaged over the batch and the decision steps (pytorch-tabnet's M_loss / n_steps;
        // tabnet_model.py's entropy / (num_decision_steps - 1), whose step count includes the initial split).
        _pendingSparsityLoss = sparsity is null
            ? null
            : Engine.TensorDivideScalar(sparsity, NumOps.FromDouble((double)batch * _numSteps));

        return aggregated ?? DecisionPart(ft0);
    }

    /// <summary>
    /// Takes the mask-sparsity term L_sparse of the training forward that just ran (null after an inference forward),
    /// so the owning model can add <c>lambda_sparse * L_sparse</c> to its objective (Arik and Pfister 2021, sec. 3).
    /// </summary>
    internal Tensor<T>? TakeSparsityLoss()
    {
        var term = _pendingSparsityLoss;
        _pendingSparsityLoss = null;
        return term;
    }

    /// <summary>The first n_d columns of a feature-transformer output: the decision part.</summary>
    private Tensor<T> DecisionPart(Tensor<T> ft) => Engine.TensorNarrow(ft, dim: 1, start: 0, length: _decisionDim);

    /// <summary>The last n_a columns of a feature-transformer output: the attention part.</summary>
    private Tensor<T> AttentionPart(Tensor<T> ft) => Engine.TensorNarrow(ft, dim: 1, start: _decisionDim, length: _attentionDim);

    /// <inheritdoc/>
    public override void UpdateParameters(T learningRate)
    {
        foreach (var sub in GetSubLayers()) sub.UpdateParameters(learningRate);
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
        _pendingSparsityLoss = null;
        foreach (var sub in GetSubLayers()) sub.ResetState();
    }

    /// <inheritdoc/>
    public override void SetTrainingMode(bool isTraining)
    {
        // Base propagates to registered sub-layers; the input GhostBatchNormalization is
        // not an ILayer<T> (driven directly), so propagate to it explicitly.
        base.SetTrainingMode(isTraining);
        _inputBatchNorm?.SetTrainingMode(isTraining);
    }

    /// <inheritdoc/>
    internal override System.Collections.Generic.Dictionary<string, string> GetMetadata()
    {
        // Persist the constructor configuration so DeserializationHelper can rebuild this
        // layer exactly (numFeatures comes from the persisted InputShape).
        var m = base.GetMetadata();
        var inv = System.Globalization.CultureInfo.InvariantCulture;
        m["DecisionDim"] = _decisionDim.ToString(inv);
        m["AttentionDim"] = _attentionDim.ToString(inv);
        m["NumSteps"] = _numSteps.ToString(inv);
        m["NumSharedLayers"] = _numSharedLayers.ToString(inv);
        m["NumStepSpecificLayers"] = _numStepSpecificLayers.ToString(inv);
        m["RelaxationFactor"] = _relaxationFactor.ToString(inv);
        m["VirtualBatchSize"] = _virtualBatchSize.ToString(inv);
        m["Momentum"] = _momentum.ToString(inv);
        m["Epsilon"] = _epsilon.ToString(inv);
        m[StepNormalizationKey] = _stepsShareNormalization ? "Shared" : "Separate";
        return m;
    }

    internal const string StepNormalizationKey = "StepNormalization";

    /// <summary>
    /// Rebuilds the encoder with one normalization for all steps, the layout of files that carry no
    /// <see cref="StepNormalizationKey"/>, so that they keep their weights and their answers.
    /// </summary>
    internal void ShareStepNormalization()
    {
        _stepsShareNormalization = true;
        BuildComponents(_numFeatures);
    }
}
