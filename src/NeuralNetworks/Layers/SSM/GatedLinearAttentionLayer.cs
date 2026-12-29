using AiDotNet.Attributes;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;

namespace AiDotNet.NeuralNetworks.Layers.SSM;

/// <summary>
/// Implements the Gated Linear Attention (GLA) layer from Yang et al., 2023.
/// </summary>
/// <remarks>
/// <para>
/// GLA materializes the linear attention mechanism as a gated linear RNN with data-dependent
/// gating. It bridges the gap between linear attention (which can be computed as an RNN) and
/// traditional gated RNNs (which have data-dependent transitions), resulting in a model that
/// is both expressive and hardware-efficient.
/// </para>
/// <para>
/// The computation:
/// <code>
///   Q = x * W_q, K = x * W_k, V = x * W_v  // Query, Key, Value projections
///   G = sigmoid(x * W_g)                      // Data-dependent gate (per-head)
///
///   For each head h:
///     S_t = G_t * S_{t-1} + K_t^T * V_t      // Gated state update (KV outer product)
///     O_t = Q_t * S_t                          // Output from state
///
///   output = concat(O_1, ..., O_H) * W_o      // Multi-head output projection
/// </code>
/// The key insight is that the gate G controls how quickly the state forgets old information,
/// making the effective attention window data-dependent.
/// </para>
/// <para>
/// GLA supports a hardware-efficient chunked computation mode where the sequence is processed
/// in blocks, with intra-chunk computation parallelized as matrix multiplications.
/// </para>
/// <para><b>For Beginners:</b> GLA is a way to make attention fast by adding a "memory gate."
///
/// Standard attention: "Look at everything" -> O(n^2) cost
/// Linear attention: "Keep a running summary" -> O(n) cost, but forgets old info uniformly
/// GLA: "Keep a running summary with a gate that controls forgetting" -> O(n) cost, smart forgetting
///
/// The gate lets the model decide: "This information is important, keep it longer" or
/// "This is no longer relevant, forget it faster." This simple addition makes linear attention
/// much more competitive with standard attention.
/// </para>
/// <para>
/// <b>Reference:</b> Yang et al., "Gated Linear Attention Transformers with Hardware-Efficient Training", 2024.
/// https://arxiv.org/abs/2312.06635
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[LayerCategory(LayerCategory.StateSpaceModel)]
[LayerCategory(LayerCategory.Attention)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerTask(LayerTask.AttentionComputation)]
[LayerProperty(IsTrainable = true, IsStateful = true, Cost = ComputeCost.High, TestInputShape = "4, 256", TestConstructorArgs = "4")]
// Shape-preserving. Relations discovered by probing; roles read from the forward - this folder's
// convention is seqLen = Shape[rank-2], modelDim = Shape[rank-1], so rank 2 is [Time, Features].
[TensorLayout(TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class GatedLinearAttentionLayer<T> : LayerBase<T>, IShapeContract, ISelfResidualLayer, IStreamingStateLayer
{
    private readonly int _modelDimension;
    private readonly int _numHeads;
    private readonly int _headDimension;
    private readonly int _keyDimension;

    // Q, K, V projections: [modelDim, numHeads * headDim]
    [TrainableParameter(Role = PersistentTensorRole.Weights)]

    private Tensor<T> _queryWeights;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]

    private Tensor<T> _keyWeights;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]

    private Tensor<T> _valueWeights;

    // Gate projection: [modelDim, numHeads * headDim]
    [TrainableParameter(Role = PersistentTensorRole.Weights)]

    private Tensor<T> _gateWeights;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]

    private Tensor<T> _gateBias;

    // Output projection: [numHeads * headDim, modelDim]
    [TrainableParameter(Role = PersistentTensorRole.Weights)]

    private Tensor<T> _outputWeights;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]

    private Tensor<T> _outputBias;

    // Fixed (non-trainable) unit-gamma / zero-beta for the residual-block output LayerNorm.
    // Allocated once and reused so the hot forward path doesn't re-allocate them per step.
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T> _residualNormGamma;
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T> _residualNormBeta;
    private readonly Tensor<T> _headGateSelector;
    private const double ResidualNormEpsilon = 1e-5;

    // Persistent non-trainable marker buffer identifying checkpoints saved with 1 / sqrt(headDim) query scaling.
    // Legacy checkpoints saved before query scaling lack this buffer in their ParameterLayoutNode and are rejected
    // with InvalidDataException on Deserialize rather than silently producing altered predictions.
    private readonly Tensor<T> _queryScaleMarker;

    // Cached values
    private int[]? _originalInputShape;

    // Gradients
    [Scratch]
    private Tensor<T>? _queryWeightsGradient;
    [Scratch]
    private Tensor<T>? _keyWeightsGradient;
    [Scratch]
    private Tensor<T>? _valueWeightsGradient;
    [Scratch]
    private Tensor<T>? _gateWeightsGradient;
    [Scratch]
    private Tensor<T>? _gateBiasGradient;
    [Scratch]
    private Tensor<T>? _outputWeightsGradient;
    [Scratch]
    private Tensor<T>? _outputBiasGradient;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <summary>
    /// Gets the model dimension.
    /// </summary>
    public int ModelDimension => _modelDimension;

    // True when the layer is used on its own; HybridBlockScheduler, which adds the residual itself, sets it to false.
    private bool _appliesOwnResidual = true;

    bool ISelfResidualLayer.AppliesOwnResidual
    {
        get => _appliesOwnResidual;
        set => _appliesOwnResidual = value;
    }

    // Streaming inference (IStreamingStateLayer): the per-head matrix state the previous inference forward ended in.
    private bool _carriesState;

    [AiDotNet.Attributes.KeepsActivation("Streaming state: the next streaming inference forward resumes the recurrence from it.")]
    private Tensor<T>? _carriedState;        // [batch * numHeads, headDim (value), headDim (key)]

    bool IStreamingStateLayer.CarriesState
    {
        get => _carriesState;
        set
        {
            _carriesState = value;
            _carriedState = null;
        }
    }

    // The GLA recurrence from a carried state (the fused scan starts from zero):
    // S_t = g_t S_{t-1} + v_t k_t^T, o_t = S_t q_t, per head. Inference only.
    private Tensor<T> StreamingScan(Tensor<T> q, Tensor<T> k, Tensor<T> v, Tensor<T> gate, int batchSize, int seqLen)
    {
        int bh = batchSize * _numHeads, hd = _headDimension, total = _numHeads * _headDimension;
        if (_carriedState is not null && _carriedState.Shape[0] != bh) _carriedState = null;
        var state = _carriedState ?? new Tensor<T>(new[] { bh, hd, hd });
        var steps = new Tensor<T>[seqLen];
        for (int t = 0; t < seqLen; t++)
        {
            var qT = Engine.Reshape(Engine.TensorSliceAxis(q, axis: 1, index: t), new[] { bh, hd, 1 });
            var kT = Engine.Reshape(Engine.TensorSliceAxis(k, axis: 1, index: t), new[] { bh, 1, hd });
            var vT = Engine.Reshape(Engine.TensorSliceAxis(v, axis: 1, index: t), new[] { bh, hd, 1 });
            var gT = Engine.Reshape(Engine.TensorSliceAxis(gate, axis: 1, index: t), new[] { bh, 1, 1 });
            state = Engine.TensorAdd(Engine.TensorMultiply(state, gT), Engine.BatchMatMul(vT, kT));
            steps[t] = Engine.Reshape(Engine.BatchMatMul(state, qT), new[] { batchSize, 1, total });
        }
        _carriedState = state;
        return Engine.TensorConcatenate(steps, 1);
    }

    /// <summary>
    /// Gets the number of attention heads.
    /// </summary>
    public int NumHeads => _numHeads;

    /// <summary>
    /// Gets the dimension per head.
    /// </summary>
    public int HeadDimension => _headDimension;

    /// <summary>Construction state: the 'sequenceLength' the layer was built with.</summary>
    private readonly int _sequenceLength;

    /// <summary>
    /// Creates a new Gated Linear Attention layer.
    /// </summary>
    /// <param name="sequenceLength">Maximum sequence length.</param>
    /// <param name="modelDimension">
    /// Model dimension (d_model). Default: 256.
    /// </param>
    /// <param name="numHeads">
    /// Number of attention heads. Default: 8.
    /// <para><b>For Beginners:</b> Each head independently maintains its own state matrix.
    /// Must evenly divide modelDimension.</para>
    /// </param>
    /// <param name="activationFunction">Optional activation function applied to the final output.</param>
    /// <exception cref="ArgumentException">Thrown when parameters are invalid.</exception>
    public GatedLinearAttentionLayer(
        int sequenceLength,
        int modelDimension = 256,
        int numHeads = 8,
        IActivationFunction<T>? activationFunction = null,
        IInitializationStrategy<T>? initializationStrategy = null)
        : base(
            [sequenceLength, modelDimension],
            [sequenceLength, modelDimension],
            activationFunction ?? new IdentityActivation<T>())
    {
        _sequenceLength = sequenceLength;
        InitializationStrategy = initializationStrategy ?? InitializationStrategies<T>.Eager;

        if (sequenceLength <= 0)
            throw new ArgumentException($"Sequence length ({sequenceLength}) must be positive.", nameof(sequenceLength));
        if (modelDimension <= 0)
            throw new ArgumentException($"Model dimension ({modelDimension}) must be positive.", nameof(modelDimension));
        if (numHeads <= 0)
            throw new ArgumentException($"Number of heads ({numHeads}) must be positive.", nameof(numHeads));
        if (modelDimension % numHeads != 0)
            throw new ArgumentException($"Model dimension ({modelDimension}) must be divisible by numHeads ({numHeads}).", nameof(numHeads));

        _modelDimension = modelDimension;
        _numHeads = numHeads;
        _headDimension = modelDimension / numHeads;
        _keyDimension = _headDimension;

        int totalDim = numHeads * _headDimension;

        _queryWeights = new Tensor<T>([modelDimension, totalDim]);
        _keyWeights = new Tensor<T>([modelDimension, totalDim]);
        _valueWeights = new Tensor<T>([modelDimension, totalDim]);
        _gateWeights = new Tensor<T>([modelDimension, totalDim]);
        _gateBias = new Tensor<T>([totalDim]);
        _outputWeights = new Tensor<T>([totalDim, modelDimension]);
        _outputBias = new Tensor<T>([modelDimension]);
        _residualNormGamma = new Tensor<T>([modelDimension]);
        _residualNormBeta = new Tensor<T>([modelDimension]);
        var selectorData = new T[totalDim * numHeads];
        for (int h = 0; h < numHeads; h++)
        {
            selectorData[(h * _headDimension * numHeads) + h] = NumOps.One;
        }
        _headGateSelector = new Tensor<T>(selectorData, [totalDim, numHeads]);
        _queryScaleMarker = new Tensor<T>([1]);

        InitializeParameters();
    }

    private void InitializeParameters()
    {
        InitializeTensor(_queryWeights);
        InitializeTensor(_keyWeights);
        InitializeTensor(_valueWeights);
        InitializeTensor(_gateWeights);
        // Positive gate bias (~2.0 so sigmoid(2) ~= 0.88) preserves initial state retention across
        // sequences, matching Yang et al. (2024) GLA and GatedDeltaNetLayer. A zero bias gave
        // sigmoid(0) = 0.5, decaying early-token memory by 0.5^32 ~= 2.3e-10 over 32 tokens.
        _gateBias.Fill(NumOps.FromDouble(2.0));
        InitializeTensor(_outputWeights);
        _outputBias.Fill(NumOps.Zero);
        _residualNormGamma.Fill(NumOps.One);
        _residualNormBeta.Fill(NumOps.Zero);
        _queryScaleMarker[0] = NumOps.One;
        RegisterBuffer(_queryScaleMarker, nameof(_queryScaleMarker));

        RegisterTrainableParameters();
    }

    private void RegisterTrainableParameters()
    {
        RegisterTrainableParameter(_queryWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_keyWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_valueWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_gateWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_gateBias, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_outputWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_outputBias, PersistentTensorRole.Biases);
    }

    private void InitializeTensor(Tensor<T> tensor)
    {
        InitializeLayerWeights(tensor, tensor.Shape[0], tensor.Shape[1]);
    }

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        _originalInputShape = input._shape;

        int rank = input.Shape.Length;
        int seqLen = rank >= 2 ? input.Shape[rank - 2] : 1;
        int modelDim = input.Shape[rank - 1];

        int batchSize = 1;
        for (int d = 0; d < rank - 2; d++)
            batchSize *= input.Shape[d];
        if (rank < 3) batchSize = 1;

        var input3D = rank == 3
            ? input
            : (rank == 2
                ? Engine.Reshape(input, new[] { 1, seqLen, modelDim })
                : Engine.Reshape(input, new[] { batchSize, seqLen, modelDim }));

        int totalDim = _numHeads * _headDimension;

        int rows2D = batchSize * seqLen;
        var input2D = Engine.Reshape(input3D, new[] { rows2D, modelDim });
        Tensor<T> q;
        Tensor<T> k;
        Tensor<T> v;
        Tensor<T> gByHeadFlat;
        if (CanUseDerivedParameterCache)
        {
            var selector = _headGateSelector;
            var qkvgWeights = GetOrBuildDerivedParameter(
                "GlaPackedQkvgWeights",
                (eng, srcs) =>
                {
                    var effGateW = eng.TensorMatMul(srcs[3], selector);
                    return AiDotNet.Tensors.Engines.TensorScope.Detach(
                        eng.TensorConcatenate(new[] { srcs[0], srcs[1], srcs[2], effGateW }, axis: 1));
                },
                _queryWeights,
                _keyWeights,
                _valueWeights,
                _gateWeights,
                variantKey: _numHeads,
                persistentRole: PersistentTensorRole.Weights,
                registerPersistent: true);
            var effectiveGateBias = GetOrBuildDerivedParameter(
                "GlaEffectiveGateBias",
                (eng, srcs) => AiDotNet.Tensors.Engines.TensorScope.Detach(
                    eng.TensorMatMul(eng.Reshape(srcs[0], new[] { 1, totalDim }), selector)),
                _gateBias,
                variantKey: _numHeads,
                persistentRole: PersistentTensorRole.Biases,
                registerPersistent: true);
            var qkvgFlat = Engine.TensorMatMul(input2D, qkvgWeights);
            q = Engine.Reshape(Engine.TensorSlice(qkvgFlat, new[] { 0, 0 }, new[] { rows2D, totalDim }), new[] { batchSize, seqLen, totalDim });
            k = Engine.Reshape(Engine.TensorSlice(qkvgFlat, new[] { 0, totalDim }, new[] { rows2D, totalDim }), new[] { batchSize, seqLen, totalDim });
            v = Engine.Reshape(Engine.TensorSlice(qkvgFlat, new[] { 0, 2 * totalDim }, new[] { rows2D, totalDim }), new[] { batchSize, seqLen, totalDim });
            var gProj = Engine.TensorSlice(qkvgFlat, new[] { 0, 3 * totalDim }, new[] { rows2D, _numHeads });
            gByHeadFlat = Engine.TensorAdd(gProj, effectiveGateBias);
        }
        else
        {
            q = Engine.Reshape(Engine.TensorMatMul(input2D, _queryWeights), new[] { batchSize, seqLen, totalDim });
            k = Engine.Reshape(Engine.TensorMatMul(input2D, _keyWeights), new[] { batchSize, seqLen, totalDim });
            v = Engine.Reshape(Engine.TensorMatMul(input2D, _valueWeights), new[] { batchSize, seqLen, totalDim });
            var effectiveGateWeights = Engine.TensorMatMul(_gateWeights, _headGateSelector);
            var effectiveGateBias = Engine.TensorMatMul(Engine.Reshape(_gateBias, new[] { 1, totalDim }), _headGateSelector);
            gByHeadFlat = Engine.TensorAdd(Engine.TensorMatMul(input2D, effectiveGateWeights), effectiveGateBias);
        }
        // Scale queries by 1 / sqrt(headDim) per Yang et al. (2024) GLA (fla/layers/gla.py) so the
        // inner product k^T q stays O(1) as headDim grows instead of exploding and drowning out the residual.
        var qScaled = Engine.TensorMultiplyScalar(q, NumOps.FromDouble(1.0 / Math.Sqrt(_headDimension)));
        var gateByHead = Engine.Reshape(Engine.Sigmoid(gByHeadFlat), new[] { batchSize, seqLen, _numHeads });
        var output = _carriesState && !IsTrainingMode
            ? StreamingScan(qScaled, k, v, gateByHead, batchSize, seqLen)
            : Engine.GlaScanForward(qScaled, k, v, gateByHead, _numHeads);

        // Output projection in 2D so LinearFusionPattern + 2D MatMulBackward fuse into single-launch GEMMs
        var outFlat = Engine.Reshape(output, new[] { rows2D, totalDim });
        var outputFlat = Engine.TensorMatMul(outFlat, _outputWeights);
        var outBias2D = Engine.Reshape(_outputBias, new[] { 1, _modelDimension });
        outputFlat = Engine.TensorAdd(outputFlat, outBias2D);
        var output3D = Engine.Reshape(outputFlat, new[] { batchSize, seqLen, _modelDimension });

        // Residual + output normalization. The gated-linear-attention recurrence above is
        // computed with in-place state updates and is OFF the autodiff tape, so the gradient
        // cannot cross it to reach the q/k/v/gate projections or any upstream layer (the
        // model trained nothing — params never changed). The residual skip (output + input)
        // re-attaches the block output to its input ON the tape so gradients flow to every
        // projection and propagate down; the LayerNorm (fixed unit-gamma / zero-beta, no
        // extra trainable tensors) keeps the per-layer signal at unit scale so the stacked
        // blocks don't collapse the activations to zero gradient. Mirrors the xLSTM /
        // recurrence-block fix.
        // A HybridBlockScheduler computes h + mixer(RMSNorm(h)) and switches this off, so the block returns the
        // mixer output alone (it used to add the residual twice and LayerNorm the sum; #3020).
        if (_appliesOwnResidual)
        {
            output3D = Engine.LayerNorm(
                Engine.TensorAdd(output3D, input3D),
                _residualNormGamma, _residualNormBeta, ResidualNormEpsilon, out _, out _);
        }

        var result = ApplyActivation(output3D);

        if (rank == 3)
            return result;
        if (rank == 2)
            return Engine.Reshape(result, new[] { seqLen, _modelDimension });

        var outputShape = new int[rank];
        for (int i = 0; i < rank - 2; i++)
            outputShape[i] = input.Shape[i];
        outputShape[rank - 2] = seqLen;
        outputShape[rank - 1] = _modelDimension;
        return Engine.Reshape(result, outputShape);
    }

    #region Parameter Management

    /// <inheritdoc />
    public override void UpdateParameters(T learningRate)
    {
        if (_queryWeightsGradient is null || _keyWeightsGradient is null ||
            _valueWeightsGradient is null || _gateWeightsGradient is null ||
            _gateBiasGradient is null || _outputWeightsGradient is null ||
            _outputBiasGradient is null)
        {
            throw new InvalidOperationException("Backward pass must be called before updating parameters.");
        }

        T negLR = NumOps.Negate(learningRate);
        Engine.TensorAddInPlace(_queryWeights, Engine.TensorMultiplyScalar(_queryWeightsGradient, negLR));
        Engine.TensorAddInPlace(_keyWeights, Engine.TensorMultiplyScalar(_keyWeightsGradient, negLR));
        Engine.TensorAddInPlace(_valueWeights, Engine.TensorMultiplyScalar(_valueWeightsGradient, negLR));
        Engine.TensorAddInPlace(_gateWeights, Engine.TensorMultiplyScalar(_gateWeightsGradient, negLR));
        Engine.TensorAddInPlace(_gateBias, Engine.TensorMultiplyScalar(_gateBiasGradient, negLR));
        Engine.TensorAddInPlace(_outputWeights, Engine.TensorMultiplyScalar(_outputWeightsGradient, negLR));
        Engine.TensorAddInPlace(_outputBias, Engine.TensorMultiplyScalar(_outputBiasGradient, negLR));

        RegisterTrainableParameters();
    }

    private Tensor<T>[] GetAllTensors() =>
    [
        _queryWeights, _keyWeights, _valueWeights,
        _gateWeights, _gateBias,
        _outputWeights, _outputBias
    ];

    /// <inheritdoc />
    public override void ClearGradients()
    {
        base.ClearGradients();
        _queryWeightsGradient = null; _keyWeightsGradient = null; _valueWeightsGradient = null; _gateWeightsGradient = null; _gateBiasGradient = null;
        _outputWeightsGradient = null; _outputBiasGradient = null;
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        _carriedState = null;
        _originalInputShape = null;
        _queryWeightsGradient = null;
        _keyWeightsGradient = null;
        _valueWeightsGradient = null;
        _gateWeightsGradient = null;
        _gateBiasGradient = null;
        _outputWeightsGradient = null;
        _outputBiasGradient = null;
    }

    #endregion

    internal override ParameterLayoutNode TranslateParameterLayout(ParameterLayoutNode layout)
    {
        bool hasQueryScaleMarker = false;
        foreach (var buffer in layout.Buffers)
        {
            if (string.Equals(buffer.Name, nameof(_queryScaleMarker), StringComparison.Ordinal))
            {
                hasQueryScaleMarker = true;
                break;
            }
        }

        if (!hasQueryScaleMarker)
        {
            throw new InvalidDataException(
                "Legacy GatedLinearAttentionLayer checkpoints saved before 1 / sqrt(headDim) query scaling " +
                "are incompatible with this version because query scaling changes layer outputs; retrain and re-save the model.");
        }

        return base.TranslateParameterLayout(layout);
    }

    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["ModelDimension"] = _modelDimension.ToString();
        metadata["NumHeads"] = _numHeads.ToString();
        metadata["HeadDimension"] = _headDimension.ToString();
        metadata["QueryScaling"] = "ScaledByInvSqrtHeadDim";
        return metadata;
    }

    /// <summary>
    /// Gets a copy of the query projection weights for external inspection.
    /// </summary>
    public Tensor<T> GetQueryWeights() => _queryWeights.Clone();

    /// <summary>
    /// Gets a copy of the output projection weights for external inspection.
    /// </summary>
    public Tensor<T> GetOutputWeights() => _outputWeights.Clone();
}
