
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks.Attention;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// A multi-head attention layer using the Flash Attention algorithm for memory-efficient computation.
/// </summary>
/// <remarks>
/// <para>
/// FlashAttentionLayer provides the same functionality as MultiHeadAttentionLayer but uses the
/// Flash Attention algorithm which is 2-4x faster and uses significantly less memory.
/// It can be used as a drop-in replacement in transformer architectures.
/// </para>
/// <para><b>For Beginners:</b> This is like MultiHeadAttentionLayer but faster and more memory-efficient.
///
/// Flash Attention is a breakthrough algorithm that makes transformers much faster:
/// - Standard attention: O(N^2) memory, slow for long sequences
/// - Flash Attention: O(N) memory, 2-4x faster
///
/// Use this layer when:
/// - Training with long sequences (1024+ tokens)
/// - Training large models with limited GPU memory
/// - You need faster training/inference
///
/// The output is mathematically identical to standard attention - only the computation is different.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for computations (typically float or double).</typeparam>
// Tiled attention with the same result as standard attention: shape-preserving at rank 2
// [Time, Features], the rank the discovery sweep probed.
[AiDotNet.Attributes.TensorLayout(TensorAxis.Time, TensorAxis.Features,
    Direction = AiDotNet.Attributes.TensorLayoutDirection.Input)]
[AiDotNet.Attributes.TensorLayout(TensorAxis.Time, TensorAxis.Features,
    Direction = AiDotNet.Attributes.TensorLayoutDirection.Output)]
[AutoParameters]
public partial class FlashAttentionLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _headCount;
    private readonly int _headDimension;
    private readonly FlashAttentionConfig _config;

    // Positional encoding support
    private RotaryPositionalEncodingLayer<T>? _ropeLayer;
    private ALiBiPositionalBiasLayer<T>? _alibiLayer;

    /// <summary>
    /// Gets the positional encoding type used by this attention layer.
    /// </summary>
    public PositionalEncodingType PositionalEncoding { get; private set; } = PositionalEncodingType.None;

    /// <summary>
    /// Gets the RoPE base frequency (theta) if RoPE is configured.
    /// </summary>
    public double RoPETheta => _ropeLayer?.Theta ?? 10000.0;

    // Projection weights stored as Tensor<T> so they can participate in the
    // gradient tape. Previously stored as Matrix<T> / Vector<T>, which
    // silently excluded them from the tape graph entirely — every diffusion
    // UNet attention block was training nothing through these weights.
    [TrainableParameter(Role = PersistentTensorRole.Weights, Shape = "_headCount * _headDimension, _headCount * _headDimension")]
    private Tensor<T> _queryWeights;
    [TrainableParameter(Role = PersistentTensorRole.Weights, Shape = "_headCount * _headDimension, _headCount * _headDimension")]
    private Tensor<T> _keyWeights;
    [TrainableParameter(Role = PersistentTensorRole.Weights, Shape = "_headCount * _headDimension, _headCount * _headDimension")]
    private Tensor<T> _valueWeights;
    [TrainableParameter(Role = PersistentTensorRole.Weights, Shape = "_headCount * _headDimension, _headCount * _headDimension")]
    private Tensor<T> _outputWeights;
    [TrainableParameter(Role = PersistentTensorRole.Biases, Shape = "_headCount * _headDimension")]
    private Tensor<T> _outputBias;

    private bool _isInitialized;

    /// <summary>
    /// Whether the output projection starts at zero instead of Xavier-uniform. A block that adds this
    /// layer's output to a residual sets it, so the block starts as the identity: Ho et al. zero the
    /// attention block's proj_out (init_scale=0.).
    /// </summary>
    internal bool ZeroInitializeOutputProjection { get; set; }

    // Tracks the original input shape so ForwardGpu / Forward can reshape the
    // output back to the caller's rank before returning.
    private int[]? _originalInputShape;

    /// <summary>
    /// Gets whether this layer supports training.
    /// </summary>
    public override bool SupportsTraining => true;

    /// <summary>
    /// Gets the number of attention heads.
    /// </summary>
    public int HeadCount => _headCount;

    /// <summary>
    /// Gets the dimension of each attention head.
    /// </summary>
    public int HeadDimension => _headDimension;

    /// <summary>
    /// Gets the Flash Attention configuration.
    /// </summary>
    public FlashAttentionConfig Config => _config;

    /// <summary>Construction state: the 'sequenceLength' the layer was built with.</summary>
    private readonly int _sequenceLength;

    /// <summary>Construction state: the 'embeddingDimension' the layer was built with.</summary>
    private readonly int _embeddingDimension;

    /// <summary>
    /// Creates a new Flash Attention layer with the specified dimensions.
    /// </summary>
    /// <param name="sequenceLength">The length of the input sequence.</param>
    /// <param name="embeddingDimension">The dimension of each embedding vector.</param>
    /// <param name="headCount">The number of attention heads.</param>
    /// <param name="config">Optional Flash Attention configuration.</param>
    /// <param name="activationFunction">Optional activation function (defaults to identity).</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Creates a Flash Attention layer.
    ///
    /// Parameters:
    /// - sequenceLength: How many tokens/words in your sequence (e.g., 512, 1024, 4096)
    /// - embeddingDimension: Size of each token's representation (e.g., 768 for BERT, 4096 for GPT-3)
    /// - headCount: Number of attention heads (e.g., 12 for BERT-base, 96 for GPT-3)
    ///
    /// The embeddingDimension must be divisible by headCount.
    /// Each head will have dimension = embeddingDimension / headCount.
    /// </para>
    /// </remarks>
    public FlashAttentionLayer(
        int sequenceLength,
        int embeddingDimension,
        int headCount,
        FlashAttentionConfig? config = null,
        IActivationFunction<T>? activationFunction = null)
        : base(
            [sequenceLength, embeddingDimension],
            [sequenceLength, embeddingDimension],
            activationFunction ?? new IdentityActivation<T>())
    {
        _embeddingDimension = embeddingDimension;
        _sequenceLength = sequenceLength;
        if (embeddingDimension % headCount != 0)
        {
            throw new ArgumentException(
                $"Embedding dimension ({embeddingDimension}) must be divisible by head count ({headCount}).",
                nameof(headCount));
        }

        _headCount = headCount;
        _headDimension = embeddingDimension / headCount;
        _config = config ?? FlashAttentionConfig.Default;

        _queryWeights = new Tensor<T>([0, 0]);
        _keyWeights = new Tensor<T>([0, 0]);
        _valueWeights = new Tensor<T>([0, 0]);
        _outputWeights = new Tensor<T>([0, 0]);
        _outputBias = new Tensor<T>([0]);
        _isInitialized = false;
    }

    /// <summary>
    /// Creates a new Flash Attention layer with vector activation function.
    /// </summary>
    public FlashAttentionLayer(
        int sequenceLength,
        int embeddingDimension,
        int headCount,
        FlashAttentionConfig? config,
        IVectorActivationFunction<T>? vectorActivationFunction)
        : base(
            [sequenceLength, embeddingDimension],
            [sequenceLength, embeddingDimension],
            vectorActivationFunction ?? new IdentityActivation<T>())
    {
        _embeddingDimension = embeddingDimension;
        _sequenceLength = sequenceLength;
        if (embeddingDimension % headCount != 0)
        {
            throw new ArgumentException(
                $"Embedding dimension ({embeddingDimension}) must be divisible by head count ({headCount}).",
                nameof(headCount));
        }

        _headCount = headCount;
        _headDimension = embeddingDimension / headCount;
        _config = config ?? FlashAttentionConfig.Default;

        _queryWeights = new Tensor<T>([0, 0]);
        _keyWeights = new Tensor<T>([0, 0]);
        _valueWeights = new Tensor<T>([0, 0]);
        _outputWeights = new Tensor<T>([0, 0]);
        _outputBias = new Tensor<T>([0]);
        _isInitialized = false;
    }

    /// <inheritdoc />
    protected override bool ParametersAreConstructionSized => true;

    /// <inheritdoc />
    protected override bool IsShapePreserving => true;

    /// <inheritdoc />
    protected override void EnsureInitialized()
    {
        if (_isInitialized) return;

        lock (InitializationLock)
        {
            if (_isInitialized) return;

            int embeddingDimension = _headCount * _headDimension;
            if (WeightsAlreadyAllocated(_queryWeights, embeddingDimension, embeddingDimension)
                && WeightsAlreadyAllocated(_keyWeights, embeddingDimension, embeddingDimension)
                && WeightsAlreadyAllocated(_valueWeights, embeddingDimension, embeddingDimension)
                && WeightsAlreadyAllocated(_outputWeights, embeddingDimension, embeddingDimension)
                && WeightsAlreadyAllocated(_outputBias, embeddingDimension))
            {
                _isInitialized = true;
                return;
            }

            _queryWeights = AllocateLazyWeight([embeddingDimension, embeddingDimension]);
            _keyWeights = AllocateLazyWeight([embeddingDimension, embeddingDimension]);
            _valueWeights = AllocateLazyWeight([embeddingDimension, embeddingDimension]);
            _outputWeights = AllocateLazyWeight([embeddingDimension, embeddingDimension]);
            _outputBias = AllocateLazyWeight([embeddingDimension]);
            InitializeParameters();
            RegisterAttentionParameters();
            _isInitialized = true;
        }
    }

    /// <summary>
    /// Registers all trainable projection tensors with the layer base so that
    /// recursive parameter collection and tape-based gradient training pick them up.
    /// </summary>
    private void RegisterAttentionParameters()
    {
        RegisterTrainableParameter(_queryWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_keyWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_valueWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_outputWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_outputBias, PersistentTensorRole.Biases);
    }

    /// <summary>
    /// Configures positional encoding for this Flash Attention layer.
    /// </summary>
    /// <param name="encodingType">The type of positional encoding to use.</param>
    /// <param name="ropeTheta">Base frequency for RoPE (default: 10000.0).</param>
    /// <param name="maxSequenceLength">Maximum sequence length for pre-computation (default: 2048).</param>
    public void ConfigurePositionalEncoding(
        PositionalEncodingType encodingType,
        double ropeTheta = 10000.0,
        int maxSequenceLength = 2048)
    {
        PositionalEncoding = encodingType;
        _ropeLayer = null;
        _alibiLayer = null;

        switch (encodingType)
        {
            case PositionalEncodingType.Rotary:
                _ropeLayer = new RotaryPositionalEncodingLayer<T>(
                    maxSequenceLength, _headDimension, ropeTheta);
                break;
            case PositionalEncodingType.ALiBi:
                _alibiLayer = new ALiBiPositionalBiasLayer<T>(_headCount, maxSequenceLength);
                break;
            case PositionalEncodingType.None:
                break;
            default:
                throw new ArgumentException(
                    $"Unsupported positional encoding type for FlashAttentionLayer: {encodingType}.",
                    nameof(encodingType));
        }
    }

    /// <summary>
    /// Initializes projection weights using Xavier/Glorot uniform initialization.
    /// </summary>
    private void InitializeParameters()
    {
        int rows = _queryWeights.Shape[0];
        int cols = _queryWeights.Shape[1];
        // U(-a, a) with a = sqrt(6 / (fan_in + fan_out)). This multiplied U(-0.5, 0.5) by sqrt(2 / (fan_in +
        // fan_out)), which is the Xavier standard deviation used as a half-width: weights 2*sqrt(3) times too small.
        T scale = NumOps.FromDouble(2.0 * Math.Sqrt(6.0 / (rows + cols)));

        InitializeWeightTensor(_queryWeights, scale);
        InitializeWeightTensor(_keyWeights, scale);
        InitializeWeightTensor(_valueWeights, scale);
        if (ZeroInitializeOutputProjection) _outputWeights.Fill(NumOps.Zero);
        else InitializeWeightTensor(_outputWeights, scale);

        // Bias starts at zero. Write in-place so any existing tape references
        // (or already-registered parameter entries) keep the same tensor handle.
        var biasSpan = _outputBias.Data.Span;
        for (int i = 0; i < biasSpan.Length; i++) biasSpan[i] = NumOps.Zero;
    }

    private void InitializeWeightTensor(Tensor<T> weights, T scale)
    {
        double scaleD = NumOps.ToDouble(scale);
        var random = Random;
        ConversionsHelper.FillFromSamples(weights.AsWritableSpan(), () => (random.NextDouble() - 0.5) * scaleD);
        weights.MarkModified();
    }

    /// <summary>
    /// Performs the forward pass using Flash Attention.
    /// </summary>
    /// <param name="input">Input tensor of shape [batch, sequenceLength, embeddingDimension].</param>
    /// <returns>Output tensor of the same shape as input.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is where the Flash Attention computation happens.
    ///
    /// The forward pass:
    /// 1. Projects input to Query, Key, Value using learned weights
    /// 2. Reshapes into multiple heads
    /// 3. Applies Flash Attention (the fast, memory-efficient algorithm)
    /// 4. Concatenates heads and projects output
    ///
    /// Flash Attention computes the same result as standard attention but:
    /// - Never materializes the full N x N attention matrix
    /// - Processes in tiles that fit in fast cache memory
    /// - Uses online softmax for numerical stability
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (IsInferringShapes)
            return ShapeInferenceOutput(input);

        EnsureInitializationSerialized();

        _originalInputShape = input._shape;
        var input3D = NormalizeTo3D(input, out int batchSize, out int sequenceLength, out int embeddingDimension);

        // Compute scale factor for attention (null lets IEngine use 1/sqrt(headDim))
        double? scale = _config.ScaleFactor.HasValue
            ? (double)_config.ScaleFactor.Value
            : null;

        // Stateless unmasked self-attention inference fast path: single fused MultiHeadAttentionForward op
        // matching MultiHeadAttentionLayer.TryFusedAttentionInference (packed QKV + Flash/ShortAttention + Wo).
        if (!IsTrainingMode
            && AiDotNet.Tensors.Engines.Autodiff.GradientTape<T>.Current is null
            && _ropeLayer == null
            && _alibiLayer == null
            && !_config.UseCausalMask
            && !scale.HasValue
            && embeddingDimension == _embeddingDimension
            && _headCount > 0
            && embeddingDimension % _headCount == 0
            && _queryWeights.Rank == 2
            && _queryWeights.Shape[0] > 0)
        {
            var fused = Engine.MultiHeadAttentionForward(
                input3D, _queryWeights, _keyWeights, _valueWeights, _outputWeights, _headCount, mask: null);
            Tensor<T> biased;
            if (!AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive
                && (Engine is CpuEngine || Engine is DirectGpuTensorEngine))
            {
                Engine.TensorBroadcastAddInPlace(fused, _outputBias);
                biased = fused;
            }
            else
            {
                biased = Engine.TensorAdd(fused, _outputBias);
            }
            var fusedActivated = ApplyActivation(biased);
            return RestoreOriginalRank(fusedActivated, embeddingDimension);
        }

        // Flatten leading [batch, seq] to 2D [batch*seq, embed] before linear projections so compiled
        // inference and training plans dispatch standard rank-2 GEMM specialization cleanly.
        int flatRows = batchSize * sequenceLength;
        var input2D = Engine.Reshape(input3D, new[] { flatRows, embeddingDimension });
        var qFlat = Engine.TensorMatMul(input2D, _queryWeights);
        var kFlat = Engine.TensorMatMul(input2D, _keyWeights);
        var vFlat = Engine.TensorMatMul(input2D, _valueWeights);

        // Head-interleaved fused attention (covers both causal and non-causal without head-split permutes
        // or [B*H, S, S] score matrix materialization on float CPU/GPU engines).
        if (typeof(T) == typeof(float) && _ropeLayer == null && _alibiLayer == null)
        {
            double coreScale = scale ?? (1.0 / Math.Sqrt(_headDimension));
            var fusedContext = Engine.MultiHeadAttentionCore(
                Engine.Reshape(qFlat, new[] { batchSize, sequenceLength, embeddingDimension }),
                Engine.Reshape(kFlat, new[] { batchSize, sequenceLength, embeddingDimension }),
                Engine.Reshape(vFlat, new[] { batchSize, sequenceLength, embeddingDimension }),
                _headCount,
                coreScale,
                _config.UseCausalMask);
            var context2D = Engine.Reshape(fusedContext, new[] { flatRows, embeddingDimension });
            var projected2D = Engine.FusedLinear(context2D, _outputWeights, _outputBias, AiDotNet.Tensors.Engines.FusedActivationType.None);
            var projected3D = Engine.Reshape(projected2D, new[] { batchSize, sequenceLength, embeddingDimension });
            return RestoreOriginalRank(ApplyActivation(projected3D), embeddingDimension);
        }

        // Reshape to [batch, heads, seq, headDim] via tape-tracked shape ops.
        var queries = Engine.TensorPermute(
            Engine.Reshape(qFlat, new[] { batchSize, sequenceLength, _headCount, _headDimension }),
            new[] { 0, 2, 1, 3 });
        var keys = Engine.TensorPermute(
            Engine.Reshape(kFlat, new[] { batchSize, sequenceLength, _headCount, _headDimension }),
            new[] { 0, 2, 1, 3 });
        var values = Engine.TensorPermute(
            Engine.Reshape(vFlat, new[] { batchSize, sequenceLength, _headCount, _headDimension }),
            new[] { 0, 2, 1, 3 });

        // Apply RoPE to Q and K if configured
        if (_ropeLayer != null)
        {
            (queries, keys) = _ropeLayer.ApplyRoPE(queries, keys, startPosition: 0);
        }

        // Compute ALiBi bias if configured, passing it directly to the engine.
        // The engine natively supports additive attention bias.
        Tensor<T>? aliBiBias = _alibiLayer != null
            ? _alibiLayer.ComputeBias(queries.Shape[2], keys.Shape[2], _config.UseCausalMask)
            : null;

        // Apply Flash Attention — tape records the op so backward flows through
        // FlashAttentionBackward automatically via the gradient tape. Under GraphMode,
        // decompose into primitive recorded ops so compiled training plans replay fresh Q/K/V.
        Tensor<T> attentionOutput;
        if (AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive)
        {
            double resolvedScale = scale ?? (1.0 / Math.Sqrt(_headDimension));
            if (aliBiBias == null)
            {
                attentionOutput = Engine.ScaledDotProductAttention(
                    queries, keys, values, mask: null, scale: resolvedScale, isCausal: _config.UseCausalMask);
            }
            else
            {
                int seqQ = queries.Shape[2];
                int seqK = keys.Shape[2];
                int bh = batchSize * _headCount;
                var q3 = Engine.Reshape(queries, new[] { bh, seqQ, _headDimension });
                var kT3 = Engine.Reshape(
                    Engine.TensorPermute(keys, new[] { 0, 1, 3, 2 }),
                    new[] { bh, _headDimension, seqK });
                var v3 = Engine.Reshape(values, new[] { bh, seqK, _headDimension });
                var scores = Engine.TensorMultiplyScalar(
                    Engine.BatchMatMul(q3, kT3),
                    NumOps.FromDouble(resolvedScale));

                var bias4 = aliBiBias.Rank == 3
                    ? Engine.TensorBroadcastTo(
                        Engine.Reshape(aliBiBias, new[] { 1, _headCount, seqQ, seqK }),
                        new[] { batchSize, _headCount, seqQ, seqK })
                    : aliBiBias;
                scores = Engine.TensorAdd(scores, Engine.Reshape(bias4, new[] { bh, seqQ, seqK }));
                if (_config.UseCausalMask)
                {
                    Tensor<T> causalPlane;
                    using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
                    using (AiDotNet.Tensors.Engines.Compilation.GraphMode.SuspendRecording())
                    {
                        int keyOffset = seqK - seqQ;
                        var qPos = Engine.Reshape(
                            Engine.TensorAddScalar(Engine.TensorArange<int>(0, seqQ), keyOffset),
                            new[] { seqQ, 1 });
                        var kPos = Engine.Reshape(Engine.TensorArange<int>(0, seqK), new[] { 1, seqK });
                        var future = Engine.TensorLessThan(
                            Engine.TensorBroadcastTo(qPos, new[] { seqQ, seqK }),
                            Engine.TensorBroadcastTo(kPos, new[] { seqQ, seqK })).Cast<T>();
                        var masked = Tensor<T>.CreateDefault(
                            new[] { seqQ, seqK },
                            NumOps.FromDouble(double.NegativeInfinity));
                        var zeros2D = new Tensor<T>(new[] { seqQ, seqK });
                        causalPlane = Engine.Reshape(
                            Engine.TensorWhere(future, masked, zeros2D),
                            new[] { 1, seqQ, seqK });
                    }
                    scores = Engine.TensorAdd(
                        scores,
                        Engine.TensorBroadcastTo(causalPlane, new[] { bh, seqQ, seqK }));
                }

                var probs = Engine.Softmax(scores, -1);
                attentionOutput = Engine.Reshape(
                    Engine.BatchMatMul(probs, v3),
                    new[] { batchSize, _headCount, seqQ, _headDimension });
            }
        }
        else
        {
            attentionOutput = Engine.FlashAttention(
                queries,
                keys,
                values,
                scale,
                _config.UseCausalMask,
                out _,
                attentionBias: aliBiBias);
        }

        // Reshape back to [batch, seq, embedding] via tape-tracked shape ops.
        var permutedOut = Engine.TensorPermute(attentionOutput, new[] { 0, 2, 1, 3 });
        var outFlat = Engine.Reshape(permutedOut, new[] { flatRows, embeddingDimension });

        // Output projection with broadcast bias add — all tape-tracked via 2D GEMM.
        var projectedFlat = Engine.TensorMatMul(outFlat, _outputWeights);
        var biasedFlat = Engine.TensorAdd(projectedFlat, _outputBias);
        var output = Engine.Reshape(biasedFlat, new[] { batchSize, sequenceLength, embeddingDimension });
        var activated = ApplyActivation(output);
        return RestoreOriginalRank(activated, embeddingDimension);
    }

    private Tensor<T> RestoreOriginalRank(Tensor<T> activated, int embeddingDimension)
    {
        if (_originalInputShape == null || _originalInputShape.Length == 3)
        {
            return activated;
        }

        if (_originalInputShape.Length == 1)
        {
            return Engine.Reshape(activated, new[] { embeddingDimension });
        }

        return Engine.Reshape(activated, _originalInputShape);
    }

    private Tensor<T> NormalizeTo3D(Tensor<T> input, out int batchSize, out int sequenceLength, out int embeddingDimension)
    {
        if (input.Rank == 3)
        {
            batchSize = input.Shape[0];
            sequenceLength = input.Shape[1];
            embeddingDimension = input.Shape[2];
            return input;
        }

        if (input.Rank == 2)
        {
            batchSize = 1;
            sequenceLength = input.Shape[0];
            embeddingDimension = input.Shape[1];
            return Engine.Reshape(input, new[] { 1, sequenceLength, embeddingDimension });
        }

        if (input.Rank > 3)
        {
            int flatBatch = 1;
            for (int d = 0; d < input.Rank - 2; d++)
            {
                flatBatch *= input.Shape[d];
            }
            batchSize = flatBatch;
            sequenceLength = input.Shape[input.Rank - 2];
            embeddingDimension = input.Shape[input.Rank - 1];
            return Engine.Reshape(input, new[] { batchSize, sequenceLength, embeddingDimension });
        }

        batchSize = 1;
        sequenceLength = 1;
        embeddingDimension = input.Shape[0];
        return Engine.Reshape(input, new[] { 1, 1, embeddingDimension });
    }

    /// <summary>
    /// Resets the layer's internal state.
    /// </summary>
    public override void ResetState()
    {
        _originalInputShape = null;
    }

    /// <summary>
    /// Gets diagnostic information about the layer.
    /// </summary>
    public override Dictionary<string, string> GetDiagnostics()
    {
        var diagnostics = base.GetDiagnostics();

        diagnostics["HeadCount"] = _headCount.ToString();
        diagnostics["HeadDimension"] = _headDimension.ToString();
        diagnostics["UseCausalMask"] = _config.UseCausalMask.ToString();
        diagnostics["BlockSizeQ"] = _config.BlockSizeQ.ToString();
        diagnostics["BlockSizeKV"] = _config.BlockSizeKV.ToString();
        diagnostics["RecomputeInBackward"] = _config.RecomputeInBackward.ToString();
        diagnostics["Precision"] = _config.Precision.ToString();
        diagnostics["PositionalEncoding"] = PositionalEncoding.ToString();

        return diagnostics;
    }

    /// <summary>
    /// Gets the query projection weights (for external access/debugging).
    /// </summary>
    public Tensor<T> GetQueryWeights()
    {
        EnsureInitializationSerialized();
        return _queryWeights;
    }

    /// <summary>
    /// Gets the key projection weights.
    /// </summary>
    public Tensor<T> GetKeyWeights()
    {
        EnsureInitializationSerialized();
        return _keyWeights;
    }

    /// <summary>
    /// Gets the value projection weights.
    /// </summary>
    public Tensor<T> GetValueWeights()
    {
        EnsureInitializationSerialized();
        return _valueWeights;
    }

    /// <summary>
    /// Gets the output projection weights.
    /// </summary>
    public Tensor<T> GetOutputWeights()
    {
        EnsureInitializationSerialized();
        return _outputWeights;
    }
}
