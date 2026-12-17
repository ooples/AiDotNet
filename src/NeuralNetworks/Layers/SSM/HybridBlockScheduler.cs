// File-level, deliberately: two Tensors namespaces in the project's global usings also define a
// TensorLayout, so [TensorLayout(...)] only binds when this import shadows them from a nearer scope.
using AiDotNet.Attributes;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;

namespace AiDotNet.NeuralNetworks.Layers.SSM;

/// <summary>
/// Defines the scheduling pattern for hybrid SSM/attention architectures.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Hybrid architectures mix SSM blocks (like Mamba) with attention blocks.
/// The schedule pattern determines which layers are SSM and which are attention. Different patterns
/// have been shown to work well for different use cases.</para>
/// </remarks>
public enum HybridSchedulePattern
{
    /// <summary>
    /// Jamba-style: every Nth layer is attention, rest are SSM.
    /// Used by AI21's Jamba model (132B parameters).
    /// </summary>
    JambaStyle,

    /// <summary>
    /// Zamba-style: shared attention layers interleaved with Mamba blocks.
    /// The attention weights are shared (tied) to reduce parameter count.
    /// Used by Zyphra's Zamba models.
    /// </summary>
    ZambaStyle,

    /// <summary>
    /// Samba-style: alternating Mamba and sliding window attention blocks.
    /// Sliding window attention has a fixed context window instead of full quadratic attention.
    /// Used by Microsoft's Samba model.
    /// </summary>
    SambaStyle,

    /// <summary>
    /// User provides an explicit sequence of layer types.
    /// </summary>
    Custom
}

/// <summary>
/// Implements a composable hybrid block that schedules SSM and attention layers according to
/// configurable patterns used in modern hybrid architectures (Jamba, Zamba, Samba).
/// </summary>
/// <remarks>
/// <para>
/// Pure SSM models (all Mamba) and pure Transformer models (all attention) each have strengths:
/// - SSM: O(n) linear complexity, good at long-range sequential patterns
/// - Attention: O(n^2) quadratic complexity, but excellent at in-context learning and recall
///
/// Hybrid architectures combine both to get the best of each. The <see cref="HybridBlockScheduler{T}"/>
/// lets you define the mixing pattern.
/// </para>
/// <para>
/// Each block in the schedule applies: LayerNorm -> SubLayer -> Residual Connection.
/// This follows the pre-norm Transformer convention used by all modern architectures.
/// </para>
/// <para><b>For Beginners:</b> This is like a playlist that decides which type of layer
/// (SSM or attention) to use at each position in the network.
///
/// Imagine building a team:
/// - Mamba blocks are fast workers who process one thing at a time very efficiently
/// - Attention blocks are thorough workers who compare everything to everything else
///
/// A hybrid schedule picks the best worker for each position:
/// - Jamba: mostly fast workers, with a thorough worker every Nth position
/// - Zamba: fast workers sharing one set of thorough worker notes (shared attention)
/// - Samba: alternating fast workers and thorough workers with limited vision (sliding window)
///
/// The result is faster than pure attention but more capable than pure SSM.
/// </para>
/// <para>
/// <b>References:</b>
/// <list type="bullet">
/// <item><description>Jamba: Lieber et al., "Jamba: A Hybrid Transformer-Mamba Language Model", 2024</description></item>
/// <item><description>Zamba: Glorioso et al., "Zamba: A Compact 7B SSM Hybrid Model", 2024</description></item>
/// <item><description>Samba: Ren et al., "Samba: Simple Hybrid State Space Models for Efficient Unlimited Context Language Modeling", 2024</description></item>
/// </list>
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
// A STACK of residual blocks, so it is shape-preserving for the same reason any pre-norm residual
// stack is: ForwardTraced does `current = Engine.TensorAdd(current, blockOut)` per block, which forces
// every sub-layer to return the shape it was given, and then reshapes back to the shape it came in
// with - `return Engine.Reshape(result, _originalInputShape)`. Nothing here can resize anything.
// Axes are named rather than left to [ElementWiseShape] because they are not anonymous: ForwardTraced
// reads seqLen = Shape[rank-2] and modelDim = Shape[rank-1] and flattens everything before them into
// batch, and the base constructor declares [sequenceLength, modelDimension]. Time and Features are
// real roles here, and a hybrid SSM/attention stack chained onto anything else is worth checking
// against them.
// BatchOptional covers the unbatched [Time, Features] form, which ForwardTraced handles explicitly
// (`if (rank == 2) return Engine.Reshape(result, new[] { seqLen, modelDim })`).
// Same rank and same roles both directions, so OutputAxesFor is generated as Same on every axis.
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    BatchOptional = true, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    BatchOptional = true, Direction = TensorLayoutDirection.Output,
    Note = "Pre-norm -> sub-layer -> residual, repeated; the residual add pins every axis.")]
[AutoParameters]
public partial class HybridBlockScheduler<T> : LayerBase<T>, IShapeContract
{
    private readonly int _modelDimension;
    private readonly int _sequenceLength;
    private readonly HybridSchedulePattern _schedulePattern;
    private readonly ILayer<T>[] _blocks;
    private readonly bool[] _isAttentionBlock;

    // Pre-norm parameters: one set per block
    private readonly Tensor<T>[] _normGammas;
    private readonly Tensor<T>[] _normBetas;

    // Zamba2's shared transformer block (Glorioso et al. 2024, "Zamba2 Suite"; HF Zamba2AttentionDecoderLayer and
    // Zamba2HybridLayer), off unless EnableSharedAttention is called. Shared across invocations, in this order:
    // input RMSNorm gamma [2D], Wq/Wk/Wv [2D, 2D], Wo [2D, D], pre-FFN RMSNorm gamma [D], gate_up [D, 2F], down [F, D].
    // Per invocation j (one per attention-flagged block), at j * PerInvocationTensors: LoRA pairs on q, k, v
    // ([2D, r], [r, 2D]) and on gate_up ([D, r], [r, 2F]), then the hybrid layer's own linear [D, D].
    private readonly List<Tensor<T>> _sharedTensors = new();
    private readonly List<Tensor<T>> _invocationTensors = new();
    private int[] _invocationOfBlock = Array.Empty<int>();
    private int _sharedAttentionHeads;
    private int _sharedAdapterRank;
    private int _sharedFfnDimension;
    private const int PerInvocationTensors = 9;
    private const double SharedNormEpsilon = 1e-5;

    // Cached values for backward pass
    private int[]? _originalInputShape;

    // Gradients for norm parameters
    private Tensor<T>[]? _normGammaGradients;
    private Tensor<T>[]? _normBetaGradients;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <summary>
    /// Gets the model dimension.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> The width of the hidden representation shared by all blocks
    /// in this hybrid schedule. All SSM and attention blocks must use this same dimension.</para>
    /// </remarks>
    public int ModelDimension => _modelDimension;

    /// <summary>
    /// Gets the number of blocks in the schedule.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> The total number of layers (both SSM and attention) in this
    /// hybrid architecture. This determines the depth of the model.</para>
    /// </remarks>
    public int NumBlocks => _blocks.Length;

    /// <summary>
    /// Gets the schedule pattern.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> The pattern that determines which positions in the model use
    /// SSM blocks vs. attention blocks. See <see cref="HybridSchedulePattern"/> for available patterns.</para>
    /// </remarks>
    public HybridSchedulePattern SchedulePattern => _schedulePattern;

    /// <summary>
    /// Gets or sets whether each inference forward continues the sequence the previous inference forward ended.
    /// </summary>
    /// <remarks>
    /// <para>
    /// When true, every block keeps its recurrent state (and its short-convolution inputs, and the shared attention's
    /// keys and values) between inference calls, so feeding a sequence in chunks or one token at a time gives the
    /// outputs of a single forward over the whole sequence. Call <see cref="ResetState"/> to start a new sequence.
    /// Training forwards never read or write the carried state. Setting the property clears any carried state.
    /// Default false: every forward is an independent sequence.
    /// </para>
    /// <para><b>For Beginners:</b> turn this on for token-by-token generation, so each new token sees the memory
    /// of everything before it without re-running the whole prefix.</para>
    /// </remarks>
    public bool CarriesStateAcrossCalls
    {
        get => _carriesStateAcrossCalls;
        set
        {
            _carriesStateAcrossCalls = value;
            _sharedKeyCache.Clear();
            _sharedValueCache.Clear();
            foreach (var block in _blocks)
            {
                if (block is IStreamingStateLayer streaming)
                    streaming.CarriesState = value;
            }
        }
    }

    private bool _carriesStateAcrossCalls;

    // Streaming keys and values of the shared attention, per invocation: [batch, heads, past, headDim].
    [AiDotNet.Attributes.KeepsActivation("Streaming state: the next streaming inference forward attends over these cached keys.")]
    private readonly Dictionary<int, Tensor<T>> _sharedKeyCache = new();
    [AiDotNet.Attributes.KeepsActivation("Streaming state: the next streaming inference forward attends over these cached values.")]
    private readonly Dictionary<int, Tensor<T>> _sharedValueCache = new();

    /// <summary>
    /// Creates a new hybrid block scheduler.
    /// </summary>
    /// <param name="sequenceLength">Maximum sequence length.</param>
    /// <param name="blocks">List of sub-layers (SSM and/or attention) in execution order.</param>
    /// <param name="isAttentionBlock">Boolean array indicating which blocks are attention (true) vs SSM (false).</param>
    /// <param name="schedulePattern">The scheduling pattern used (for metadata/identification).</param>
    /// <param name="modelDimension">Model dimension (d_model). Must match all sub-layer dimensions.</param>
    /// <param name="activationFunction">Optional activation function applied to final output.</param>
    /// <exception cref="ArgumentException">When blocks or isAttentionBlock arrays are empty or mismatched.</exception>
    public HybridBlockScheduler(
        int sequenceLength,
        ILayer<T>[] blocks,
        bool[] isAttentionBlock,
        HybridSchedulePattern schedulePattern,
        int modelDimension,
        IActivationFunction<T>? activationFunction = null)
        : base(
            [sequenceLength, modelDimension],
            [sequenceLength, modelDimension],
            activationFunction ?? new ActivationFunctions.IdentityActivation<T>())
    {
        if (blocks == null || blocks.Length == 0)
            throw new ArgumentException("Must provide at least one block.", nameof(blocks));

        if (isAttentionBlock == null || isAttentionBlock.Length != blocks.Length)
            throw new ArgumentException(
                "isAttentionBlock must have the same length as blocks.", nameof(isAttentionBlock));

        if (modelDimension <= 0)
            throw new ArgumentException(
                $"Model dimension ({modelDimension}) must be positive.", nameof(modelDimension));

        _sequenceLength = sequenceLength;
        _modelDimension = modelDimension;
        _schedulePattern = schedulePattern;
        _blocks = blocks;
        _isAttentionBlock = isAttentionBlock;

        // This scheduler adds every block's residual itself (h + block(RMSNorm(h))), so a block that would add its
        // own as well runs as a bare mixer here; the residual used to be counted twice (#3020).
        foreach (var block in blocks)
        {
            if (block is ISelfResidualLayer selfResidual)
                selfResidual.AppliesOwnResidual = false;
        }

        // Initialize pre-norm parameters (RMSNorm-style: gamma only, beta for flexibility)
        _normGammas = new Tensor<T>[blocks.Length];
        _normBetas = new Tensor<T>[blocks.Length];
        for (int i = 0; i < blocks.Length; i++)
        {
            _normGammas[i] = new Tensor<T>(new[] { modelDimension });
            _normGammas[i].Fill(NumOps.One);
            _normBetas[i] = new Tensor<T>(new[] { modelDimension });
            _normBetas[i].Fill(NumOps.Zero);

            // Tape-based training (NeuralNetworkBase.TrainWithTape) discovers all
            // trainable state by recursively walking GetSubLayers() and
            // GetTrainableParameters(). Register each inner Mamba/attention block as a
            // sub-layer and each pre-norm gain/shift as a trainable parameter so the
            // optimizer actually updates them. Without this the ENTIRE hybrid stack was
            // invisible to the gradient tape — only the embedding and LM head trained,
            // so loss never decreased (Samba/Zamba/Jamba training-convergence failures).
            RegisterSubLayer(blocks[i]);
            RegisterTrainableParameter(_normGammas[i], PersistentTensorRole.NormalizationParams);
            RegisterTrainableParameter(_normBetas[i], PersistentTensorRole.NormalizationParams);
        }
    }

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        _originalInputShape = input._shape;

        int rank = input.Shape.Length;
        int seqLen = rank >= 2 ? input.Shape[rank - 2] : 1;
        int modelDim = input.Shape[rank - 1];

        // Flatten to 3D [batch, seq, modelDim]
        int batchSize = 1;
        for (int d = 0; d < rank - 2; d++)
            batchSize *= input.Shape[d];
        if (rank < 3) batchSize = 1;

        var current = rank == 2
            ? Engine.Reshape(input, new[] { 1, seqLen, modelDim })
            : Engine.Reshape(input, new[] { batchSize, seqLen, modelDim });

        // Zamba2 concatenates the block input with the scheduler's input (the token embeddings) for its shared block.
        var embeddings = current;

        // Process through each block: pre-norm -> block -> residual
        for (int i = 0; i < _blocks.Length; i++)
        {
            // Zamba2 hybrid layer: the shared transformer's output, through this invocation's linear, is added to the
            // block input before its norm, while the residual stays the plain h (HF Zamba2MambaDecoderLayer).
            var blockInput = _invocationOfBlock.Length > 0 && _invocationOfBlock[i] >= 0
                ? Engine.TensorAdd(current, SharedTransformerForward(current, embeddings, _invocationOfBlock[i]))
                : current;

            // Pre-norm: RMSNorm-style normalization
            var normed = ApplyRMSNorm(blockInput, _normGammas[i], _normBetas[i], batchSize, seqLen);

            // Run through sub-layer
            var blockOut = _blocks[i].Forward(normed);

            // Residual connection
            current = Engine.TensorAdd(current, blockOut);
        }

        var result = ApplyActivation(current);

        // Reshape back to original rank
        if (rank == 2)
            return Engine.Reshape(result, new[] { seqLen, modelDim });

        return Engine.Reshape(result, _originalInputShape);
    }

    /// <summary>
    /// Adds Zamba2's shared transformer block, applied before every attention-flagged block with its own LoRA
    /// adapters and output linear per invocation.
    /// </summary>
    /// <remarks>
    /// Zamba2 (Glorioso et al. 2024) shares one attention + MLP block across the hybrid layers. Its input is the
    /// concatenation of the current hidden state and the original token embeddings (width 2D), the attention runs at
    /// that width with head size 2D / heads and score scale (headSize / 2)^-1/2, and its output is projected back to
    /// D. Untied LoRA adapters on q, k, v and the MLP's gate/up projection, and a linear per hybrid layer, let each
    /// invocation differ. The attention flags of a Zamba2 schedule used to change nothing: it had no attention.
    /// </remarks>
    internal void EnableSharedAttention(int numHeads, int adapterRank, int ffnDimension)
    {
        if (_sharedTensors.Count > 0)
            throw new InvalidOperationException("The shared attention block is already enabled.");
        int width = 2 * _modelDimension;
        if (numHeads <= 0 || width % numHeads != 0)
            throw new ArgumentException($"numHeads ({numHeads}) must divide twice the model dimension ({width}).", nameof(numHeads));
        if (adapterRank <= 0) throw new ArgumentOutOfRangeException(nameof(adapterRank));
        if (ffnDimension <= 0) throw new ArgumentOutOfRangeException(nameof(ffnDimension));

        _sharedAttentionHeads = numHeads;
        _sharedAdapterRank = adapterRank;
        _sharedFfnDimension = ffnDimension;
        int d = _modelDimension;

        Tensor<T> Norm(int n) { var t = new Tensor<T>(new[] { n }); t.Fill(NumOps.One); return t; }
        Tensor<T> Weight(int rows, int cols) { var t = new Tensor<T>(new[] { rows, cols }); InitializeLayerWeights(t, rows, cols); return t; }

        _sharedTensors.Add(Norm(width));
        _sharedTensors.Add(Weight(width, width));
        _sharedTensors.Add(Weight(width, width));
        _sharedTensors.Add(Weight(width, width));
        _sharedTensors.Add(Weight(width, d));
        _sharedTensors.Add(Norm(d));
        _sharedTensors.Add(Weight(d, 2 * ffnDimension));
        _sharedTensors.Add(Weight(ffnDimension, d));

        _invocationOfBlock = new int[_blocks.Length];
        int invocations = 0;
        for (int i = 0; i < _blocks.Length; i++)
        {
            _invocationOfBlock[i] = _isAttentionBlock[i] ? invocations++ : -1;
            if (!_isAttentionBlock[i]) continue;
            for (int m = 0; m < 3; m++)
            {
                _invocationTensors.Add(Weight(width, adapterRank));
                _invocationTensors.Add(Weight(adapterRank, width));
            }
            _invocationTensors.Add(Weight(d, adapterRank));
            _invocationTensors.Add(Weight(adapterRank, 2 * ffnDimension));
            _invocationTensors.Add(Weight(d, d));
        }

        for (int i = 0; i < _sharedTensors.Count; i++)
            RegisterTrainableParameter(_sharedTensors[i], i == 0 || i == 5
                ? PersistentTensorRole.NormalizationParams
                : PersistentTensorRole.Weights);
        foreach (var tensor in _invocationTensors)
            RegisterTrainableParameter(tensor, PersistentTensorRole.Weights);
    }

    /// <summary>
    /// The shared transformer block of invocation <paramref name="invocation"/>, followed by that invocation's linear
    /// (HF Zamba2AttentionDecoderLayer then Zamba2HybridLayer.linear). Inputs and output are [batch, seq, D].
    /// </summary>
    internal Tensor<T> SharedTransformerForward(Tensor<T> hidden, Tensor<T> embeddings, int invocation)
    {
        int batch = hidden.Shape[0], seq = hidden.Shape[1], d = _modelDimension, width = 2 * d;
        int heads = _sharedAttentionHeads, headDim = width / heads, ffn = _sharedFfnDimension;
        int rows = batch * seq;
        int baseIndex = invocation * PerInvocationTensors;
        Tensor<T> Inv(int m) => _invocationTensors[baseIndex + m];

        var x = Engine.Reshape(Engine.TensorConcatenate(new[] { hidden, embeddings }, 2), new[] { rows, width });
        x = RmsNormGammaOnly(x, _sharedTensors[0], width);

        Tensor<T> Project(Tensor<T> weight, Tensor<T> loraA, Tensor<T> loraB)
            => Engine.TensorAdd(Engine.TensorMatMul(x, weight), Engine.TensorMatMul(Engine.TensorMatMul(x, loraA), loraB));
        Tensor<T> Heads(Tensor<T> t) => Engine.Reshape(Engine.TensorPermute(
            Engine.Reshape(t, new[] { batch, seq, heads, headDim }), new[] { 0, 2, 1, 3 }), new[] { batch, heads, seq, headDim });

        var q = Heads(Project(_sharedTensors[1], Inv(0), Inv(1)));
        var k = Heads(Project(_sharedTensors[2], Inv(2), Inv(3)));
        var v = Heads(Project(_sharedTensors[3], Inv(4), Inv(5)));

        // A streaming forward attends over the cached keys and values of the earlier calls as well.
        bool streaming = _carriesStateAcrossCalls && !IsTrainingMode;
        int past = 0;
        if (streaming && _sharedKeyCache.TryGetValue(invocation, out var pastKeys)
            && _sharedValueCache.TryGetValue(invocation, out var pastValues) && pastKeys.Shape[0] == batch)
        {
            past = pastKeys.Shape[2];
            k = Engine.TensorConcatenate(new[] { pastKeys, k }, 2);
            v = Engine.TensorConcatenate(new[] { pastValues, v }, 2);
        }
        if (streaming)
        {
            _sharedKeyCache[invocation] = k;
            _sharedValueCache[invocation] = v;
        }

        int keys = past + seq;
        var causal = new bool[seq * keys];
        for (int qi = 0; qi < seq; qi++)
            for (int ki = 0; ki <= past + qi; ki++)
                causal[qi * keys + ki] = true;
        var context = Engine.ScaledDotProductAttention(
            q, k, v, new Tensor<bool>(causal, new[] { 1, 1, seq, keys }), Math.Sqrt(2.0 / headDim), out _);
        var merged = Engine.Reshape(Engine.TensorPermute(context, new[] { 0, 2, 1, 3 }), new[] { rows, width });
        var attention = Engine.TensorMatMul(merged, _sharedTensors[4]);

        var f = RmsNormGammaOnly(attention, _sharedTensors[5], d);
        var gateUp = Engine.TensorAdd(
            Engine.TensorMatMul(f, _sharedTensors[6]),
            Engine.TensorMatMul(Engine.TensorMatMul(f, Inv(6)), Inv(7)));
        var mlp = Engine.TensorMultiply(
            Engine.GELU(Engine.TensorNarrow(gateUp, 1, 0, ffn)),
            Engine.TensorNarrow(gateUp, 1, ffn, ffn));
        var output = Engine.TensorMatMul(Engine.TensorMatMul(mlp, _sharedTensors[7]), Inv(8));
        return Engine.Reshape(output, new[] { batch, seq, d });
    }

    // Zamba2RMSNorm: x * rsqrt(mean(x^2) + eps) * gamma over the last axis of a [rows, width] tensor.
    private Tensor<T> RmsNormGammaOnly(Tensor<T> x, Tensor<T> gamma, int width)
    {
        var meanSq = Engine.TensorDivideScalar(
            Engine.ReduceSum(Engine.TensorSquare(x), new[] { 1 }, keepDims: true), NumOps.FromDouble(width));
        var invRms = Engine.TensorReciprocal(Engine.TensorSqrt(Engine.TensorAddScalar(meanSq, NumOps.FromDouble(SharedNormEpsilon))));
        return Engine.TensorMultiply(Engine.TensorMultiply(x, invRms), gamma);
    }

    private Tensor<T> ApplyRMSNorm(Tensor<T> input, Tensor<T> gamma, Tensor<T> beta,
        int batchSize, int seqLen)
    {
        // Tape-aware pre-norm over the last (feature) axis, composed entirely from
        // Engine ops so the gradient tape records the graph: gamma/beta receive
        // gradients and the norm's Jacobian flows into the residual input. The
        // previous per-timestep scalar-write implementation severed the tape (the
        // rented output tensor was disconnected from `input`), so this normalization
        // was invisible to autodiff. gamma/beta are 1-D [modelDim] and broadcast
        // against the trailing feature axis of `input` ([batch, seq, modelDim]).
        int rank = input.Shape.Length;
        T eps = NumOps.FromDouble(1e-6);

        var squared = Engine.TensorSquare(input);
        var sumSq = Engine.ReduceSum(squared, new[] { rank - 1 }, keepDims: true);
        var meanSq = Engine.TensorDivideScalar(sumSq, NumOps.FromDouble(_modelDimension));
        var rms = Engine.TensorSqrt(Engine.TensorAddScalar(meanSq, eps));
        var invRms = Engine.TensorReciprocal(rms);

        var normalised = Engine.TensorMultiply(input, invRms);
        var scaled = Engine.TensorMultiply(normalised, gamma);
        return Engine.TensorAdd(scaled, beta);
    }

    /// <inheritdoc />
    public override void UpdateParameters(T learningRate)
    {
        if (_normGammaGradients == null || _normBetaGradients == null)
            throw new InvalidOperationException("Backward pass must be called before updating parameters.");

        T negLR = NumOps.Negate(learningRate);

        for (int i = 0; i < _blocks.Length; i++)
        {
            _blocks[i].UpdateParameters(learningRate);

            var gammaUpdate = Engine.TensorMultiplyScalar(_normGammaGradients[i], negLR);
            Engine.TensorAddInPlace(_normGammas[i], gammaUpdate);
            Engine.InvalidatePersistentTensor(_normGammas[i]);

            var betaUpdate = Engine.TensorMultiplyScalar(_normBetaGradients[i], negLR);
            Engine.TensorAddInPlace(_normBetas[i], betaUpdate);
            Engine.InvalidatePersistentTensor(_normBetas[i]);
        }
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        _sharedKeyCache.Clear();
        _sharedValueCache.Clear();
        _originalInputShape = null;
        _normGammaGradients = null;
        _normBetaGradients = null;

        foreach (var block in _blocks)
            block.ResetState();
    }

    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        // Persist the constructor's full parameter set so deser can reconstruct
        // without fabricating SequenceLength / ModelDimension defaults.
        metadata["SequenceLength"] = _sequenceLength.ToString();
        metadata["ModelDimension"] = _modelDimension.ToString();
        metadata["NumBlocks"] = _blocks.Length.ToString();
        metadata["SchedulePattern"] = _schedulePattern.ToString();
        if (_sharedTensors.Count > 0)
        {
            metadata["SharedAttentionHeads"] = _sharedAttentionHeads.ToString();
            metadata["SharedAttentionAdapterRank"] = _sharedAdapterRank.ToString();
            metadata["SharedAttentionFfnDimension"] = _sharedFfnDimension.ToString();
        }

        int attentionCount = 0;
        int ssmCount = 0;
        for (int i = 0; i < _isAttentionBlock.Length; i++)
        {
            if (_isAttentionBlock[i]) attentionCount++;
            else ssmCount++;
        }
        metadata["AttentionBlocks"] = attentionCount.ToString();
        metadata["SSMBlocks"] = ssmCount.ToString();

        // Persist the per-position attention/SSM pattern so deserialization
        // can construct each inner block with the correct type instead of
        // assuming all-SSM (issue #1239 placeholder follow-up). Format is
        // a comma-free 0/1 string ("01000010" → length-8 with attention at
        // positions 1 and 6).
        var patternChars = new char[_isAttentionBlock.Length];
        for (int i = 0; i < _isAttentionBlock.Length; i++)
            patternChars[i] = _isAttentionBlock[i] ? '1' : '0';
        metadata["AttentionPattern"] = new string(patternChars);

        // Persist enough info for the deserializer to construct real inner-block
        // instances (each with the matching ParameterCount). We sample from the
        // first SSM block and the first attention block we find — the LayerHelper
        // factories (CreateJambaLayers/CreateSambaLayers/CreateZamba2Layers)
        // construct uniform per-type dimensions, so a single sample suffices.
        // The BLOCK TYPE matters: Jamba/Samba use MambaBlock (SSM) +
        // GatedLinearAttentionLayer (attention), whereas Zamba2 uses Mamba2Block
        // for BOTH its SSM and its attention-flagged positions. Without persisting
        // the type, deserialization rebuilt every block as MambaBlock/GLA and the
        // cloned scheduler's ParameterCount diverged from the original (Zamba2
        // Clone_AfterTraining: 5052928 vs 5618976).
        void PersistMamba2Dims(Mamba2Block<T> m2)
        {
            metadata["Mamba2StateDimension"] = m2.StateDimension.ToString();
            metadata["Mamba2NumHeads"] = m2.NumHeads.ToString();
            metadata["Mamba2ExpandFactor"] =
                (m2.InnerDimension / Math.Max(1, m2.ModelDimension)).ToString();
            metadata["Mamba2ConvKernelSize"] = m2.ConvKernelSize.ToString();
            metadata["Mamba2ChunkSize"] = m2.ChunkSize.ToString();
        }
        for (int i = 0; i < _blocks.Length; i++)
        {
            if (_isAttentionBlock[i]) continue;
            if (_blocks[i] is Mamba2Block<T> m2)
            {
                metadata["SsmBlockType"] = "Mamba2";
                PersistMamba2Dims(m2);
                break;
            }
            if (_blocks[i] is MambaBlock<T> mamba)
            {
                metadata["SsmBlockType"] = "Mamba1";
                metadata["MambaStateDimension"] = mamba.StateDimension.ToString();
                metadata["MambaExpandFactor"] =
                    (mamba.InnerDimension / Math.Max(1, mamba.ModelDimension)).ToString();
                metadata["MambaConvKernelSize"] = mamba.ConvKernelSize.ToString();
                metadata["MambaDtRank"] = mamba.DtRank.ToString();
                break;
            }
        }
        for (int i = 0; i < _blocks.Length; i++)
        {
            if (!_isAttentionBlock[i]) continue;
            if (_blocks[i] is Mamba2Block<T> m2)
            {
                metadata["AttnBlockType"] = "Mamba2";
                PersistMamba2Dims(m2);
                break;
            }
            if (_blocks[i] is GatedLinearAttentionLayer<T> gla)
            {
                metadata["AttnBlockType"] = "GLA";
                metadata["AttentionNumHeads"] = gla.NumHeads.ToString();
                break;
            }
        }

        return metadata;
    }

    /// <summary>
    /// Creates a Jamba-style hybrid schedule where every Nth layer is attention and the rest are SSM.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The Jamba architecture (AI21, 2024) interleaves SSM layers with full attention layers at a
    /// fixed ratio. For example, with attentionFrequency=4 and 12 total layers, layers 3, 7, and 11
    /// would be attention blocks and the remaining 9 would be Mamba blocks.
    /// </para>
    /// <para><b>For Beginners:</b> Jamba mostly uses fast Mamba layers but adds a few attention layers
    /// at regular intervals to boost recall and in-context learning. Think of it as a team that's
    /// mostly sprinters (Mamba) with a few analysts (attention) placed every Nth position.</para>
    /// </remarks>
    /// <param name="sequenceLength">Maximum sequence length.</param>
    /// <param name="modelDimension">Model embedding dimension.</param>
    /// <param name="numLayers">Total number of layers in the schedule.</param>
    /// <param name="attentionFrequency">
    /// Place an attention block every N layers. Default: 4.
    /// <para><b>For Beginners:</b> A value of 4 means 1 out of every 4 layers is attention.
    /// Lower values = more attention layers (more capable but slower).</para>
    /// </param>
    /// <param name="stateDimension">SSM state dimension for Mamba blocks. Default: 16.</param>
    /// <param name="numAttentionHeads">Number of attention heads. Default: 8.</param>
    /// <returns>A configured HybridBlockScheduler with Jamba-style scheduling.</returns>
    public static HybridBlockScheduler<T> CreateJambaSchedule(
        int sequenceLength,
        int modelDimension,
        int numLayers,
        int attentionFrequency = 4,
        int stateDimension = 16,
        int numAttentionHeads = 8)
    {
        if (numLayers <= 0)
            throw new ArgumentException($"Number of layers ({numLayers}) must be positive.", nameof(numLayers));
        if (attentionFrequency <= 0)
            throw new ArgumentException($"Attention frequency ({attentionFrequency}) must be positive.", nameof(attentionFrequency));

        var blocks = new ILayer<T>[numLayers];
        var isAttention = new bool[numLayers];

        for (int i = 0; i < numLayers; i++)
        {
            if ((i + 1) % attentionFrequency == 0)
            {
                // Attention layer at every Nth position
                blocks[i] = new GatedLinearAttentionLayer<T>(sequenceLength, modelDimension, numAttentionHeads);
                isAttention[i] = true;
            }
            else
            {
                // SSM (Mamba) block for the rest
                blocks[i] = new MambaBlock<T>(sequenceLength, modelDimension, stateDimension);
                isAttention[i] = false;
            }
        }

        return new HybridBlockScheduler<T>(sequenceLength, blocks, isAttention,
            HybridSchedulePattern.JambaStyle, modelDimension);
    }

    /// <summary>
    /// Creates a Zamba-style hybrid schedule with attention layers interleaved with SSM blocks.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The Zamba architecture (Zyphra, 2024) interleaves attention layers between groups of Mamba blocks.
    /// Attention layers appear at regular intervals determined by the frequency parameter, with all
    /// remaining positions filled by Mamba SSM blocks.
    /// </para>
    /// <para><b>For Beginners:</b> This creates a schedule that alternates between Mamba blocks
    /// and attention layers. Mamba handles most of the sequence processing efficiently, while
    /// attention layers appear periodically to capture global dependencies.</para>
    /// </remarks>
    /// <param name="sequenceLength">Maximum sequence length.</param>
    /// <param name="modelDimension">Model embedding dimension.</param>
    /// <param name="numLayers">Total number of layers in the schedule.</param>
    /// <param name="attentionFrequency">
    /// Place an attention block every N layers. Default: 3.
    /// <para><b>For Beginners:</b> How often attention layers appear. A value of 3
    /// means attention layers are placed at positions 2, 5, 8, etc.</para>
    /// </param>
    /// <param name="stateDimension">SSM state dimension for Mamba blocks. Default: 16.</param>
    /// <param name="numAttentionHeads">Number of attention heads for attention layers. Default: 8.</param>
    /// <returns>A configured HybridBlockScheduler with Zamba-style interleaved attention.</returns>
    public static HybridBlockScheduler<T> CreateZambaSchedule(
        int sequenceLength,
        int modelDimension,
        int numLayers,
        int attentionFrequency = 3,
        int stateDimension = 16,
        int numAttentionHeads = 8)
    {
        if (numLayers <= 0)
            throw new ArgumentException($"Number of layers ({numLayers}) must be positive.", nameof(numLayers));
        if (attentionFrequency <= 0)
            throw new ArgumentException($"Attention frequency ({attentionFrequency}) must be positive.", nameof(attentionFrequency));

        var blocks = new ILayer<T>[numLayers];
        var isAttention = new bool[numLayers];

        // Zamba uses independent attention instances at each attention position.
        // Each instance gets its own cached activations for correct backward pass.
        // True weight-tying (shared parameter tensors) would require explicit parameter
        // synchronization during updates, which can be added as an optimization later.
        for (int i = 0; i < numLayers; i++)
        {
            if ((i + 1) % attentionFrequency == 0)
            {
                // Independent attention layer per position (avoids cache corruption during backward)
                blocks[i] = new GatedLinearAttentionLayer<T>(sequenceLength, modelDimension, numAttentionHeads);
                isAttention[i] = true;
            }
            else
            {
                // Independent Mamba blocks
                blocks[i] = new MambaBlock<T>(sequenceLength, modelDimension, stateDimension);
                isAttention[i] = false;
            }
        }

        return new HybridBlockScheduler<T>(sequenceLength, blocks, isAttention,
            HybridSchedulePattern.ZambaStyle, modelDimension);
    }

    /// <summary>
    /// Creates a Samba-style hybrid schedule alternating Mamba blocks and sliding window attention.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The Samba architecture (Microsoft, 2024) alternates between Mamba blocks and sliding window
    /// attention. Unlike full attention (which looks at all tokens), sliding window attention only
    /// attends to a fixed window of nearby tokens, making it O(n * w) where w is the window size.
    /// This combines the global context of SSM with the local precision of windowed attention.
    /// </para>
    /// <para><b>For Beginners:</b> Samba alternates between two types of layers:
    /// - Mamba: reads the whole sequence efficiently (captures long-range patterns)
    /// - Sliding window attention: focuses on nearby tokens precisely (captures local patterns)
    ///
    /// It's like alternating between reading a summary of a book (Mamba) and re-reading specific
    /// paragraphs carefully (windowed attention). You get both global understanding and local detail.</para>
    /// </remarks>
    /// <param name="sequenceLength">Maximum sequence length.</param>
    /// <param name="modelDimension">Model embedding dimension.</param>
    /// <param name="numLayers">Total number of layers (should be even for clean alternation).</param>
    /// <param name="stateDimension">SSM state dimension for Mamba blocks. Default: 16.</param>
    /// <param name="numAttentionHeads">Number of attention heads. Default: 8.</param>
    /// <returns>A configured HybridBlockScheduler with Samba-style alternation.</returns>
    public static HybridBlockScheduler<T> CreateSambaSchedule(
        int sequenceLength,
        int modelDimension,
        int numLayers,
        int stateDimension = 16,
        int numAttentionHeads = 8)
    {
        if (numLayers <= 0)
            throw new ArgumentException($"Number of layers ({numLayers}) must be positive.", nameof(numLayers));

        var blocks = new ILayer<T>[numLayers];
        var isAttention = new bool[numLayers];

        for (int i = 0; i < numLayers; i++)
        {
            if (i % 2 == 0)
            {
                // Even positions: Mamba block
                blocks[i] = new MambaBlock<T>(sequenceLength, modelDimension, stateDimension);
                isAttention[i] = false;
            }
            else
            {
                // Odd positions: sliding window attention (using GatedLinearAttention which has linear complexity)
                blocks[i] = new GatedLinearAttentionLayer<T>(sequenceLength, modelDimension, numAttentionHeads);
                isAttention[i] = true;
            }
        }

        return new HybridBlockScheduler<T>(sequenceLength, blocks, isAttention,
            HybridSchedulePattern.SambaStyle, modelDimension);
    }
}
