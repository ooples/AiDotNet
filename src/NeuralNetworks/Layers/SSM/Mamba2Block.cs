using System.Buffers;
using System.Runtime.CompilerServices;
using AiDotNet.Attributes;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Memory;
using SimdVec = System.Numerics.Vector<float>;

namespace AiDotNet.NeuralNetworks.Layers.SSM;

/// <summary>
/// Implements the Mamba-2 block using the State Space Duality (SSD) framework from Dao and Gu, 2024.
/// </summary>
/// <remarks>
/// <para>
/// Mamba-2 reveals a deep connection between state space models and structured attention:
/// the selective scan can be expressed as multiplication by a semi-separable matrix, which is
/// equivalent to a form of structured masked attention. This duality enables 2-8x faster
/// computation than Mamba-1 through hardware-efficient block-wise parallel algorithms.
/// </para>
/// <para>
/// Key differences from Mamba-1:
/// - Multi-head SSM: state is partitioned into heads (like multi-head attention)
/// - Block-size chunking: sequence is processed in chunks for parallel within-chunk computation
/// - Simplified parameterization: A is scalar per head (not per-dimension), B and C are shared across heads
/// - SSD computation: combines efficient chunked quadratic attention within blocks with linear recurrence across blocks
/// </para>
/// <para>
/// The architecture per timestep:
/// <code>
///   1. Input projection -> x, z branches (same as Mamba-1)
///   2. Conv1D -> SiLU on x branch
///   3. Project to B, C (shared across heads) and per-head scalar A, delta
///   4. SSD computation: chunked semi-separable matrix multiplication
///   5. Output gating with SiLU(z) and output projection
/// </code>
/// </para>
/// <para><b>For Beginners:</b> Mamba-2 is the faster sequel to Mamba.
///
/// Think of it this way:
/// - Mamba-1 processes each token one at a time (like reading a book word by word)
/// - Mamba-2 processes chunks of tokens at once (like reading a paragraph at a time)
///
/// Within each chunk, it uses a matrix multiplication (like attention) that is very fast on GPUs.
/// Between chunks, it uses the efficient state-passing from Mamba-1.
/// The result: same quality as Mamba-1, but 2-8x faster in practice.
///
/// The "multi-head" aspect is similar to multi-head attention in Transformers:
/// each head can focus on different patterns independently.
/// </para>
/// <para>
/// <b>Reference:</b> Dao and Gu, "Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality", 2024.
/// https://arxiv.org/abs/2405.21060
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[LayerCategory(LayerCategory.StateSpaceModel)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerTask(LayerTask.TemporalProcessing)]
[LayerProperty(IsTrainable = true, IsStateful = true, Cost = ComputeCost.High, TestInputShape = "4, 16", TestConstructorArgs = "4, 16, 4, 2")]
// Shape-preserving. Relations discovered by probing; roles read from the forward - this folder's
// convention is seqLen = Shape[rank-2], modelDim = Shape[rank-1], so rank 2 is [Time, Features].
[TensorLayout(TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class Mamba2Block<T> : LayerBase<T>, IShapeContract, IStreamingStateLayer
{
    // Streaming inference (IStreamingStateLayer): the SSD state and the last convKernelSize - 1 conv inputs the
    // previous inference forward ended with.
    private bool _carriesState;

    [AiDotNet.Attributes.Scratch]
    [AiDotNet.Attributes.KeepsActivation("Streaming state: the next streaming inference forward resumes the recurrence from it.")]
    private Tensor<T>? _carriedSsdState;     // [batch, innerDim, stateDim]

    [AiDotNet.Attributes.Scratch]
    [AiDotNet.Attributes.KeepsActivation("Streaming state: the next streaming inference forward prepends it to its causal convolution input.")]
    private Tensor<T>? _carriedConvTail;     // [batch, convKernelSize - 1, innerDim]

    bool IStreamingStateLayer.CarriesState
    {
        get => _carriesState;
        set
        {
            _carriesState = value;
            _carriedSsdState = null;
            _carriedConvTail = null;
        }
    }

    // Configuration
    private readonly int _modelDimension;
    private readonly int _stateDimension;
    private readonly int _innerDimension;
    private readonly int _numHeads;
    private readonly int _headDimension;
    private readonly int _convKernelSize;
    private readonly int _chunkSize;

    // Input projection: [modelDim, innerDim * 2]
    [TrainableParameter(Role = PersistentTensorRole.Weights)]

    private Tensor<T> _inputProjectionWeights;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]

    private Tensor<T> _inputProjectionBias;

    // Conv1D weights: [innerDim, convKernelSize]
    [TrainableParameter(Role = PersistentTensorRole.Weights)]

    private Tensor<T> _convWeights;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]

    private Tensor<T> _convBias;

    // B projection: [innerDim, stateDim] (shared across heads)
    [TrainableParameter(Role = PersistentTensorRole.Weights)]

    private Tensor<T> _bProjectionWeights;

    // C projection: [innerDim, stateDim] (shared across heads)
    [TrainableParameter(Role = PersistentTensorRole.Weights)]

    private Tensor<T> _cProjectionWeights;

    // Per-head scalar A (stored as log for stability): [numHeads]
    private Tensor<T> _aLog;

    // Delta projection: [innerDim, numHeads]
    [TrainableParameter(Role = PersistentTensorRole.Weights)]

    private Tensor<T> _dtProjectionWeights;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]

    private Tensor<T> _dtProjectionBias;

    // D: [numHeads] skip connection per head
    private Tensor<T> _dParam;

    // Output projection: [innerDim, modelDim]
    [TrainableParameter(Role = PersistentTensorRole.Weights)]

    private Tensor<T> _outputProjectionWeights;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]

    private Tensor<T> _outputProjectionBias;

    // Layer norm on output (GroupNorm in original, simplified to per-head norm)
    private Tensor<T> _normGamma;
    private Tensor<T> _normBeta;

    // Cached values for backward pass
    private int[]? _originalInputShape;

    // Gradients
    [Scratch]
    private Tensor<T>? _inputProjectionWeightsGradient;
    [Scratch]
    private Tensor<T>? _inputProjectionBiasGradient;
    [Scratch]
    private Tensor<T>? _convWeightsGradient;
    [Scratch]
    private Tensor<T>? _convBiasGradient;
    [Scratch]
    private Tensor<T>? _bProjectionWeightsGradient;
    [Scratch]
    private Tensor<T>? _cProjectionWeightsGradient;
    [Scratch]
    private Tensor<T>? _aLogGradient;
    [Scratch]
    private Tensor<T>? _dtProjectionWeightsGradient;
    [Scratch]
    private Tensor<T>? _dtProjectionBiasGradient;
    [Scratch]
    private Tensor<T>? _dParamGradient;
    [Scratch]
    private Tensor<T>? _outputProjectionWeightsGradient;
    [Scratch]
    private Tensor<T>? _outputProjectionBiasGradient;
    [Scratch]
    private Tensor<T>? _normGammaGradient;
    [Scratch]
    private Tensor<T>? _normBetaGradient;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <summary>
    /// Gets the model dimension (d_model) of this Mamba-2 block.
    /// </summary>
    public int ModelDimension => _modelDimension;

    /// <summary>
    /// Gets the SSM state dimension (N).
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> In Mamba-2, the state dimension is typically larger than Mamba-1
    /// (e.g., 64-128 vs 16) because the SSD algorithm is more efficient with larger states.
    /// </para>
    /// </remarks>
    public int StateDimension => _stateDimension;

    /// <summary>
    /// Gets the inner dimension (d_inner = modelDim * expandFactor).
    /// </summary>
    public int InnerDimension => _innerDimension;

    /// <summary>
    /// Gets the number of SSM heads.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Like multi-head attention, multiple heads allow the model to
    /// capture different types of patterns simultaneously. Each head independently tracks its own
    /// state. The inner dimension is evenly divided among heads.
    /// </para>
    /// </remarks>
    public int NumHeads => _numHeads;

    /// <summary>
    /// Gets the dimension per head.
    /// </summary>
    public int HeadDimension => _headDimension;

    /// <summary>
    /// Gets the convolution kernel size.
    /// </summary>
    public int ConvKernelSize => _convKernelSize;

    /// <summary>
    /// Gets the chunk size used for block-wise parallel computation.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> The sequence is divided into chunks of this size.
    /// Within each chunk, computation is done in parallel (like attention).
    /// Between chunks, state is passed sequentially (like an RNN).
    /// Larger chunk sizes give more parallelism but use more memory.
    /// </para>
    /// </remarks>
    public int ChunkSize => _chunkSize;

    /// <summary>Construction state: the 'sequenceLength' the layer was built with.</summary>
    private readonly int _sequenceLength;

    /// <summary>Construction state: the 'expandFactor' the layer was built with.</summary>
    private readonly int _expandFactor;

    /// <summary>
    /// Creates a new Mamba-2 block with State Space Duality (SSD) computation.
    /// </summary>
    /// <param name="sequenceLength">Maximum sequence length.</param>
    /// <param name="modelDimension">
    /// Model dimension (d_model). Default: 256.
    /// </param>
    /// <param name="stateDimension">
    /// SSM state dimension (N). Default: 64.
    /// <para><b>For Beginners:</b> Mamba-2 can use larger state dimensions than Mamba-1 because
    /// its SSD algorithm is more efficient. Default 64 vs Mamba-1's 16.</para>
    /// </param>
    /// <param name="numHeads">
    /// Number of SSM heads. Default: 8.
    /// <para><b>For Beginners:</b> Similar to multi-head attention. Must evenly divide innerDim.</para>
    /// </param>
    /// <param name="expandFactor">
    /// Expansion factor for inner dimension. Default: 2.
    /// </param>
    /// <param name="convKernelSize">
    /// Convolution kernel size. Default: 4.
    /// </param>
    /// <param name="chunkSize">
    /// Block size for SSD chunked computation. Default: 64.
    /// <para><b>For Beginners:</b> Controls the balance between parallel and sequential computation.
    /// 64 is the default from the paper. Larger values use more memory but may be faster on GPUs.</para>
    /// </param>
    /// <param name="activationFunction">Optional activation function applied to the final output.</param>
    /// <exception cref="ArgumentException">Thrown when parameters are invalid.</exception>
    public Mamba2Block(
        int sequenceLength,
        int modelDimension = 256,
        int stateDimension = 64,
        int numHeads = 8,
        int expandFactor = 2,
        int convKernelSize = 4,
        int chunkSize = 64,
        IActivationFunction<T>? activationFunction = null,
        IInitializationStrategy<T>? initializationStrategy = null)
        : base(
            [sequenceLength, modelDimension],
            [sequenceLength, modelDimension],
            activationFunction ?? new IdentityActivation<T>())
    {
        _expandFactor = expandFactor;
        _sequenceLength = sequenceLength;
        InitializationStrategy = initializationStrategy ?? InitializationStrategies<T>.Eager;

        if (modelDimension <= 0)
            throw new ArgumentException($"Model dimension ({modelDimension}) must be positive.", nameof(modelDimension));
        if (stateDimension <= 0)
            throw new ArgumentException($"State dimension ({stateDimension}) must be positive.", nameof(stateDimension));
        if (numHeads <= 0)
            throw new ArgumentException($"Number of heads ({numHeads}) must be positive.", nameof(numHeads));
        if (expandFactor <= 0)
            throw new ArgumentException($"Expand factor ({expandFactor}) must be positive.", nameof(expandFactor));
        if (convKernelSize <= 0)
            throw new ArgumentException($"Conv kernel size ({convKernelSize}) must be positive.", nameof(convKernelSize));
        if (chunkSize <= 0)
            throw new ArgumentException($"Chunk size ({chunkSize}) must be positive.", nameof(chunkSize));

        int innerDim = modelDimension * expandFactor;
        if (innerDim % numHeads != 0)
            throw new ArgumentException($"Inner dimension ({innerDim}) must be divisible by numHeads ({numHeads}).", nameof(numHeads));

        _modelDimension = modelDimension;
        _stateDimension = stateDimension;
        _innerDimension = innerDim;
        _numHeads = numHeads;
        _headDimension = innerDim / numHeads;
        _convKernelSize = convKernelSize;
        _chunkSize = chunkSize;

        // Input projection: [modelDim, innerDim * 2]
        _inputProjectionWeights = new Tensor<T>([modelDimension, _innerDimension * 2]);
        _inputProjectionBias = new Tensor<T>([_innerDimension * 2]);

        // Conv1D: [innerDim, convKernelSize]
        _convWeights = new Tensor<T>([_innerDimension, convKernelSize]);
        _convBias = new Tensor<T>([_innerDimension]);

        // B and C projections (shared across heads): [innerDim, stateDim]
        _bProjectionWeights = new Tensor<T>([_innerDimension, stateDimension]);
        _cProjectionWeights = new Tensor<T>([_innerDimension, stateDimension]);

        // Per-head scalar A (as log): [numHeads]
        _aLog = new Tensor<T>([numHeads]);

        // Delta projection: [innerDim, numHeads]
        _dtProjectionWeights = new Tensor<T>([_innerDimension, numHeads]);
        _dtProjectionBias = new Tensor<T>([numHeads]);

        // D per head: [numHeads]
        _dParam = new Tensor<T>([numHeads]);

        // Output projection: [innerDim, modelDim]
        _outputProjectionWeights = new Tensor<T>([_innerDimension, modelDimension]);
        _outputProjectionBias = new Tensor<T>([modelDimension]);

        // Group norm parameters (per innerDim): simplified as per-channel scale/shift
        _normGamma = new Tensor<T>([_innerDimension]);
        _normBeta = new Tensor<T>([_innerDimension]);

        InitializeParameters();
    }

    private void InitializeParameters()
    {
        InitializeTensor(_inputProjectionWeights);
        _inputProjectionBias.Fill(NumOps.Zero);

        InitializeTensor(_convWeights);
        _convBias.Fill(NumOps.Zero);

        InitializeTensor(_bProjectionWeights);
        InitializeTensor(_cProjectionWeights);

        // A_log: initialized to log(1) = 0 for each head (gives A = -1)
        // Using small negative values so A = -exp(A_log) is a mild decay
        // A_log[h] = log(1 + h)
        Engine.TensorCopy(Engine.TensorLog(Engine.TensorArange<T>(1, _numHeads + 1, 1)), _aLog);

        InitializeTensor(_dtProjectionWeights);
        // dt_init (Dao & Gu 2024, mamba_ssm/modules/mamba2.py): draw dt log-uniformly from [0.001, 0.1]
        // and store its inverse softplus, since ForwardTraced applies Softplus to this bias. Storing 0.01
        // directly gave softplus(0.01) = 0.698 (70x too large), making exp(dt * A) as small as 0.0037 and
        // erasing state memory within 1-2 tokens.
        var dtRandom = Random;
        double logDeltaMin = Math.Log(0.001);
        double logDeltaMax = Math.Log(0.1);
        var dtBiasValues = new double[_dtProjectionBias.Length];
        for (int h = 0; h < dtBiasValues.Length; h++)
        {
            double dt = Math.Exp(logDeltaMin + (dtRandom.NextDouble() * (logDeltaMax - logDeltaMin)));
            dtBiasValues[h] = dt < 1e-3 ? Math.Log(dt) + (dt / 2.0) : Math.Log(Math.Exp(dt) - 1.0);
        }
        Engine.TensorCopy(new Tensor<double>(dtBiasValues, [_dtProjectionBias.Length]).Cast<T>(), _dtProjectionBias);

        _dParam.Fill(NumOps.One);

        InitializeTensor(_outputProjectionWeights);
        _outputProjectionBias.Fill(NumOps.Zero);

        _normGamma.Fill(NumOps.One);
        _normBeta.Fill(NumOps.Zero);

        // Register ALL trainable parameters at construction so the tape training path collects them before
        // the first UpdateParameters call â€” otherwise the projection weights (registered only inside
        // UpdateParameters previously) are never tape-tracked and every Train step silently no-ops on them.
        RegisterTrainableParameters();
    }

    // Registers every trainable tensor (matching GetParameters' set) with the autodiff/optimizer machinery.
    // Called at init and re-called after UpdateParameters swaps in new tensor instances.
    private void RegisterTrainableParameters()
    {
        RegisterTrainableParameter(_inputProjectionWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_inputProjectionBias, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_convWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_convBias, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_bProjectionWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_cProjectionWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_aLog, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_dtProjectionWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_dtProjectionBias, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_dParam, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_outputProjectionWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_outputProjectionBias, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_normGamma, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_normBeta, PersistentTensorRole.Biases);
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

        var input3D = rank == 2
            ? Engine.Reshape(input, new[] { 1, seqLen, modelDim })
            : Engine.Reshape(input, new[] { batchSize, seqLen, modelDim });

        // Step 1: Input projection -> x and z branches
        var input2D = Engine.Reshape(input3D, new[] { batchSize * seqLen, modelDim });
        var projected = Engine.TensorMatMul(input2D, _inputProjectionWeights);
        var bias2D = Engine.Reshape(_inputProjectionBias, new[] { 1, _innerDimension * 2 });
        var projectedWithBias = Engine.TensorAdd(projected, bias2D);
        var projected3D = Engine.Reshape(projectedWithBias, new[] { batchSize, seqLen, _innerDimension * 2 });

        var xBranch = SliceTensor(projected3D, 2, 0, _innerDimension);
        var zBranch = SliceTensor(projected3D, 2, _innerDimension, _innerDimension);
        // Step 2: Conv1D on x branch
        // A streaming forward prepends the previous call's last convKernelSize - 1 conv inputs (zeros at first).
        bool streaming = _carriesState && !IsTrainingMode;
        // Both carried tensors are checked: with convKernelSize 1 there is no convolution tail, and the SSD state alone
        // must still reset when the batch size changes.
        if (streaming && ((_carriedConvTail is not null && _carriedConvTail.Shape[0] != batchSize)
                          || (_carriedSsdState is not null && _carriedSsdState.Shape[0] != batchSize)))
        {
            _carriedConvTail = null;
            _carriedSsdState = null;
        }
        Tensor<T> convOutput;
        if (streaming && _convKernelSize > 1)
        {
            int tail = _convKernelSize - 1;
            var previous = _carriedConvTail ?? new Tensor<T>(new[] { batchSize, tail, _innerDimension });
            var extended = Engine.TensorConcatenate(new[] { previous, xBranch }, 1);
            convOutput = Engine.TensorNarrow(DepthwiseConv1DForward(extended, batchSize, seqLen + tail), 1, tail, seqLen);
            _carriedConvTail = Engine.TensorNarrow(extended, 1, seqLen, tail).Clone();
        }
        else
        {
            convOutput = DepthwiseConv1DForward(xBranch, batchSize, seqLen);
        }

        // Step 3: SiLU activation
        var siluOutput = Engine.Swish(convOutput);

        // Step 4: Project to B, C, delta
        var siluFlat = Engine.Reshape(siluOutput, new[] { batchSize * seqLen, _innerDimension });
        var bParam = Engine.TensorMatMul(siluFlat, _bProjectionWeights)
            .Reshape(batchSize, seqLen, _stateDimension);
        var cParam = Engine.TensorMatMul(siluFlat, _cProjectionWeights)
            .Reshape(batchSize, seqLen, _stateDimension);
        var dtParam = Engine.TensorMatMul(siluFlat, _dtProjectionWeights);
        var dtBias2D = Engine.Reshape(_dtProjectionBias, new[] { 1, _numHeads });
        dtParam = Engine.TensorAdd(dtParam, dtBias2D);
        var dt3D = Engine.Reshape(dtParam, new[] { batchSize, seqLen, _numHeads });
        var delta = Engine.Softplus(dt3D);

        // Step 5: SSD computation (multi-head selective scan)
        Tensor<T> ssdOutput;
        if (streaming)
        {
            // Continue from the carried state; the chunked SSD path always starts from zero.
            ssdOutput = SSDForwardSequential(siluOutput, delta, bParam, cParam, batchSize, seqLen,
                _carriedSsdState, out var finalState);
            _carriedSsdState = finalState;
        }
        else
        {
            ssdOutput = SSDForward(siluOutput, delta, bParam, cParam, batchSize, seqLen);
        }

        // Step 6: RMS Norm (simplified group norm)
        var normedOutput = ApplyRMSNorm(ssdOutput, batchSize, seqLen);

        // Step 7: Output gating: y = normed * SiLU(z)
        var zGate = Engine.Swish(zBranch);
        var gatedOutput = Engine.TensorMultiply(normedOutput, zGate);

        // Step 8: Output projection
        var gatedFlat = Engine.Reshape(gatedOutput, new[] { batchSize * seqLen, _innerDimension });
        var outputFlat = Engine.TensorMatMul(gatedFlat, _outputProjectionWeights);
        var outBias2D = Engine.Reshape(_outputProjectionBias, new[] { 1, _modelDimension });
        var outputWithBias = Engine.TensorAdd(outputFlat, outBias2D);
        var output3D = Engine.Reshape(outputWithBias, new[] { batchSize, seqLen, _modelDimension });

        var result = ApplyActivation(output3D);

        if (rank == 2)
            return Engine.Reshape(result, new[] { seqLen, _modelDimension });

        var outputShape = new int[rank];
        for (int i = 0; i < rank - 2; i++)
            outputShape[i] = input.Shape[i];
        outputShape[rank - 2] = seqLen;
        outputShape[rank - 1] = _modelDimension;
        return Engine.Reshape(result, outputShape);
    }

    /// <summary>
    /// SSD (State Space Duality) forward computation using multi-head selective scan.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The key insight of SSD is that within a chunk, the SSM computation is equivalent to a
    /// structured matrix multiplication (semi-separable matrix). Between chunks, state is passed
    /// using the efficient recurrent form.
    /// </para>
    /// <para>
    /// For each head h with scalar A_h, the computation is:
    ///   h_t = exp(delta_t * A_h) * h_{t-1} + delta_t * B_t * x_t
    ///   y_t = C_t * h_t + D_h * x_t
    /// where A_h is a scalar per head (simplified from Mamba-1's per-dimension A).
    /// </para>
    /// </remarks>
    private Tensor<T> SSDForward(
        Tensor<T> x, Tensor<T> delta, Tensor<T> b, Tensor<T> c,
        int batchSize, int seqLen)
    {
        if (!IsTrainingMode
            && Engine.GetType() == typeof(AiDotNet.Tensors.Engines.CpuEngine)
            && !AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive
            && AiDotNet.Tensors.Engines.Autodiff.GradientTape<T>.Current is null
            && typeof(T) == typeof(float))
        {
            return SSDForwardFloatFast(x, delta, b, c, batchSize, seqLen);
        }

        // Dispatch to the configured chunked SSD path when a chunk size is set and the sequence is long
        // enough to have more than one timestep. The chunked path computes each chunk's contribution with
        // the semiseparable (block-parallel) matrix form and carries the recurrent state between chunks,
        // so _chunkSize now has a real effect on the computation. It is numerically equivalent to the
        // sequential scan below (validated to machine precision), which is retained as the reference used
        // by the equivalence test and as the fallback for the degenerate single-timestep case.
        if (_chunkSize >= 1 && seqLen > 1)
            return SSDForwardChunked(x, delta, b, c, batchSize, seqLen, _chunkSize);

        return SSDForwardSequential(x, delta, b, c, batchSize, seqLen, null, out _);
    }

    private Tensor<T> SSDForwardFloatFast(
        Tensor<T> x, Tensor<T> delta, Tensor<T> b, Tensor<T> c,
        int batchSize, int seqLen)
    {
        int innerDim = _innerDimension;
        int sd = _stateDimension;
        int numHeads = _numHeads;
        int headDim = _headDimension;

        var output = new Tensor<T>(new[] { batchSize, seqLen, innerDim });
        ReadOnlySpan<float> xSpan = Unsafe.As<Tensor<T>, Tensor<float>>(ref x).Contiguous().Data.Span;
        ReadOnlySpan<float> dtSpan = Unsafe.As<Tensor<T>, Tensor<float>>(ref delta).Contiguous().Data.Span;
        ReadOnlySpan<float> bSpan = Unsafe.As<Tensor<T>, Tensor<float>>(ref b).Contiguous().Data.Span;
        ReadOnlySpan<float> cSpan = Unsafe.As<Tensor<T>, Tensor<float>>(ref c).Contiguous().Data.Span;
        ReadOnlySpan<float> aLogSpan = Unsafe.As<Tensor<T>, Tensor<float>>(ref _aLog).Data.Span;
        ReadOnlySpan<float> dSpan = Unsafe.As<Tensor<T>, Tensor<float>>(ref _dParam).Data.Span;
        Span<float> ySpan = Unsafe.As<Tensor<T>, Tensor<float>>(ref output).Data.Span;

        float[] negA = ArrayPool<float>.Shared.Rent(numHeads);
        float[] hBuf = ArrayPool<float>.Shared.Rent(innerDim * sd);
        try
        {
            for (int h = 0; h < numHeads; h++)
                negA[h] = -(float)Math.Exp(aLogSpan[h]);

#if NETCOREAPP3_0_OR_GREATER || NETSTANDARD2_1_OR_GREATER
            int vecLen = SimdVec.Count;
#endif
            int xBatchStride = seqLen * innerDim;
            int dtBatchStride = seqLen * numHeads;
            int bcBatchStride = seqLen * sd;

            for (int bi = 0; bi < batchSize; bi++)
            {
                Array.Clear(hBuf, 0, innerDim * sd);
                int xB = bi * xBatchStride;
                int dtB = bi * dtBatchStride;
                int bcB = bi * bcBatchStride;

                for (int t = 0; t < seqLen; t++)
                {
                    int xT = xB + t * innerDim;
                    int dtT = dtB + t * numHeads;
                    int bcT = bcB + t * sd;
                    ReadOnlySpan<float> bSlice = bSpan.Slice(bcT, sd);
                    ReadOnlySpan<float> cSlice = cSpan.Slice(bcT, sd);

                    for (int hi = 0; hi < numHeads; hi++)
                    {
                        float dtVal = dtSpan[dtT + hi];
                        float aBar = (float)Math.Exp(dtVal * negA[hi]);
                        float dHead = dSpan[hi];
#if NETCOREAPP3_0_OR_GREATER || NETSTANDARD2_1_OR_GREATER
                        var vABar = new SimdVec(aBar);
#endif
                        int chStart = hi * headDim;
                        int chEnd = chStart + headDim;

                        for (int ch = chStart; ch < chEnd; ch++)
                        {
                            float xVal = xSpan[xT + ch];
                            float dtx = dtVal * xVal;
                            int hRow = ch * sd;
                            Span<float> hSlice = hBuf.AsSpan(hRow, sd);

                            float acc = 0f;
                            int n = 0;
#if NETCOREAPP3_0_OR_GREATER || NETSTANDARD2_1_OR_GREATER
                            var vDtx = new SimdVec(dtx);
                            var vAcc = SimdVec.Zero;
                            for (; n <= sd - vecLen; n += vecLen)
                            {
                                var vh = new SimdVec(hSlice.Slice(n, vecLen));
                                var vb = new SimdVec(bSlice.Slice(n, vecLen));
                                var vc = new SimdVec(cSlice.Slice(n, vecLen));
                                var vNewH = vABar * vh + vDtx * vb;
                                vNewH.CopyTo(hSlice.Slice(n, vecLen));
                                vAcc += vc * vNewH;
                            }
                            for (int lane = 0; lane < vecLen; lane++)
                                acc += vAcc[lane];
#endif
                            for (; n < sd; n++)
                            {
                                float newH = aBar * hSlice[n] + dtx * bSlice[n];
                                hSlice[n] = newH;
                                acc += cSlice[n] * newH;
                            }

                            ySpan[xT + ch] = acc + dHead * xVal;
                        }
                    }
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(negA);
            ArrayPool<float>.Shared.Return(hBuf);
        }

        return output;
    }

    private Tensor<T> SSDForwardSequential(
        Tensor<T> x, Tensor<T> delta, Tensor<T> b, Tensor<T> c,
        int batchSize, int seqLen, Tensor<T>? initialState, out Tensor<T> finalState)
    {
        // Tape-aware selective scan. The previous body was a scalar .Data.Span nested loop that wrote a
        // rented output buffer â€” it SEVERED the autodiff tape, so under tape training every Mamba2 block
        // was FROZEN (verified: block activations were byte-identical before/after training; only the
        // output projection learned, and over many iterations it memorized the constant target and
        // collapsed input-sensitivity â€” DifferentInputs_AfterTraining L2 ~= 0). Express the recurrence
        //   aBar_t = exp(dt_t * (-exp(A))),  h_t = aBar_t (.) h_{t-1} + (dt_t (.) x_t) (x) B_t,
        //   y_t    = sum_n (C_t (.) h_t) + D (.) x_t
        // through tape-aware Engine ops so gradients flow to every selective projection.
        int innerDim = _innerDimension;
        int sd = _stateDimension;

        // Constant [numHeads, headDim] ones to REPEAT a per-head value across its head's channels
        // (per-head -> per-inner-dim). A plain constant â€” not a differentiated leaf â€” so a scalar fill
        // here severs no gradient path.
        var onesHD = new Tensor<T>(new[] { _numHeads, _headDimension });
        var onesHDSpan = onesHD.Data.Span;
        for (int i = 0; i < onesHDSpan.Length; i++) onesHDSpan[i] = NumOps.One;

        // negAExp[1, innerDim] = repeat(-exp(A_log), headDim); dExp[1, innerDim] = repeat(D, headDim).
        var negAExpRow = Engine.Reshape(
            Engine.TensorMultiply(
                Engine.Reshape(Engine.TensorNegate(Engine.TensorExp(_aLog)), new[] { _numHeads, 1 }), onesHD),
            new[] { 1, innerDim });
        var dExpRow = Engine.Reshape(
            Engine.TensorMultiply(Engine.Reshape(_dParam, new[] { _numHeads, 1 }), onesHD),
            new[] { 1, innerDim });

        // h_0 = 0 : [batch, innerDim, stateDim] (initial recurrent state, a constant).
        var h = initialState ?? new Tensor<T>(new[] { batchSize, innerDim, sd });

        var ySteps = new List<Tensor<T>>(seqLen);
        for (int t = 0; t < seqLen; t++)
        {
            var xT = Engine.Reshape(Engine.TensorSliceAxis(x, axis: 1, index: t), new[] { batchSize, innerDim });
            var deltaHeads = Engine.Reshape(Engine.TensorSliceAxis(delta, axis: 1, index: t), new[] { batchSize, _numHeads });
            var bT = Engine.Reshape(Engine.TensorSliceAxis(b, axis: 1, index: t), new[] { batchSize, sd });
            var cT = Engine.Reshape(Engine.TensorSliceAxis(c, axis: 1, index: t), new[] { batchSize, sd });

            // dt_t expanded per-head -> per-inner-dim: [B, numHeads, 1] * ones[numHeads, headDim] -> [B, innerDim].
            var deltaExp = Engine.Reshape(
                Engine.TensorMultiply(Engine.Reshape(deltaHeads, new[] { batchSize, _numHeads, 1 }), onesHD),
                new[] { batchSize, innerDim });

            // aBar_t = exp(dt_t * (-exp(A))) : [B, innerDim].
            var aBar = Engine.TensorExp(Engine.TensorMultiply(deltaExp, negAExpRow));

            // h_t = aBar_t (.) h_{t-1} + (dt_t (.) x_t) (x) B_t : [B, innerDim, stateDim].
            var term1 = Engine.TensorMultiply(Engine.Reshape(aBar, new[] { batchSize, innerDim, 1 }), h);
            var dtx = Engine.TensorMultiply(deltaExp, xT);
            var term2 = Engine.TensorMultiply(
                Engine.Reshape(dtx, new[] { batchSize, innerDim, 1 }),
                Engine.Reshape(bT, new[] { batchSize, 1, sd }));
            h = Engine.TensorAdd(term1, term2);

            // y_t = sum_n (C_t (.) h_t) + D (.) x_t : [B, innerDim].
            var cH = Engine.TensorMultiply(Engine.Reshape(cT, new[] { batchSize, 1, sd }), h);
            var ySsm = Engine.ReduceSum(cH, new[] { 2 }, keepDims: false);
            var yT = Engine.TensorAdd(ySsm, Engine.TensorMultiply(xT, dExpRow));
            ySteps.Add(Engine.Reshape(yT, new[] { batchSize, 1, innerDim }));
        }

        // Assemble [batch, seqLen, innerDim] from the per-timestep outputs.
        finalState = h;
        return Engine.TensorConcatenate(ySteps.ToArray(), 1);
    }

    /// <summary>
    /// Chunked semiseparable SSD. Partitions the sequence into chunks of <paramref name="chunkSize"/> and,
    /// for each chunk, computes the intra-chunk contribution with the block-parallel semiseparable matrix
    /// form (a lower-triangular decay-weighted CÂ·Báµ€ "attention" times the input) while carrying the
    /// recurrent state h between chunks via the efficient recurrent form. This is what makes the configured
    /// chunk size actually affect the computation. It is numerically identical to
    /// <see cref="SSDForwardSequential"/> (validated to machine precision by the SSD-equivalence test), and
    /// every op is tape-aware, so gradients still reach every selective projection, <c>_aLog</c> and
    /// <c>_dParam</c>. Decays are handled in log space (segment sums of dtÂ·(âˆ’exp(A)) â‰¤ 0) so the
    /// intra-chunk decay matrix exp(cumA_t âˆ’ cumA_j) stays bounded and never overflows.
    /// </summary>
    private Tensor<T> SSDForwardChunked(
        Tensor<T> x, Tensor<T> delta, Tensor<T> b, Tensor<T> c,
        int batchSize, int seqLen, int chunkSize)
    {
        int innerDim = _innerDimension;
        int sd = _stateDimension;
        int numHeads = _numHeads;
        int headDim = _headDimension;

        // ones[H, headDim] repeats a per-head value across its head's channels (used for the D-term row).
        var onesHD = new Tensor<T>(new[] { numHeads, headDim });
        { var s = onesHD.Data.Span; for (int i = 0; i < s.Length; i++) s[i] = NumOps.One; }

        // Eb[b, h, c] = 1 when channel c belongs to head h (c / headDim == h), else 0. Multiplying a
        // [B, L, H] per-head tensor by this via a batched matmul expands it to [B, L, innerDim] â€” the
        // rank-3-safe equivalent of repeat-interleave across head channels.
        var eb = new Tensor<T>(new[] { batchSize, numHeads, innerDim });
        {
            var s = eb.Data.Span; int idx = 0;
            for (int bi = 0; bi < batchSize; bi++)
                for (int h = 0; h < numHeads; h++)
                    for (int ch = 0; ch < innerDim; ch++)
                        s[idx++] = (ch / headDim == h) ? NumOps.One : NumOps.Zero;
        }

        // negAHeads[H] = -exp(A_log); dExpRow[1, innerDim] = repeat(D, headDim) for the y += D (.) x term.
        var negAHeads = Engine.TensorNegate(Engine.TensorExp(_aLog));                    // [H]
        var negAHeadsRow = Engine.Reshape(negAHeads, new[] { 1, 1, numHeads });
        var dExpRow = Engine.Reshape(
            Engine.TensorMultiply(Engine.Reshape(_dParam, new[] { numHeads, 1 }), onesHD),
            new[] { 1, 1, innerDim });

        // Carried recurrent state h_in : [B, innerDim, sd], starts at zero.
        var hIn = new Tensor<T>(new[] { batchSize, innerDim, sd });

        var yChunks = new List<Tensor<T>>();
        for (int s0 = 0; s0 < seqLen; s0 += chunkSize)
        {
            int ln = Math.Min(chunkSize, seqLen - s0);

            var xc = Engine.TensorNarrow(x, dim: 1, start: s0, length: ln);              // [B, ln, innerDim]
            var dc = Engine.TensorNarrow(delta, dim: 1, start: s0, length: ln);          // [B, ln, H]
            var bc = Engine.TensorNarrow(b, dim: 1, start: s0, length: ln);              // [B, ln, sd]
            var cc = Engine.TensorNarrow(c, dim: 1, start: s0, length: ln);              // [B, ln, sd]

            // logA[b, t, h] = dt * (-exp(A))  (<= 0).
            var logA = Engine.TensorMultiply(dc, negAHeadsRow);                 // [B, ln, H]

            // cumA[b, t, h] = inclusive prefix sum over time = TrilOnes[ln, ln] @ logA.
            var trilOnes = BuildBatchedLowerTriOnes(batchSize, ln);                      // [B, ln, ln]
            var cumA = Engine.BatchMatMul(trilOnes, logA);                               // [B, ln, H]

            // Per-head lower-triangular decay L[bh, t, j] = exp(cumA_t - cumA_j) for t >= j, else 0.
            var cumAbh = Engine.Reshape(Engine.TensorPermute(cumA, new[] { 0, 2, 1 }),
                new[] { batchSize * numHeads, ln });                                     // [B*H, ln]
            var decayDiff = Engine.TensorSubtract(
                Engine.Reshape(cumAbh, new[] { batchSize * numHeads, ln, 1 }),
                Engine.Reshape(cumAbh, new[] { batchSize * numHeads, 1, ln }));          // [B*H, ln, ln]
            var trilMask = BuildBatchedLowerTriOnes(batchSize * numHeads, ln);          // [B*H, ln, ln] (0/1)
            // Mask in LOG space BEFORE the exp, as the reference Mamba-2 segsum does
            // (masked_fill(~causal, -inf) then exp). cumA decreases monotonically, so on the causal
            // half decayDiff = cumA_t - cumA_j <= 0 and exp is bounded by 1 â€” but the discarded upper
            // half holds the same magnitudes with the opposite sign (up to ~+350 at seqLen 512 /
            // chunk 64). exp overflows at ~88 in float32 (~709 in float64), so exponentiating first
            // produced +Infinity there, and Infinity * 0 from the mask is NaN, which then propagated
            // through the matmul below and made the whole forward non-finite at <float>.
            // Zeroing decayDiff first leaves the causal half untouched and turns the upper half into
            // exp(0) = 1, which the same mask then zeroes â€” identical result, no overflow.
            var decayDiffMasked = Engine.TensorMultiply(decayDiff, trilMask);            // [B*H, ln, ln]
            var lDecay = Engine.TensorMultiply(Engine.TensorExp(decayDiffMasked), trilMask); // [B*H, ln, ln]

            // G[b, t, j] = C_t . B_j (dot over sd), shared across heads; tile it to [B*H, ln, ln].
            var g = Engine.BatchMatMul(cc, Engine.TensorPermute(bc, new[] { 0, 2, 1 }));  // [B, ln, ln]
            var onesHrow = new Tensor<T>(new[] { 1, numHeads, 1 });
            { var s = onesHrow.Data.Span; for (int i = 0; i < s.Length; i++) s[i] = NumOps.One; }
            var gTiled = Engine.Reshape(
                Engine.TensorMultiply(Engine.Reshape(g, new[] { batchSize, 1, ln * ln }), onesHrow),
                new[] { batchSize * numHeads, ln, ln });                                 // [B*H, ln, ln]
            var mMat = Engine.TensorMultiply(lDecay, gTiled);                            // [B*H, ln, ln]

            // dtx[b, t, c] = (dt expanded per channel) * x.
            var dexp = Engine.BatchMatMul(dc, eb);                                       // [B, ln, innerDim]
            var dtx = Engine.TensorMultiply(dexp, xc);                                   // [B, ln, innerDim]
            var dtxHead = Engine.Reshape(
                Engine.TensorPermute(Engine.Reshape(dtx, new[] { batchSize, ln, numHeads, headDim }),
                    new[] { 0, 2, 1, 3 }),
                new[] { batchSize * numHeads, ln, headDim });                            // [B*H, ln, headDim]

            // y_intra = M @ dtxHead : [B*H, ln, headDim] -> [B, ln, innerDim].
            var yIntraHead = Engine.BatchMatMul(mMat, dtxHead);                          // [B*H, ln, headDim]
            var yIntra = Engine.Reshape(
                Engine.TensorPermute(Engine.Reshape(yIntraHead, new[] { batchSize, numHeads, ln, headDim }),
                    new[] { 0, 2, 1, 3 }),
                new[] { batchSize, ln, innerDim });                                      // [B, ln, innerDim]

            // Carried-state contribution: y_carry[b,t,c] = exp(cumA[b,t,h(c)]) * (C_t . h_in[c,:]).
            var cumACh = Engine.BatchMatMul(cumA, eb);                                   // [B, ln, innerDim]
            var pCh = Engine.TensorExp(cumACh);
            var cDotH = Engine.BatchMatMul(cc, Engine.TensorPermute(hIn, new[] { 0, 2, 1 })); // [B, ln, innerDim]
            var yCarry = Engine.TensorMultiply(pCh, cDotH);

            // y_chunk = y_intra + y_carry + D (.) x.
            var yChunk = Engine.TensorAdd(
                Engine.TensorAdd(yIntra, yCarry),
                Engine.TensorMultiply(xc, dExpRow));
            yChunks.Add(yChunk);

            // Carry state to the next chunk:
            //   h_end[c,n] = exp(cumA_last[c]) * h_in[c,n] + sum_j exp(cumA_last[c]-cumA_j[c]) * dtx[j,c] * b_j[n]
            var cumALast = Engine.Reshape(Engine.TensorSliceAxis(cumA, axis: 1, index: ln - 1),
                new[] { batchSize, 1, numHeads });                                       // [B, 1, H]
            var cumALastCh = Engine.BatchMatMul(cumALast, eb);                           // [B, 1, innerDim]
            var decayFull = Engine.TensorExp(Engine.Reshape(cumALastCh, new[] { batchSize, innerDim, 1 }));
            var w = Engine.TensorExp(Engine.TensorSubtract(cumALastCh, cumACh)); // [B, ln, innerDim]
            var wdtx = Engine.TensorMultiply(w, dtx);                                     // [B, ln, innerDim]
            var contrib = Engine.BatchMatMul(Engine.TensorPermute(wdtx, new[] { 0, 2, 1 }), bc); // [B, innerDim, sd]
            hIn = Engine.TensorAdd(Engine.TensorMultiply(decayFull, hIn), contrib);
        }

        return Engine.TensorConcatenate(yChunks.ToArray(), 1);                            // [B, seqLen, innerDim]
    }

    /// <summary>
    /// Builds a constant [batch, n, n] lower-triangular ones matrix (1 where column â‰¤ row, else 0),
    /// identical across the batch axis. Used both as the prefix-sum operator and as the causal decay mask.
    /// A plain constant (not a differentiated leaf), so filling it with a scalar loop severs no gradient.
    /// </summary>
    private Tensor<T> BuildBatchedLowerTriOnes(int batch, int n)
    {
        var t = new Tensor<T>(new[] { batch, n, n });
        var span = t.Data.Span;
        int idx = 0;
        for (int bi = 0; bi < batch; bi++)
            for (int i = 0; i < n; i++)
                for (int j = 0; j < n; j++)
                    span[idx++] = (j <= i) ? NumOps.One : NumOps.Zero;
        return t;
    }

    // Test-only hooks: expose both SSD paths so the equivalence test can verify the chunked semiseparable
    // form matches the sequential reference on random inputs. They call the private forwards directly.
    internal Tensor<T> DebugSSDSequential(Tensor<T> x, Tensor<T> delta, Tensor<T> b, Tensor<T> c, int batch, int seq)
        => SSDForwardSequential(x, delta, b, c, batch, seq, null, out _);

    internal Tensor<T> DebugSSDChunked(Tensor<T> x, Tensor<T> delta, Tensor<T> b, Tensor<T> c, int batch, int seq, int chunk)
        => SSDForwardChunked(x, delta, b, c, batch, seq, chunk);

    /// <summary>
    /// Applies RMS normalization to the SSD output.
    /// </summary>
    // Tape-aware RMS norm over the channel (inner) axis:
    //   rms[b, t]      = sqrt(mean_d(input^2) + eps)
    //   output[b,t,d]  = gamma[d] * input[b,t,d] / rms[b,t] + beta[d]
    // Built from differentiable Engine ops so the gradient flows to gamma/beta AND to
    // the SSD scan output upstream. The previous scalar indexer body severed the tape:
    // gamma/beta received no gradient and the whole pre-norm path was frozen.
    private Tensor<T> ApplyRMSNorm(Tensor<T> input, int batchSize, int seqLen)
    {
        if (!IsTrainingMode
            && Engine.GetType() == typeof(AiDotNet.Tensors.Engines.CpuEngine)
            && !AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive
            && AiDotNet.Tensors.Engines.Autodiff.GradientTape<T>.Current is null
            && typeof(T) == typeof(float))
        {
            int dim = _innerDimension;
            int rows = batchSize * seqLen;
            var output = new Tensor<T>(input._shape);
            ReadOnlySpan<float> inSpan = Unsafe.As<Tensor<T>, Tensor<float>>(ref input).Contiguous().Data.Span;
            Span<float> outSpan = Unsafe.As<Tensor<T>, Tensor<float>>(ref output).Data.Span;
            ReadOnlySpan<float> gammaSpan = Unsafe.As<Tensor<T>, Tensor<float>>(ref _normGamma).Data.Span;
            ReadOnlySpan<float> betaSpan = Unsafe.As<Tensor<T>, Tensor<float>>(ref _normBeta).Data.Span;

#if NETCOREAPP3_0_OR_GREATER || NETSTANDARD2_1_OR_GREATER
            int vecLen = SimdVec.Count;
#endif
            float invDim = 1f / dim;
            const float eps = 1e-6f;

            for (int r = 0; r < rows; r++)
            {
                int rowBase = r * dim;
                float sumSq = 0f;
                int d = 0;
#if NETCOREAPP3_0_OR_GREATER || NETSTANDARD2_1_OR_GREATER
                var vSumSq = SimdVec.Zero;
                for (; d <= dim - vecLen; d += vecLen)
                {
                    var vx = new SimdVec(inSpan.Slice(rowBase + d, vecLen));
                    vSumSq += vx * vx;
                }
                for (int lane = 0; lane < vecLen; lane++)
                    sumSq += vSumSq[lane];
#endif
                for (; d < dim; d++)
                {
                    float v = inSpan[rowBase + d];
                    sumSq += v * v;
                }

                float invRms = 1f / (float)Math.Sqrt(sumSq * invDim + eps);
                d = 0;
#if NETCOREAPP3_0_OR_GREATER || NETSTANDARD2_1_OR_GREATER
                var vInvRms = new SimdVec(invRms);
                for (; d <= dim - vecLen; d += vecLen)
                {
                    var vx = new SimdVec(inSpan.Slice(rowBase + d, vecLen));
                    var vg = new SimdVec(gammaSpan.Slice(d, vecLen));
                    var vb = new SimdVec(betaSpan.Slice(d, vecLen));
                    (vx * vInvRms * vg + vb).CopyTo(outSpan.Slice(rowBase + d, vecLen));
                }
#endif
                for (; d < dim; d++)
                {
                    outSpan[rowBase + d] = inSpan[rowBase + d] * invRms * gammaSpan[d] + betaSpan[d];
                }
            }

            return output;
        }

        var sq = Engine.TensorMultiply(input, input);                          // [b, s, d]
        var meanSq = Engine.ReduceMean(sq, new[] { 2 }, keepDims: true);       // [b, s, 1]
        var rms = Engine.TensorSqrt(Engine.TensorAddScalar(meanSq, NumOps.FromDouble(1e-6)));
        var normalized = Engine.TensorDivide(input, rms);             // [b, s, d]

        var gammaR = Engine.Reshape(_normGamma, new[] { 1, 1, _innerDimension });
        var betaR = Engine.Reshape(_normBeta, new[] { 1, 1, _innerDimension });
        var scaled = Engine.TensorMultiply(normalized, gammaR);
        return Engine.TensorAdd(scaled, betaR);
    }

    #region Engine-Accelerated Conv1D

    /// <summary>
    /// Depthwise causal Conv1D forward using explicit per-element computation.
    /// </summary>
    // Tape-aware causal depthwise 1-D convolution over the time axis:
    //   output[b, t, d] = bias[d] + Î£_k weights[d, k] * input[b, t - k, d]   (t - k >= 0)
    // Built entirely from differentiable Engine ops so the gradient flows back to the
    // conv weights/bias AND to the input (the input projection). The previous body was
    // a scalar indexer loop that produced a fresh detached tensor and severed the tape.
    private Tensor<T> DepthwiseConv1DForward(Tensor<T> input, int batchSize, int seqLen)
    {
        if (!IsTrainingMode
            && Engine.GetType() == typeof(AiDotNet.Tensors.Engines.CpuEngine)
            && !AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive
            && AiDotNet.Tensors.Engines.Autodiff.GradientTape<T>.Current is null
            && typeof(T) == typeof(float))
        {
            int dim = _innerDimension;
            int kSize = _convKernelSize;
            var output = new Tensor<T>(new[] { batchSize, seqLen, dim });
            ReadOnlySpan<float> inSpan = Unsafe.As<Tensor<T>, Tensor<float>>(ref input).Contiguous().Data.Span;
            ReadOnlySpan<float> wSpan = Unsafe.As<Tensor<T>, Tensor<float>>(ref _convWeights).Data.Span;
            ReadOnlySpan<float> bSpan = Unsafe.As<Tensor<T>, Tensor<float>>(ref _convBias).Data.Span;
            Span<float> outSpan = Unsafe.As<Tensor<T>, Tensor<float>>(ref output).Data.Span;

            // Transpose weights [dim, kSize] -> [kSize, dim] in rented buffer for contiguous SIMD over dim.
            float[] wT = ArrayPool<float>.Shared.Rent(kSize * dim);
            try
            {
                for (int d = 0; d < dim; d++)
                    for (int k = 0; k < kSize; k++)
                        wT[k * dim + d] = wSpan[d * kSize + k];

#if NETCOREAPP3_0_OR_GREATER || NETSTANDARD2_1_OR_GREATER
                int vecLen = SimdVec.Count;
#endif
                int batchStride = seqLen * dim;

                for (int bi = 0; bi < batchSize; bi++)
                {
                    int bBase = bi * batchStride;
                    for (int t = 0; t < seqLen; t++)
                    {
                        int outOff = bBase + t * dim;
                        bSpan.Slice(0, dim).CopyTo(outSpan.Slice(outOff, dim));

                        int maxK = Math.Min(kSize, t + 1);
                        for (int k = 0; k < maxK; k++)
                        {
                            int inOff = bBase + (t - k) * dim;
                            int wOff = k * dim;
                            int d = 0;
#if NETCOREAPP3_0_OR_GREATER || NETSTANDARD2_1_OR_GREATER
                            for (; d <= dim - vecLen; d += vecLen)
                            {
                                var vo = new SimdVec(outSpan.Slice(outOff + d, vecLen));
                                var vi = new SimdVec(inSpan.Slice(inOff + d, vecLen));
                                var vw = new SimdVec(wT.AsSpan(wOff + d, vecLen));
                                (vo + vi * vw).CopyTo(outSpan.Slice(outOff + d, vecLen));
                            }
#endif
                            for (; d < dim; d++)
                            {
                                outSpan[outOff + d] += inSpan[inOff + d] * wT[wOff + d];
                            }
                        }
                    }
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(wT);
            }

            return output;
        }

        var inputNcl = Engine.TensorPermute(input, new[] { 0, 2, 1 }).Contiguous();
        var reversedWeights = Engine.TensorFlip(_convWeights, new[] { 1 });
        var kernel = Engine.Reshape(reversedWeights, new[] { _innerDimension, 1, _convKernelSize });
        var padded = Engine.DepthwiseConv1D(
            inputNcl, kernel, stride: 1, padding: _convKernelSize - 1);
        var causalNcl = Engine.TensorNarrow(padded, dim: 2, start: 0, length: seqLen);
        var causal = Engine.TensorPermute(causalNcl, new[] { 0, 2, 1 }).Contiguous();
        var bias = Engine.Reshape(_convBias, new[] { 1, 1, _innerDimension });
        return Engine.TensorAdd(causal, bias);
    }

    #endregion

    #region Helpers

    private Tensor<T> ComputeSiLUDerivative(Tensor<T> input)
    {
        var sig = Engine.Sigmoid(input);
        var negSig = Engine.TensorNegate(sig);
        var oneMinusSig = Engine.TensorAddScalar(negSig, NumOps.One);
        var xSigOneMinusSig = Engine.TensorMultiply(input,
            Engine.TensorMultiply(sig, oneMinusSig));
        return Engine.TensorAdd(sig, xSigOneMinusSig);
    }

    // Tape-aware slice. Engine.TensorNarrow records a differentiable op so the gradient
    // flows back through the branch split into the input projection. The previous body
    // was a scalar indexer copy that produced a fresh detached tensor and severed the
    // tape, so neither the input projection nor the input received any gradient.
    private Tensor<T> SliceTensor(Tensor<T> input, int axis, int start, int length)
        => Engine.TensorNarrow(input, axis, start, length);

    #endregion

    #region Parameter Management

    /// <inheritdoc />
    public override void UpdateParameters(T learningRate)
    {
        if (_inputProjectionWeightsGradient == null)
            throw new InvalidOperationException("Backward pass must be called before updating parameters.");

        T negLR = NumOps.Negate(learningRate);
        Engine.TensorAddInPlace(_inputProjectionWeights, Engine.TensorMultiplyScalar(_inputProjectionWeightsGradient, negLR));
        Engine.TensorAddInPlace(_inputProjectionBias, Engine.TensorMultiplyScalar((_inputProjectionBiasGradient ?? throw new InvalidOperationException("_inputProjectionBiasGradient is null where it is required.")), negLR));
        Engine.TensorAddInPlace(_convWeights, Engine.TensorMultiplyScalar((_convWeightsGradient ?? throw new InvalidOperationException("_convWeightsGradient is null where it is required.")), negLR));
        Engine.TensorAddInPlace(_convBias, Engine.TensorMultiplyScalar((_convBiasGradient ?? throw new InvalidOperationException("_convBiasGradient is null where it is required.")), negLR));
        Engine.TensorAddInPlace(_bProjectionWeights, Engine.TensorMultiplyScalar((_bProjectionWeightsGradient ?? throw new InvalidOperationException("_bProjectionWeightsGradient is null where it is required.")), negLR));
        Engine.TensorAddInPlace(_cProjectionWeights, Engine.TensorMultiplyScalar((_cProjectionWeightsGradient ?? throw new InvalidOperationException("_cProjectionWeightsGradient is null where it is required.")), negLR));
        Engine.TensorAddInPlace(_aLog, Engine.TensorMultiplyScalar((_aLogGradient ?? throw new InvalidOperationException("_aLogGradient is null where it is required.")), negLR));
        Engine.TensorAddInPlace(_dtProjectionWeights, Engine.TensorMultiplyScalar((_dtProjectionWeightsGradient ?? throw new InvalidOperationException("_dtProjectionWeightsGradient is null where it is required.")), negLR));
        Engine.TensorAddInPlace(_dtProjectionBias, Engine.TensorMultiplyScalar((_dtProjectionBiasGradient ?? throw new InvalidOperationException("_dtProjectionBiasGradient is null where it is required.")), negLR));
        Engine.TensorAddInPlace(_dParam, Engine.TensorMultiplyScalar((_dParamGradient ?? throw new InvalidOperationException("_dParamGradient is null where it is required.")), negLR));
        Engine.TensorAddInPlace(_outputProjectionWeights, Engine.TensorMultiplyScalar((_outputProjectionWeightsGradient ?? throw new InvalidOperationException("_outputProjectionWeightsGradient is null where it is required.")), negLR));
        Engine.TensorAddInPlace(_outputProjectionBias, Engine.TensorMultiplyScalar((_outputProjectionBiasGradient ?? throw new InvalidOperationException("_outputProjectionBiasGradient is null where it is required.")), negLR));
        Engine.TensorAddInPlace(_normGamma, Engine.TensorMultiplyScalar((_normGammaGradient ?? throw new InvalidOperationException("_normGammaGradient is null where it is required.")), negLR));
        Engine.TensorAddInPlace(_normBeta, Engine.TensorMultiplyScalar((_normBetaGradient ?? throw new InvalidOperationException("_normBetaGradient is null where it is required.")), negLR));

        // Re-register against the new tensor instances created above so the autodiff registry tracks the
        // live weights (now the full parameter set, matching GetParameters).
        RegisterTrainableParameters();
    }

    /// <inheritdoc />
    public override void ClearGradients()
    {
        base.ClearGradients();
        _inputProjectionWeightsGradient = null; _inputProjectionBiasGradient = null;
        _convWeightsGradient = null; _convBiasGradient = null;
        _bProjectionWeightsGradient = null; _cProjectionWeightsGradient = null;
        _aLogGradient = null;
        _dtProjectionWeightsGradient = null; _dtProjectionBiasGradient = null;
        _dParamGradient = null;
        _outputProjectionWeightsGradient = null; _outputProjectionBiasGradient = null;
        _normGammaGradient = null; _normBetaGradient = null;
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        _carriedSsdState = null;
        _carriedConvTail = null;
        _originalInputShape = null;
        _inputProjectionWeightsGradient = null;
        _inputProjectionBiasGradient = null;
        _convWeightsGradient = null;
        _convBiasGradient = null;
        _bProjectionWeightsGradient = null;
        _cProjectionWeightsGradient = null;
        _aLogGradient = null;
        _dtProjectionWeightsGradient = null;
        _dtProjectionBiasGradient = null;
        _dParamGradient = null;
        _outputProjectionWeightsGradient = null;
        _outputProjectionBiasGradient = null;
        _normGammaGradient = null;
        _normBetaGradient = null;
    }

    #endregion

    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["ModelDimension"] = _modelDimension.ToString();
        metadata["StateDimension"] = _stateDimension.ToString();
        metadata["InnerDimension"] = _innerDimension.ToString();
        metadata["NumHeads"] = _numHeads.ToString();
        metadata["HeadDimension"] = _headDimension.ToString();
        metadata["ConvKernelSize"] = _convKernelSize.ToString();
        metadata["ChunkSize"] = _chunkSize.ToString();
        return metadata;
    }

    /// <summary>
    /// Gets the input projection weights for external inspection or quantization.
    /// </summary>
    public Tensor<T> GetInputProjectionWeights() => _inputProjectionWeights;

    /// <summary>
    /// Gets the output projection weights for external inspection or quantization.
    /// </summary>
    public Tensor<T> GetOutputProjectionWeights() => _outputProjectionWeights;

    /// <summary>
    /// Gets the A_log parameter tensor for external inspection.
    /// </summary>
    public Tensor<T> GetALogParameter() => _aLog;

    /// <summary>
    /// Gets the D skip connection parameter for external inspection.
    /// </summary>
    public Tensor<T> GetDParameter() => _dParam;
}
