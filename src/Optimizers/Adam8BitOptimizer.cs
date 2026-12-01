using AiDotNet.Helpers;
using System.Buffers;
using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using SimdVector = System.Numerics.Vector;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.Helpers;
using Newtonsoft.Json;

using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.MixedPrecision;

namespace AiDotNet.Optimizers;

/// <summary>
/// Implements an 8-bit quantized Adam optimizer that reduces memory usage by storing optimizer states in 8-bit format.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// 8-bit Adam provides the same optimization algorithm as standard Adam but uses quantized 8-bit representations
/// for storing the first moment (m) and second moment (v) estimates. This reduces memory usage by approximately
/// 4x for optimizer states, which is particularly beneficial when training large models.
/// </para>
/// <para><b>For Beginners:</b> When training a neural network, the optimizer needs to remember information about
/// past gradients. Standard Adam stores two numbers per parameter (momentum and variance), which can use a lot of
/// memory for large models. 8-bit Adam compresses these numbers, similar to how images are compressed, reducing
/// memory usage while maintaining training quality.
/// </para>
/// <para><b>How It Works:</b>
/// <list type="bullet">
/// <item>Optimizer states are divided into blocks (default 2048 elements each)</item>
/// <item>Each block has its own scaling factor for accurate quantization</item>
/// <item>States are dequantized before computing updates, then requantized after</item>
/// <item>The actual parameter updates use full precision for accuracy</item>
/// </list>
/// </para>
/// <para><b>When to Use:</b>
/// <list type="bullet">
/// <item>Training large models where optimizer memory is a bottleneck</item>
/// <item>GPU training with limited VRAM</item>
/// <item>Distributed training where memory per GPU is constrained</item>
/// </list>
/// </para>
/// </remarks>
[ComponentType(ComponentType.Optimizer)]
[PipelineStage(PipelineStage.Training)]
[CustomSerializationFormat]
public class Adam8BitOptimizer<T, TInput, TOutput> : GradientBasedOptimizerBase<T, TInput, TOutput>, Fused.IFusedOptimizerSpec
{
    /// <inheritdoc/>
    /// <remarks>
    /// #1745: in BFloat16 moment-storage mode the optimizer state is plain Adam
    /// with bf16 m/v — which the fused CPU kernel now supports directly via
    /// <c>ICompiledTrainingPlan.RequestBf16MomentStorage</c>. So this optimizer
    /// keeps the fused fast path AND the halved moment footprint, instead of
    /// falling back to the eager tape. The true 8-bit block-quantized mode
    /// (UseBFloat16MomentStorage == false) has no fused kernel yet and stays on
    /// the eager tape (returns false). Adaptive LR / AMSGrad — which the bf16
    /// Adam/AdamW kernels don't model — also fall back.
    /// </remarks>
    bool Fused.IFusedOptimizerSpec.TryGetFusedOptimizerConfig(out Fused.FusedOptimizerConfig config)
    {
        config = default;
        // Only BF16 moment storage maps to a fused kernel today; the int8
        // block-quant path changes the update enough to need its own kernel.
        if (!_options.UseBFloat16MomentStorage) return false;
        // Adaptive LR mutates the rate between steps and AMSGrad needs the
        // max-second-moment variant — neither is modeled by the bf16 Adam/AdamW
        // kernels, so fall back to eager for those.
        if (_options.UseAdaptiveLearningRate || _options.UseAMSGrad) return false;
        if (!TryGetFusedLrSchedule(out var schedule)) return false;
        config = new Fused.FusedOptimizerConfig(
            _options.UseDecoupledWeightDecay && _options.WeightDecay > 0.0
                ? Tensors.Engines.Compilation.OptimizerType.AdamW
                : Tensors.Engines.Compilation.OptimizerType.Adam,
            GetCurrentLearningRate(),
            _options.Beta1, _options.Beta2, _options.Epsilon,
            _options.WeightDecay, schedule)
        { UseBf16Moments = true };
        return true;
    }

    /// <summary>
    /// Magic header for the v2 checkpoint format ("A8B1" in ASCII LE).
    /// Written immediately after the options JSON in <see cref="Serialize"/>
    /// and validated as the first read in <see cref="Deserialize"/> so v1
    /// payloads (which wrote <c>_t</c> at this position) can't be silently
    /// mis-detected as v2. See Serialize/Deserialize for design notes.
    /// </summary>
    private const int Adam8BitV2Magic = unchecked((int)0x31423841);

    /// <summary>
    /// Current checkpoint format version. Bumped whenever the byte layout
    /// after the magic header changes in a non-backward-compatible way;
    /// readers reject mismatched versions with a clear migration message.
    /// </summary>
    // 3: quantized bytes are indices into the block-wise DYNAMIC codebook (DynamicQuantizationMap) with the block
    // absmax as the scale. Version 2 stored LINEAR values (m as q - 128 times absmax/127, v as q times absmax/255);
    // those are still read and converted on load, because decoding them as codebook indices would silently corrupt
    // every moment.
    private const int StateFormatVersion = 3;
    private const int LegacyLinearStateFormatVersion = 2;

    /// <summary>
    /// The options specific to the 8-bit Adam optimizer.
    /// </summary>
    /// <summary>Read from the single instance OptimizerBase.Options holds, so there is
    /// no second copy that could disagree with it.</summary>
    private Adam8BitOptimizerOptions<T, TInput, TOutput> _options => (Adam8BitOptimizerOptions<T, TInput, TOutput>)Options;

    /// <summary>
    /// Quantized first moment vector (moving average of gradients).
    /// Span-optimized <see cref="Vector{T}"/> over <c>byte</c>; backed by
    /// span-aware memory the engine can address without extra copies.
    /// </summary>
    private Vector<byte>? _mQuantized;

    /// <summary>
    /// Quantized second moment vector (moving average of squared gradients).
    /// </summary>
    private Vector<byte>? _vQuantized;

    /// <summary>
    /// Scaling factors for first moment quantization blocks.
    /// </summary>
    private Vector<double>? _mScales;

    /// <summary>
    /// Scaling factors for second moment quantization blocks.
    /// </summary>
    private Vector<double>? _vScales;

    /// <summary>
    /// Full-precision first moment vector (used when CompressBothMoments is false).
    /// </summary>
    private Vector<T>? _mFullPrecision;

    // Non-null when the flat parameter vector is shorter than Min8BitSize: both moments are then full precision
    // (_mFullPrecision holds m) and the quantized fields are null.
    private Vector<T>? _vFullPrecision;

    /// <summary>
    /// The current time step (iteration count).
    /// </summary>
    private int _t;

    /// <summary>
    /// The current value of beta1 (exponential decay rate for first moment estimates).
    /// </summary>
    private T _currentBeta1;

    /// <summary>
    /// The current value of beta2 (exponential decay rate for second moment estimates).
    /// </summary>
    private T _currentBeta2;

    /// <summary>
    /// Number of quantization blocks.
    /// </summary>
    private int _numBlocks;

    /// <summary>
    /// Length of the parameter vector.
    /// </summary>
    private int _parameterLength;

    /// <summary>
    /// Initializes a new instance of the Adam8BitOptimizer class.
    /// </summary>
    /// <param name="model">The model to optimize.</param>
    /// <param name="options">The options for configuring the 8-bit Adam optimizer.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This sets up the 8-bit Adam optimizer with its initial configuration.
    /// The optimizer will use quantized storage for momentum and variance estimates, reducing memory usage.
    /// </para>
    /// </remarks>
    public Adam8BitOptimizer(
        IFullModel<T, TInput, TOutput>? model,
        Adam8BitOptimizerOptions<T, TInput, TOutput>? options = null)
        : base(model, options ?? new())
    {
        ValidateAdam8BitOptions(_options);
        _t = 0;
        _currentBeta1 = NumOps.Zero;
        _currentBeta2 = NumOps.Zero;

        InitializeAdaptiveParameters();
    }

    /// <summary>
    /// Creates an 8-bit Adam optimizer for minimizing a plain function, with no model attached.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Use this with <see cref="GradientBasedOptimizerBase{T, TInput, TOutput}.Minimize(Vector{T}, Func{Vector{T}, ValueTuple{T, Vector{T}}}, int, T)"/>
    /// when you want to minimize a mathematical function directly rather than train a model.
    /// <see cref="Optimize"/> requires a model and is not available on an instance created
    /// this way.
    /// </para>
    /// <para><b>For Beginners:</b> The constructor above asks for a model because it is set up
    /// to tune that model against training data. If all you have is a formula you want to make
    /// as small as possible, there is no model to hand over — use this factory instead.
    /// </para>
    /// </remarks>
    /// <param name="options">The optimizer-specific options. If null, defaults are used.</param>
    public static Adam8BitOptimizer<T, TInput, TOutput> CreateForFunction(
        Adam8BitOptimizerOptions<T, TInput, TOutput>? options = null)
        => new(null, options);

    /// <summary>
    /// Initializes the adaptive parameters used by the Adam optimizer.
    /// </summary>
    protected override void InitializeAdaptiveParameters()
    {
        _currentBeta1 = NumOps.FromDouble(_options.Beta1);
        _currentBeta2 = NumOps.FromDouble(_options.Beta2);
    }

    /// <summary>
    /// Initializes the quantized optimizer state buffers.
    /// </summary>
    /// <param name="length">The number of parameters to optimize.</param>
    private void InitializeQuantizedState(int length)
    {
        _parameterLength = length;
        _numBlocks = (length + _options.BlockSize - 1) / _options.BlockSize;

        if (length < _options.Min8BitSize)
        {
            _mQuantized = null;
            _vQuantized = null;
            _mScales = null;
            _vScales = null;
            _mFullPrecision = new Vector<T>(length);
            _vFullPrecision = new Vector<T>(length);
            return;
        }
        _vFullPrecision = null;

        // Always-quantized second moment. Vector<byte> is the span-aware
        // wrapper over the byte buffer the engine kernels can address
        // without extra copies.
        _vQuantized = new Vector<byte>(length);
        _vScales = new Vector<double>(_numBlocks);

        if (_options.CompressBothMoments)
        {
            _mQuantized = new Vector<byte>(length);
            _mScales = new Vector<double>(_numBlocks);
            _mFullPrecision = null;

            // m starts at zero: the signed dynamic codebook's zero entry.
            _mQuantized.Fill(DynamicQuantizationMap.SignedZeroIndex);
        }
        else
        {
            _mQuantized = null;
            _mScales = null;
            _mFullPrecision = new Vector<T>(length);
        }

        // Initialize scales (scale of 1.0 works with the zero-initialized state).
        _mScales?.Fill(1.0);
        _vScales.Fill(1.0);
    }

    /// <summary>
    /// Quantizes a full-precision vector to 8-bit representation.
    /// </summary>
    /// <param name="values">The full-precision values to quantize.</param>
    /// <param name="quantized">The output quantized byte vector (span-backed).</param>
    /// <param name="scales">The output scaling factors per block.</param>
    /// <param name="isSigned">Whether to use signed quantization (for m) or unsigned (for v).</param>
    private void Quantize(Vector<T> values, Vector<byte> quantized, Vector<double> scales, bool isSigned)
    {
        // Blocks are independent (disjoint slices + own scale[b]) — parallelize.
        // Stochastic rounding uses RandomHelper.ThreadSafeRandom (per-thread
        // LockedRandom) so it stays thread-safe; exact seed reproducibility can't
        // survive parallel work-stealing regardless, and the default path is
        // deterministic round-to-nearest (UseStochasticRounding == false).
        int blockSize = _options.BlockSize;
        int length = _parameterLength;
        CpuParallelSettings.ParallelForOrSerial(0, _numBlocks, (long)length, b =>
        {
            int blockStart = b * blockSize;
            int blockEnd = Math.Min(blockStart + blockSize, length);

            // Find the scale for this block
            double maxAbs = 0;
            if (_options.QuantizationPercentile >= 100)
            {
                // Use absolute maximum
                for (int i = blockStart; i < blockEnd; i++)
                {
                    double val = Math.Abs(NumOps.ToDouble(values[i]));
                    if (val > maxAbs) maxAbs = val;
                }
            }
            else
            {
                // Use percentile-based scale (collect values, sort, take percentile).
                int count = blockEnd - blockStart;
                var absValues = ArrayPool<double>.Shared.Rent(count);
                try
                {
                    for (int i = blockStart; i < blockEnd; i++)
                    {
                        absValues[i - blockStart] = Math.Abs(NumOps.ToDouble(values[i]));
                    }

                    Array.Sort(absValues, 0, count);
                    int percentileIdx = (int)((count - 1) * _options.QuantizationPercentile / 100.0);
                    maxAbs = absValues[percentileIdx];
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(absValues);
                }
            }

            // Block-wise dynamic quantization (Dettmers et al., ICLR 2022): the scale is the block absmax (or the configured
            // percentile) and each value is stored as its nearest dynamic-codebook entry. Linear absmax quantization rounded
            // every second moment below ~1/510 of its block maximum to zero, collapsing Adam's denominator to epsilon.
            double scale = DynamicQuantizationMap.Scale(maxAbs);
            scales[b] = scale;
            double[] code = isSigned ? DynamicQuantizationMap.Signed : DynamicQuantizationMap.Unsigned;

            // Quantize values in this block
            for (int i = blockStart; i < blockEnd; i++)
            {
                double value = NumOps.ToDouble(values[i]);
                quantized[i] = _options.UseStochasticRounding
                    ? DynamicQuantizationMap.EncodeStochastic(value, scale, code, RandomHelper.ThreadSafeRandom.NextDouble())
                    : DynamicQuantizationMap.Encode(value, scale, code);
            }
        });
    }

    /// <summary>
    /// Dequantizes an 8-bit representation back to full precision.
    /// </summary>
    /// <param name="quantized">The quantized byte vector.</param>
    /// <param name="scales">The scaling factors per block.</param>
    /// <param name="isSigned">Whether the quantization used signed format.</param>
    /// <returns>The dequantized full-precision vector.</returns>
    private Vector<T> Dequantize(Vector<byte> quantized, Vector<double> scales, bool isSigned)
    {
        var result = new Vector<T>(_parameterLength);

        // Blocks are independent (disjoint slices + own scale) — parallelize over
        // them; the grain gate keeps small parameters serial.
        int blockSize = _options.BlockSize;
        int length = _parameterLength;
        CpuParallelSettings.ParallelForOrSerial(0, _numBlocks, (long)length, b =>
        {
            int blockStart = b * blockSize;
            int blockEnd = Math.Min(blockStart + blockSize, length);
            double scale = scales[b];
            double[] code = isSigned ? DynamicQuantizationMap.Signed : DynamicQuantizationMap.Unsigned;

            for (int i = blockStart; i < blockEnd; i++)
            {
                result[i] = NumOps.FromDouble(DynamicQuantizationMap.Decode(quantized[i], scale, code));
            }
        });

        return result;
    }

    /// <inheritdoc/>
    protected override bool SupportsModelOwnStep => true;

    /// <inheritdoc/>
    internal override bool SupportsShardedTapeStateConsolidation => false;

    /// <summary>
    /// Performs the optimization process using the 8-bit Adam algorithm.
    /// </summary>
    /// <param name="inputData">The input data for optimization, including training data and targets.</param>
    /// <returns>The result of the optimization process, including the best solution found.</returns>
    public override OptimizationResult<T, TInput, TOutput> Optimize(OptimizationInputData<T, TInput, TOutput> inputData)
    {
        var currentSolution = InitializeWorkingSolution(inputData.XTrain);
        var bestStepData = new OptimizationStepData<T, TInput, TOutput>();
        if (currentSolution is NeuralNetworks.NeuralNetworkBase<T> && SupportsModelOwnStep)
        {
            // Tape-stepped neural networks maintain per-parameter quantized moments in _tapeStates (via StepCore) and
            // may have lazy-shape layers whose full parameter count is not materialized before the first forward pass.
            // Deferring flat state initialization avoids a full-model contiguous GetParameters() LOH allocation and
            // prevents GetMemoryStats() from double-counting flat + tape parameter lengths; UpdateParameters still
            // lazy-initializes flat state if ever reached.
            _parameterLength = 0;
            _numBlocks = 0;
            _mQuantized = null;
            _vQuantized = null;
            _mScales = null;
            _vScales = null;
            _mFullPrecision = null;
            _vFullPrecision = null;
            _t = 0;
        }
        else
        {
            var parameters = InterfaceGuard.Parameterizable(currentSolution).GetParameters();
            InitializeQuantizedState(parameters.Length);
            _t = 0;
        }
        InitializeAdaptiveParameters();

        var previousStepData = PrepareAndEvaluateSolution(currentSolution, inputData);

        for (int epoch = 0; epoch < _options.MaxIterations; epoch++)
        {
            NotifyEpochStart(epoch);

            var batcher = CreateBatcher(inputData, _options.BatchSize, epoch);

            foreach (var (xBatch, yBatch, batchIndices) in batcher.GetBatches())
            {
                _t++;
                if (TryModelOwnStep(currentSolution, xBatch, yBatch)) continue;   // the network's own step; see GradientBasedOptimizerBase
                var gradient = CalculateGradient(currentSolution, xBatch, yBatch);
                var newSolution = UpdateSolution(currentSolution, gradient);
                currentSolution = newSolution;
            }

            var currentStepData = EvaluateSolution(currentSolution, inputData);
            UpdateBestSolution(currentStepData, ref bestStepData);
            UpdateAdaptiveParameters(currentStepData, previousStepData);

            if (UpdateIterationHistoryAndCheckEarlyStopping(epoch, bestStepData))
            {
                return CreateOptimizationResult(bestStepData, inputData);
            }

            if (IsConvergedAgainstPreviousEpoch(epoch, currentStepData, previousStepData, _options.Tolerance))
            {
                // H6 convergence fix (PR #1364): compare CURRENT vs PREVIOUS
                // epoch (not bestStepData — UpdateBestSolution copies
                // currentStepData into bestStepData on epoch 0, so |best -
                // current| = 0 < tolerance would falsely converge). Skip
                // check on epoch 0 where previousStepData is the pre-training
                // baseline. Helper is on GradientBasedOptimizerBase.
                return CreateOptimizationResult(bestStepData, inputData);
            }

            previousStepData = currentStepData;
        }

        return CreateOptimizationResult(bestStepData, inputData);
    }

    /// <summary>
    /// Per-parameter quantized Adam state for the tape training path.
    /// Each registered parameter tensor gets its own block-quantized m
    /// and v estimates stored in span-backed <see cref="Vector{T}"/>
    /// over <c>byte</c> buffers (signed [-127, 127] mapped to [1, 255]
    /// for m, unsigned [0, 255] for v) plus per-block scaling factors
    /// in span-backed <see cref="Vector{T}"/> over <c>double</c>. When
    /// <see cref="Adam8BitOptimizerOptions{T,TInput,TOutput}.CompressBothMoments"/>
    /// is false, m is kept as a full-precision Tensor instead — matching the
    /// legacy <see cref="UpdateSolution"/> path's contract.
    /// </summary>
    /// <remarks>
    /// Allocated lazily on the first Step() that sees the parameter. The
    /// moment storage is a <see cref="Vector{T}"/> over <c>byte</c> (the
    /// span-backed wrapper this codebase uses for all optimizer state)
    /// plus a per-block <see cref="Vector{T}"/> over <c>double</c> for
    /// scales. Together these replace what would have been
    /// 2 × (parameter.Length × sizeof(T)) bytes of full-precision Tensor
    /// state. For a 300 M-parameter foundation model at fp64 this drops
    /// the optimizer's resident state from ~4.8 GB to ~600 MB (the 8×
    /// reduction the class name promised but was not delivering before
    /// this fix).
    /// </remarks>
    private sealed class QuantizedTapeState
    {
        public int Length;
        public int NumBlocks;
        public Vector<byte>? MQuantized;        // null when CompressBothMoments == false
        public Tensor<T>? MFullPrecision;       // null when CompressBothMoments == true
        // Null under BF16 moment storage and for a state restored without them; AllocateTapeState fills them for
        // the byte-quantized layout.
        public Vector<byte>? VQuantized;
        public Vector<double>? MScales;         // null when CompressBothMoments == false
        public Vector<double>? VScales;

        // BF16 moment storage (UseBFloat16MomentStorage == true): 2 bytes/element, no per-block
        // scales. Mutually exclusive with the byte-quantized fields above — only one set is allocated.
        public ushort[]? MBf16;
        public ushort[]? VBf16;

        // Parameter below Min8BitSize: both moments are full precision (MFullPrecision, VFullPrecision, allocated
        // at the parameter's shape on its first step) and every quantized/BF16 field is null.
        public bool FullPrecisionMoments;
        public Tensor<T>? VFullPrecision;

        // GPU-resident compressed-moment buffers (allocated lazily on DirectGpuTensorEngine when T == float).
        public IGpuBuffer? GpuMQuantized;
        public IGpuBuffer? GpuVQuantized;
        public IGpuBuffer? GpuMScales;
        public IGpuBuffer? GpuVScales;
        public IGpuBuffer? GpuMBf16;
        public IGpuBuffer? GpuVBf16;
        public IDirectGpuBackend? GpuBackend;
        public bool GpuDirty;
        public bool HostRestored;
        // Set when a CPU step updated the host moments; the next GPU step uploads them before running. Without it a GPU
        // step after a scheduled full-precision (CPU) step, or after a first step that ran on the CPU, reused GPU buffers
        // holding the moments from before the CPU update.
        public bool HostDirty;

        public void FreeGpuBuffers()
        {
            GpuOptimizer.FreeGpuBuffer(GpuMQuantized);
            GpuOptimizer.FreeGpuBuffer(GpuVQuantized);
            GpuOptimizer.FreeGpuBuffer(GpuMScales);
            GpuOptimizer.FreeGpuBuffer(GpuVScales);
            GpuOptimizer.FreeGpuBuffer(GpuMBf16);
            GpuOptimizer.FreeGpuBuffer(GpuVBf16);
            GpuMQuantized = GpuVQuantized = GpuMScales = GpuVScales = GpuMBf16 = GpuVBf16 = null;
            GpuBackend = null;
            GpuDirty = false;
        }
    }

    private readonly ConcurrentDictionary<Tensor<T>, QuantizedTapeState> _tapeStates =
        new(TensorReferenceComparer<Tensor<T>>.Instance);
    private readonly Dictionary<int, QuantizedTapeState> _pendingTapeStatesByParameterIndex = new();
    // Guards _pendingTapeStatesByParameterIndex (a plain, non-concurrent Dictionary): Serialize's
    // WriteTapeStates enumerates it while Deserialize/restore/Reset mutate it, so without this lock a
    // checkpoint taken concurrently with training could throw "collection was modified" or snapshot a
    // torn state.
    private readonly object _pendingTapeStatesLock = new();
    private int _tapeStep;

    /// <inheritdoc />
    protected override void StepCore(TapeStepContext<T> context)
    {
        PrepareTapeState(context);

        _tapeStep++;

        T beta1 = _currentBeta1;
        T beta2 = _currentBeta2;
        T oneMinusBeta1 = NumOps.Subtract(NumOps.One, beta1);
        T oneMinusBeta2 = NumOps.Subtract(NumOps.One, beta2);
        T epsilon = NumOps.FromDouble(_options.Epsilon);
        double lrDouble = NumOps.ToDouble(CurrentLearningRate);
        double beta1Double = Convert.ToDouble(beta1);
        double beta2Double = Convert.ToDouble(beta2);
        double bc1Double = 1.0 - Math.Pow(beta1Double, _tapeStep);
        double bc2Double = 1.0 - Math.Pow(beta2Double, _tapeStep);
        if (bc1Double <= 0.0) bc1Double = 1.0;
        if (bc2Double <= 0.0) bc2Double = 1.0;
        T biasCorrection1 = NumOps.FromDouble(bc1Double);
        T biasCorrection2 = NumOps.FromDouble(bc2Double);
        double weightDecay = _options.WeightDecay;
        bool decoupledWeightDecay = _options.UseDecoupledWeightDecay;
        T decoupledDecayFactor = weightDecay > 0.0 && decoupledWeightDecay
            ? NumOps.FromDouble(1.0 - lrDouble * weightDecay)
            : NumOps.One;
        T coupledDecayScalar = weightDecay > 0.0 && !decoupledWeightDecay
            ? NumOps.FromDouble(weightDecay)
            : NumOps.Zero;
        DirectGpuTensorEngine? gpuEngine = typeof(T) == typeof(float) ? Engine as DirectGpuTensorEngine : null;
        var multiFn = decoupledWeightDecay
            ? Training.GpuMultiTensorAdamBridge.TryAdamWMultiTensor
            : Training.GpuMultiTensorAdamBridge.TryAdamMultiTensor;
        bool canBatchFp32Gpu = gpuEngine is not null && !_options.UseBFloat16MomentStorage && multiFn is not null;
        List<Tensor<float>>? mtParams = null;
        List<Tensor<float>>? mtGrads = null;
        List<Tensor<float>>? mtMs = null;
        List<Tensor<float>>? mtVs = null;
        List<(Tensor<T> Param, Tensor<T> Grad, QuantizedTapeState State)>? mtFallbacks = null;
        int parameterIndex = -1;
        foreach (var param in context.Parameters)
        {
            parameterIndex++;
            // Mirror PrepareTapeState: tolerate null parameter slots — skip restoring/updating their
            // tape state but keep advancing parameterIndex so the stable parameter ordering is preserved.
            if (param is null) continue;
            RestorePendingTapeState(parameterIndex, param);

            // True sparse scatter Adam8Bit: dequant + Adam + requant only on the
            // BLOCKS that contain touched indices. The block granularity is
            // necessary because changing a block's per-block scale re-interprets
            // every byte in that block — we can't touch one byte without
            // re-encoding the rest at the new scale. Only the most-common
            // configuration is eligible (compressBothMoments=true,
            // percentile>=100, no stochastic rounding); other configs fall
            // through to the dense ToDense path so quantization semantics stay
            // bit-identical with the dense code. Weight decay also takes the dense path: coupled decay adds
            // WeightDecay * param to every row and decoupled decay scales the whole tensor, so neither is sparse, and the
            // sparse helper would skip it.
            if (!_options.UseBFloat16MomentStorage && weightDecay <= 0.0
                && SparseEmbeddingOptimizerHelpers.HasUnprocessedSparseEmbeddingGrad(context, param))
            {
                // Lazily allocate quantized state at the parameter's actual length —
                // mirroring the same shape-mismatch handling as the dense path below
                // so a lazy-init shape change is caught BEFORE the sparse helper runs
                // (the helper assumes Length matches between param and state).
                if (!_tapeStates.TryGetValue(param, out var stateSp) || stateSp.Length != param.Length)
                {
                    stateSp?.FreeGpuBuffers();
                    stateSp = AllocateTapeState(param.Length);
                    _tapeStates[param] = stateSp;
                }
                if (stateSp.GpuDirty)
                {
                    SyncGpuStateToHost(stateSp);
                }
                if (!stateSp.FullPrecisionMoments
                    && stateSp.VQuantized is { } sparseVQuantized
                    && stateSp.VScales is { } sparseVScales
                    && SparseEmbeddingOptimizerHelpers.TryApplyAdam8BitSparse(
                        param,
                        stateSp.MQuantized, stateSp.MScales,
                        sparseVQuantized, sparseVScales,
                        _options.BlockSize, stateSp.NumBlocks,
                        lrDouble,
                        beta1Double, beta2Double,
                        bc1Double, bc2Double,
                        _options.Epsilon,
                        _options.CompressBothMoments,
                        _options.QuantizationPercentile,
                        _options.UseStochasticRounding))
                {
                    stateSp.HostDirty = true;
                    continue;
                }
            }

            if (!SparseEmbeddingOptimizerHelpers.TryGetEffectiveGradient(context, param, Engine, out var grad))
                continue;

            // Look up or lazily allocate the per-parameter quantized state. The
            // byte[] storage replaces the full-precision Tensor pair the original
            // Step path was holding, which is the whole point of Adam8Bit — see
            // QuantizedTapeState's remarks for the memory math.
            //
            // Shape-mismatch guard mirrors AdamOptimizer.Step's: if the
            // parameter was first seen at a lazy-init placeholder shape
            // (e.g., a MultiHeadAttentionLayer that hadn't yet seen its
            // first Forward), our cached state's Vector<byte> /
            // Vector<double> scale buffers were sized for the placeholder.
            // Once the real weights materialize the parameter length grows;
            // without a re-alloc here, DequantizeTensor / QuantizeTensor
            // would index past the end of the stored vectors.
            if (!_tapeStates.TryGetValue(param, out var state) || state.Length != param.Length)
            {
                state?.FreeGpuBuffers();
                state = AllocateTapeState(param.Length);
                _tapeStates[param] = state;
            }

            // Reshape gradient to match parameter shape when element counts
            // match — same fix as AdamOptimizer.Step. Reshape() adds/removes
            // batch dimensions in some forward paths, leaving grad and param
            // with different _shape arrays but identical Length. The math
            // ops below assume shape compatibility; without this guard,
            // TensorAdd would throw on a length-equal-but-shape-different
            // pair.
            if (!param._shape.SequenceEqual(grad._shape) && param.Length == grad.Length)
            {
                grad = Engine.Reshape(grad, param._shape);
            }

            if (canBatchFp32Gpu && state.FullPrecisionMoments && param.Length > 0 && param.Length == grad.Length)
            {
                var paramRef = param;
                var pFloat = Unsafe.As<Tensor<T>, Tensor<float>>(ref paramRef);
                var gFloat = Unsafe.As<Tensor<T>, Tensor<float>>(ref grad);
                EnsureFullPrecisionMomentsForGpu(param, pFloat, state, out var mFloat, out var vFloat);
                (mtParams ??= new List<Tensor<float>>()).Add(pFloat);
                (mtGrads ??= new List<Tensor<float>>()).Add(gFloat);
                (mtMs ??= new List<Tensor<float>>()).Add(mFloat);
                (mtVs ??= new List<Tensor<float>>()).Add(vFloat);
                (mtFallbacks ??= new List<(Tensor<T>, Tensor<T>, QuantizedTapeState)>()).Add((param, grad, state));
                continue;
            }

            ApplyResolvedAdam8BitParameter(param, grad, state);
        }

        if (mtParams is { Count: > 0 }
            && mtGrads is not null
            && mtMs is not null
            && mtVs is not null
            && mtFallbacks is not null
            && multiFn is not null)
        {
            if (!multiFn(
                    mtParams, mtGrads, mtMs, mtVs,
                    (float)lrDouble, (float)beta1Double, (float)beta2Double,
                    (float)_options.Epsilon, (float)weightDecay, _tapeStep))
            {
                for (int i = 0; i < mtFallbacks.Count; i++)
                {
                    var fb = mtFallbacks[i];
                    ApplyResolvedAdam8BitParameter(fb.Param, fb.Grad, fb.State);
                }
            }
        }

        void ApplyResolvedAdam8BitParameter(Tensor<T> param, Tensor<T> grad, QuantizedTapeState state)
        {
            if (gpuEngine is not null && param.Length > 0 && TryStepParameterOnGpu(
                gpuEngine, param, grad, state,
                (float)lrDouble, (float)beta1Double, (float)beta2Double,
                (float)_options.Epsilon, (float)bc1Double, (float)bc2Double,
                (float)weightDecay, decoupledWeightDecay))
            {
                return;
            }

            if (state.GpuDirty)
            {
                SyncGpuStateToHost(state);
            }
            // This CPU step updates the host moments below.
            state.HostDirty = true;

            // BF16 moments on host arrays: one pass that reads the gradient, updates the 2-byte moments where
            // they are stored and writes the parameter, with no parameter-sized temporary (#2447). The tensor-op
            // recurrence below needs about ten parameter-sized tensors for the same arithmetic.
            if (_options.UseBFloat16MomentStorage && TryFusedHostBf16Step(
                    param, grad, state, lrDouble, beta1Double, beta2Double, bc1Double, bc2Double,
                    weightDecay, decoupledWeightDecay))
            {
                return;
            }

            if (weightDecay > 0.0)
            {
                if (decoupledWeightDecay)
                {
                    Engine.TensorMultiplyScalarInPlace(param, decoupledDecayFactor);
                }
                else
                {
                    grad = Engine.TensorAdd(grad, Engine.TensorMultiplyScalar(param, coupledDecayScalar));
                }
            }
            // BF16 moment storage: expand the 2-byte moments to a transient full-precision tensor,
            // run the identical Adam recurrence + update, then re-pack to BF16. Only this parameter's
            // moments are materialized at a time (per-parameter loop), so the resident footprint stays
            // at 2 bytes/element while the math runs at full precision.
            if (_options.UseBFloat16MomentStorage)
            {
                // Moments expanded to transient full-precision tensors; update them IN PLACE to avoid
                // ~7 extra full-size scratch allocations per parameter (#1688 Fix 2). Math identical.
                // AllocateTapeState always allocates both BF16 buffers when UseBFloat16MomentStorage is
                // set, so they are non-null on this path; capture into locals (no null-forgiving operator).
                ushort[] mBf16 = state.MBf16 ?? throw new InvalidOperationException("BF16 moment buffer M was not allocated.");
                ushort[] vBf16 = state.VBf16 ?? throw new InvalidOperationException("BF16 moment buffer V was not allocated.");

                Tensor<T> mB = Bf16ToTensor(mBf16, param._shape);
                Tensor<T> vB = Bf16ToTensor(vBf16, param._shape);

                var gradScaledB = Engine.TensorMultiplyScalar(grad, oneMinusBeta1); // (1-beta1)·g
                Engine.TensorMultiplyScalarInPlace(mB, beta1);                      // mB *= beta1
                Engine.TensorAddInPlace(mB, gradScaledB);                           // mB := m_t
                var gradSqB = Engine.TensorMultiply(grad, grad);                    // g²
                Engine.TensorMultiplyScalarInPlace(gradSqB, oneMinusBeta2);         // (1-beta2)·g²
                Engine.TensorMultiplyScalarInPlace(vB, beta2);                      // vB *= beta2
                Engine.TensorAddInPlace(vB, gradSqB);                               // vB := v_t

                // mB/vB were updated in place above, so they hold m_t/v_t — pack them straight back into
                // the null-safe BF16 buffers (no separate newMB/newVB tensors, no null-forgiving operator).
                TensorToBf16(mB, mBf16);
                TensorToBf16(vB, vBf16);

                var mHatB = Engine.TensorDivideScalar(mB, biasCorrection1);
                var vHatB = Engine.TensorDivideScalar(vB, biasCorrection2);
                var denomB = Engine.TensorAddScalar(Engine.TensorSqrt(vHatB), epsilon);
                var updateB = Engine.TensorMultiplyScalar(Engine.TensorDivide(mHatB, denomB), CurrentLearningRate);
                Engine.TensorSubtractInPlace(param, updateB);
                return;
            }

            // Below Min8BitSize: plain Adam on full-precision moments (bitsandbytes' min_8bit_size).
            if (state.FullPrecisionMoments)
            {
                var mF = state.MFullPrecision = ShapeMomentLike(state.MFullPrecision, param._shape);
                var vF = state.VFullPrecision = ShapeMomentLike(state.VFullPrecision, param._shape);
                var gradScaledF = Engine.TensorMultiplyScalar(grad, oneMinusBeta1);
                Engine.TensorMultiplyScalarInPlace(mF, beta1);
                Engine.TensorAddInPlace(mF, gradScaledF);
                var gradSqF = Engine.TensorMultiply(grad, grad);
                Engine.TensorMultiplyScalarInPlace(gradSqF, oneMinusBeta2);
                Engine.TensorMultiplyScalarInPlace(vF, beta2);
                Engine.TensorAddInPlace(vF, gradSqF);
                var mHatF = Engine.TensorDivideScalar(mF, biasCorrection1);
                var vHatF = Engine.TensorDivideScalar(vF, biasCorrection2);
                var denomF = Engine.TensorAddScalar(Engine.TensorSqrt(vHatF), epsilon);
                Engine.TensorSubtractInPlace(param,
                    Engine.TensorMultiplyScalar(Engine.TensorDivide(mHatF, denomF), CurrentLearningRate));
                return;
            }
            // Dequantize moments into transient Tensors for the math path. These
            // are scoped to this iteration only — when Step returns, the
            // engine's TensorArena reclaims them, leaving only the byte[] state
            // in resident memory.
            Tensor<T> m;
            if (_options.CompressBothMoments)
            {
                m = DequantizeTensor((state.MQuantized ?? throw new InvalidOperationException("state.MQuantized is null where it is required.")), (state.MScales ?? throw new InvalidOperationException("state.MScales is null where it is required.")), param._shape, state.NumBlocks, isSigned: true);
            }
            else
            {
                // Lazy-allocate the full-precision m on the first Step that
                // sees this parameter — AllocateTapeState intentionally
                // leaves state.MFullPrecision null because the parameter's
                // _shape isn't known until Step actually runs (the
                // optimizer's tape state is keyed by Tensor reference, not
                // by an a-priori-known shape). Zero-initialization on first
                // alloc matches Adam's m_0 = 0 initial condition.
                //
                // Shape-rebuild guard: the outer Length-mismatch branch only
                // triggers when element counts differ. A parameter can keep
                // the same Length but switch its _shape (e.g., reshape from
                // [B, F] to [F, B], or a lazy-init layer migrating from
                // placeholder rank to its resolved rank with the same
                // element count). MFullPrecision is allocated against a
                // fixed _shape and the math ops below assume shape
                // compatibility with `param`/`grad`. Reallocate when the
                // cached tensor's shape no longer matches the parameter's
                // — preserve numeric content by copying into the
                // freshly-shaped tensor since Adam's m_t is the running
                // first moment of gradients and zeroing it on shape change
                // would produce a transient gradient-flow stall.
                if (state.MFullPrecision is null)
                {
                    state.MFullPrecision = new Tensor<T>(param._shape);
                }
                else if (!state.MFullPrecision._shape.SequenceEqual(param._shape))
                {
                    var rebuilt = new Tensor<T>(param._shape);
                    // Element counts match (we're in the Length-equal branch),
                    // so a flat copy preserves the moment values across the
                    // shape change. The rank/axes can differ — only the
                    // element count must match for a valid in-place reshape.
                    Engine.TensorCopy(state.MFullPrecision, rebuilt);
                    state.MFullPrecision = rebuilt;
                }
                m = state.MFullPrecision;
            }
            var vQuantized = state.VQuantized ?? throw new InvalidOperationException(
                "Adam8Bit: this parameter's byte-quantized second moment was never allocated or restored.");
            var vScales = state.VScales ?? throw new InvalidOperationException(
                "Adam8Bit: this parameter's second-moment block scales were never allocated or restored.");
            Tensor<T> v = DequantizeTensor(vQuantized, vScales, param._shape, state.NumBlocks, isSigned: false);

            // Update biased first / second moments IN PLACE to minimize per-parameter transient
            // allocations (#1688 Fix 2). Identical recurrences to the legacy path, but expressed with
            // in-place ops so a step over a large parameter no longer allocates ~7 full-size scratch
            // tensors for the moment update (plus it removes the prior TensorCopy):
            //     m_t = beta1·m_{t-1} + (1-beta1)·g
            //     v_t = beta2·v_{t-1} + (1-beta2)·g²
            // `m` is either the persistent state.MFullPrecision (CompressBothMoments == false) or a
            // transient dequant — either way updating it in place IS the moment update, so when
            // CompressBothMoments is false no separate copy into state.MFullPrecision is needed. `v` is
            // always a transient dequant. `grad` is tape-owned/shared, so it is never mutated.
            var gradScaled = Engine.TensorMultiplyScalar(grad, oneMinusBeta1); // (1-beta1)·g
            Engine.TensorMultiplyScalarInPlace(m, beta1);                      // m *= beta1
            Engine.TensorAddInPlace(m, gradScaled);                            // m := m_t
            var gradSq = Engine.TensorMultiply(grad, grad);                    // g²
            Engine.TensorMultiplyScalarInPlace(gradSq, oneMinusBeta2);         // (1-beta2)·g²
            Engine.TensorMultiplyScalarInPlace(v, beta2);                      // v *= beta2
            Engine.TensorAddInPlace(v, gradSq);                                // v := v_t

            // Re-quantize the updated moments back into the byte[] state. When CompressBothMoments is
            // false, m IS state.MFullPrecision and was updated in place above — no copy needed.
            if (_options.CompressBothMoments)
            {
                QuantizeTensor(m, (state.MQuantized ?? throw new InvalidOperationException("state.MQuantized is null where it is required.")), (state.MScales ?? throw new InvalidOperationException("state.MScales is null where it is required.")), state.NumBlocks, isSigned: true);
            }
            QuantizeTensor(v, vQuantized, vScales, state.NumBlocks, isSigned: false);

            // Apply the bias-corrected Adam update directly to the parameter.
            //     update = lr · (m_t / (1 - beta1^t)) / (sqrt(v_t / (1 - beta2^t)) + eps)
            var mHat = Engine.TensorDivideScalar(m, biasCorrection1);
            var vHat = Engine.TensorDivideScalar(v, biasCorrection2);
            var denom = Engine.TensorAddScalar(Engine.TensorSqrt(vHat), epsilon);
            var update = Engine.TensorMultiplyScalar(Engine.TensorDivide(mHat, denom), CurrentLearningRate);
            Engine.TensorSubtractInPlace(param, update);
        }
    }

    /// <summary>
    /// One Adam step on a host parameter whose moments are stored as BF16, in a single pass over the parameter:
    /// each element's moments are widened, advanced, rounded back into their 2-byte slots and applied to the
    /// parameter without materializing a parameter-sized tensor. The same recurrence, in the same order, as the
    /// tensor-op recurrence in <see cref="StepCore"/>: weight decay (decoupled scales the parameter first, coupled adds
    /// WeightDecay * parameter to the gradient), m and v, the update from the unrounded moments, then the subtraction.
    /// Each operation is a plain IEEE one, so a result can differ from an engine kernel in its last bit.
    /// False (nothing done) for a GPU engine, an element type other than float or double, or a layout without
    /// zero-copy host arrays; the caller then runs the tensor-op recurrence.
    /// </summary>
    private bool TryFusedHostBf16Step(Tensor<T> param, Tensor<T> grad, QuantizedTapeState state,
        double lr, double beta1, double beta2, double bc1, double bc2, double weightDecay, bool decoupledWeightDecay)
    {
        if (Engine.SupportsGpu || param.Length != grad.Length || !param.IsContiguous || !grad.IsContiguous
            || state.MBf16 is not { } mBf16 || state.VBf16 is not { } vBf16
            || mBf16.Length < param.Length || vBf16.Length < param.Length)
        {
            return false;
        }

        int length = param.Length;
        double decoupledFactor = weightDecay > 0.0 && decoupledWeightDecay ? 1.0 - lr * weightDecay : 1.0;
        double coupledDecay = weightDecay > 0.0 && !decoupledWeightDecay ? weightDecay : 0.0;
        if (typeof(T) == typeof(float))
        {
            float[]? pA = ((Tensor<float>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            float[]? gA = ((Tensor<float>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            if (!CoversHostRange(pA, pO, length) || !CoversHostRange(gA, gO, length)) return false;
            var k = new Bf16AdamCoefficients<float>(
                (float)lr, (float)beta1, 1f - (float)beta1, (float)beta2, 1f - (float)beta2, (float)_options.Epsilon,
                (float)bc1, (float)bc2, (float)decoupledFactor, (float)coupledDecay);
            CpuParallelSettings.ParallelForChunks(length, Bf16BulkChunkGrain, (chunkStart, chunkCount) =>
                Bf16AdamRange(pA, pO, gA, gO, mBf16, vBf16, chunkStart, chunkCount, k));
        }
        else if (typeof(T) == typeof(double))
        {
            double[]? pA = ((Tensor<double>)(object)param).GetCpuBackingForContiguousWrite(out int pO);
            double[]? gA = ((Tensor<double>)(object)grad).GetCpuBackingForStridedRead(out int gO);
            if (!CoversHostRange(pA, pO, length) || !CoversHostRange(gA, gO, length)) return false;
            var k = new Bf16AdamCoefficients<double>(
                lr, beta1, 1.0 - beta1, beta2, 1.0 - beta2, _options.Epsilon, bc1, bc2, decoupledFactor, coupledDecay);
            CpuParallelSettings.ParallelForChunks(length, Bf16BulkChunkGrain, (chunkStart, chunkCount) =>
                Bf16AdamRange(pA, pO, gA, gO, mBf16, vBf16, chunkStart, chunkCount, k));
        }
        else
        {
            return false;
        }

        param.IncrementVersion();
        return true;
    }

    /// <summary>
    /// Whether <paramref name="backing"/> holds all <paramref name="length"/> elements from <paramref name="offset"/>.
    /// The writable accessor does not materialize a streamed weight, so a parameter that is paged out exposes
    /// storage shorter than its logical length; the fused pass must leave that one to the tensor-op recurrence, which
    /// rehydrates it.
    /// </summary>
    private static bool CoversHostRange<TElement>(
        [System.Diagnostics.CodeAnalysis.NotNullWhen(true)] TElement[]? backing, int offset, int length)
        => backing is not null && offset >= 0 && backing.Length - offset >= length;

    /// <summary>The per-step scalars of the fused BF16 Adam pass, in the element type the pass computes in.</summary>
    internal readonly struct Bf16AdamCoefficients<TScalar>
        where TScalar : struct
    {
        public Bf16AdamCoefficients(TScalar learningRate, TScalar beta1, TScalar oneMinusBeta1, TScalar beta2,
            TScalar oneMinusBeta2, TScalar epsilon, TScalar biasCorrection1, TScalar biasCorrection2,
            TScalar decoupledDecayFactor, TScalar coupledDecay)
        {
            LearningRate = learningRate;
            Beta1 = beta1;
            OneMinusBeta1 = oneMinusBeta1;
            Beta2 = beta2;
            OneMinusBeta2 = oneMinusBeta2;
            Epsilon = epsilon;
            BiasCorrection1 = biasCorrection1;
            BiasCorrection2 = biasCorrection2;
            DecoupledDecayFactor = decoupledDecayFactor;
            CoupledDecay = coupledDecay;
        }

        public TScalar LearningRate { get; }
        public TScalar Beta1 { get; }
        public TScalar OneMinusBeta1 { get; }
        public TScalar Beta2 { get; }
        public TScalar OneMinusBeta2 { get; }
        public TScalar Epsilon { get; }
        public TScalar BiasCorrection1 { get; }
        public TScalar BiasCorrection2 { get; }

        /// <summary>Multiplies the parameter before the update; 1 when decoupled weight decay is off.</summary>
        public TScalar DecoupledDecayFactor { get; }

        /// <summary>Times the pre-update parameter, added to the gradient; 0 when coupled weight decay is off.</summary>
        public TScalar CoupledDecay { get; }
    }

    /// <summary>
    /// The fused BF16 Adam pass over elements [start, start + count) of a float parameter. Whole
    /// <see cref="System.Numerics.Vector{T}"/> blocks run vectorized on NET7+, the rest element by element; both
    /// perform the same IEEE operations in the same order, so the split point does not change a result.
    /// </summary>
    internal static void Bf16AdamRange(float[] p, int pO, float[] g, int gO, ushort[] m, ushort[] v,
        int start, int count, Bf16AdamCoefficients<float> k)
    {
        int i = start;
        int end = start + count;
        // The tensor path multiplies by a decay factor, or adds a WeightDecay * parameter tensor, only when that
        // decay is on. Doing either unconditionally with 1 or 0 would still be exact except for the sign of zero.
        bool decoupled = k.DecoupledDecayFactor != 1f;
        bool coupled = k.CoupledDecay != 0f;
#if NET7_0_OR_GREATER
        int laneU = System.Numerics.Vector<uint>.Count;
        int stride = System.Numerics.Vector<ushort>.Count;
        var c7fff = new System.Numerics.Vector<uint>(0x7FFFu);
        var cInf = new System.Numerics.Vector<uint>(0x7F800000u);
        var cAbs = new System.Numerics.Vector<uint>(0x7FFFFFFFu);
        var cNan = new System.Numerics.Vector<uint>(0x0040u);
        var cOne = new System.Numerics.Vector<uint>(1u);
        for (; i + stride <= end; i += stride)
        {
            SimdVector.Widen(new System.Numerics.Vector<ushort>(m, i), out System.Numerics.Vector<uint> mLo, out System.Numerics.Vector<uint> mHi);
            SimdVector.Widen(new System.Numerics.Vector<ushort>(v, i), out System.Numerics.Vector<uint> vLo, out System.Numerics.Vector<uint> vHi);
            Bf16AdamLane(p, pO + i, g, gO + i, mLo, vLo, k, decoupled, coupled,
                out System.Numerics.Vector<float> mLoNew, out System.Numerics.Vector<float> vLoNew);
            Bf16AdamLane(p, pO + i + laneU, g, gO + i + laneU, mHi, vHi, k, decoupled, coupled,
                out System.Numerics.Vector<float> mHiNew, out System.Numerics.Vector<float> vHiNew);
            SimdVector.Narrow(
                FloatLaneToBf16(mLoNew, c7fff, cInf, cAbs, cNan, cOne),
                FloatLaneToBf16(mHiNew, c7fff, cInf, cAbs, cNan, cOne)).CopyTo(m, i);
            SimdVector.Narrow(
                FloatLaneToBf16(vLoNew, c7fff, cInf, cAbs, cNan, cOne),
                FloatLaneToBf16(vHiNew, c7fff, cInf, cAbs, cNan, cOne)).CopyTo(v, i);
        }
#endif
        for (; i < end; i++)
        {
            float pi = p[pO + i];
            if (decoupled) pi *= k.DecoupledDecayFactor;
            float gi = g[gO + i];
            if (coupled) gi += pi * k.CoupledDecay;
            float mi = BitConverterHelper.Bf16BitsToFloat(m[i]) * k.Beta1 + gi * k.OneMinusBeta1;
            float vi = BitConverterHelper.Bf16BitsToFloat(v[i]) * k.Beta2 + gi * gi * k.OneMinusBeta2;
            m[i] = BitConverterHelper.FloatToBf16Bits(mi);
            v[i] = BitConverterHelper.FloatToBf16Bits(vi);
            float denom = (float)Math.Sqrt(vi / k.BiasCorrection2) + k.Epsilon;
            p[pO + i] = pi - mi / k.BiasCorrection1 / denom * k.LearningRate;
        }
    }

#if NET7_0_OR_GREATER
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Bf16AdamLane(float[] p, int pIndex, float[] g, int gIndex,
        System.Numerics.Vector<uint> mBits, System.Numerics.Vector<uint> vBits, Bf16AdamCoefficients<float> k,
        bool decoupled, bool coupled,
        out System.Numerics.Vector<float> mNew, out System.Numerics.Vector<float> vNew)
    {
        var pv = new System.Numerics.Vector<float>(p, pIndex);
        if (decoupled) pv *= k.DecoupledDecayFactor;
        var gv = new System.Numerics.Vector<float>(g, gIndex);
        if (coupled) gv += pv * k.CoupledDecay;
        mNew = SimdVector.AsVectorSingle(SimdVector.ShiftLeft(mBits, 16)) * k.Beta1 + gv * k.OneMinusBeta1;
        vNew = SimdVector.AsVectorSingle(SimdVector.ShiftLeft(vBits, 16)) * k.Beta2 + gv * gv * k.OneMinusBeta2;
        var denom = SimdVector.SquareRoot(vNew / new System.Numerics.Vector<float>(k.BiasCorrection2))
            + new System.Numerics.Vector<float>(k.Epsilon);
        (pv - mNew / new System.Numerics.Vector<float>(k.BiasCorrection1) / denom * k.LearningRate).CopyTo(p, pIndex);
    }
#endif

    /// <summary>The fused BF16 Adam pass over elements [start, start + count) of a double parameter.</summary>
    internal static void Bf16AdamRange(double[] p, int pO, double[] g, int gO, ushort[] m, ushort[] v,
        int start, int count, Bf16AdamCoefficients<double> k)
    {
        int end = start + count;
        bool decoupled = k.DecoupledDecayFactor != 1.0;
        bool coupled = k.CoupledDecay != 0.0;
        for (int i = start; i < end; i++)
        {
            double pi = p[pO + i];
            if (decoupled) pi *= k.DecoupledDecayFactor;
            double gi = g[gO + i];
            if (coupled) gi += pi * k.CoupledDecay;
            double mi = BitConverterHelper.Bf16BitsToFloat(m[i]) * k.Beta1 + gi * k.OneMinusBeta1;
            double vi = BitConverterHelper.Bf16BitsToFloat(v[i]) * k.Beta2 + gi * gi * k.OneMinusBeta2;
            m[i] = BitConverterHelper.FloatToBf16Bits((float)mi);
            v[i] = BitConverterHelper.FloatToBf16Bits((float)vi);
            double denom = Math.Sqrt(vi / k.BiasCorrection2) + k.Epsilon;
            p[pO + i] = pi - mi / k.BiasCorrection1 / denom * k.LearningRate;
        }
    }

    private void EnsureFullPrecisionMomentsForGpu(
        Tensor<T> param,
        Tensor<float> pFloat,
        QuantizedTapeState state,
        out Tensor<float> mFloat,
        out Tensor<float> vFloat)
    {
        Tensor<T> mRef;
        if (state.MFullPrecision is null)
        {
            var createdM = GpuOptimizer.CreateStateTensor(pFloat._shape);
            mRef = Unsafe.As<Tensor<float>, Tensor<T>>(ref createdM);
            state.MFullPrecision = mRef;
        }
        else if (!state.MFullPrecision._shape.SequenceEqual(param._shape))
        {
            mRef = ShapeMomentLike(state.MFullPrecision, param._shape);
            state.MFullPrecision = mRef;
        }
        else
        {
            mRef = state.MFullPrecision;
        }

        Tensor<T> vRef;
        if (state.VFullPrecision is null)
        {
            var createdV = GpuOptimizer.CreateStateTensor(pFloat._shape);
            vRef = Unsafe.As<Tensor<float>, Tensor<T>>(ref createdV);
            state.VFullPrecision = vRef;
        }
        else if (!state.VFullPrecision._shape.SequenceEqual(param._shape))
        {
            vRef = ShapeMomentLike(state.VFullPrecision, param._shape);
            state.VFullPrecision = vRef;
        }
        else
        {
            vRef = state.VFullPrecision;
        }

        mFloat = Unsafe.As<Tensor<T>, Tensor<float>>(ref mRef);
        vFloat = Unsafe.As<Tensor<T>, Tensor<float>>(ref vRef);
    }

    private bool TryStepParameterOnGpu(
        DirectGpuTensorEngine gpuEngine,
        Tensor<T> param,
        Tensor<T> grad,
        QuantizedTapeState state,
        float lr,
        float beta1,
        float beta2,
        float epsilon,
        float biasCorrection1,
        float biasCorrection2,
        float weightDecay,
        bool decoupledWeightDecay)
    {
        if (gpuEngine.GetBackend() is not { } gpuBackend)
        {
            return false;
        }

        var pFloat = Unsafe.As<Tensor<T>, Tensor<float>>(ref param);
        var gFloat = Unsafe.As<Tensor<T>, Tensor<float>>(ref grad);

        if (_options.UseBFloat16MomentStorage)
        {
            if (state.GpuMBf16 is null || state.GpuVBf16 is null)
            {
                if (!GpuOptimizer.TryAllocBf16MomentState(pFloat.Length, out state.GpuMBf16, out state.GpuVBf16))
                    return false;
            }

            if ((state.HostRestored || state.HostDirty)
                && state.GpuMBf16 is { } gpuMBf16 && state.GpuVBf16 is { } gpuVBf16
                && state.MBf16 is not null && state.VBf16 is not null)
            {
                UploadUShortMomentsToGpu(gpuBackend, gpuMBf16, state.MBf16);
                UploadUShortMomentsToGpu(gpuBackend, gpuVBf16, state.VBf16);
                state.HostRestored = false;
                state.HostDirty = false;
            }

            if (!TryExecuteGpuAdamBf16Step(
                gpuEngine, gpuBackend, param, pFloat, gFloat,
                state.GpuMBf16, state.GpuVBf16,
                lr, beta1, beta2, epsilon, weightDecay, _tapeStep, decoupledWeightDecay))
            {
                return false;
            }

            state.GpuBackend = gpuBackend;
            state.GpuDirty = true;
            return true;
        }

        if (state.FullPrecisionMoments)
        {
            EnsureFullPrecisionMomentsForGpu(param, pFloat, state, out var mFloat, out var vFloat);
            return TryExecuteGpuAdamOrAdamWStep(
                gpuEngine, gpuBackend, param, pFloat, gFloat, mFloat, vFloat,
                lr, beta1, beta2, epsilon, weightDecay, _tapeStep, decoupledWeightDecay);
        }

        bool canUseGpu8Bit = _options.CompressBothMoments
            && _options.QuantizationPercentile >= 100.0
            && !_options.UseStochasticRounding
            && (_options.FullPrecisionUpdateFrequency <= 0 || (_tapeStep % _options.FullPrecisionUpdateFrequency) != 0);
        if (!canUseGpu8Bit)
            return false;

        if (state.GpuMQuantized is null || state.GpuVQuantized is null
            || state.GpuMScales is null || state.GpuVScales is null)
        {
            if (!GpuOptimizer.TryAllocAdam8BitState(
                pFloat.Length, _options.BlockSize,
                out state.GpuMQuantized, out state.GpuVQuantized,
                out state.GpuMScales, out state.GpuVScales))
            {
                return false;
            }
        }

        if ((state.HostRestored || state.HostDirty)
            && state.MQuantized is { } hostMQ && state.VQuantized is { } hostVQ
            && state.MScales is { } hostMScales && state.VScales is { } hostVScales
            && state.GpuMQuantized is { } devMQ && state.GpuVQuantized is { } devVQ)
        {
            Upload8BitMomentsToGpu(gpuBackend, state, hostMQ, hostVQ, hostMScales, hostVScales, devMQ, devVQ);
            state.HostRestored = false;
            state.HostDirty = false;
        }

        if (!TryExecuteGpuAdam8BitStep(
            gpuEngine, gpuBackend, param, pFloat, gFloat,
            state.GpuMQuantized, state.GpuVQuantized, state.GpuMScales, state.GpuVScales,
            lr, beta1, beta2, epsilon, biasCorrection1, biasCorrection2, _options.BlockSize,
            weightDecay, decoupledWeightDecay))
        {
            return false;
        }

        state.GpuBackend = gpuBackend;
        state.GpuDirty = true;
        return true;
    }

    private static void UploadUShortMomentsToGpu(IDirectGpuBackend backend, IGpuBuffer target, ushort[] values)
    {
        var bytes = new byte[checked(values.Length * sizeof(ushort))];
        Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length);
        backend.UploadByteBuffer(target, bytes);
    }

    private static void Upload8BitMomentsToGpu(
        IDirectGpuBackend backend,
        QuantizedTapeState state,
        Vector<byte> hostMQuantized,
        Vector<byte> hostVQuantized,
        Vector<double> hostMScales,
        Vector<double> hostVScales,
        IGpuBuffer gpuMQuantized,
        IGpuBuffer gpuVQuantized)
    {
        int len = state.Length;
        var mBytes = hostMQuantized.AsSpan().Slice(0, len).ToArray();
        var vBytes = hostVQuantized.AsSpan().Slice(0, len).ToArray();
        backend.UploadByteBuffer(gpuMQuantized, mBytes);
        backend.UploadByteBuffer(gpuVQuantized, vBytes);

        int nb = state.NumBlocks;
        var mScales = new float[nb];
        var vScales = new float[nb];
        var mScalesSrc = hostMScales.AsSpan();
        var vScalesSrc = hostVScales.AsSpan();
        for (int b = 0; b < nb; b++)
        {
            mScales[b] = (float)mScalesSrc[b];
            vScales[b] = (float)vScalesSrc[b];
        }

        if (state.GpuMScales is { } existingMScales && existingMScales.Handle != IntPtr.Zero && existingMScales.Size == nb)
        {
            backend.UploadBufferInPlace(mScales, existingMScales);
        }
        else
        {
            GpuOptimizer.FreeGpuBuffer(state.GpuMScales);
            state.GpuMScales = backend.AllocateBuffer(mScales);
        }

        if (state.GpuVScales is { } existingVScales && existingVScales.Handle != IntPtr.Zero && existingVScales.Size == nb)
        {
            backend.UploadBufferInPlace(vScales, existingVScales);
        }
        else
        {
            GpuOptimizer.FreeGpuBuffer(state.GpuVScales);
            state.GpuVScales = backend.AllocateBuffer(vScales);
        }
    }

    private static void SyncGpuStateToHost(QuantizedTapeState state)
    {
        if (!state.GpuDirty || state.GpuBackend is not { } backend)
            return;

        if (state.GpuMBf16 is not null && state.GpuVBf16 is not null
            && state.MBf16 is not null && state.VBf16 is not null)
        {
            int byteCount = checked(state.Length * sizeof(ushort));
            var mBytes = backend.DownloadByteBuffer(state.GpuMBf16, byteCount);
            var vBytes = backend.DownloadByteBuffer(state.GpuVBf16, byteCount);
            Buffer.BlockCopy(mBytes, 0, state.MBf16, 0, byteCount);
            Buffer.BlockCopy(vBytes, 0, state.VBf16, 0, byteCount);
        }
        else if (state.GpuMQuantized is not null && state.GpuVQuantized is not null
            && state.GpuMScales is not null && state.GpuVScales is not null
            && state.MQuantized is not null && state.VQuantized is not null
            && state.MScales is not null && state.VScales is not null)
        {
            var mBytes = backend.DownloadByteBuffer(state.GpuMQuantized, state.Length);
            var vBytes = backend.DownloadByteBuffer(state.GpuVQuantized, state.Length);
            mBytes.AsSpan(0, state.Length).CopyTo(state.MQuantized.AsWritableSpan());
            vBytes.AsSpan(0, state.Length).CopyTo(state.VQuantized.AsWritableSpan());
            var mScales = backend.DownloadBuffer(state.GpuMScales);
            var vScales = backend.DownloadBuffer(state.GpuVScales);
            int nb = Math.Min(state.NumBlocks, Math.Min(mScales.Length, vScales.Length));
            var mScalesDst = state.MScales.AsWritableSpan();
            var vScalesDst = state.VScales.AsWritableSpan();
            for (int b = 0; b < nb; b++)
            {
                mScalesDst[b] = mScales[b];
                vScalesDst[b] = vScales[b];
            }
        }

        state.GpuDirty = false;
    }
    /// <summary>
    /// Returns a full-precision moment tensor at <paramref name="shape"/>: zeros on first use, the same values
    /// re-laid out when only the shape changed (element count is guaranteed equal by the caller's length check).
    /// </summary>
    private Tensor<T> ShapeMomentLike(Tensor<T>? moment, int[] shape)
    {
        if (moment is null) return new Tensor<T>(shape);
        if (moment._shape.SequenceEqual(shape)) return moment;
        var rebuilt = new Tensor<T>(shape);
        moment.AsSpan().CopyTo(rebuilt.AsWritableSpan());
        return rebuilt;
    }

    /// <summary>
    /// Allocates a freshly-zeroed <see cref="QuantizedTapeState"/> sized for a
    /// parameter tensor of the given length. Block count is derived from
    /// <see cref="Adam8BitOptimizerOptions{T,TInput,TOutput}.BlockSize"/>; each
    /// block carries its own scale so per-block magnitude variation doesn't get
    /// crushed into a single global scale.
    /// </summary>
    private QuantizedTapeState AllocateTapeState(int paramLength)
    {
        if (_options.UseBFloat16MomentStorage)
        {
            // BF16 moments: 2 bytes/element, zero-initialized (BF16 0x0000 == +0.0), no scales/blocks.
            return new QuantizedTapeState
            {
                Length = paramLength,
                NumBlocks = 0,
                MBf16 = new ushort[paramLength],
                VBf16 = new ushort[paramLength],
            };
        }

        if (paramLength < _options.Min8BitSize)
        {
            return new QuantizedTapeState
            {
                Length = paramLength,
                NumBlocks = 0,
                FullPrecisionMoments = true,
            };
        }

        int blockSize = _options.BlockSize;
        int numBlocks = (paramLength + blockSize - 1) / blockSize;

        var state = new QuantizedTapeState
        {
            Length = paramLength,
            NumBlocks = numBlocks,
            VQuantized = new Vector<byte>(paramLength),
            VScales = new Vector<double>(numBlocks),
        };
        // v starts at zero. Unsigned byte 0 maps to the zero quantization
        // bucket, so default-init is correct.
        state.VScales.Fill(1.0);

        if (_options.CompressBothMoments)
        {
            state.MQuantized = new Vector<byte>(paramLength);
            state.MScales = new Vector<double>(numBlocks);
            // m starts at zero: the signed dynamic codebook's zero entry.
            state.MQuantized.Fill(DynamicQuantizationMap.SignedZeroIndex);
            state.MScales.Fill(1.0);
        }
        else
        {
            // Full-precision m allocated on first Step iteration once the
            // parameter's shape is observed.
            state.MFullPrecision = null;
        }

        return state;
    }

    /// <summary>
    /// Block-quantizes a tensor's values into a pre-allocated byte buffer.
    /// Each block of <see cref="Adam8BitOptimizerOptions{T,TInput,TOutput}.BlockSize"/>
    /// elements gets its own scale (max-abs or percentile-based) so per-block
    /// magnitude variation is preserved. Mirrors the legacy
    /// <see cref="Quantize"/> Vector path but works against a Tensor without
    /// requiring shared instance state, so it can run from the tape Step where
    /// many parameters of different sizes coexist.
    /// </summary>
    /// <summary>
    /// Serializes a <see cref="Vector{T}"/> of <see cref="byte"/> to a
    /// <see cref="BinaryWriter"/> in fixed-size chunks rather than allocating
    /// a full-size scratch <c>byte[]</c>. For a 300 M-parameter checkpoint
    /// the previous implementation doubled resident quantized state during
    /// the copy (300 MB live + 300 MB scratch = 600 MB peak); the chunked
    /// path caps the scratch overhead at <see cref="ChunkBytes"/> regardless
    /// of vector length.
    /// </summary>
    private const int ChunkBytes = 64 * 1024;
    private static void WriteVectorBytesChunked(BinaryWriter writer, Vector<byte> v)
    {
        int total = v.Length;
        if (total == 0) return;
        var chunk = new byte[Math.Min(total, ChunkBytes)];
        int offset = 0;
        while (offset < total)
        {
            int n = Math.Min(chunk.Length, total - offset);
            v.AsSpan().Slice(offset, n).CopyTo(chunk);
            writer.Write(chunk, 0, n);
            offset += n;
        }
    }

    private void QuantizeTensor(Tensor<T> values, Vector<byte> quantized, Vector<double> scales, int numBlocks, bool isSigned)
    {
        int blockSize = _options.BlockSize;
        int totalLength = values.Length;

        // Blocks are independent — parallelize over them (grain-gated for small
        // tensors). The percentile path needs a per-block sort scratch; rather
        // than allocate one List per block (the dominant allocator hotspot at
        // foundation scale), each worker lazily rents ONE ArrayPool buffer via
        // localInit and reuses it across the blocks it processes, returning it in
        // localFinally. Stochastic rounding uses the thread-safe per-thread RNG.
        CpuParallelSettings.ParallelForOrSerial<double[]?>(
            0, numBlocks, (long)totalLength,
            () => null,
            (b, _, rentedBuffer) =>
            {
                int blockStart = b * blockSize;
                int blockEnd = Math.Min(blockStart + blockSize, totalLength);

                double maxAbs = 0;
                if (_options.QuantizationPercentile >= 100)
                {
                    for (int i = blockStart; i < blockEnd; i++)
                    {
                        double val = Math.Abs(NumOps.ToDouble(values[i]));
                        if (val > maxAbs) maxAbs = val;
                    }
                }
                else
                {
                    int blockLen = blockEnd - blockStart;
                    rentedBuffer ??= System.Buffers.ArrayPool<double>.Shared.Rent(blockSize);
                    for (int i = 0; i < blockLen; i++)
                        rentedBuffer[i] = Math.Abs(NumOps.ToDouble(values[blockStart + i]));
                    Array.Sort(rentedBuffer, 0, blockLen);
                    int percentileIdx = (int)((blockLen - 1) * _options.QuantizationPercentile / 100.0);
                    maxAbs = rentedBuffer[percentileIdx];
                }

                // Block-wise dynamic quantization (Dettmers et al., ICLR 2022): the scale is the block absmax (or the configured
                // percentile) and each value is stored as its nearest dynamic-codebook entry. Linear absmax quantization rounded
                // every second moment below ~1/510 of its block maximum to zero, collapsing Adam's denominator to epsilon.
                double scale = DynamicQuantizationMap.Scale(maxAbs);
                scales[b] = scale;
                double[] code = isSigned ? DynamicQuantizationMap.Signed : DynamicQuantizationMap.Unsigned;

                for (int i = blockStart; i < blockEnd; i++)
                {
                    double value = NumOps.ToDouble(values[i]);
                    quantized[i] = _options.UseStochasticRounding
                        ? DynamicQuantizationMap.EncodeStochastic(value, scale, code, RandomHelper.ThreadSafeRandom.NextDouble())
                        : DynamicQuantizationMap.Encode(value, scale, code);
                }

                return rentedBuffer;
            },
            rentedBuffer =>
            {
                if (rentedBuffer is not null)
                    System.Buffers.ArrayPool<double>.Shared.Return(rentedBuffer);
            });
    }

    /// <summary>
    /// Block-dequantizes an 8-bit byte buffer into a freshly-allocated tensor
    /// of the supplied shape. The transient tensor is intended to be consumed
    /// by Adam's compute path within a single Step iteration and then released
    /// to the engine arena.
    /// </summary>
    private Tensor<T> DequantizeTensor(Vector<byte> quantized, Vector<double> scales, int[] paramShape, int numBlocks, bool isSigned)
    {
        var result = new Tensor<T>(paramShape);
        int blockSize = _options.BlockSize;
        int totalLength = result.Length;
        // Blocks are independent — parallelize (grain-gated for small tensors).
        CpuParallelSettings.ParallelForOrSerial(0, numBlocks, (long)totalLength, b =>
        {
            int blockStart = b * blockSize;
            int blockEnd = Math.Min(blockStart + blockSize, totalLength);
            double scale = scales[b];
            double[] code = isSigned ? DynamicQuantizationMap.Signed : DynamicQuantizationMap.Unsigned;

            for (int i = blockStart; i < blockEnd; i++)
            {
                result[i] = NumOps.FromDouble(DynamicQuantizationMap.Decode(quantized[i], scale, code));
            }
        });
        return result;
    }

    /// <summary>
    /// Expands a BF16 (2 bytes/element) moment buffer into a freshly-allocated full-precision tensor of
    /// the given shape. Transient — consumed within a single Step iteration and released to the arena.
    /// </summary>
    private Tensor<T> Bf16ToTensor(ushort[] bf16, int[] paramShape)
    {
        var result = new Tensor<T>(paramShape);
        int length = result.Length;
        // Raw-array dequant (no Tensor/Vector indexer, no NumOps dispatch on the float fast path).
        // Profiled as ~half the NN-training managed hot path (ViT) before this; the typeof(T) branch
        // folds at JIT. BF16→float is a pure widening, no scale.
        var dst = result.GetCpuData();
        if (typeof(T) == typeof(float))
        {
            var f = (float[])(object)dst;
            // Chunked range loop (not per-element delegate) so the inner loop is tight and can run a
            // SIMD bulk widen on NET7+. Bit-identical to BitConverterHelper.Bf16BitsToFloat (the scalar
            // tail uses it directly, and the SIMD body reproduces the same high-16-bits placement).
            CpuParallelSettings.ParallelForChunks(length, Bf16BulkChunkGrain, (chunkStart, chunkCount) =>
            {
                int i = chunkStart;
                int chunkEnd = chunkStart + chunkCount;
#if NET7_0_OR_GREATER
                i = ConvertBf16ToFloatSimd(bf16, f, chunkStart, chunkCount);
#endif
                for (; i < chunkEnd; i++)
                    f[i] = BitConverterHelper.Bf16BitsToFloat(bf16[i]);
            });
        }
        else
        {
            CpuParallelSettings.ParallelForOrSerial(0, length, (long)length, i => dst[i] = NumOps.FromDouble(BitConverterHelper.Bf16BitsToFloat(bf16[i])));
        }
        return result;
    }

    /// <summary>
    /// Packs a full-precision tensor's values back into a pre-allocated BF16 (2 bytes/element) buffer
    /// with round-to-nearest-even. BF16 keeps the float32 exponent, so no scale factor is needed.
    /// </summary>
    private void TensorToBf16(Tensor<T> values, ushort[] bf16)
    {
        int length = values.Length;
        // Raw-array quant (no Tensor/Vector indexer, no NumOps dispatch on the float fast path).
        var src = values.GetCpuData();
        if (typeof(T) == typeof(float))
        {
            var f = (float[])(object)src;
            // Chunked range loop + SIMD bulk round-to-nearest-even on NET7+. Bit-identical to
            // BitConverterHelper.FloatToBf16Bits (the scalar tail calls it; the SIMD body reproduces
            // the same RNE add + NaN-preserving path lane-for-lane).
            CpuParallelSettings.ParallelForChunks(length, Bf16BulkChunkGrain, (chunkStart, chunkCount) =>
            {
                int i = chunkStart;
                int chunkEnd = chunkStart + chunkCount;
#if NET7_0_OR_GREATER
                i = ConvertFloatToBf16Simd(f, bf16, chunkStart, chunkCount);
#endif
                for (; i < chunkEnd; i++)
                    bf16[i] = BitConverterHelper.FloatToBf16Bits(f[i]);
            });
        }
        else
        {
            CpuParallelSettings.ParallelForOrSerial(0, length, (long)length, i => bf16[i] = BitConverterHelper.FloatToBf16Bits((float)NumOps.ToDouble(src[i])));
        }
    }

    /// <summary>
    /// Minimum elements per parallel chunk for the BF16 bulk conversions. Below this the work runs
    /// serially (single chunk); above it the work is split across cores, and within each chunk the
    /// inner loop runs a SIMD bulk convert (NET7+) followed by a scalar tail.
    /// </summary>
    private const int Bf16BulkChunkGrain = 8192;

#if NET7_0_OR_GREATER
    /// <summary>
    /// SIMD bulk float→BF16 with round-to-nearest-even, bit-identical to
    /// <see cref="BitConverterHelper.FloatToBf16Bits(float)"/>. Processes whole <see cref="Vector{T}"/>
    /// blocks in <paramref name="src"/>[<paramref name="start"/>, start+count); returns the first index
    /// not covered (the caller finishes the &lt; one-vector tail with the scalar helper).
    /// </summary>
    private static int ConvertFloatToBf16Simd(float[] src, ushort[] dst, int start, int count)
    {
        int laneU = System.Numerics.Vector<uint>.Count;        // == Vector<float>.Count
        int stride = System.Numerics.Vector<ushort>.Count;     // == 2 * laneU ushorts produced per iteration
        var c7fff = new System.Numerics.Vector<uint>(0x7FFFu);
        var cInf = new System.Numerics.Vector<uint>(0x7F800000u);
        var cAbs = new System.Numerics.Vector<uint>(0x7FFFFFFFu);
        var cNan = new System.Numerics.Vector<uint>(0x0040u);
        var cOne = new System.Numerics.Vector<uint>(1u);
        int i = start;
        int end = start + count;
        for (; i + stride <= end; i += stride)
        {
            System.Numerics.Vector<uint> lo = FloatLaneToBf16(new System.Numerics.Vector<float>(src, i), c7fff, cInf, cAbs, cNan, cOne);
            System.Numerics.Vector<uint> hi = FloatLaneToBf16(new System.Numerics.Vector<float>(src, i + laneU), c7fff, cInf, cAbs, cNan, cOne);
            SimdVector.Narrow(lo, hi).CopyTo(dst, i);
        }
        return i;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static System.Numerics.Vector<uint> FloatLaneToBf16(System.Numerics.Vector<float> value,
        System.Numerics.Vector<uint> c7fff, System.Numerics.Vector<uint> cInf,
        System.Numerics.Vector<uint> cAbs, System.Numerics.Vector<uint> cNan, System.Numerics.Vector<uint> cOne)
    {
        System.Numerics.Vector<uint> bits = SimdVector.AsVectorUInt32(value);
        System.Numerics.Vector<uint> high = SimdVector.ShiftRightLogical(bits, 16);
        System.Numerics.Vector<uint> isNan = SimdVector.GreaterThan(bits & cAbs, cInf);   // (bits & 0x7FFFFFFF) > 0x7F800000
        System.Numerics.Vector<uint> nanResult = high | cNan;                              // (bits>>16) | 0x40
        System.Numerics.Vector<uint> lsb = high & cOne;                                    // (bits>>16) & 1
        System.Numerics.Vector<uint> rounded = SimdVector.ShiftRightLogical(bits + c7fff + lsb, 16);
        // Narrow takes the low 16 bits, matching the scalar (ushort) truncation.
        return SimdVector.ConditionalSelect(isNan, nanResult, rounded);
    }

    /// <summary>
    /// SIMD bulk BF16→float (pure widening, bit-identical to
    /// <see cref="BitConverterHelper.Bf16BitsToFloat(ushort)"/>). Returns the first index not covered.
    /// </summary>
    private static int ConvertBf16ToFloatSimd(ushort[] src, float[] dst, int start, int count)
    {
        int laneU = System.Numerics.Vector<uint>.Count;
        int stride = System.Numerics.Vector<ushort>.Count;
        int i = start;
        int end = start + count;
        for (; i + stride <= end; i += stride)
        {
            SimdVector.Widen(new System.Numerics.Vector<ushort>(src, i), out System.Numerics.Vector<uint> lo, out System.Numerics.Vector<uint> hi);
            SimdVector.AsVectorSingle(SimdVector.ShiftLeft(lo, 16)).CopyTo(dst, i);
            SimdVector.AsVectorSingle(SimdVector.ShiftLeft(hi, 16)).CopyTo(dst, i + laneU);
        }
        return i;
    }

    /// <summary>
    /// Test-only hook: runs the exact production float→BF16→float path (SIMD block + scalar tail) over
    /// whole arrays so a unit test can assert bit-identity against the scalar
    /// <see cref="BitConverterHelper"/> reference. Not part of the optimizer's runtime behavior.
    /// </summary>
    internal static void Bf16RoundTripForTest(float[] src, ushort[] bf16, float[] back)
    {
        int i = ConvertFloatToBf16Simd(src, bf16, 0, src.Length);
        for (; i < src.Length; i++)
            bf16[i] = BitConverterHelper.FloatToBf16Bits(src[i]);
        int j = ConvertBf16ToFloatSimd(bf16, back, 0, bf16.Length);
        for (; j < bf16.Length; j++)
            back[j] = BitConverterHelper.Bf16BitsToFloat(bf16[j]);
    }
#endif

    /// <summary>
    /// Updates the adaptive parameters of the optimizer based on the current and previous optimization steps.
    /// </summary>
    protected override void UpdateAdaptiveParameters(OptimizationStepData<T, TInput, TOutput> currentStepData, OptimizationStepData<T, TInput, TOutput> previousStepData)
    {
        base.UpdateAdaptiveParameters(currentStepData, previousStepData);

        if (_options.UseAdaptiveLearningRate)
        {
            CurrentLearningRate = MathHelper.Max(NumOps.FromDouble(_options.MinLearningRate),
                MathHelper.Min(NumOps.FromDouble(_options.MaxLearningRate), CurrentLearningRate));
        }

        if (_options.UseAdaptiveBetas)
        {
            _currentBeta1 = MathHelper.Max(NumOps.FromDouble(_options.MinBeta1),
                MathHelper.Min(NumOps.FromDouble(_options.MaxBeta1), _currentBeta1));
            _currentBeta2 = MathHelper.Max(NumOps.FromDouble(_options.MinBeta2),
                MathHelper.Min(NumOps.FromDouble(_options.MaxBeta2), _currentBeta2));
        }
    }

    /// <summary>
    /// Updates the current solution using the 8-bit Adam update rule.
    /// </summary>
    protected override IFullModel<T, TInput, TOutput> UpdateSolution(IFullModel<T, TInput, TOutput> currentSolution, Vector<T> gradient)
    {
        // #1413 CONSOLIDATION: NN solutions go through base.UpdateSolution
        // which synthesizes a TapeStepContext and delegates to Step
        // (one source of truth, matches PyTorch/TF/JAX). Non-NN solutions
        // (regression, clustering, classical models) keep the legacy
        // flat-vector path below for backward compatibility.
        if (currentSolution is AiDotNet.Interfaces.INeuralNetwork<T>)
        {
            return base.UpdateSolution(currentSolution, gradient);
        }
        var parameters = InterfaceGuard.Parameterizable(currentSolution).GetParameters();

        if (_mQuantized == null && _mFullPrecision == null)
        {
            InitializeQuantizedState(parameters.Length);
        }

        // Dequantize current moment estimates
        bool fullPrecisionMoments = _vFullPrecision is not null;
        Vector<T> m;
        Vector<T> v;
        if (fullPrecisionMoments)
        {
            m = RequireMoment(_mFullPrecision, nameof(_mFullPrecision));
            v = RequireMoment(_vFullPrecision, nameof(_vFullPrecision));
        }
        else
        {
            m = _options.CompressBothMoments
                ? Dequantize(RequireMoment(_mQuantized, nameof(_mQuantized)), RequireMoment(_mScales, nameof(_mScales)), isSigned: true)
                : RequireMoment(_mFullPrecision, nameof(_mFullPrecision));
            v = Dequantize(RequireMoment(_vQuantized, nameof(_vQuantized)), RequireMoment(_vScales, nameof(_vScales)), isSigned: false);
        }

        // Compute Adam update using full precision
        T beta1 = _currentBeta1;
        T beta2 = _currentBeta2;
        T oneMinusBeta1 = NumOps.Subtract(NumOps.One, beta1);
        T oneMinusBeta2 = NumOps.Subtract(NumOps.One, beta2);
        T biasCorrection1 = NumOps.Subtract(NumOps.One, NumOps.Power(beta1, NumOps.FromDouble(_t)));
        T biasCorrection2 = NumOps.Subtract(NumOps.One, NumOps.Power(beta2, NumOps.FromDouble(_t)));
        T epsilon = NumOps.FromDouble(_options.Epsilon);

        // Update biased first moment: m = beta1 * m + (1 - beta1) * gradient
        var mScaled = (Vector<T>)Engine.Multiply(m, beta1);
        var gradScaled = (Vector<T>)Engine.Multiply(gradient, oneMinusBeta1);
        m = (Vector<T>)Engine.Add(mScaled, gradScaled);

        // Update biased second moment: v = beta2 * v + (1 - beta2) * gradient^2
        var gradSquared = (Vector<T>)Engine.Multiply(gradient, gradient);
        var vScaled = (Vector<T>)Engine.Multiply(v, beta2);
        var gradSquaredScaled = (Vector<T>)Engine.Multiply(gradSquared, oneMinusBeta2);
        v = (Vector<T>)Engine.Add(vScaled, gradSquaredScaled);

        // Re-quantize the updated moments
        if (fullPrecisionMoments)
        {
            _mFullPrecision = m;
            _vFullPrecision = v;
        }
        else
        {
            if (_options.CompressBothMoments)
            {
                Quantize(m, RequireMoment(_mQuantized, nameof(_mQuantized)), RequireMoment(_mScales, nameof(_mScales)), isSigned: true);
            }
            else
            {
                _mFullPrecision = m;
            }
            Quantize(v, RequireMoment(_vQuantized, nameof(_vQuantized)), RequireMoment(_vScales, nameof(_vScales)), isSigned: false);
        }

        // Compute bias-corrected first moment: mHat = m / (1 - beta1^t)
        var mHat = (Vector<T>)Engine.Divide(m, biasCorrection1);

        // Compute bias-corrected second moment: vHat = v / (1 - beta2^t)
        var vHat = (Vector<T>)Engine.Divide(v, biasCorrection2);

        // Compute update: update = learningRate * mHat / (sqrt(vHat) + epsilon)
        var vHatSqrt = (Vector<T>)Engine.Sqrt(vHat);
        var epsilonVec = Vector<T>.CreateDefault(vHatSqrt.Length, epsilon);
        var denominator = (Vector<T>)Engine.Add(vHatSqrt, epsilonVec);
        var updateDiv = (Vector<T>)Engine.Divide(mHat, denominator);
        var update = (Vector<T>)Engine.Multiply(updateDiv, CurrentLearningRate);

        // Apply update: parameters = parameters - update
        var updatedParams = (Vector<T>)Engine.Subtract(parameters, update);

        return InterfaceGuard.Parameterizable(currentSolution).WithParameters(updatedParams);
    }

    /// <summary>
    /// Updates a vector of parameters using the 8-bit Adam optimization algorithm.
    /// </summary>
    public override Vector<T> UpdateParameters(Vector<T> parameters, Vector<T> gradient)
    {
        if (parameters.Length != gradient.Length)
        {
            throw new ArgumentException(
                $"Parameter vector length ({parameters.Length}) must match gradient vector length ({gradient.Length}).",
                nameof(gradient));
        }

        if (_mQuantized == null && _mFullPrecision == null || _parameterLength != parameters.Length)
        {
            InitializeQuantizedState(parameters.Length);
            _t = 0;
        }

        _t++;

        T beta1 = _currentBeta1;
        T beta2 = _currentBeta2;
        T oneMinusBeta1 = NumOps.Subtract(NumOps.One, beta1);
        T oneMinusBeta2 = NumOps.Subtract(NumOps.One, beta2);
        T epsilon = NumOps.FromDouble(_options.Epsilon);
        double beta1Double = Convert.ToDouble(beta1);
        double beta2Double = Convert.ToDouble(beta2);
        T biasCorrection1 = NumOps.FromDouble(1 - Math.Pow(beta1Double, _t));
        T biasCorrection2 = NumOps.FromDouble(1 - Math.Pow(beta2Double, _t));

        var updatedParameters = new Vector<T>(parameters.Length, skipZeroInit: true);
        var parameterSpan = parameters.AsSpan();
        var gradientSpan = gradient.AsSpan();
        var updatedSpan = updatedParameters.AsWritableSpan();

        if (_vFullPrecision is not null)
        {
            // Below Min8BitSize: plain Adam on full-precision moments.
            var engine = Engine;
            var gradientTensor = gradient.AsTensor();
            var mState = RequireMoment(_mFullPrecision, nameof(_mFullPrecision)).AsTensor();
            var vState = _vFullPrecision.AsTensor();
            var mNew = engine.TensorAddScaled(mState, gradientTensor, beta1, oneMinusBeta1);
            var vNew = engine.TensorAdd(
                engine.TensorMultiplyScalar(vState, beta2),
                engine.TensorMultiplyScalar(engine.TensorMultiply(gradientTensor, gradientTensor), oneMinusBeta2));
            engine.TensorCopy(mNew, mState);
            engine.TensorCopy(vNew, vState);
            var fullDenominator = engine.TensorAddScalar(
                engine.TensorSqrt(engine.TensorDivideScalar(vNew, biasCorrection2)), epsilon);
            var fullUpdate = engine.TensorMultiplyScalar(
                engine.TensorDivide(engine.TensorDivideScalar(mNew, biasCorrection1), fullDenominator), CurrentLearningRate);
            return engine.TensorSubtract(parameters.AsTensor(), fullUpdate).AsVector();
        }
        // Resolved once, outside the per-element loop. The quantized first moment exists only when both moments are
        // compressed; otherwise m lives in _mFullPrecision.
        Vector<byte>? mQuantizedState = _options.CompressBothMoments ? RequireMoment(_mQuantized, nameof(_mQuantized)) : null;
        Vector<double>? mScaleState = _options.CompressBothMoments ? RequireMoment(_mScales, nameof(_mScales)) : null;
        var vQuantizedState = RequireMoment(_vQuantized, nameof(_vQuantized));
        var vScaleState = RequireMoment(_vScales, nameof(_vScales));
        Span<T> fullPrecisionMSpan = mQuantizedState is not null
            ? Span<T>.Empty
            : RequireMoment(_mFullPrecision, nameof(_mFullPrecision)).AsWritableSpan();
        int blockSize = _options.BlockSize;

        T[] mBlock = ArrayPool<T>.Shared.Rent(blockSize);
        T[] vBlock = ArrayPool<T>.Shared.Rent(blockSize);
        double[] absoluteValues = ArrayPool<double>.Shared.Rent(blockSize);
        try
        {
            for (int block = 0; block < _numBlocks; block++)
            {
                int blockStart = block * blockSize;
                int blockLength = Math.Min(blockSize, parameters.Length - blockStart);
                double oldMScale = mScaleState is not null ? mScaleState[block] : 0.0;
                double oldVScale = vScaleState[block];

                for (int j = 0; j < blockLength; j++)
                {
                    int i = blockStart + j;
                    T g = gradientSpan[i];
                    T oldM = mQuantizedState is not null
                        ? NumOps.FromDouble(DynamicQuantizationMap.Decode(mQuantizedState[i], oldMScale, DynamicQuantizationMap.Signed))
                        : fullPrecisionMSpan[i];
                    T oldV = NumOps.FromDouble(DynamicQuantizationMap.Decode(vQuantizedState[i], oldVScale, DynamicQuantizationMap.Unsigned));
                    T newM = NumOps.Add(
                        NumOps.Multiply(beta1, oldM),
                        NumOps.Multiply(oneMinusBeta1, g));
                    T newV = NumOps.Add(
                        NumOps.Multiply(beta2, oldV),
                        NumOps.Multiply(oneMinusBeta2, NumOps.Multiply(g, g)));

                    mBlock[j] = newM;
                    vBlock[j] = newV;
                    if (!_options.CompressBothMoments)
                    {
                        fullPrecisionMSpan[i] = newM;
                    }

                    T mHat = NumOps.Divide(newM, biasCorrection1);
                    T vHat = NumOps.Divide(newV, biasCorrection2);
                    T denominator = NumOps.Add(NumOps.Sqrt(vHat), epsilon);
                    T update = NumOps.Multiply(
                        CurrentLearningRate,
                        NumOps.Divide(mHat, denominator));
                    updatedSpan[i] = NumOps.Subtract(parameterSpan[i], update);
                }

                if (mQuantizedState is not null && mScaleState is not null)
                {
                    QuantizeBlock(mBlock, blockLength, blockStart, block, mQuantizedState, mScaleState, true, absoluteValues);
                }
                QuantizeBlock(vBlock, blockLength, blockStart, block, vQuantizedState, vScaleState, false, absoluteValues);
            }
        }
        finally
        {
            ArrayPool<T>.Shared.Return(mBlock, clearArray: true);
            ArrayPool<T>.Shared.Return(vBlock, clearArray: true);
            ArrayPool<double>.Shared.Return(absoluteValues);
        }

        return updatedParameters;
    }

    private void QuantizeBlock(
        T[] values,
        int count,
        int targetOffset,
        int block,
        Vector<byte> quantized,
        Vector<double> scales,
        bool isSigned,
        double[] absoluteValues)
    {
        double maxAbs = 0.0;
        if (_options.QuantizationPercentile >= 100)
        {
            for (int i = 0; i < count; i++)
            {
                double absoluteValue = Math.Abs(NumOps.ToDouble(values[i]));
                if (absoluteValue > maxAbs) maxAbs = absoluteValue;
            }
        }
        else
        {
            for (int i = 0; i < count; i++)
            {
                absoluteValues[i] = Math.Abs(NumOps.ToDouble(values[i]));
            }
            Array.Sort(absoluteValues, 0, count);
            int percentileIndex = (int)((count - 1) * _options.QuantizationPercentile / 100.0);
            maxAbs = absoluteValues[percentileIndex];
        }

        // Block-wise dynamic quantization (Dettmers et al., ICLR 2022): the scale is the block absmax (or the configured
        // percentile) and each value is stored as its nearest dynamic-codebook entry. Linear absmax quantization rounded
        // every second moment below ~1/510 of its block maximum to zero, collapsing Adam's denominator to epsilon.
        double scale = DynamicQuantizationMap.Scale(maxAbs);
        scales[block] = scale;
        double[] code = isSigned ? DynamicQuantizationMap.Signed : DynamicQuantizationMap.Unsigned;

        for (int i = 0; i < count; i++)
        {
            double value = NumOps.ToDouble(values[i]);
            quantized[targetOffset + i] = _options.UseStochasticRounding
                ? DynamicQuantizationMap.EncodeStochastic(value, scale, code, RandomHelper.ThreadSafeRandom.NextDouble())
                : DynamicQuantizationMap.Encode(value, scale, code);
        }
    }

    /// <summary>
    /// Updates a matrix of parameters using the 8-bit Adam optimization algorithm.
    /// </summary>
    public override Matrix<T> UpdateParameters(Matrix<T> parameters, Matrix<T> gradient)
    {
        int totalSize = parameters.Rows * parameters.Columns;

        // Flatten matrix to vector
        var paramVec = parameters.ToRowVector();
        var gradVec = gradient.ToRowVector();

        // Update using vector method
        var updatedVec = UpdateParameters(paramVec, gradVec);

        // Unflatten vector back to matrix
        var updatedMatrix = new Matrix<T>(parameters.Rows, parameters.Columns);
        updatedVec.AsSpan().CopyTo(updatedMatrix.AsWritableSpan());

        return updatedMatrix;
    }

    /// <summary>
    /// Resets the optimizer's internal state.
    /// </summary>
    public override void Reset()
    {
        base.Reset();
        // Legacy flat-state path (Step(IFullModel) / UpdateSolution).
        _mQuantized = null;
        _vQuantized = null;
        _mScales = null;
        _vScales = null;
        _mFullPrecision = null;
        _vFullPrecision = null;
        _t = 0;
        _parameterLength = 0;
        _numBlocks = 0;
        // Tape-state path (Step(TapeStepContext)). Without these clears,
        // a fresh Reset() leaves stale per-parameter moments + bias-
        // correction step counter in place — the next training run
        // would resume from old state instead of cold-starting.
        // Clear BOTH maps under _pendingTapeStatesLock so this reset is atomic
        // with RestorePendingTapeState (which does its pending lookup and the
        // matching _tapeStates insert under the same lock). Otherwise a restore
        // running concurrently could read a pending entry, we clear both maps,
        // and the restore then writes a stale checkpoint moment back into the
        // freshly-reset optimizer.
        lock (_pendingTapeStatesLock)
        {
            foreach (var s in _tapeStates.Values) s.FreeGpuBuffers();
            foreach (var s in _pendingTapeStatesByParameterIndex.Values) s.FreeGpuBuffers();
            _tapeStates.Clear();
            _pendingTapeStatesByParameterIndex.Clear();
        }
        _tapeStep = 0;
    }


    /// <summary>
    /// Gets the current optimizer options.
    /// </summary>
    public override OptimizationAlgorithmOptions<T, TInput, TOutput> GetOptions()
    {
        return _options;
    }

    /// <summary>
    /// Gets the memory usage statistics for this optimizer.
    /// </summary>
    /// <returns>A dictionary containing memory usage information.</returns>
    public Dictionary<string, long> GetMemoryUsage()
    {
        var stats = new Dictionary<string, long>();

        // Quantized state memory
        long quantizedStateMemory = 0;
        if (_mQuantized != null) quantizedStateMemory += _mQuantized.Length;
        if (_vQuantized != null) quantizedStateMemory += _vQuantized.Length;

        // Scaling factors memory (8 bytes per double)
        long scalesMemory = 0;
        if (_mScales != null) scalesMemory += _mScales.Length * 8;
        if (_vScales != null) scalesMemory += _vScales.Length * 8;

        // Type size for T (float = 4 bytes, double = 8 bytes)
        int bytesPerElement = typeof(T) == typeof(float) ? 4 : 8;

        // Full precision state memory (if used)
        long fullPrecisionMemory = 0;
        if (_mFullPrecision != null)
        {
            fullPrecisionMemory += _mFullPrecision.Length * bytesPerElement;
        }
        if (_vFullPrecision != null)
        {
            fullPrecisionMemory += _vFullPrecision.Length * bytesPerElement;
        }

        // Tape-mode state memory: Step(TapeStepContext<T>) writes its
        // per-parameter Adam moments into _tapeStates rather than the
        // legacy flat _m*/_v* fields. After a tape-only run those legacy
        // fields are still null and the dictionary holds the actual byte/
        // scale buffers — which is the resident optimizer memory the
        // 8× saving claim is measured against. Walk the dictionary and
        // attribute each QuantizedTapeState's contribution to the same
        // category (quantized / scales / full-precision) so the
        // saving math stays apples-to-apples regardless of which Step
        // path the optimizer drove.
        long tapeStateCount = 0;
        long tapeParameterLength = 0;
        foreach (var kvp in _tapeStates)
        {
            var tapeState = kvp.Value;
            tapeStateCount++;
            tapeParameterLength += tapeState.Length;
            if (tapeState.MQuantized != null) quantizedStateMemory += tapeState.MQuantized.Length;
            // VQuantized/VScales are null after a BF16 run (UseBFloat16MomentStorage) — the V moment
            // lives in VBf16 instead — so guard the deref to avoid a NullReferenceException, and
            // attribute the BF16 buffers (2 bytes/element, no per-block scales) so the savings math
            // stays correct regardless of which storage mode the run used.
            if (tapeState.VQuantized != null) quantizedStateMemory += tapeState.VQuantized.Length;
            if (tapeState.MScales != null) scalesMemory += tapeState.MScales.Length * 8;
            if (tapeState.VScales != null) scalesMemory += tapeState.VScales.Length * 8;
            if (tapeState.MBf16 != null) quantizedStateMemory += tapeState.MBf16.Length * 2;
            if (tapeState.VBf16 != null) quantizedStateMemory += tapeState.VBf16.Length * 2;
            if (tapeState.MFullPrecision != null)
            {
                fullPrecisionMemory += tapeState.MFullPrecision.Length * bytesPerElement;
            }
            if (tapeState.VFullPrecision != null)
            {
                fullPrecisionMemory += tapeState.VFullPrecision.Length * bytesPerElement;
            }
        }

        stats["QuantizedStateBytes"] = quantizedStateMemory;
        stats["ScalingFactorBytes"] = scalesMemory;
        stats["FullPrecisionStateBytes"] = fullPrecisionMemory;
        stats["TotalBytes"] = quantizedStateMemory + scalesMemory + fullPrecisionMemory;
        stats["TapeStateCount"] = tapeStateCount;

        // Calculate savings compared to standard Adam. Standard Adam's m
        // and v are both at full precision, so its baseline is
        // 2 × paramLength × bytesPerElement. For a legacy-Step run that's
        // _parameterLength; for a tape-Step run it's the sum of every
        // tape state's Length (each tape entry corresponds to a distinct
        // model parameter the tape touched). For a mixed run, both add
        // — the optimizer is bookkeeping for both populations.
        long totalParamLength = _parameterLength + tapeParameterLength;
        long standardAdamMemory = totalParamLength * 2 * bytesPerElement;
        stats["StandardAdamBytes"] = standardAdamMemory;
        stats["MemorySavingsBytes"] = standardAdamMemory - stats["TotalBytes"];

        return stats;
    }

    /// <summary>
    /// Test-only snapshot of one tape-state entry. Exposes the structural
    /// fields downstream tests need (lengths, presence of m-quantized vs
    /// m-fullprecision, scale block counts) without forcing tests to
    /// reach into private state via reflection. The fields are public
    /// readonly because the type itself is internal — only assemblies
    /// listed in <c>InternalsVisibleTo</c> on AiDotNet.csproj see it.
    /// </summary>
    internal sealed class TapeStateInfo
    {
        public int Length { get; init; }
        public int NumBlocks { get; init; }
        public bool HasMQuantized { get; init; }
        public int MQuantizedLength { get; init; }
        public bool HasMScales { get; init; }
        public int MScalesLength { get; init; }
        public bool HasMFullPrecision { get; init; }
        public int MFullPrecisionLength { get; init; }
        public int VQuantizedLength { get; init; }
        public int VScalesLength { get; init; }
        public bool HasVFullPrecision { get; init; }
    }

    /// <summary>
    /// Test hook: returns a structural snapshot of every tape-state entry.
    /// Tests use this to assert per-parameter quantization layout
    /// (block count, presence of m vs m-fullprecision, etc.) without
    /// reflecting into private fields. Snapshot is a copy, not a live
    /// view — mutating the returned dictionary or its values does not
    /// affect optimizer state.
    /// </summary>
    internal IReadOnlyDictionary<Tensor<T>, TapeStateInfo> GetTapeStateSnapshotForTests()
    {
        // Use the same reference-identity comparer the live state uses, so a
        // hypothetical Tensor<T>.Equals override that compares by value
        // doesn't merge distinct parameter tensors in the snapshot.
        var snapshot = new Dictionary<Tensor<T>, TapeStateInfo>(
            _tapeStates.Count,
            TensorReferenceComparer<Tensor<T>>.Instance);
        foreach (var kvp in _tapeStates)
        {
            var s = kvp.Value;
            snapshot[kvp.Key] = new TapeStateInfo
            {
                Length = s.Length,
                NumBlocks = s.NumBlocks,
                HasMQuantized = s.MQuantized is not null,
                MQuantizedLength = s.MQuantized?.Length ?? 0,
                HasMScales = s.MScales is not null,
                MScalesLength = s.MScales?.Length ?? 0,
                HasMFullPrecision = s.MFullPrecision is not null,
                MFullPrecisionLength = s.MFullPrecision?.Length ?? 0,
                // Null after a BF16 run (the V moment is in VBf16) — guard so the test snapshot
                // doesn't throw a NullReferenceException.
                VQuantizedLength = s.VQuantized?.Length ?? 0,
                VScalesLength = s.VScales?.Length ?? 0,
                HasVFullPrecision = s.VFullPrecision is not null,
            };
        }
        return snapshot;
    }

    private void WriteTapeStates(BinaryWriter writer)
    {
        var entries = new SortedDictionary<int, QuantizedTapeState>();

        // Snapshot the pending map under the lock so a concurrent Deserialize/restore/Reset can't mutate
        // it mid-enumeration (see _pendingTapeStatesLock).
        lock (_pendingTapeStatesLock)
        {
            foreach (var entry in _pendingTapeStatesByParameterIndex)
            {
                entries[entry.Key] = entry.Value;
            }
        }

        foreach (var entry in _tapeStates)
        {
            if (TryGetTapeParameterIndex(entry.Key, out int parameterIndex))
            {
                entries[parameterIndex] = entry.Value;
            }
        }

        writer.Write(entries.Count);
        foreach (var entry in entries)
        {
            writer.Write(entry.Key);
            WriteTapeState(writer, entry.Value);
        }
    }

    private Dictionary<int, QuantizedTapeState> ParseTapeStates(BinaryReader reader, bool hasFullPrecisionLayout, Adam8BitOptimizerOptions<T, TInput, TOutput> options)
    {
        // Parse into a LOCAL map only; the restore's commit swaps it in under _pendingTapeStatesLock (WriteTapeStates
        // snapshots the shared map under the same lock, so a concurrent Serialize sees either the old or the new full
        // state, never a torn one).
        var pending = new Dictionary<int, QuantizedTapeState>();

        int count = reader.ReadInt32();
        // Each entry is at minimum a 4-byte parameter index, so a valid count can't exceed the bytes
        // remaining. This rejects a negative count (which would silently restore zero entries) and an
        // absurd positive count before the loop.
        ValidateDeclaredCount(reader, count, sizeof(int), "tape-state table");
        for (int i = 0; i < count; i++)
        {
            int parameterIndex = reader.ReadInt32();
            if (parameterIndex < 0)
            {
                throw new InvalidOperationException(
                    $"Adam8BitOptimizer: invalid tape-state parameter index {parameterIndex}.");
            }
            // ContainsKey (not Dictionary.TryAdd, which is unavailable on net471) before reading the
            // state, so a duplicate index throws instead of silently overwriting an earlier entry.
            if (pending.ContainsKey(parameterIndex))
            {
                throw new InvalidOperationException(
                    $"Adam8BitOptimizer: duplicate tape-state parameter index {parameterIndex} in checkpoint.");
            }
            pending[parameterIndex] = ReadTapeState(reader, hasFullPrecisionLayout, options);
        }

        return pending;
    }

    private void WriteTapeState(BinaryWriter writer, QuantizedTapeState state)
    {
        SyncGpuStateToHost(state);
        writer.Write(state.Length);
        writer.Write(state.NumBlocks);
        WriteByteVector(writer, state.MQuantized);
        WriteTensor(writer, state.MFullPrecision);
        WriteByteVector(writer, state.VQuantized);
        WriteDoubleVector(writer, state.MScales);
        WriteDoubleVector(writer, state.VScales);
        WriteUShortArray(writer, state.MBf16);
        WriteUShortArray(writer, state.VBf16);
        // Format version 3: the below-Min8BitSize full-precision layout.
        writer.Write(state.FullPrecisionMoments);
        WriteTensor(writer, state.VFullPrecision);
    }

    private QuantizedTapeState ReadTapeState(BinaryReader reader, bool hasFullPrecisionLayout, Adam8BitOptimizerOptions<T, TInput, TOutput> options)
    {
        var state = new QuantizedTapeState
        {
            Length = reader.ReadInt32(),
            NumBlocks = reader.ReadInt32(),
            MQuantized = ReadByteVector(reader),
            MFullPrecision = ReadTensor(reader),
            VQuantized = ReadByteVector(reader),
            MScales = ReadDoubleVector(reader),
            VScales = ReadDoubleVector(reader),
            MBf16 = ReadUShortArray(reader),
            VBf16 = ReadUShortArray(reader),
        };
        if (hasFullPrecisionLayout)
        {
            state.FullPrecisionMoments = reader.ReadBoolean();
            state.VFullPrecision = ReadTensor(reader);
        }
        state.HostRestored = true;

        if (state.Length < 0)
        {
            throw new InvalidOperationException($"Adam8BitOptimizer: invalid tape-state length {state.Length}.");
        }

        // Validate that each payload buffer is not just PRESENT but the RIGHT length for this state's
        // element count — a malformed checkpoint with a short/long moment buffer would otherwise crash
        // later or silently apply partial moment data. Quantized moments are one byte per element;
        // per-block scales are one double per block; BF16 moments are one ushort per element.
        int expectedBlocks = state.Length == 0 ? 0 : (state.Length + options.BlockSize - 1) / options.BlockSize;

        if (state.FullPrecisionMoments)
        {
            // The layout is recorded per state, so a checkpoint restores the layout it was trained with even if
            // Min8BitSize has since changed. Both moments are allocated together on the parameter's first step.
            if ((state.MFullPrecision is null) != (state.VFullPrecision is null)
                || (state.MFullPrecision is not null && state.MFullPrecision.Length != state.Length)
                || (state.VFullPrecision is not null && state.VFullPrecision.Length != state.Length)
                || state.MQuantized is not null || state.VQuantized is not null || state.MBf16 is not null || state.VBf16 is not null)
            {
                throw new InvalidOperationException("Adam8BitOptimizer: full-precision tape-state payload is inconsistent.");
            }
            return state;
        }
        if (state.VFullPrecision is not null)
        {
            throw new InvalidOperationException("Adam8BitOptimizer: quantized tape state carries a full-precision v payload.");
        }

        if (options.UseBFloat16MomentStorage)
        {
            if (state.MBf16 is null || state.VBf16 is null)
            {
                throw new InvalidOperationException("Adam8BitOptimizer: BF16 tape-state payload is incomplete.");
            }
            if (state.MBf16.Length != state.Length || state.VBf16.Length != state.Length)
            {
                throw new InvalidOperationException("Adam8BitOptimizer: BF16 tape-state payload has inconsistent lengths.");
            }
        }
        else
        {
            if (state.VQuantized is null || state.VScales is null)
            {
                throw new InvalidOperationException("Adam8BitOptimizer: V tape-state payload is incomplete.");
            }
            if (state.VQuantized.Length != state.Length || state.VScales.Length != expectedBlocks)
            {
                throw new InvalidOperationException("Adam8BitOptimizer: V tape-state payload has inconsistent lengths.");
            }

            if (options.CompressBothMoments)
            {
                if (state.MQuantized is null || state.MScales is null)
                {
                    throw new InvalidOperationException("Adam8BitOptimizer: quantized M tape-state payload is incomplete.");
                }
                if (state.MQuantized.Length != state.Length || state.MScales.Length != expectedBlocks)
                {
                    throw new InvalidOperationException("Adam8BitOptimizer: quantized M tape-state payload has inconsistent lengths.");
                }
            }
            else if (state.MFullPrecision is null)
            {
                throw new InvalidOperationException("Adam8BitOptimizer: full-precision M tape-state payload is incomplete.");
            }
            else if (state.MFullPrecision.Length != state.Length)
            {
                throw new InvalidOperationException("Adam8BitOptimizer: full-precision M tape-state payload has inconsistent length.");
            }
        }

        if (!options.UseBFloat16MomentStorage && state.NumBlocks != expectedBlocks)
        {
            throw new InvalidOperationException(
                $"Adam8BitOptimizer: tape-state block count {state.NumBlocks} does not match " +
                $"length {state.Length} and BlockSize {options.BlockSize} (expected {expectedBlocks}).");
        }

        return state;
    }

    private void RestorePendingTapeState(int parameterIndex, Tensor<T> parameter)
    {
        // Do the pending lookup, the _tapeStates insert, and the pending remove
        // all under _pendingTapeStatesLock (and Reset() clears both maps under the
        // same lock). Releasing the lock between the lookup and the insert let a
        // concurrent Reset() clear both maps in the gap, after which this method
        // wrote a stale checkpoint moment back into the freshly-reset optimizer.
        lock (_pendingTapeStatesLock)
        {
            if (!_pendingTapeStatesByParameterIndex.TryGetValue(parameterIndex, out var state))
            {
                return;
            }

            if (state.Length != parameter.Length)
            {
                throw new InvalidOperationException(
                    $"Adam8BitOptimizer checkpoint tape state for parameter {parameterIndex} has length " +
                    $"{state.Length}, but the current parameter has length {parameter.Length}.");
            }

            if (state.MFullPrecision is not null)
                state.MFullPrecision = ShapeMomentLike(state.MFullPrecision, parameter._shape);
            if (state.VFullPrecision is not null)
                state.VFullPrecision = ShapeMomentLike(state.VFullPrecision, parameter._shape);

            _tapeStates[parameter] = state;
            _pendingTapeStatesByParameterIndex.Remove(parameterIndex);
        }
    }

    private static void WriteByteVector(BinaryWriter writer, Vector<byte>? vector)
    {
        writer.Write(vector is not null);
        if (vector is null) return;

        writer.Write(vector.Length);
        // Bounded chunks: a full-size copy of a large moment would double the checkpoint's memory.
        WriteVectorBytesChunked(writer, vector);
    }

    // Reject a stream-declared element count that is negative OR larger than the bytes physically
    // remaining in the (seekable) checkpoint stream, BEFORE allocating. A malformed/truncated payload
    // could otherwise declare billions of elements and force a multi-GB allocation (OOM) before the
    // read loop ever fails. elementSize is the on-wire bytes per element.
    private static void ValidateDeclaredCount(BinaryReader reader, int length, int elementSize, string what)
    {
        if (length < 0)
        {
            throw new InvalidOperationException($"Adam8BitOptimizer: invalid {what} length {length}.");
        }

        var stream = reader.BaseStream;
        if (stream.CanSeek)
        {
            long remaining = stream.Length - stream.Position;
            if ((long)length * elementSize > remaining)
            {
                throw new InvalidOperationException(
                    $"Adam8BitOptimizer: {what} declares {length} elements ({(long)length * elementSize} bytes) " +
                    $"but only {remaining} bytes remain in the checkpoint stream.");
            }
        }
    }

    private static Vector<byte>? ReadByteVector(BinaryReader reader)
    {
        if (!reader.ReadBoolean()) return null;

        int length = reader.ReadInt32();
        ValidateDeclaredCount(reader, length, sizeof(byte), "byte-vector");

        var bytes = reader.ReadBytes(length);
        if (bytes.Length != length)
        {
            throw new EndOfStreamException("Adam8BitOptimizer: byte-vector truncated.");
        }

        return Vector<byte>.Wrap(bytes);
    }

    private static void WriteDoubleVector(BinaryWriter writer, Vector<double>? vector)
    {
        writer.Write(vector is not null);
        if (vector is null) return;

        writer.Write(vector.Length);
        for (int i = 0; i < vector.Length; i++)
        {
            writer.Write(vector[i]);
        }
    }

    private static Vector<double>? ReadDoubleVector(BinaryReader reader)
    {
        if (!reader.ReadBoolean()) return null;

        int length = reader.ReadInt32();
        ValidateDeclaredCount(reader, length, sizeof(double), "double-vector");

        var vector = new Vector<double>(length);
        for (int i = 0; i < length; i++)
        {
            vector[i] = reader.ReadDouble();
        }

        return vector;
    }

    private void WriteTensor(BinaryWriter writer, Tensor<T>? tensor)
    {
        writer.Write(tensor is not null);
        if (tensor is null) return;

        writer.Write(tensor._shape.Length);
        foreach (int dimension in tensor._shape)
        {
            writer.Write(dimension);
        }

        var span = tensor.AsSpan();
        writer.Write(span.Length);
        for (int i = 0; i < span.Length; i++)
        {
            writer.Write(NumOps.ToDouble(span[i]));
        }
    }

    private Tensor<T>? ReadTensor(BinaryReader reader)
    {
        if (!reader.ReadBoolean()) return null;

        int rank = reader.ReadInt32();
        // Each rank dimension is a 4-byte int on the wire; reject an absurd rank before allocating shape.
        ValidateDeclaredCount(reader, rank, sizeof(int), "tensor rank");

        var shape = new int[rank];
        long declaredElements = rank == 0 ? 0 : 1;
        for (int i = 0; i < rank; i++)
        {
            shape[i] = reader.ReadInt32();
            if (shape[i] < 0)
            {
                throw new InvalidOperationException($"Adam8BitOptimizer: invalid tensor dimension {shape[i]} at axis {i}.");
            }
            // checked: an unchecked long product can silently overflow/wrap for a malicious shape,
            // producing a small count that bypasses the byte-remaining guard and forces a huge alloc.
            try
            {
                declaredElements = checked(declaredElements * shape[i]);
            }
            catch (OverflowException)
            {
                throw new InvalidOperationException(
                    $"Adam8BitOptimizer: tensor shape overflows its element count at axis {i}. Checkpoint is corrupted or malicious.");
            }
        }

        // A single in-memory tensor cannot exceed int.MaxValue elements (Tensor.Length is Int32); reject
        // an out-of-range count so a wrapped/absurd shape can't slip past the byte-bound check.
        if (declaredElements > int.MaxValue)
        {
            throw new InvalidOperationException(
                $"Adam8BitOptimizer: tensor shape declares {declaredElements} elements, exceeding the maximum supported tensor size.");
        }

        // Bound the element count (each element is an 8-byte double on the wire) against the bytes that
        // physically remain BEFORE allocating the tensor, so a malformed shape can't force an OOM.
        var stream = reader.BaseStream;
        if (stream.CanSeek)
        {
            long remaining = stream.Length - stream.Position;
            if (declaredElements * sizeof(double) > remaining)
            {
                throw new InvalidOperationException(
                    $"Adam8BitOptimizer: tensor shape declares {declaredElements} elements " +
                    $"({declaredElements * sizeof(double)} bytes) but only {remaining} bytes remain in the checkpoint stream.");
            }
        }

        int length = reader.ReadInt32();
        var tensor = new Tensor<T>(shape);
        if (tensor.Length != length)
        {
            throw new InvalidOperationException(
                $"Adam8BitOptimizer: serialized tensor length {length} does not match shape length {tensor.Length}.");
        }

        var span = tensor.AsWritableSpan();
        for (int i = 0; i < length; i++)
        {
            span[i] = NumOps.FromDouble(reader.ReadDouble());
        }

        return tensor;
    }

    private static void WriteUShortArray(BinaryWriter writer, ushort[]? values)
    {
        writer.Write(values is not null);
        if (values is null) return;

        writer.Write(values.Length);
        for (int i = 0; i < values.Length; i++)
        {
            writer.Write(values[i]);
        }
    }

    private static ushort[]? ReadUShortArray(BinaryReader reader)
    {
        if (!reader.ReadBoolean()) return null;

        int length = reader.ReadInt32();
        ValidateDeclaredCount(reader, length, sizeof(ushort), "ushort-array");

        var values = new ushort[length];
        for (int i = 0; i < length; i++)
        {
            values[i] = reader.ReadUInt16();
        }

        return values;
    }

    /// <summary>
    /// Serializes the optimizer's state into a byte array.
    /// </summary>
    public override byte[] Serialize()
    {
        using (MemoryStream ms = new MemoryStream())
        using (BinaryWriter writer = new BinaryWriter(ms))
        {
            // Serialize base class data
            byte[] baseData = base.Serialize();
            writer.Write(baseData.Length);
            writer.Write(baseData);

            // Serialize options
            string optionsJson = JsonConvert.SerializeObject(_options);
            writer.Write(optionsJson);

            // Magic header + format version. Pre-#1240 (v1) checkpoints
            // wrote `_t` (the Adam step counter) immediately after the
            // options JSON. Writing a bare version int here would be
            // ambiguous: an older checkpoint with `_t == 2` (after just
            // two training steps) would be mis-detected as v2 format and
            // every field that follows would parse with the wrong layout
            // (corrupted lengths, multi-GB phantom allocations on
            // ReadBytes, confusing failures deep in the call stack).
            //
            // Write a distinctive 4-byte ASCII magic before the version
            // so we disambiguate v2 from v1 by signature, not by guess.
            // Magic = "A8B1" (Adam-8-Bit v1-of-versioned-format) which
            // BinaryWriter writes as bytes 0x41 0x38 0x42 0x31 in stream
            // order — visible in hex dumps. Probability that a v1 _t
            // ever equals this 32-bit value is 1/2^32 (~2e-10), and
            // because v1's _t is monotonic from 0 it'd take 0.83 billion
            // steps to first hit the value — well past any realistic
            // training run length. Independent of probability, the
            // semantic check is unambiguous: v1 wrote a step counter,
            // not this magic, so a match here is a deliberate v2 marker.
            // Constants are class-level (Adam8BitV2Magic / StateFormatVersion)
            // so Serialize/Deserialize can't drift out of sync.
            writer.Write(Adam8BitV2Magic);
            writer.Write(StateFormatVersion);

            // Serialize 8-bit Adam-specific state
            writer.Write(_t);
            writer.Write(_parameterLength);
            writer.Write(_numBlocks);

            // Serialize quantized first moment (if used). Always emit a
            // hasMState flag BEFORE the conditional payload so Deserialize
            // doesn't blindly read length+data when the optimizer was never
            // initialized (legacy UpdateSolution path) or when only the
            // tape Step has run (no _mQuantized / _mFullPrecision yet).
            // The previous serialization wrote the data conditionally but
            // Deserialize unconditionally read it, producing
            // EndOfStreamException on uninitialized state.
            // The compressBothMoments flag is written for cross-checking on
            // load — _options.CompressBothMoments is the authoritative source
            // of truth (it round-trips through the options JSON above), but
            // emitting it here lets Deserialize fail fast on a tampered or
            // mode-mismatched payload before allocating the wrong moment
            // representation.
            writer.Write(_options.CompressBothMoments);
            // Below Min8BitSize both moments are full precision and are written after v instead (version 3).
            bool hasMState = _vFullPrecision is null && (_options.CompressBothMoments
                ? _mQuantized is not null
                : _mFullPrecision is not null);
            writer.Write(hasMState);
            if (hasMState)
            {
                if (_options.CompressBothMoments)
                {
                    writer.Write((_mQuantized ?? throw new InvalidOperationException("_mQuantized is null where it is required.")).Length);
                    WriteVectorBytesChunked(writer, _mQuantized);
                    foreach (var scale in (_mScales ?? throw new InvalidOperationException("_mScales is null where it is required.")))
                    {
                        writer.Write(scale);
                    }
                }
                else
                {
                    writer.Write((_mFullPrecision ?? throw new InvalidOperationException("_mFullPrecision is null where it is required.")).Length);
                    foreach (var value in _mFullPrecision)
                    {
                        writer.Write(Convert.ToDouble(value));
                    }
                }
            }

            // Serialize quantized second moment
            writer.Write(_vQuantized is not null);
            if (_vQuantized is not null)
            {
                writer.Write(_vQuantized.Length);
                WriteVectorBytesChunked(writer, _vQuantized);
                foreach (var scale in (_vScales ?? throw new InvalidOperationException("_vScales is null where it is required.")))
                {
                    writer.Write(scale);
                }
            }

            writer.Write(_vFullPrecision is not null);
            if (_vFullPrecision is not null)
            {
                writer.Write(_vFullPrecision.Length);
                foreach (var value in RequireMoment(_mFullPrecision, nameof(_mFullPrecision))) writer.Write(Convert.ToDouble(value));
                foreach (var value in _vFullPrecision) writer.Write(Convert.ToDouble(value));
            }

            // Tape-state checkpoint: persist both the bias-correction step
            // counter and the per-parameter quantized moments by parameter
            // order. The runtime dictionary is still keyed by Tensor<T>
            // reference for hot-path lookup, but the serialized form uses
            // the stable TapeStepContext parameter index and rebinds to the
            // next model's tensor references on the first resumed Step.
            writer.Write(_tapeStep);
            WriteTapeStates(writer);

            return ms.ToArray();
        }
    }

    /// <summary>
    /// Deserializes the optimizer's state from a byte array.
    /// </summary>
    public override void Deserialize(byte[] data)
    {
        if (data is null) throw new ArgumentNullException(nameof(data));
        RunAtomicRestore(data, StageAdam8BitRestore);
    }

    /// <summary>
    /// Reads and validates an Adam8Bit checkpoint - the base optimizer payload, then this optimizer's quantized
    /// moments and tape states - without changing anything, and returns the commit that installs all of it.
    /// </summary>
    private StagedRestore StageAdam8BitRestore(byte[] data)
    {
        using (MemoryStream ms = new MemoryStream(data))
        using (BinaryReader reader = new BinaryReader(ms))
        {
            // Deserialize base class data. The first ReadBytes is the only
            // pre-magic-check allocation in the wire format, so guard it
            // against malformed/tampered checkpoints that could otherwise
            // request an arbitrarily large allocation. Cap against the
            // remaining stream length: a baseDataLength larger than what's
            // actually present in the buffer is unambiguously invalid.
            int baseDataLength = reader.ReadInt32();
            if (baseDataLength < 0)
            {
                throw new InvalidOperationException(
                    $"Adam8BitOptimizer: invalid baseDataLength={baseDataLength} in checkpoint header.");
            }
            long remainingBytes = ms.Length - ms.Position;
            if (baseDataLength > remainingBytes)
            {
                throw new InvalidOperationException(
                    $"Adam8BitOptimizer: declared baseDataLength={baseDataLength} exceeds remaining " +
                    $"stream bytes ({remainingBytes}). Checkpoint is truncated or malformed.");
            }
            byte[] baseData = reader.ReadBytes(baseDataLength);
            var baseRestore = StageDeserialize(baseData);
            // The options this restore will adopt; the live _options still hold the previous configuration here.
            var restoredOptions = baseRestore.Options as Adam8BitOptimizerOptions<T, TInput, TOutput> ?? _options;

            // Consume the options JSON. The read itself still matters - the stream position
            // depends on it and a malformed payload must fail here - but the VALUE is discarded:
            // the base payload staged above carries the authoritative copy (restoredOptions), which the
            // commit adopts into Options and _options reads through. Keeping a second copy is what this
            // refactor removed.
            string optionsJson = reader.ReadString();
            _ = JsonConvert.DeserializeObject<Adam8BitOptimizerOptions<T, TInput, TOutput>>(optionsJson)
                ?? throw new InvalidOperationException("Failed to deserialize optimizer options.");

            // Read magic header + format version (added in #1240 follow-
            // up). Pre-#1240 (v1) payloads wrote _t immediately after the
            // options JSON; using a bare version int as the discriminator
            // would mis-detect any v1 checkpoint whose _t happens to equal
            // the version number. Read the magic first — the magic value
            // is a fixed marker (class-level constant Adam8BitV2Magic)
            // that v1 never wrote at this position, so a match here is
            // unambiguous evidence of v2 format.
            int magic = reader.ReadInt32();
            if (magic != Adam8BitV2Magic)
            {
                throw new InvalidOperationException(
                    $"Adam8BitOptimizer: incompatible checkpoint format. Expected v2 " +
                    $"magic header 0x{Adam8BitV2Magic:X8} ('A8B1' in ASCII LE) immediately " +
                    $"after the options JSON; got 0x{magic:X8}. Older checkpoints " +
                    $"(format v1) wrote the Adam step counter (_t) at that position and " +
                    $"the byte layout that follows is incompatible with this build. Load " +
                    $"the checkpoint with the build that wrote it, then carry the model weights " +
                    $"over and start a new version-{StateFormatVersion} optimizer state. If you authored a custom serializer, write " +
                    $"BinaryWriter.Write(0x{Adam8BitV2Magic:X8}) followed by " +
                    $"BinaryWriter.Write((int){StateFormatVersion}) immediately after the " +
                    $"options JSON.");
            }
            int stateFormatVersion = reader.ReadInt32();
            bool legacyLinearEncoding = stateFormatVersion == LegacyLinearStateFormatVersion;
            if (stateFormatVersion != StateFormatVersion && !legacyLinearEncoding)
            {
                throw new InvalidOperationException(
                    $"Adam8BitOptimizer: unrecognized format version {stateFormatVersion} " +
                    $"after valid v2 magic. Expected version {StateFormatVersion}; this " +
                    $"build does not yet support reading newer formats. Upgrade to a build " +
                    $"that recognizes version {stateFormatVersion} or re-serialize from " +
                    $"this build.");
            }

            // Deserialize state
            int t = reader.ReadInt32();
            int parameterLength = reader.ReadInt32();
            int numBlocks = reader.ReadInt32();
            Vector<byte>? mQuantized = null;
            Vector<double>? mScales = null;
            Vector<T>? mFullPrecision = null;
            Vector<byte>? vQuantized = null;
            Vector<double>? vScales = null;

            // Bounds-check ALL structural fields before allocating anything
            // sized off them. Untrusted/tampered checkpoints could otherwise:
            //   (a) force multi-GB phantom allocations on the ReadBytes calls
            //       below by claiming impossibly large lengths,
            //   (b) trigger DivideByZeroException via BlockSize <= 0,
            //   (c) overflow (parameterLength + blockSize - 1) when both
            //       are near int.MaxValue and the addition wraps to negative,
            //   (d) skip the consistency check via negative numBlocks that
            //       happen to satisfy `numBlocks != expectedNumBlocks`
            //       being false (it isn't, but defensive belt-and-suspenders).
            // All checks happen before any allocation downstream.
            if (parameterLength < 0)
                throw new InvalidOperationException(
                    $"Adam8BitOptimizer: invalid parameterLength={parameterLength} in checkpoint.");
            int blockSize = restoredOptions.BlockSize;
            if (blockSize <= 0)
                throw new InvalidOperationException(
                    $"Adam8BitOptimizer: invalid BlockSize={blockSize} in checkpoint options. " +
                    $"BlockSize must be positive (typical values: 64, 128, 256, 2048).");
            if (numBlocks < 0)
                throw new InvalidOperationException(
                    $"Adam8BitOptimizer: invalid numBlocks={numBlocks} in checkpoint.");
            // Compute expected blocks in long arithmetic to avoid int
            // overflow on hostile parameterLength near int.MaxValue.
            long expectedNumBlocksLong = parameterLength == 0 ? 0L
                : ((long)parameterLength + blockSize - 1L) / blockSize;
            if (expectedNumBlocksLong > int.MaxValue)
                throw new InvalidOperationException(
                    $"Adam8BitOptimizer: parameterLength={parameterLength} and BlockSize=" +
                    $"{blockSize} produce {expectedNumBlocksLong} blocks, exceeding int.MaxValue. " +
                    $"Checkpoint is malformed or out of supported range.");
            if (numBlocks != (int)expectedNumBlocksLong)
                throw new InvalidOperationException(
                    $"Adam8BitOptimizer: numBlocks={numBlocks} inconsistent with " +
                    $"parameterLength={parameterLength} and BlockSize={blockSize} " +
                    $"(expected {expectedNumBlocksLong}). Checkpoint may be corrupted.");

            // The m-quantized and v-quantized read branches below each
            // cap their declared length against the remaining stream
            // bytes (ms.Length - ms.Position) so a payload claiming
            // mLength=int.MaxValue can't force a 2 GB ReadBytes
            // allocation before the truncation check fires.

            // Deserialize first moment. The hasMState flag (added in #1240
            // follow-up) tells us whether m was actually initialized at
            // serialize time. If false, leave the m fields null so the
            // first Step / UpdateSolution call after deser allocates them
            // freshly — matches the contract of an optimizer that was
            // serialized before any training had run.
            //
            // The streamed compressBothMoments flag is cross-checked
            // against restoredOptions.CompressBothMoments (the authoritative
            // value, just deserialized from the options JSON). A
            // mismatch indicates a tampered payload, manual format
            // surgery, or a bug — fail fast rather than allocate the
            // wrong moment representation and silently produce wrong
            // updates downstream.
            bool streamedCompressBothMoments = reader.ReadBoolean();
            if (streamedCompressBothMoments != restoredOptions.CompressBothMoments)
                throw new InvalidOperationException(
                    $"Adam8BitOptimizer: checkpoint compressBothMoments flag " +
                    $"({streamedCompressBothMoments}) does not match the value in the " +
                    $"deserialized options ({restoredOptions.CompressBothMoments}). The options " +
                    $"JSON is the source of truth — a mismatch here means the payload's " +
                    $"m-state layout is inconsistent with the options that were " +
                    $"serialized alongside it. Re-serialize from a consistent build.");
            bool hasMState = reader.ReadBoolean();
            if (hasMState)
            {
                if (restoredOptions.CompressBothMoments)
                {
                    int mLength = reader.ReadInt32();
                    if (mLength != parameterLength)
                        throw new InvalidOperationException(
                            $"Adam8BitOptimizer: m-quantized length {mLength} does not " +
                            $"match parameterLength={parameterLength}.");
                    // Pre-check: payload can't exceed the remaining stream
                    // bytes — protects against a malformed payload whose
                    // declared length passes the parameterLength check but
                    // the actual data was truncated upstream. Without this,
                    // ReadBytes would allocate a full-sized array and only
                    // then notice the truncation.
                    long mAfter = ms.Position + mLength;
                    if (mLength < 0 || mAfter > ms.Length)
                        throw new InvalidOperationException(
                            $"Adam8BitOptimizer: m-quantized declared length {mLength} exceeds " +
                            $"remaining stream bytes ({ms.Length - ms.Position}). Checkpoint truncated.");
                    // Bulk read — per-element copy was O(N) writer touches
                    // and unnecessarily slow for large checkpoints. ReadBytes
                    // returns a single contiguous byte[] which we copy into
                    // the Vector<byte>. The bounds check above caps the
                    // allocation at remaining stream bytes so a tampered
                    // length can't force a multi-GB phantom allocation.
                    var mBytes = reader.ReadBytes(mLength);
                    if (mBytes.Length != mLength)
                        throw new InvalidOperationException(
                            $"Adam8BitOptimizer: m-quantized truncated (expected {mLength} " +
                            $"bytes, got {mBytes.Length}). Checkpoint is corrupted.");
                    mQuantized = new Vector<byte>(mLength);
                    for (int i = 0; i < mLength; i++) mQuantized[i] = mBytes[i];
                    mScales = new Vector<double>(numBlocks);
                    for (int i = 0; i < numBlocks; i++)
                    {
                        mScales[i] = reader.ReadDouble();
                    }
                    // Clear stale full-precision m on mode switch — see
                    // OzYc: deserializing a CompressBothMoments=true payload
                    // into an instance that previously held mFullPrecision
                    // would otherwise leave that buffer resident, inflating
                    // GetMemoryUsage and breaking the 8x savings claim.
                    mFullPrecision = null;
                }
                else
                {
                    int mLength = reader.ReadInt32();
                    if (mLength != parameterLength)
                        throw new InvalidOperationException(
                            $"Adam8BitOptimizer: m-fullprecision length {mLength} does not " +
                            $"match parameterLength={parameterLength}.");
                    mFullPrecision = new Vector<T>(mLength);
                    for (int i = 0; i < mLength; i++)
                    {
                        mFullPrecision[i] = NumOps.FromDouble(reader.ReadDouble());
                    }
                    // Clear stale quantized m on mode switch (symmetric
                    // with the compressBothMoments branch above).
                    mQuantized = null;
                    mScales = null;
                }
            }
            else
            {
                mQuantized = null;
                mFullPrecision = null;
                mScales = null;
            }

            // Deserialize second moment
            bool hasVQuantized = reader.ReadBoolean();
            if (hasVQuantized)
            {
                int vLength = reader.ReadInt32();
                if (vLength != parameterLength)
                    throw new InvalidOperationException(
                        $"Adam8BitOptimizer: v-quantized length {vLength} does not " +
                        $"match parameterLength={parameterLength}.");
                // Pre-check declared length against remaining stream — see
                // the m-quantized branch for rationale.
                long vAfter = ms.Position + vLength;
                if (vLength < 0 || vAfter > ms.Length)
                    throw new InvalidOperationException(
                        $"Adam8BitOptimizer: v-quantized declared length {vLength} exceeds " +
                        $"remaining stream bytes ({ms.Length - ms.Position}). Checkpoint truncated.");
                var vBytes = reader.ReadBytes(vLength);
                if (vBytes.Length != vLength)
                    throw new InvalidOperationException(
                        $"Adam8BitOptimizer: v-quantized truncated (expected {vLength} " +
                        $"bytes, got {vBytes.Length}). Checkpoint is corrupted.");
                vQuantized = new Vector<byte>(vLength);
                for (int i = 0; i < vLength; i++) vQuantized[i] = vBytes[i];
                vScales = new Vector<double>(numBlocks);
                for (int i = 0; i < numBlocks; i++)
                {
                    vScales[i] = reader.ReadDouble();
                }
            }
            else
            {
                // Clear stale v state when deserializing into a reused
                // optimizer instance. Without this, an instance that
                // previously held vQuantized / vScales from an earlier
                // load would carry that state forward when a fresh,
                // never-stepped checkpoint is loaded — silently producing
                // wrong updates. Symmetric with the m-state else branch
                // above.
                vQuantized = null;
                vScales = null;
            }

            Vector<T>? vFullPrecision = null;
            if (!legacyLinearEncoding && reader.ReadBoolean())
            {
                int fullLength = reader.ReadInt32();
                if (fullLength != parameterLength)
                    throw new InvalidOperationException(
                        $"Adam8BitOptimizer: full-precision moment length {fullLength} does not " +
                        $"match parameterLength={parameterLength}.");
                ValidateDeclaredCount(reader, fullLength, 2 * sizeof(double), "full-precision moments");
                var mFull = new Vector<T>(fullLength);
                var vFull = new Vector<T>(fullLength);
                for (int i = 0; i < fullLength; i++) mFull[i] = NumOps.FromDouble(reader.ReadDouble());
                for (int i = 0; i < fullLength; i++) vFull[i] = NumOps.FromDouble(reader.ReadDouble());
                mFullPrecision = mFull;
                vFullPrecision = vFull;
            }

            // Tape-state checkpoint (matches Serialize): read the global
            // step counter plus per-parameter quantized moments. Some older
            // v2 payloads ended before any tape-step data existed; those
            // remain readable and resume with cold-started tape moments.
            int tapeStep = 0;
            Dictionary<int, QuantizedTapeState>? restoredTapeStates = null;
            long tapePayloadBytes = reader.BaseStream.Length - reader.BaseStream.Position;
            if (tapePayloadBytes != 0)
            {
                if (tapePayloadBytes < sizeof(int))
                {
                    throw new InvalidOperationException(
                        "Adam8BitOptimizer: truncated tape-state payload before the tape-step header.");
                }

                tapeStep = reader.ReadInt32();
                if (tapeStep < 0)
                {
                    throw new InvalidOperationException(
                        $"Adam8BitOptimizer: invalid tape-step counter {tapeStep} in checkpoint.");
                }

                if (reader.BaseStream.Position < reader.BaseStream.Length)
                {
                    try
                    {
                        restoredTapeStates = ParseTapeStates(reader, hasFullPrecisionLayout: !legacyLinearEncoding, restoredOptions);
                    }
                    catch (EndOfStreamException ex)
                    {
                        throw new InvalidOperationException(
                            "Adam8BitOptimizer: truncated tape-state payload after the tape-step header.",
                            ex);
                    }
                }
            }

            // A version-2 checkpoint holds linear per-block quantization; re-encode it into the dynamic codebook now,
            // on the parsed copies, so the conversion is part of the staged restore and never touches live state.
            if (legacyLinearEncoding)
                ConvertLegacyLinearState(mQuantized, mScales, vQuantized, vScales, restoredTapeStates, blockSize);

            // Everything above only read and validated. Install it all together: the base optimizer first (declared
            // state, options, extension), then this optimizer's moments and tape states.
            return new StagedRestore(baseRestore.Options, () =>
            {
                baseRestore.Commit();
                _t = t;
                _parameterLength = parameterLength;
                _numBlocks = numBlocks;
                _mQuantized = mQuantized;
                _mScales = mScales;
                _mFullPrecision = mFullPrecision;
                _vFullPrecision = vFullPrecision;
                _vQuantized = vQuantized;
                _vScales = vScales;
                // Cleared under the same lock as the pending map, as Reset() does: a concurrent Step moving an old
                // pending entry into _tapeStates between the two clears would otherwise shadow the restored one.
                lock (_pendingTapeStatesLock)
                {
                    foreach (var s in _tapeStates.Values) s.FreeGpuBuffers();
                    foreach (var s in _pendingTapeStatesByParameterIndex.Values) s.FreeGpuBuffers();
                    _tapeStates.Clear();
                    _pendingTapeStatesByParameterIndex.Clear();
                    if (restoredTapeStates is not null)
                    {
                        foreach (var entry in restoredTapeStates)
                            _pendingTapeStatesByParameterIndex[entry.Key] = entry.Value;
                    }
                }
                _tapeStep = tapeStep;
                InitializeAdaptiveParameters();
            }, baseRestore.HasFallibleCommit);
        }
    }

    /// <inheritdoc/>
    protected override void ValidateRestoredOptions(OptimizationAlgorithmOptions<T, TInput, TOutput> options)
    {
        base.ValidateRestoredOptions(options);
        if (options is Adam8BitOptimizerOptions<T, TInput, TOutput> adam8BitOptions)
            ValidateAdam8BitOptions(adam8BitOptions);
    }

    /// <summary>
    /// Rejects 8-bit settings that cannot describe a valid moment layout. Runs at construction and before a restored
    /// checkpoint's options are installed.
    /// </summary>
    private static void ValidateAdam8BitOptions(Adam8BitOptimizerOptions<T, TInput, TOutput> options)
    {
        if (options.Min8BitSize < 0)
            throw new ArgumentOutOfRangeException(nameof(options), options.Min8BitSize,
                "Adam8BitOptimizerOptions.Min8BitSize must be non-negative; 0 quantizes every parameter.");
        if (double.IsNaN(options.WeightDecay) || double.IsInfinity(options.WeightDecay) || options.WeightDecay < 0.0)
            throw new ArgumentOutOfRangeException(nameof(options), options.WeightDecay,
                "Adam8BitOptimizerOptions.WeightDecay must be finite and non-negative.");
    }

    /// <summary>
    /// Returns a moment buffer the current layout guarantees is allocated, or reports the broken invariant by name.
    /// </summary>
    private static TBuffer RequireMoment<TBuffer>(TBuffer? buffer, string name) where TBuffer : class
        => buffer ?? throw new InvalidOperationException(
            $"Adam8BitOptimizer: {name} is not allocated although the moment layout requires it. The optimizer state " +
            "is inconsistent; call Reset() or restore a consistent checkpoint.");

    /// <summary>
    /// Re-encodes quantized state read from a version-2 checkpoint (linear per-block quantization) into the dynamic
    /// codebook this optimizer now uses, block by block, so a resumed run continues from the same moments.
    /// </summary>
    private static void ConvertLegacyLinearState(
        Vector<byte>? mQuantized, Vector<double>? mScales, Vector<byte>? vQuantized, Vector<double>? vScales,
        Dictionary<int, QuantizedTapeState>? tapeStates, int blockSize)
    {
        if (mQuantized is not null && mScales is not null)
            ConvertLegacyLinearBlocks(mQuantized, mScales, mQuantized.Length, blockSize, signed: true);
        if (vQuantized is not null && vScales is not null)
            ConvertLegacyLinearBlocks(vQuantized, vScales, vQuantized.Length, blockSize, signed: false);
        if (tapeStates is null) return;

        foreach (var state in tapeStates.Values)
        {
            if (state.MQuantized is not null && state.MScales is not null)
                ConvertLegacyLinearBlocks(state.MQuantized, state.MScales, state.Length, blockSize, signed: true);
            if (state.VQuantized is not null && state.VScales is not null)
                ConvertLegacyLinearBlocks(state.VQuantized, state.VScales, state.Length, blockSize, signed: false);
        }
    }

    private static void ConvertLegacyLinearBlocks(
        Vector<byte> quantized, Vector<double> scales, int length, int blockSize, bool signed)
    {
        double[] code = signed ? DynamicQuantizationMap.Signed : DynamicQuantizationMap.Unsigned;
        var block = new double[blockSize];
        for (int b = 0, start = 0; start < length && b < scales.Length; b++, start += blockSize)
        {
            int count = Math.Min(blockSize, length - start);
            double oldScale = scales[b];
            double absMax = 0.0;
            for (int i = 0; i < count; i++)
            {
                byte q = quantized[start + i];
                double value = signed ? (q - 128) * oldScale : q * oldScale;
                block[i] = value;
                if (Math.Abs(value) > absMax) absMax = Math.Abs(value);
            }

            double scale = DynamicQuantizationMap.Scale(absMax);
            scales[b] = scale;
            for (int i = 0; i < count; i++)
                quantized[start + i] = DynamicQuantizationMap.Encode(block[i], scale, code);
        }
    }

    /// <summary>
    /// Generates a unique key for caching gradients.
    /// </summary>
    protected override string GenerateGradientCacheKey(IFullModel<T, TInput, TOutput> model, TInput X, TOutput y)
    {
        var baseKey = base.GenerateGradientCacheKey(model, X, y);
        return $"{baseKey}_Adam8Bit_{_options.InitialLearningRate}_{_options.MaxIterations}_{_options.BlockSize}";
    }
}
