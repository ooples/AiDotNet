using System;
using System.Collections.Generic;
using AiDotNet.Helpers;
using AiDotNet.MixedPrecision;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Training;

/// <summary>
/// Shared per-parameter block-quantized state machinery for streaming optimizers.
/// Concrete optimizers only provide the per-element update rule and moment layout.
/// </summary>
internal abstract class BlockQuantizedStreamingOptimizer<T>
    : IStagedClippingStreamingOptimizer<T>, IStreamingOptimizerLearningRate, IStreamingParameterGroups<T>, IDisposable
{
    protected sealed class QuantizedState
    {
        public readonly byte[][] Quantized;
        public readonly double[][] Scales;
        public readonly int Length;
        public readonly int NumBlocks;

        public QuantizedState(int momentCount, int length, int numBlocks, IReadOnlyList<bool> signedMoments)
        {
            Length = length;
            NumBlocks = numBlocks;
            Quantized = new byte[momentCount][];
            Scales = new double[momentCount][];

            for (int m = 0; m < momentCount; m++)
            {
                Quantized[m] = new byte[length];
                Scales[m] = new double[numBlocks];
                // net471 has no Array.Fill — initialize with loops. Signed moments quantize 0 as
                // byte 128 (the zero point); unsigned default to 0. All block scales start at 1.0.
                if (signedMoments[m])
                {
                    for (int i = 0; i < length; i++) Quantized[m][i] = 128;
                }

                for (int i = 0; i < numBlocks; i++) Scales[m][i] = 1.0;
            }
        }
    }

    private readonly Dictionary<Tensor<T>, QuantizedState> _state =
        new(TensorReferenceComparer<Tensor<T>>.Instance);
    private readonly INumericOperations<T> _ops = MathHelper.GetNumericOperations<T>();
    private readonly bool[] _signedMoments;
    private readonly double[] _previousMomentValues;
    private readonly double[] _nextMomentValues;
    private readonly double[][] _momentScratch;
    private readonly double[] _momentMax;
    private readonly string _optimizerName;
    // The unquantized moment layouts: BF16 moments for every parameter, or FP32 moments for parameters shorter than
    // Min8BitSize. Keyed by parameter, like the 8-bit state.
    private readonly Dictionary<Tensor<T>, ushort[][]> _bf16State =
        new(TensorReferenceComparer<Tensor<T>>.Instance);
    private readonly Dictionary<Tensor<T>, float[][]> _fp32State =
        new(TensorReferenceComparer<Tensor<T>>.Instance);
    private StreamingStagedGradientBuffer<T>? _stagedBuffer;
    private bool _flushingStagedEndStep;

    protected readonly int BlockSize;
    protected readonly double MaxUpdateRatio;
    /// <summary>Whether every parameter keeps its moments as BF16 instead of block-quantized 8-bit values.</summary>
    protected readonly bool UseBf16Moments;
    /// <summary>Parameters shorter than this keep FP32 moments (bitsandbytes' <c>min_8bit_size</c>); 0 quantizes all.</summary>
    protected readonly int Min8BitSize;
    private readonly StreamingParameterSteps<T> _parameterSteps;

    /// <summary>
    /// The number of updates the parameter being updated has taken, this one included. Bias correction uses it, as
    /// torch.optim does: a step that brought a parameter no gradient does not count for that parameter. An optimizer
    /// built with <c>sharedStepCount</c> counts every step for every parameter instead.
    /// </summary>
    protected int Step { get; private set; }
    private double _learningRate;
    private readonly StreamingParameterGroups<T> _groups = new();

    /// <summary>The learning rate of the parameter being updated.</summary>
    protected double LearningRate => _learningRate * _groups.RateFactor;

    /// <summary>The weight decay of the parameter being updated: 0 when it is exempt.</summary>
    protected double ParameterWeightDecay(double weightDecay) => _groups.Decays ? weightDecay : 0.0;

    public void SetParameterGroups(Dictionary<Tensor<T>, double>? rateFactors, HashSet<Tensor<T>>? decayExempt)
        => _groups.Set(rateFactors, decayExempt);

    protected BlockQuantizedStreamingOptimizer(
        string optimizerName,
        double learningRate,
        bool[] signedMoments,
        int blockSize = 2048,
        double maxUpdateRatio = 5.0,
        bool useBf16Moments = false,
        int min8BitSize = 0,
        bool sharedStepCount = false)
    {
        _optimizerName = optimizerName;
        _parameterSteps = new StreamingParameterSteps<T> { SharedCount = sharedStepCount };
        UseBf16Moments = useBf16Moments;
        Min8BitSize = Math.Max(0, min8BitSize);
        _learningRate = learningRate;
        _signedMoments = signedMoments;
        BlockSize = Math.Max(1, blockSize);
        MaxUpdateRatio = maxUpdateRatio > 0 ? maxUpdateRatio : 5.0;

        _previousMomentValues = new double[signedMoments.Length];
        _nextMomentValues = new double[signedMoments.Length];
        _momentScratch = new double[signedMoments.Length][];
        _momentMax = new double[signedMoments.Length];
        for (int i = 0; i < signedMoments.Length; i++)
        {
            _momentScratch[i] = new double[BlockSize];
        }
    }

    public void SetLearningRate(double learningRate)
    {
        if (learningRate > 0.0 && !double.IsNaN(learningRate) && !double.IsInfinity(learningRate))
        {
            _learningRate = learningRate;
        }
    }

    public void ConfigureStagedClipping(
        StreamingGradientClipMode? clipMode,
        double maxGradNorm,
        double optimizerClipNorm = 0.0,
        PerGradientClip optimizerClipValue = default,
        HashSet<Tensor<T>>? clipSet = null,
        Func<Tensor<T>, Tensor<T>, Tensor<T>>? postClipRegularizer = null,
        T? stepLoss = default)
    {
        if (clipMode is StreamingGradientClipMode.ExactStagedGlobalNorm
            or StreamingGradientClipMode.ExactHostStagedGlobalNorm)
        {
            _stagedBuffer ??= new StreamingStagedGradientBuffer<T>();
            _stagedBuffer.Configure(clipMode, maxGradNorm, optimizerClipNorm, optimizerClipValue, clipSet, postClipRegularizer, stepLoss);
        }
        else if (_stagedBuffer is not null)
        {
            _stagedBuffer.ResetStep();
            _stagedBuffer.Configure(null, 0.0, 0.0, 0.0, null, null, stepLoss);
        }
    }

    /// <summary>Stages the gradient for <see cref="EndStep"/> when staging is active; otherwise the update runs now, and
    /// <see cref="Step"/> becomes this parameter's update number.</summary>
    protected bool TryStageIfActive(Tensor<T> param, Tensor<T> grad)
    {
        if (!_flushingStagedEndStep && _stagedBuffer is { IsStagedActive: true } staged)
        {
            staged.Stage(param, grad);
            return true;
        }
        Step = _parameterSteps.UpdateNumber(param);
        _groups.Enter(param);
        return false;
    }

    private IReadOnlyList<Tensor<T>>? _stepParameters;

    public void BeginStep()
    {
        _parameterSteps.BeginStep();
        _stagedBuffer?.ResetStep();
        if (_stepParameters is not null)
        {
            AiDotNet.NeuralNetworks.Layers.DerivedTensorCacheGeneration.NoteMutatedMany(_stepParameters);
        }
        else
        {
            AiDotNet.NeuralNetworks.Layers.DerivedTensorCacheGeneration.Advance();
        }
        OnBeginStep();
    }

    protected virtual void OnBeginStep()
    {
    }

    public void RegisterStepParameterOrder(IReadOnlyList<Tensor<T>>? modelParameters)
    {
        _stepParameters = modelParameters;
    }

    public void AbortStep()
    {
        _flushingStagedEndStep = false;
        _stagedBuffer?.AbortStep();
    }

    public virtual void EndStep()
    {
        if (_stagedBuffer is not { IsStagedActive: true } staged)
            return;

        if (staged.Count == 0)
        {
            staged.AbortStep();
            return;
        }

        _flushingStagedEndStep = true;
        try
        {
            var (parameters, gradients, _, _) = staged.ClipInPlaceAndMaterialize();
            ApplyBatch(parameters, gradients);
            if (AiDotNetEngine.Current is DirectGpuTensorEngine sg)
            {
                for (int i = 0; i < parameters.Count; i++)
                {
                    var p = parameters[i];
                    if (!p.HasPendingGpuData && !sg.IsDeviceAuthoritative(p))
                        sg.InvalidateResidentWeightBuffer(p);
                }
            }
        }
        finally
        {
            _flushingStagedEndStep = false;
            staged.AbortStep();
        }
    }

    public virtual void Dispose() => AbortStep();

    public virtual void ApplyBatch(IReadOnlyList<Tensor<T>> parameters, IReadOnlyList<Tensor<T>> gradients)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        if (gradients is null) throw new ArgumentNullException(nameof(gradients));
        int count = parameters.Count;
        if (gradients.Count != count)
            throw new ArgumentException("Parameters and gradients must have identical counts.", nameof(gradients));
        if (count == 0) return;

        if (!_flushingStagedEndStep && _stagedBuffer is { IsStagedActive: true } staged)
        {
            staged.StageBatch(parameters, gradients);
            return;
        }

        // Each call takes one Step, learning rate and weight decay, so a batch whose parameters differ in them is split.
        _parameterSteps.ForEachUpdateNumber(parameters, gradients, (step, groupParameters, groupGradients) =>
        {
            Step = step;
            _groups.ForEachGroup(groupParameters, groupGradients, (sameRate, sameRateGradients) =>
            {
                if (TryApplyBatchOnGpu(sameRate, sameRateGradients)) return;
                for (int i = 0; i < sameRate.Count; i++) Apply(sameRate[i], sameRateGradients[i]);
            });
        });
    }

    /// <summary>
    /// Base-class hook for batched GPU multi-tensor execution across a streaming segment's parameters.
    /// Returns <c>true</c> when every parameter in the batch has been updated (including deferred quantized tensors),
    /// or <c>false</c> to run the base per-parameter <see cref="Apply"/> loop.
    /// </summary>
    protected virtual bool TryApplyBatchOnGpu(
        IReadOnlyList<Tensor<T>> parameters,
        IReadOnlyList<Tensor<T>> gradients) => false;

    /// <summary>
    /// Shared base-class multi-tensor GPU dispatcher for parameters shorter than <see cref="Min8BitSize"/> that keep
    /// FP32 moments on device, deferring quantized or ineligible parameters cleanly to <see cref="Apply"/>.
    /// </summary>
    protected bool TryApplySmallParametersGpuListStep(
        IReadOnlyList<Tensor<T>> parameters,
        IReadOnlyList<Tensor<T>> gradients,
        Dictionary<Tensor<T>, bool> keepsMomentsOnGpu,
        Dictionary<Tensor<float>, Tensor<float>[]> gpuFp32SmallState,
        string listStepName,
        int stateCount,
        params object[] scalarArguments)
    {
        if (typeof(T) != typeof(float)
            || UseBf16Moments
            || Min8BitSize <= 0
            || AiDotNet.Tensors.Engines.AiDotNetEngine.Current is not AiDotNet.Tensors.Engines.DirectGpuTensorEngine)
        {
            return false;
        }

        var method = Optimizers.GpuListStepBridge.Resolve(listStepName, stateCount, scalarArguments);
        if (method is null) return false;

        int count = parameters.Count;
        var mtParams = new List<Tensor<float>>(count);
        var mtGrads = new List<Tensor<float>>(count);
        var mtStates = new List<Tensor<float>>[stateCount];
        for (int s = 0; s < stateCount; s++) mtStates[s] = new List<Tensor<float>>(count);
        var mtSourceRefs = new List<Tensor<T>>(count);
        var mtOrigGrads = new List<Tensor<T>>(count);
        List<int>? deferredIndices = null;

        for (int i = 0; i < count; i++)
        {
            var p = parameters[i];
            var g = gradients[i];
            if (p is null) throw new ArgumentNullException(nameof(parameters));
            if (g is null) throw new ArgumentNullException(nameof(gradients));
            int len = p.Length;
            bool eligible = len > 0
                && g.Length == len
                && len < Min8BitSize
                && (!keepsMomentsOnGpu.TryGetValue(p, out bool prevOnGpu) || prevOnGpu);
            if (!eligible)
            {
                (deferredIndices ??= new List<int>()).Add(i);
                continue;
            }

            var pFloat = System.Runtime.CompilerServices.Unsafe.As<Tensor<T>, Tensor<float>>(ref p);
            var gFloat = System.Runtime.CompilerServices.Unsafe.As<Tensor<T>, Tensor<float>>(ref g);
            if (!gpuFp32SmallState.TryGetValue(pFloat, out var stateArr)
                || stateArr.Length != stateCount
                || stateArr[0].Length != len)
            {
                stateArr = new Tensor<float>[stateCount];
                for (int s = 0; s < stateCount; s++)
                    stateArr[s] = AiDotNet.Tensors.Engines.Gpu.GpuOptimizer.CreateStateTensor(pFloat._shape);
                gpuFp32SmallState[pFloat] = stateArr;
            }

            mtParams.Add(pFloat);
            mtGrads.Add(gFloat);
            for (int s = 0; s < stateCount; s++) mtStates[s].Add(stateArr[s]);
            mtSourceRefs.Add(p);
            mtOrigGrads.Add(g);
        }

        if (mtParams.Count > 0)
        {
            if (Optimizers.GpuListStepBridge.TryInvokeLists(method, mtParams, mtGrads, mtStates, scalarArguments))
            {
                for (int i = 0; i < mtSourceRefs.Count; i++)
                    keepsMomentsOnGpu[mtSourceRefs[i]] = true;
            }
            else
            {
                for (int i = 0; i < mtSourceRefs.Count; i++)
                    Apply(mtSourceRefs[i], mtOrigGrads[i]);
            }
        }

        if (deferredIndices is not null)
        {
            for (int i = 0; i < deferredIndices.Count; i++)
            {
                int idx = deferredIndices[i];
                Apply(parameters[idx], gradients[idx]);
            }
        }

        return true;
    }

    public virtual void Apply(Tensor<T> param, Tensor<T> grad)
    {
        if (param is null) throw new ArgumentNullException(nameof(param));
        if (grad is null) throw new ArgumentNullException(nameof(grad));

        int length = param.Length;
        if (length == 0)
        {
            throw new ArgumentException(
                $"{_optimizerName}.Apply: param is empty (length == 0); a zero-length parameter should never be registered as a training source.",
                nameof(param));
        }

        if (grad.Length != length)
        {
            throw new ArgumentException(
                $"{_optimizerName}.Apply: gradient length {grad.Length} does not match param length {length}.",
                nameof(grad));
        }

        if (TryStageIfActive(param, grad))
            return;

        if (UseBf16Moments || length < Min8BitSize)
        {
            ApplyUnquantized(param, grad, length);
            return;
        }

        int numBlocks = (length + BlockSize - 1) / BlockSize;
        if (!_state.TryGetValue(param, out var state) || state.Length != length)
        {
            state = new QuantizedState(_signedMoments.Length, length, numBlocks, _signedMoments);
            _state[param] = state;
        }

        PrepareParameter(param, grad, state, length);
        ApplyBlocks(param, grad, state, length);
    }

    protected virtual void PrepareParameter(Tensor<T> param, Tensor<T> grad, QuantizedState state, int length)
    {
    }

    protected abstract double UpdateElement(
        double parameter,
        double gradient,
        ReadOnlySpan<double> moments,
        Span<double> nextMoments,
        int index);

    protected double ToDouble(T value) => _ops.ToDouble(value);

    protected T FromDouble(double value) => _ops.FromDouble(value);

    protected double Dequantize(QuantizedState state, int moment, int index)
    {
        int block = index / BlockSize;
        double scale = state.Scales[moment][block];
        byte q = state.Quantized[moment][index];
        return _signedMoments[moment] ? (q - 128) * scale : q * scale;
    }

    [AiDotNet.Attributes.ScalarKernel("Memory-bounded streaming norm that skips non-finite elements without an O(n) staging buffer.")]
    protected double L2Norm(Tensor<T> tensor)
    {
        double sum = 0.0;
        for (int i = 0; i < tensor.Length; i++)
        {
            double v = ToDouble(tensor[i]);
            if (double.IsNaN(v) || double.IsInfinity(v)) continue;
            sum += v * v;
        }

        return Math.Sqrt(sum);
    }

    protected double ApplyDecoupledWeightDecay(double parameter, double weightDecay)
    {
        return weightDecay == 0.0 ? parameter : parameter - LearningRate * weightDecay * parameter;
    }

    protected double ClampUpdate(double update)
    {
        double maxStep = LearningRate * MaxUpdateRatio;
        if (maxStep <= 0.0 || double.IsNaN(maxStep) || double.IsInfinity(maxStep))
            return update;

        if (double.IsNaN(update) || double.IsInfinity(update))
            return update > 0 ? maxStep : -maxStep;
        if (update > maxStep) return maxStep;
        if (update < -maxStep) return -maxStep;
        return update;
    }

    // Only parallelize the block loop when there is enough work to amortize thread
    // dispatch. Small parameters (biases, norms) stay on the serial, zero-dispatch path.
    private const int ParallelApplyMinLength = 1 << 15;

    private void ApplyBlocks(Tensor<T> param, Tensor<T> grad, QuantizedState state, int length)
    {
        int momentCount = _signedMoments.Length;

        // Force any lazy-graph realization / streaming-weight rehydration ONCE on this thread,
        // then try to grab the LIVE contiguous backing arrays. For trainable weights and their
        // gradients (simple, contiguous, CPU-resident storage) this lets us update the parameter
        // array IN PLACE with raw indexing — no per-element tensor-indexer overhead (each
        // GetFlat/SetFlat re-checks materialization, bounds, and does an Interlocked version
        // bump) — and bump the version exactly ONCE at the end. Views / GPU-resident / lazy
        // tensors return null here and fall back to the per-element indexer. Either way each
        // block updates a DISJOINT parameter/gradient/state slice, so the loop parallelizes
        // with per-worker scratch and stays deterministic (no O(n) staging buffer, so the
        // memory-bounded design is preserved).
        _ = _ops.ToDouble(param[0]);
        _ = _ops.ToDouble(grad[0]);
        T[]? paramArr = param.GetLiveBackingArrayOrNull();
        T[]? gradArr = grad.GetLiveBackingArrayOrNull();

        if (length < ParallelApplyMinLength || state.NumBlocks < 2 || Environment.ProcessorCount < 2)
        {
            for (int b = 0; b < state.NumBlocks; b++)
            {
                ApplyOneBlock(b, param, grad, paramArr, gradArr, state, length, momentCount,
                    _previousMomentValues, _nextMomentValues, _momentScratch, _momentMax);
            }
        }
        else
        {
            System.Threading.Tasks.Parallel.For(
                0,
                state.NumBlocks,
                () => new BlockScratch(momentCount, BlockSize),
                (b, _, scratch) =>
                {
                    ApplyOneBlock(b, param, grad, paramArr, gradArr, state, length, momentCount,
                        scratch.Previous, scratch.Next, scratch.MomentScratch, scratch.MomentMax);
                    return scratch;
                },
                _ => { });
        }

        // The raw-array write path bypasses the indexer's per-element version bump, so bump
        // once here to invalidate any cached GPU buffer for the now-mutated parameter.
        if (paramArr is not null) param.IncrementVersion();
    }

    /// <summary>
    /// The CPU step for the BF16 and FP32 moment layouts: the same per-element update as the 8-bit path, with each
    /// moment read from and written back to its 2-byte or 4-byte slot instead of a quantized block.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Each element's moments are decoded from their BF16 or FP32 slots, updated by the subclass's per-element "
        + "UpdateElement and re-encoded, as ApplyOneBlock does for the 8-bit layout; the indexer is only the fallback for "
        + "a parameter or gradient without a live backing array.")]
    private void ApplyUnquantized(Tensor<T> param, Tensor<T> grad, int length)
    {
        int momentCount = _signedMoments.Length;
        ushort[][]? bf16 = null;
        float[][]? fp32 = null;
        if (UseBf16Moments)
        {
            if (!_bf16State.TryGetValue(param, out bf16) || bf16[0].Length != length)
            {
                // BF16 bits 0x0000 are +0.0, so a fresh array is the zero initial moment.
                bf16 = new ushort[momentCount][];
                for (int m = 0; m < momentCount; m++) bf16[m] = new ushort[length];
                _bf16State[param] = bf16;
            }
        }
        else if (!_fp32State.TryGetValue(param, out fp32) || fp32[0].Length != length)
        {
            fp32 = new float[momentCount][];
            for (int m = 0; m < momentCount; m++) fp32[m] = new float[length];
            _fp32State[param] = fp32;
        }

        _ = _ops.ToDouble(param[0]);
        _ = _ops.ToDouble(grad[0]);
        T[]? paramArr = param.GetLiveBackingArrayOrNull();
        T[]? gradArr = grad.GetLiveBackingArrayOrNull();
        var previous = _previousMomentValues.AsSpan(0, momentCount);
        var next = _nextMomentValues.AsSpan(0, momentCount);

        for (int i = 0; i < length; i++)
        {
            for (int m = 0; m < momentCount; m++)
            {
                double value = bf16 is not null
                    ? BitConverterHelper.Bf16BitsToFloat(bf16[m][i])
                    : fp32 is not null ? fp32[m][i] : 0.0;
                previous[m] = value;
                next[m] = value;
            }

            double gradientValue = gradArr is not null ? ToDouble(gradArr[i]) : ToDouble(grad[i]);
            if (!double.IsNaN(gradientValue) && !double.IsInfinity(gradientValue))
            {
                double parameterValue = paramArr is not null ? ToDouble(paramArr[i]) : ToDouble(param[i]);
                double nextParameter = UpdateElement(parameterValue, gradientValue, previous, next, i);
                if (!double.IsNaN(nextParameter) && !double.IsInfinity(nextParameter))
                {
                    if (paramArr is not null) paramArr[i] = FromDouble(nextParameter);
                    else param[i] = FromDouble(nextParameter);
                }
            }

            for (int m = 0; m < momentCount; m++)
            {
                if (bf16 is not null) bf16[m][i] = BitConverterHelper.FloatToBf16Bits((float)next[m]);
                else if (fp32 is not null) fp32[m][i] = (float)next[m];
            }
        }

        if (paramArr is not null) param.IncrementVersion();
    }

    [AiDotNet.Attributes.ScalarKernel("Memory-bounded block update: the live-array path is raw indexing, and views or device tensors fall back to the indexer per element so no O(n) staging buffer is allocated.")]
    private void ApplyOneBlock(
        int b, Tensor<T> param, Tensor<T> grad, T[]? paramArr, T[]? gradArr,
        QuantizedState state, int length, int momentCount,
        double[] previous, double[] next, double[][] momentScratch, double[] momentMax)
    {
        int start = b * BlockSize;
        int end = Math.Min(start + BlockSize, length);
        for (int m = 0; m < momentCount; m++) momentMax[m] = 0.0;

        var previousSpan = previous.AsSpan(0, momentCount);
        var nextSpan = next.AsSpan(0, momentCount);

        for (int i = start; i < end; i++)
        {
            int local = i - start;
            for (int m = 0; m < momentCount; m++)
            {
                double value = Dequantize(state, m, i);
                previous[m] = value;
                next[m] = value;
            }

            double gradientValue = gradArr is not null ? ToDouble(gradArr[i]) : ToDouble(grad[i]);
            if (!double.IsNaN(gradientValue) && !double.IsInfinity(gradientValue))
            {
                double parameterValue = paramArr is not null ? ToDouble(paramArr[i]) : ToDouble(param[i]);
                double nextParameter = UpdateElement(parameterValue, gradientValue, previousSpan, nextSpan, i);
                if (!double.IsNaN(nextParameter) && !double.IsInfinity(nextParameter))
                {
                    if (paramArr is not null) paramArr[i] = FromDouble(nextParameter);
                    else param[i] = FromDouble(nextParameter);
                }
            }

            for (int m = 0; m < momentCount; m++)
            {
                double value = next[m];
                momentScratch[m][local] = value;
                double magnitude = _signedMoments[m] ? Math.Abs(value) : Math.Max(0.0, value);
                if (magnitude > momentMax[m]) momentMax[m] = magnitude;
            }
        }

        for (int m = 0; m < momentCount; m++)
        {
            double divisor = _signedMoments[m] ? 127.0 : 255.0;
            double scale = momentMax[m] / divisor;
            if (scale < 1e-10 || double.IsNaN(scale) || double.IsInfinity(scale))
                scale = 1e-10;
            state.Scales[m][b] = scale;

            double invScale = 1.0 / scale;
            for (int i = start; i < end; i++)
            {
                int local = i - start;
                double value = momentScratch[m][local];
                if (_signedMoments[m])
                {
                    int q = (int)Math.Round(value * invScale);
                    if (q < -127) q = -127;
                    else if (q > 127) q = 127;
                    state.Quantized[m][i] = (byte)(q + 128);
                }
                else
                {
                    int q = (int)Math.Round(Math.Max(0.0, value) * invScale);
                    if (q < 0) q = 0;
                    else if (q > 255) q = 255;
                    state.Quantized[m][i] = (byte)q;
                }
            }
        }
    }

    /// <summary>
    /// Per-worker moment scratch for the parallel block loop. Each parallel worker owns one
    /// instance (allocated once per worker via <c>Parallel.For</c> localInit, reused across the
    /// blocks that worker handles), so no two threads share the requantization scratch.
    /// </summary>
    private sealed class BlockScratch
    {
        public readonly double[] Previous;
        public readonly double[] Next;
        public readonly double[][] MomentScratch;
        public readonly double[] MomentMax;

        public BlockScratch(int momentCount, int blockSize)
        {
            Previous = new double[momentCount];
            Next = new double[momentCount];
            MomentMax = new double[momentCount];
            MomentScratch = new double[momentCount][];
            for (int m = 0; m < momentCount; m++)
                MomentScratch[m] = new double[blockSize];
        }
    }
}

