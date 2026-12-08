using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.Optimizers;

/// <summary>
/// Exact-write optimizer: a Kronecker-factored, infinite-memory least-squares write of every linear map's weight, with
/// AdamW for all other parameters.
/// </summary>
/// <typeparam name="T">The numeric type (<see cref="float"/> or <see cref="double"/>).</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// For a linear map <c>Z = X W</c> (<c>W</c> of shape <c>[in, out]</c>) the step is
/// <c>W &lt;- W - eta t0 rsc (A + lambda I)^-1 (dL/dW s) S^-1</c>:
/// </para>
/// <list type="bullet">
/// <item><description><c>A = sum_t X_t^T X_t</c> over every step so far (estimated from a row sample of each step), so the
/// write solves the least-squares problem over all data seen, not over the current batch.</description></item>
/// <item><description><c>lambda = t0 mean(diag A) / t</c>: a prior toward the current weight worth <c>t0</c> steps of data at
/// the current activation scale.</description></item>
/// <item><description><c>s = rms(Z) / rms(dL/dZ)</c> maps the gradient to a pre-activation target scale, so the step does not
/// depend on the loss normalization.</description></item>
/// <item><description><c>S</c>: the output-gradient second moment, normalized to mean diagonal 1 and damped by 0.1, refreshed
/// every 20 steps from the full-batch <c>G^T G</c>, for outputs up to 512 wide (identity above).</description></item>
/// <item><description>The inverse of <c>A + lambda I</c> is refactorized every
/// <see cref="ExactWriteOptimizerOptions{T, TInput, TOutput}.FactorRefreshEvery"/> steps; in between it is rescaled by
/// <c>rsc = hbar_0 / hbar_t</c>, the ratio of mean diagonals.</description></item>
/// <item><description>The relative change of each weight is capped at
/// <see cref="ExactWriteOptimizerOptions{T, TInput, TOutput}.TrustRegion"/>.</description></item>
/// <item><description>Transport: when a layer's input is the output of another written layer's op (two projections of an
/// MLP block), its statistics are carried through the lower layer's accumulated change every
/// <see cref="ExactWriteOptimizerOptions{T, TInput, TOutput}.TransportEvery"/> steps, to first order:
/// with <c>P = dW_below diag(mean act'(Z_below))</c> and <c>K = sum X_below^T X</c>,
/// <c>A += P^T K + K^T P + P^T A_below P</c> and <c>K += A_below P</c>.</description></item>
/// </list>
/// <para>
/// The layer statistics come from the tape (<see cref="TapeStepContext{T}.LayerStatistics"/>), so the exact write applies to
/// models trained through the tape path (<c>AiModelBuilder</c> with a neural network, in memory or streaming). Matrix
/// parameters no linear op consumes (embedding tables), weights used by more than one linear op per step, vectors, and
/// every parameter of a non-tape model take the inherited AdamW step. The first step only warms up statistics: matrix
/// parameters are not changed on it.
/// </para>
/// </remarks>
[ComponentType(ComponentType.Optimizer)]
[PipelineStage(PipelineStage.Training)]
public class ExactWriteOptimizer<T, TInput, TOutput> : AdamWOptimizer<T, TInput, TOutput>
{
    private const int OutputFactorMaxDim = 512;
    private const int OutputFactorRefreshEvery = 20;
    private const double OutputFactorDamping = 0.1;
    private const int WarmupRefreshMultiple = 20;

    private ExactWriteOptimizerOptions<T, TInput, TOutput> _ewOptions;
    private readonly Dictionary<Tensor<T>, LayerState> _layers = new(TensorReferenceComparer<Tensor<T>>.Instance);
    private readonly Dictionary<int, Tensor<T>> _eye = new();
    private readonly List<Tensor<T>> _adamParameters = new();
    private bool _firstStepDone;

    /// <summary>Creates the optimizer.</summary>
    /// <param name="model">The model to optimize, or null when bound later by <c>AiModelBuilder</c>.</param>
    /// <param name="options">Exact-write options; defaults when null.</param>
    public ExactWriteOptimizer(
        IFullModel<T, TInput, TOutput>? model = null,
        ExactWriteOptimizerOptions<T, TInput, TOutput>? options = null)
        : base(model, ValidateAndReturn(options ?? new ExactWriteOptimizerOptions<T, TInput, TOutput>()))
    {
        _ewOptions = (ExactWriteOptimizerOptions<T, TInput, TOutput>)GetOptions();
    }

    private static ExactWriteOptimizerOptions<T, TInput, TOutput> ValidateAndReturn(
        ExactWriteOptimizerOptions<T, TInput, TOutput> options)
    {
        if (typeof(T) != typeof(float) && typeof(T) != typeof(double))
            throw new NotSupportedException("ExactWriteOptimizer supports float and double.");
        options.Validate();
        return options;
    }

    /// <summary>Number of weights written by the exact-write step on the most recent step (diagnostic).</summary>
    internal int LastStepExactWriteCount { get; private set; }

    /// <summary>Whether the most recent exact write ran on a GPU engine (diagnostic).</summary>
    internal bool LastStepOnGpu { get; private set; }

    /// <summary>Number of transports applied so far (diagnostic).</summary>
    internal int TransportCount { get; private set; }

    /// <inheritdoc />
    protected override bool RequiresLayerStatistics => true;

    /// <inheritdoc />
    /// <remarks>No streaming optimizer implements the exact write, so streaming always runs this one.</remarks>
    internal override bool RequiresNativeStreamingStep => true;

    /// <inheritdoc />
    protected override LayerStatisticsCapture<T> CreateLayerStatisticsCapture()
        => new(_ewOptions.StatSubsample, minimumRows: 16, seed: 12345);

    /// <inheritdoc />
    protected override void OnLayerStatisticsStepBegin(LayerStatisticsCapture<T> capture)
    {
        foreach (var w in capture.Statistics.Keys)
        {
            if (w.Shape[1] > OutputFactorMaxDim) continue;
            int next = (_layers.TryGetValue(w, out var st) ? st.Seen : 0) + 1;
            if (next % OutputFactorRefreshEvery == 1) capture.RequestOutputGram(w);
        }
    }

    /// <inheritdoc />
    protected override void UpdateOptions(OptimizationAlgorithmOptions<T, TInput, TOutput> options)
    {
        if (options is not ExactWriteOptimizerOptions<T, TInput, TOutput> ew)
            throw new ArgumentException("Invalid options type. Expected ExactWriteOptimizerOptions.", nameof(options));
        ew.Validate();
        base.UpdateOptions(options);
        _ewOptions = ew;
    }

    /// <inheritdoc />
    public override void Reset()
    {
        base.Reset();
        _layers.Clear();
        _adamParameters.Clear();
        _firstStepDone = false;
        LastStepExactWriteCount = 0;
        TransportCount = 0;
        ResetLayerStatistics();
    }

    /// <inheritdoc />
    protected override void StepCore(TapeStepContext<T> context)
    {
        // Anomaly guard: skip the whole step before any statistic or parameter changes.
        if (HasAnomalousTapeGradients(context))
        {
            ReportRetainedOutputUpdateRejected();
            return;
        }

        var capture = context.LayerStatistics;
        var written = new List<(Tensor<T> W, LinearLayerStatistics<T> Stats)>();
        _adamParameters.Clear();
        foreach (var p in context.Parameters)
        {
            if (p.Rank == 2 && !_firstStepDone)
                continue; // statistics warm-up: no capture existed during this step's backward
            if (p.Rank == 2 && capture is not null && capture.Statistics.TryGetValue(p, out var stats)
                && stats.Step == capture.StepIndex && stats.CaptureCount == 1
                && stats.InputRows is not null && stats.PreActivationRows is not null && stats.PreActivationGradientRows is not null
                && context.Gradients.ContainsKey(p))
            {
                written.Add((p, stats));
            }
            else
            {
                _adamParameters.Add(p);
            }
        }
        _firstStepDone = true;

        if (_adamParameters.Count > 0)
            base.StepCore(new TapeStepContext<T>(_adamParameters, context.Gradients, context.Loss));

        double lrScale = GetCurrentLearningRate() / _ewOptions.InitialLearningRate;
        var done = new HashSet<Tensor<T>>(TensorReferenceComparer<Tensor<T>>.Instance);
        var byWeight = new Dictionary<Tensor<T>, LinearLayerStatistics<T>>(TensorReferenceComparer<Tensor<T>>.Instance);
        foreach (var (w, s) in written) byWeight[w] = s;
        foreach (var (w, s) in written) WriteInOrder(w, s, byWeight, done, context, lrScale);
        LastStepExactWriteCount = written.Count;
        LastStepOnGpu = Engine is DirectGpuTensorEngine;
    }

    // Lower layers first: a layer's transport uses the change its feeder made on this step.
    private void WriteInOrder(Tensor<T> w, LinearLayerStatistics<T> s,
        Dictionary<Tensor<T>, LinearLayerStatistics<T>> byWeight, HashSet<Tensor<T>> done,
        TapeStepContext<T> context, double lrScale)
    {
        if (!done.Add(w)) return;
        if (s.Feeder is { } f && byWeight.TryGetValue(f, out var fs)) WriteInOrder(f, fs, byWeight, done, context, lrScale);
        Write(w, s, byWeight, context, lrScale);
    }

    private void Write(Tensor<T> w, LinearLayerStatistics<T> s,
        Dictionary<Tensor<T>, LinearLayerStatistics<T>> byWeight, TapeStepContext<T> context, double lrScale)
    {
        var e = Engine;
        int inF = w.Shape[0], outF = w.Shape[1];
        var x = s.InputRows ?? throw new InvalidOperationException("Missing input rows.");
        var z = s.PreActivationRows ?? throw new InvalidOperationException("Missing pre-activation rows.");
        var g = s.PreActivationGradientRows ?? throw new InvalidOperationException("Missing gradient rows.");
        double sw = s.RowScale;

        if (!_layers.TryGetValue(w, out var st))
        {
            st = new LayerState(State(new[] { inF, inF }), typeof(T) == typeof(float) ? State(new[] { inF, inF }) : null);
            _layers[w] = st;
        }

        // A += sw Xs^T Xs  (compensated summation in float32, so the infinite-memory sum keeps full precision)
        var xtx = e.TensorMultiplyScalar(e.TensorMatMul(e.TensorTranspose(x), x), NumOps.FromDouble(sw));
        st.AddToA(e, xtx);
        st.Seen++;

        // Transport through the feeder's change (statistics of both layers come from the same sampled rows).
        bool transported = false;
        if (_ewOptions.TransportEvery > 0 && s.Feeder is { } feeder && byWeight.TryGetValue(feeder, out var fs)
            && _layers.TryGetValue(feeder, out var below) && fs.InputRows is { } xb && xb.Shape[0] == x.Shape[0]
            && feeder.Shape[1] == inF)
        {
            st.K = Accumulate(st.K, e.TensorMultiplyScalar(e.TensorMatMul(e.TensorTranspose(xb), x), NumOps.FromDouble(sw)));
            var dsum = fs.ActivationDerivativeRows is { } d ? e.ReduceSum(d, new[] { 0 }, false) : Ones(inF, x.Shape[0]);
            st.DSum = Accumulate(st.DSum, e.TensorMultiplyScalar(dsum, NumOps.FromDouble(sw)));
            st.DCount += x.Shape[0] * sw;
            if (st.Seen % _ewOptions.TransportEvery == 0 && st.Pending is { } dWb && st.K is { } k && st.DSum is { } ds)
            {
                var dbar = e.TensorMultiplyScalar(ds, NumOps.FromDouble(1.0 / Math.Max(1.0, st.DCount)));
                var pMat = e.TensorMultiply(dWb, dbar);                          // [in_below, in] = dW_below diag(dbar)
                var pT = e.TensorTranspose(pMat);
                var t1 = e.TensorMatMul(pT, k);                                  // [in, in]
                var quad = e.TensorMatMul(pT, e.TensorMatMul(below.A, pMat));    // P^T A_below P
                st.AddToA(e, e.TensorAdd(e.TensorAdd(t1, e.TensorTranspose(t1)), quad));
                e.TensorAddInPlace(k, e.TensorMatMul(below.A, pMat));
                st.Pending = null;
                transported = true;
                TransportCount++;
            }
        }

        // lambda = t0 mean(diag A) / t, hbar = mean(diag A) + lambda   (device scalars)
        var meanDiag = MeanDiagonal(st.A, inF);
        double t0 = _ewOptions.PriorSteps;
        var hbar = e.TensorMultiplyScalar(meanDiag, NumOps.FromDouble(1.0 + t0 / st.Seen));
        bool refresh = st.HInv is null || transported || st.Seen < WarmupRefreshMultiple * _ewOptions.FactorRefreshEvery
            || st.Seen % _ewOptions.FactorRefreshEvery == 0;
        if (refresh)
        {
            var lambda = e.TensorMultiplyScalar(meanDiag, NumOps.FromDouble(t0 / st.Seen));
            var h = e.TensorAdd(st.A, e.TensorMultiply(Eye(inF), lambda));
            st.HInv = Persist(st.HInv, SpdInverse(h, inF));
            st.HBar0 = Persist(st.HBar0, hbar);
        }
        var rsc = e.TensorDivide(st.HBar0 ?? hbar, hbar);

        // Output factor (refreshed from the full-batch Gram when one was captured on this step).
        var gsc = e.TensorSqrt(e.TensorDivide(e.ReduceSum(e.TensorSquare(z), null),
            e.TensorAddScalar(e.ReduceSum(e.TensorSquare(g), null), NumOps.FromDouble(1e-30))));
        if (outF <= OutputFactorMaxDim && s.OutputGradientGram is { } gram)
        {
            var add = e.TensorMultiply(e.TensorMultiplyScalar(gram, NumOps.FromDouble(OutputFactorRefreshEvery)), e.TensorSquare(gsc));
            st.S = Accumulate(st.S, add);
            var sMean = MeanDiagonal(st.S, outF);
            var sn = e.TensorDivide(st.S, e.TensorAddScalar(sMean, NumOps.FromDouble(1e-30)));
            st.SInv = Persist(st.SInv, SpdInverse(e.TensorAdd(sn, e.TensorMultiplyScalar(Eye(outF), NumOps.FromDouble(OutputFactorDamping))), outF));
        }

        // dW = eta t0 rsc gsc HInv (dL/dW) SInv, capped at TrustRegion ||W||
        var grad = context.Gradients[w];
        if (!grad._shape.SequenceEqual(w._shape)) grad = e.Reshape(grad, w._shape);
        var step = e.TensorMatMul(st.HInv ?? throw new InvalidOperationException("Missing factor."), grad);
        if (st.SInv is { } sInv) step = e.TensorMatMul(step, sInv);
        var coef = e.TensorMultiplyScalar(e.TensorMultiply(rsc, gsc), NumOps.FromDouble(_ewOptions.Eta * lrScale * t0));
        step = e.TensorMultiply(step, coef);
        var wNorm = e.TensorSqrt(e.ReduceSum(e.TensorSquare(w), null));
        var dNorm = e.TensorAddScalar(e.TensorSqrt(e.ReduceSum(e.TensorSquare(step), null)), NumOps.FromDouble(1e-30));
        var cap = e.TensorMin(e.TensorMultiplyScalar(e.TensorDivide(wNorm, dNorm), NumOps.FromDouble(_ewOptions.TrustRegion)), NumOps.One);
        step = e.TensorMultiply(step, cap);
        e.TensorSubtractInPlace(w, step);

        // Hand the applied change to every written layer this one feeds (for their next transport).
        if (_ewOptions.TransportEvery > 0)
        {
            foreach (var kv in byWeight)
            {
                if (!ReferenceEquals(kv.Value.Feeder, w) || !_layers.TryGetValue(kv.Key, out var above)) continue;
                // applied change = -step
                if (above.Pending is null) above.Pending = Persist(null, e.TensorNegate(step));
                else e.TensorSubtractInPlace(above.Pending, step);
            }
        }
    }

    // Optimizer state lives in tensors the optimizer owns (on the device for a float model on a GPU engine); step results
    // are copied in, so no state aliases a step-scoped temporary.
    private Tensor<T> State(int[] shape)
        => CreateOptimizerStateTensor(shape, typeof(T) == typeof(float) && AiDotNetEngine.Current is DirectGpuTensorEngine);

    private Tensor<T> Persist(Tensor<T>? slot, Tensor<T> value)
    {
        if (slot is null || !slot._shape.SequenceEqual(value._shape)) slot = State((int[])value._shape.Clone());
        Engine.TensorCopy(value, slot);
        return slot;
    }

    private Tensor<T> Accumulate(Tensor<T>? acc, Tensor<T> add)
    {
        if (acc is null) return Persist(null, add);
        Engine.TensorAddInPlace(acc, add);
        return acc;
    }

    private Tensor<T> Ones(int n, int count)
    {
        var t = new Tensor<T>(new[] { n });
        t.AsWritableSpan().Fill(NumOps.FromDouble(count));
        return t;
    }

    // mean(diag M) as a device scalar: sum(M * I) / n (no host round trip).
    private Tensor<T> MeanDiagonal(Tensor<T> m, int n)
        => Engine.TensorMultiplyScalar(Engine.ReduceSum(Engine.TensorMultiply(m, Eye(n)), null), NumOps.FromDouble(1.0 / n));

    private Tensor<T> Eye(int n)
    {
        if (!_eye.TryGetValue(n, out var eye)) _eye[n] = eye = Persist(null, Engine.TensorEye<T>(n));
        return eye;
    }

    // Inverse of a symmetric positive-definite matrix through its Cholesky factor; on a failed factorization the matrix
    // is regularized by 1e-3 of its mean diagonal and refactorized.
    private Tensor<T> SpdInverse(Tensor<T> h, int n)
    {
        for (int attempt = 0; ; attempt++)
        {
            if (typeof(T) == typeof(float))
            {
                var (f, info) = Linalg.CholeskyEx((Tensor<float>)(object)h);
                if (info.Length == 0 || info.ToArray().All(v => v == 0) || attempt > 0)
                    return (Tensor<T>)(object)Linalg.CholeskyInverse(f);
            }
            else
            {
                var (f, info) = Linalg.CholeskyEx((Tensor<double>)(object)h);
                if (info.Length == 0 || info.ToArray().All(v => v == 0) || attempt > 0)
                    return (Tensor<T>)(object)Linalg.CholeskyInverse(f);
            }
            var e = Engine;
            var md = e.TensorMultiplyScalar(MeanDiagonal(h, n), NumOps.FromDouble(1e-3));
            h = e.TensorAdd(h, e.TensorMultiply(Eye(n), md));
        }
    }

    private sealed class LayerState
    {
        public LayerState(Tensor<T> a, Tensor<T>? compensation)
        {
            A = a;
            Compensation = compensation;
        }

        public Tensor<T> A;
        public Tensor<T>? Compensation;
        public int Seen;
        public Tensor<T>? HInv;
        public Tensor<T>? HBar0;
        public Tensor<T>? S;
        public Tensor<T>? SInv;
        public Tensor<T>? K;
        public Tensor<T>? DSum;
        public double DCount;
        public Tensor<T>? Pending;

        // Kahan: A += x with the rounding error of each add carried into the next.
        public void AddToA(IEngine e, Tensor<T> x)
        {
            if (Compensation is null)
            {
                e.TensorAddInPlace(A, x);
                return;
            }
            var y = e.TensorSubtract(x, Compensation);
            var t = e.TensorAdd(A, y);
            var c = e.TensorSubtract(e.TensorSubtract(t, A), y);
            e.TensorCopy(c, Compensation);
            e.TensorCopy(t, A);
        }
    }
}
