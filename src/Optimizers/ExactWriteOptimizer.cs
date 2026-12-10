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
    private readonly Dictionary<int, Tensor<T>> _onesSquare = new();
    private readonly Dictionary<(int, double), Tensor<T>> _filled = new();
    private readonly List<Action> _deviceWork = new();
    private readonly System.Text.StringBuilder _planKey = new();
    private readonly List<Tensor<T>> _bound = new();
    private Tensor<T>? _lrScale;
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
        ReleaseStepGraphs();
    }

    /// <inheritdoc />
    public override void Reset()
    {
        base.Reset();
        ReleaseStepGraphs();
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

        SetStepScalar(_lrScale ??= new Tensor<T>(Array.Empty<int>()), GetCurrentLearningRate() / _ewOptions.InitialLearningRate);
        var done = new HashSet<Tensor<T>>(TensorReferenceComparer<Tensor<T>>.Instance);
        var byWeight = new Dictionary<Tensor<T>, LinearLayerStatistics<T>>(TensorReferenceComparer<Tensor<T>>.Instance);
        foreach (var (w, s) in written) byWeight[w] = s;
        _deviceWork.Clear();
        _planKey.Clear();
        _bound.Clear();
        BeginStepStaging();
        foreach (var (w, s) in written) PlanInOrder(w, s, byWeight, done, context);
        var parameters = written.Select(ws => ws.W).ToArray();
        _bound.Add(_lrScale);
        RunDeviceStep(_planKey.ToString(), _bound, parameters, StateTensors(), () =>
        {
            foreach (var work in _deviceWork) work();
        });
        _deviceWork.Clear();
        _bound.Clear();
        LastStepExactWriteCount = written.Count;
        LastStepOnGpu = Engine is DirectGpuTensorEngine;
    }

    // Lower layers first: a layer's transport uses the change its feeder made on this step.
    private void PlanInOrder(Tensor<T> w, LinearLayerStatistics<T> s,
        Dictionary<Tensor<T>, LinearLayerStatistics<T>> byWeight, HashSet<Tensor<T>> done, TapeStepContext<T> context)
    {
        if (!done.Add(w)) return;
        if (s.Feeder is { } f && byWeight.TryGetValue(f, out var fs)) PlanInOrder(f, fs, byWeight, done, context);
        Plan(w, s, byWeight, context);
    }

    // The host half of a layer's step: every decision and counter, and the per-step scalars (refreshed in place). The device
    // half it queues is then a fixed sequence of engine ops on tensors the optimizer owns, the same on every step that makes
    // the same decisions.
    private void Plan(Tensor<T> w, LinearLayerStatistics<T> s,
        Dictionary<Tensor<T>, LinearLayerStatistics<T>> byWeight, TapeStepContext<T> context)
    {
        int inF = w.Shape[0], outF = w.Shape[1];
        var x = s.InputRows ?? throw new InvalidOperationException("Missing input rows.");
        var z = s.PreActivationRows ?? throw new InvalidOperationException("Missing pre-activation rows.");
        var g = s.PreActivationGradientRows ?? throw new InvalidOperationException("Missing gradient rows.");
        double sw = s.RowScale;
        var grad = context.Gradients[w];

        if (!_layers.TryGetValue(w, out var st))
        {
            st = new LayerState(State(new[] { inF, inF }), typeof(T) == typeof(float) ? State(new[] { inF, inF }) : null);
            _layers[w] = st;
        }
        st.Seen++;

        // Transport through the feeder's change (statistics of both layers come from the same sampled rows).
        LayerState? below = null;
        Tensor<T>? xb = null;
        Tensor<T>? feederDerivative = null;
        bool transportNow = false;
        if (_ewOptions.TransportEvery > 0 && s.Feeder is { } feeder && byWeight.TryGetValue(feeder, out var fs)
            && _layers.TryGetValue(feeder, out var b) && fs.InputRows is { } fx && fx.Shape[0] == x.Shape[0]
            && feeder.Shape[1] == inF)
        {
            below = b;
            xb = fx;
            feederDerivative = fs.ActivationDerivativeRows;
            st.DCount += x.Shape[0] * sw;
            transportNow = st.Seen % _ewOptions.TransportEvery == 0 && st.PendingLive;
            if (transportNow)
            {
                SetStepScalar(st.InverseDCount ??= new Tensor<T>(Array.Empty<int>()), 1.0 / Math.Max(1.0, st.DCount));
                st.PendingLive = false;
                TransportCount++;
            }
        }

        bool warm = st.Seen >= WarmupRefreshMultiple * _ewOptions.FactorRefreshEvery;
        bool refresh = st.HInv is null || transportNow || !warm || st.Seen % _ewOptions.FactorRefreshEvery == 0;
        bool newtonSchulz = false;
        if (refresh)
        {
            // Newton-Schulz from the previous inverse only after warmup and between exact re-anchors; never right after a
            // transport (the factor jumped).
            if (!_ewOptions.UseNewtonSchulzRefresh || transportNow || st.HInv is null || typeof(T) != typeof(float) || !warm
                || ++st.HNewtonSchulzRun >= NewtonSchulzReanchorEvery)
                st.HNewtonSchulzRun = 0;
            else
                newtonSchulz = true;
        }
        var gram = outF <= OutputFactorMaxDim ? s.OutputGradientGram : null;
        SetStepScalar(st.PriorPerStep ??= new Tensor<T>(Array.Empty<int>()), _ewOptions.PriorSteps / st.Seen);

        // Every written layer this one feeds takes the applied change for its next transport.
        var recipients = new List<(LayerState Above, bool Fresh)>();
        if (_ewOptions.TransportEvery > 0)
        {
            foreach (var kv in byWeight)
            {
                if (!ReferenceEquals(kv.Value.Feeder, w) || !_layers.TryGetValue(kv.Key, out var above)) continue;
                recipients.Add((above, !above.PendingLive));
                above.PendingLive = true;
            }
        }

        _planKey.Append(refresh ? 'R' : '-').Append(newtonSchulz ? 'N' : '-').Append(gram is null ? '-' : 'S')
            .Append(below is null ? '-' : transportNow ? 'T' : 'K').Append(st.SInv is null ? '-' : 'I')
            .Append(x.Shape[0]).Append(':').Append(sw.ToString("R", System.Globalization.CultureInfo.InvariantCulture));
        foreach (var (_, fresh) in recipients) _planKey.Append(fresh ? 'f' : 'a');
        _planKey.Append('|');
        _bound.Add(st.PriorPerStep);
        if (transportNow && st.InverseDCount is { } inverseCount) _bound.Add(inverseCount);
        // The device half reads staged copies (fixed addresses when it runs as a recorded graph).
        grad = StageStepInput(grad);
        x = StageStepInput(x);
        z = StageStepInput(z);
        g = StageStepInput(g);
        if (xb is not null) xb = StageStepInput(xb);
        if (feederDerivative is not null) feederDerivative = StageStepInput(feederDerivative);
        if (gram is not null) gram = StageStepInput(gram);
        _bound.Add(grad);
        _bound.Add(x);
        _bound.Add(z);
        _bound.Add(g);
        if (xb is not null) _bound.Add(xb);
        if (feederDerivative is not null) _bound.Add(feederDerivative);
        if (gram is not null) _bound.Add(gram);

        _deviceWork.Add(() => Apply(w, st, x, g, z, sw, grad, below, xb, feederDerivative, transportNow, refresh, newtonSchulz,
            gram, recipients));
    }

    // The device half of a layer's step.
    private void Apply(Tensor<T> w, LayerState st, Tensor<T> x, Tensor<T> g, Tensor<T> z, double sw, Tensor<T> grad,
        LayerState? below, Tensor<T>? xb, Tensor<T>? feederDerivative, bool transportNow, bool refresh, bool newtonSchulz,
        Tensor<T>? gram, List<(LayerState Above, bool Fresh)> recipients)
    {
        var e = Engine;
        int inF = w.Shape[0], outF = w.Shape[1];
        double t0 = _ewOptions.PriorSteps;

        // A += sw Xs^T Xs  (compensated summation in float32, so the infinite-memory sum keeps full precision)
        st.AddToA(e, e.TensorMultiplyScalar(e.TensorMatMul(e.TensorTranspose(x), x), NumOps.FromDouble(sw)));

        if (below is not null && xb is not null)
        {
            st.K = Accumulate(st.K, e.TensorMultiplyScalar(e.TensorMatMul(e.TensorTranspose(xb), x), NumOps.FromDouble(sw)));
            var dsum = feederDerivative is { } d ? e.ReduceSum(d, new[] { 0 }, false) : Filled(inF, x.Shape[0]);
            st.DSum = Accumulate(st.DSum, e.TensorMultiplyScalar(dsum, NumOps.FromDouble(sw)));
            if (transportNow && st.Pending is { } dWb && st.K is { } k && st.DSum is { } ds && st.InverseDCount is { } inverseCount)
            {
                var dbar = e.TensorMultiply(ds, inverseCount);
                var pMat = e.TensorMultiply(dWb, dbar);                          // [in_below, in] = dW_below diag(dbar)
                var pT = e.TensorTranspose(pMat);
                var t1 = e.TensorMatMul(pT, k);                                  // [in, in]
                var quad = e.TensorMatMul(pT, e.TensorMatMul(below.A, pMat));    // P^T A_below P
                st.AddToA(e, e.TensorAdd(e.TensorAdd(t1, e.TensorTranspose(t1)), quad));
                e.TensorAddInPlace(k, e.TensorMatMul(below.A, pMat));
            }
        }

        // lambda = t0 mean(diag A) / t, hbar = mean(diag A) + lambda   (device scalars)
        var meanDiag = MeanDiagonal(st.A, inF);
        var lambda = e.TensorMultiply(meanDiag, st.PriorPerStep ?? throw new InvalidOperationException("Missing step scalar."));
        var hbar = e.TensorAdd(meanDiag, lambda);
        if (refresh)
        {
            var h = e.TensorAdd(st.A, e.TensorMultiply(Eye(inF), lambda));
            st.HInv = Persist(st.HInv, newtonSchulz && st.HInv is { } previous ? NewtonSchulzInverse(h, inF, previous) : SpdInverse(h, inF));
            st.HBar0 = Persist(st.HBar0, hbar);
        }
        var rsc = e.TensorDivide(st.HBar0 ?? hbar, hbar);

        // Output factor (refreshed from the full-batch Gram when one was captured on this step).
        var gsc = e.TensorSqrt(e.TensorDivide(e.ReduceSum(e.TensorSquare(z), null),
            e.TensorAddScalar(e.ReduceSum(e.TensorSquare(g), null), NumOps.FromDouble(1e-30))));
        if (gram is not null)
        {
            var add = e.TensorMultiply(e.TensorMultiplyScalar(gram, NumOps.FromDouble(OutputFactorRefreshEvery)), e.TensorSquare(gsc));
            st.S = Accumulate(st.S, add);
            var sMean = MeanDiagonal(st.S, outF);
            var sn = e.TensorDivide(st.S, e.TensorAddScalar(sMean, NumOps.FromDouble(1e-30)));
            st.SInv = Persist(st.SInv, SpdInverse(e.TensorAdd(sn, e.TensorMultiplyScalar(Eye(outF), NumOps.FromDouble(OutputFactorDamping))), outF));
        }

        // dW = eta t0 lrScale rsc gsc HInv (dL/dW) SInv, capped at TrustRegion ||W||
        if (!grad._shape.SequenceEqual(w._shape)) grad = e.Reshape(grad, w._shape);
        var step = e.TensorMatMul(st.HInv ?? throw new InvalidOperationException("Missing factor."), grad);
        if (st.SInv is { } sInv) step = e.TensorMatMul(step, sInv);
        var coef = e.TensorMultiply(e.TensorMultiplyScalar(e.TensorMultiply(rsc, gsc), NumOps.FromDouble(_ewOptions.Eta * t0)),
            _lrScale ?? throw new InvalidOperationException("Missing step scalar."));
        step = e.TensorMultiply(step, coef);
        var wNorm = e.TensorSqrt(e.ReduceSum(e.TensorSquare(w), null));
        var dNorm = e.TensorAddScalar(e.TensorSqrt(e.ReduceSum(e.TensorSquare(step), null)), NumOps.FromDouble(1e-30));
        var cap = e.TensorMin(e.TensorMultiplyScalar(e.TensorDivide(wNorm, dNorm), NumOps.FromDouble(_ewOptions.TrustRegion)), NumOps.One);
        step = e.TensorMultiply(step, cap);
        if (!TrySubtractFromParameterOnDevice(w, step)) e.TensorSubtractInPlace(w, step);

        // applied change = -step
        foreach (var (above, fresh) in recipients)
        {
            if (fresh || above.Pending is null) above.Pending = Persist(above.Pending, e.TensorNegate(step));
            else e.TensorSubtractInPlace(above.Pending, step);
        }
    }

    // Every state tensor the device half writes.
    private List<Tensor<T>> StateTensors()
    {
        var state = new List<Tensor<T>>();
        foreach (var st in _layers.Values)
        {
            state.Add(st.A);
            foreach (var t in new[] { st.Compensation, st.HInv, st.HBar0, st.S, st.SInv, st.K, st.DSum, st.Pending })
                if (t is not null) state.Add(t);
        }
        return state;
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

    // A persistent vector of n copies of value (a fixed device address, so a replayed step reads the same buffer).
    private Tensor<T> Filled(int n, double value)
    {
        if (!_filled.TryGetValue((n, value), out var t))
        {
            var host = new Tensor<T>(new[] { n });
            host.AsWritableSpan().Fill(NumOps.FromDouble(value));
            _filled[(n, value)] = t = Persist(null, host);
        }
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
        if (typeof(T) == typeof(float) && Engine is AiDotNet.Tensors.Engines.DirectGpuTensorEngine)
            return SpdInverseOnDevice(h, n);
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

    // The device form of SpdInverse with no host read: reading the factorization's info would synchronize the stream and
    // stall the step behind every queued kernel. Both the plain and the regularized inverse are formed on the device; a
    // failed factor leaves a zero pivot, which makes its inverse non-finite, and the selection then takes the
    // regularized one (the same matrix the retry loop would return).
    private Tensor<T> SpdInverseOnDevice(Tensor<T> h, int n)
    {
        var e = Engine;
        var inverse = FloatSpdInverse(h);
        var md = e.TensorMultiplyScalar(MeanDiagonal(h, n), NumOps.FromDouble(1e-3));
        var regularized = FloatSpdInverse(e.TensorAdd(h, e.TensorMultiply(Eye(n), md)));
        // 0 when every entry of the inverse is finite, NaN otherwise; where() takes its first branch on a nonzero (NaN).
        var failed = e.TensorMultiplyScalar(e.ReduceSum(inverse, null), NumOps.Zero);
        return e.TensorWhere(e.TensorMultiply(OnesSquare(n), failed), regularized, inverse);
    }

    // Newton-Schulz steps per refresh: from a warm start with residual r = ||I - H X0|| the residual after k steps is
    // r^(2^k), so three steps take r = 0.1 to the fp32 floor.
    private const int NewtonSchulzSteps = 3;

    // Every this-many-th refresh after warmup is an exact Cholesky inverse, so a rejected Newton-Schulz refresh (which
    // keeps the previous inverse) cannot leave a stale inverse in place for long, without a host read of the verdict.
    private const int NewtonSchulzReanchorEvery = 10;

    // Largest accepted residual ||I - H X||_F of a Newton-Schulz refresh; past it (or on a non-finite result) the
    // previous inverse is kept.
    private const double NewtonSchulzMaxResidual = 0.25;

    // Newton-Schulz refreshes the input factor only: the output factor, refreshed every OutputFactorRefreshEvery steps and
    // lightly damped, moves ||I - S X|| = 3..20 between refreshes even after warmup, outside the convergence region, so it
    // keeps Cholesky. During warmup the factor moves O(1) per refresh (the prior term scales as 1/t), outside Newton-Schulz's
    // convergence region (r < 1): the warm start is used only once the factor moves O(k/t) per refresh.

    // X <- X (2I - H X) from the previous inverse, in true fp32 (TF32 GEMMs would floor the residual near 1e-3 times
    // the condition number). The accept test runs on the device: no host read, so no stream synchronization.
    private Tensor<T> NewtonSchulzInverse(Tensor<T> h, int n, Tensor<T> previous)
    {
        var e = Engine;
        var two = e.TensorMultiplyScalar(Eye(n), NumOps.FromDouble(2.0));
        var mode = AiDotNet.Tensors.Helpers.BlasProvider.GetThreadLocalDeterministicMode();
        AiDotNet.Tensors.Helpers.BlasProvider.SetThreadLocalDeterministicMode(true);
        try
        {
            // Warm start rescaled by the scalar minimizing ||I - a H X||_F: a = tr(H X) / ||H X||_F^2.
            var hx = e.TensorMatMul(h, previous);
            var alpha = e.TensorDivide(e.ReduceSum(e.TensorMultiply(hx, Eye(n)), null),
                e.TensorAddScalar(e.ReduceSum(e.TensorSquare(hx), null), NumOps.FromDouble(1e-30)));
            var x = e.TensorMultiply(previous, alpha);
            for (int k = 0; k < NewtonSchulzSteps; k++)
                x = e.TensorMatMul(x, e.TensorSubtract(two, e.TensorMatMul(h, x)));
            x = e.TensorMultiplyScalar(e.TensorAdd(x, e.TensorTranspose(x)), NumOps.FromDouble(0.5));
            var residual = e.TensorSubtract(Eye(n), e.TensorMatMul(h, x));
            var norm = e.TensorSqrt(e.ReduceSum(e.TensorSquare(residual), null));
            // Nonzero (keep the previous inverse) when the residual is too large or anything is non-finite (NaN).
            var reject = e.TensorAdd(
                e.TensorMax(e.TensorAddScalar(norm, NumOps.FromDouble(-NewtonSchulzMaxResidual)), NumOps.Zero),
                e.TensorMultiplyScalar(e.ReduceSum(x, null), NumOps.Zero));
            return e.TensorWhere(e.TensorMultiply(OnesSquare(n), reject), previous, x);
        }
        finally
        {
            AiDotNet.Tensors.Helpers.BlasProvider.SetThreadLocalDeterministicMode(mode);
        }
    }

    private static Tensor<T> FloatSpdInverse(Tensor<T> h)
        => (Tensor<T>)(object)Linalg.CholeskyInverse(Linalg.Cholesky((Tensor<float>)(object)h));

    private Tensor<T> OnesSquare(int n)
    {
        if (!_onesSquare.TryGetValue(n, out var ones))
        {
            var t = new Tensor<T>(new[] { n, n });
            t.AsWritableSpan().Fill(NumOps.One);
            _onesSquare[n] = ones = Persist(null, t);
        }
        return ones;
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
        public int HNewtonSchulzRun;
        public Tensor<T>? HBar0;
        public Tensor<T>? S;
        public Tensor<T>? SInv;
        public Tensor<T>? K;
        public Tensor<T>? DSum;
        public double DCount;
        public Tensor<T>? Pending;
        public bool PendingLive;               // Pending holds changes not yet transported
        public Tensor<T>? PriorPerStep;        // t0 / Seen, refreshed every step
        public Tensor<T>? InverseDCount;       // 1 / max(1, DCount), refreshed on a transport step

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
