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
/// <item><description>The inverse of <c>A + lambda I</c> is refreshed every
/// <see cref="ExactWriteOptimizerOptions{T, TInput, TOutput}.FactorRefreshEvery"/> steps (during warm-up every t / 10
/// steps, at least 1), by three Newton-Schulz steps from the previous inverse with an exact Cholesky inverse every ten
/// refresh intervals (10 x FactorRefreshEvery steps); in between it is rescaled by <c>rsc = hbar_0 / hbar_t</c>, the ratio of mean diagonals.</description></item>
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
public class ExactWriteOptimizer<T, TInput, TOutput> : AdamWOptimizer<T, TInput, TOutput>, Fused.IFusedOptimizerSpec
{
    private const int OutputFactorMaxDim = 512;
    // Lower bound on mean(diag A): far below any input second moment of real data, and its inverse ridge stays finite in float.
    private const double ZeroInputFactorFloor = 1e-20;
    private const int OutputFactorRefreshEvery = 20;
    private const double OutputFactorDamping = 0.1;
    private const int WarmupRefreshMultiple = 10;

    private ExactWriteOptimizerOptions<T, TInput, TOutput> _ewOptions;
    private readonly Dictionary<Tensor<T>, LayerState> _layers = new(TensorReferenceComparer<Tensor<T>>.Instance);
    private readonly Dictionary<int, Tensor<T>> _eye = new();
    private readonly Dictionary<int, Tensor<T>> _onesSquare = new();
    private readonly Dictionary<(int, double), Tensor<T>> _filled = new();
    private readonly List<Action> _deviceWork = new();
    private readonly System.Text.StringBuilder _planKey = new();
    private readonly List<Tensor<T>> _bound = new();
    private Tensor<T>? _lrScale;
    private double _lrScaleValue = double.NaN;   // the value _lrScale holds (re-uploaded only when it changes)
    private readonly List<Tensor<T>> _adamParameters = new();
    private bool _firstStepDone;
    // Layer state read from a checkpoint, keyed by the weight's position in the step's parameter list until the first
    // step after the restore binds it to the live weight.
    private readonly Dictionary<int, LayerState> _restoredLayers = new();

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

    // Re-implemented so the AdamW configuration inherited from the base is never mapped to a fused kernel: no fused
    // kernel performs the exact write, and a direct mapper would otherwise run plain AdamW on every parameter.
    bool Fused.IFusedOptimizerSpec.TryGetFusedOptimizerConfig(out Fused.FusedOptimizerConfig config)
    {
        config = default;
        return false;
    }

    // The configured clip covers every gradient, the exact-written weights' included, so StepCore runs it once over the
    // whole step, with the anomaly check, before either partition's update (on a GPU engine in one device reduction and
    // one read; otherwise as the base step would). AdamW's partition is then neither clipped nor checked again.
    private protected override bool ClipsGradientsInStepCore => true;

    /// <inheritdoc />
    /// <remarks>No streaming optimizer implements the exact write, so streaming always runs this one.</remarks>
    internal override bool RequiresNativeStreamingStep => true;

    /// <inheritdoc />
    /// <remarks>
    /// A step pairs each layer with the layer that feeds it and closes the statistics of its one backward, so it needs
    /// every weight at once: stepped per checkpoint segment, only the first segment would get its exact write.
    /// </remarks>
    internal override bool SupportsIncrementalStreamingStep => false;

    // A weight with more outputs than the output factor covers would get a write whitened on its input side only (the
    // output factor is the identity there), a worse step than AdamW's per-element one: on a 128 -> 8192 language-model
    // head the half-whitened write cost 0.03 nats of held-out loss against AdamW. Such weights take the AdamW step.
    private protected override bool WantsLayerStatistics(Tensor<T> weight) => weight.Rank == 2 && weight.Shape[1] <= OutputFactorMaxDim;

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
        // The capture samples at the rate it was created with: options with another rate (a restored checkpoint) need a
        // new capture, and the compiled plans that fed the old one are dropped with it (LayerStatisticsGeneration).
        bool captureChanged = _ewOptions is { } previous && previous.StatSubsample != ew.StatSubsample;
        _ewOptions = ew;
        ReleaseStepGraphs();
        if (captureChanged) ResetLayerStatistics();
    }

    /// <inheritdoc />
    public override void Reset()
    {
        base.Reset();
        ReleaseStepGraphs();
        _layers.Clear();
        _restoredLayers.Clear();
        _adamParameters.Clear();
        _firstStepDone = false;
        LastStepExactWriteCount = 0;
        TransportCount = 0;
        ResetLayerStatistics();
    }

    /// <inheritdoc />
    protected override void StepCore(TapeStepContext<T> context)
    {
        // Clip, then the anomaly guard: skip the whole step before any statistic or parameter changes.
        bool checkedOnDevice = TryClipAndCheckTapeGradientsOnDevice(context, out bool anomalous, out double postClipNormSq);
        if (!checkedOnDevice)
        {
            if (!GradientsClippedAhead) ApplyStepGradientClipping(context);
            anomalous = HasAnomalousTapeGradients(context);
        }
        if (anomalous)
        {
            ReportRetainedOutputUpdateRejected();
            return;
        }

        // Index the whole parameter list (AdamW's moments and this optimizer's layer state are both keyed by position in
        // it) and bind any layer state restored from a checkpoint to the live weights.
        PrepareTapeState(context);
        BindRestoredLayers(context.Parameters);

        var capture = context.LayerStatistics;
        var written = new List<(Tensor<T> W, LinearLayerStatistics<T> Stats)>();
        _adamParameters.Clear();
        foreach (var p in context.Parameters)
        {
            // The exact write is the least-squares solution for the one backward that produced this step's gradient. When
            // several backwards reached the capture in one step (gradient accumulation over micro-batches, or a second
            // gradient pass in the same step) the statistics no longer describe the gradient, and the step is refused
            // before anything changes rather than silently given AdamW's update.
            if (p.Rank == 2 && capture is not null && capture.Statistics.TryGetValue(p, out var seen)
                && seen.Step == capture.StepIndex && seen.CaptureCount > 1)
                throw new NotSupportedException(
                    $"ExactWriteOptimizer needs the layer statistics of exactly one backward per step, but {seen.CaptureCount} " +
                    "backwards reached the capture in this step (gradient accumulation over micro-batches or a second " +
                    "gradient pass). Train with one batch per optimizer step.");
            // Statistics warm-up: no capture existed during this step's backward (the first step, or the first after a
            // restore, whose capture Step opens only now), so a matrix that will take the exact write is left unchanged
            // rather than given an AdamW step. A matrix too wide for the output factor always takes AdamW, from step one.
            if (p.Rank == 2 && WantsLayerStatistics(p) && (!_firstStepDone || capture is null || capture.StepIndex < 0))
                continue;
            if (p.Rank == 2 && WantsLayerStatistics(p) && capture is not null && capture.Statistics.TryGetValue(p, out var stats)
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
        {
            // The full parameter list with only the AdamW partition's gradients: AdamW skips a parameter without a
            // gradient, and its moment slots stay keyed by position in the same list on every step and after a restore.
            var adamGradients = new Dictionary<Tensor<T>, Tensor<T>>(TensorReferenceComparer<Tensor<T>>.Instance);
            foreach (var p in _adamParameters)
                if (context.Gradients.TryGetValue(p, out var g)) adamGradients[p] = g;
            var adamContext = new TapeStepContext<T>(context.Parameters, adamGradients, context.Loss);
            if (checkedOnDevice) RunWithGradientsCheckedAhead(postClipNormSq, () => base.StepCore(adamContext));
            else base.StepCore(adamContext);
        }

        double lrScale = GetCurrentLearningRate() / _ewOptions.InitialLearningRate;
        if (_lrScale is null || lrScale != _lrScaleValue)
        {
            SetStepScalar(_lrScale ??= new Tensor<T>(Array.Empty<int>()), lrScale);
            _lrScaleValue = lrScale;
        }
        var done = new HashSet<Tensor<T>>(TensorReferenceComparer<Tensor<T>>.Instance);
        var byWeight = new Dictionary<Tensor<T>, LinearLayerStatistics<T>>(TensorReferenceComparer<Tensor<T>>.Instance);
        foreach (var (w, s) in written) byWeight[w] = s;
        // Every written layer has its state before the first write, so a feeder written first hands its change to a
        // consumer that is new on this step instead of dropping it.
        foreach (var (w, _) in written) LayerFor(w);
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
        // The base step rescales this weight's change by its layer's learning-rate factor after StepCore; the trust region
        // bounds the change after that rescale.
        double layerFactor = LayerLearningRateFactor(w);

        var st = LayerFor(w);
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

        bool warm = st.Seen >= (long)WarmupRefreshMultiple * _ewOptions.FactorRefreshEvery;
        // Warm: every FactorRefreshEvery steps, when the factor moves at most 1/WarmupRefreshMultiple of itself between
        // refreshes (A grows linearly in the step count). Warming up, the same bound sets the interval: Seen /
        // WarmupRefreshMultiple steps, so the first WarmupRefreshMultiple steps refresh every step and the interval grows
        // to FactorRefreshEvery. A pure function of Seen, so a resumed run refreshes on the same steps.
        int warmupInterval = Math.Max(1, st.Seen / WarmupRefreshMultiple);
        bool refresh = st.HInv is null || transportNow
            || (warm ? st.Seen % _ewOptions.FactorRefreshEvery == 0 : st.Seen % warmupInterval == 0);
        bool newtonSchulz = false;
        if (refresh)
        {
            // Newton-Schulz from the previous inverse between exact re-anchors; never right after a transport (the factor
            // jumped). The re-anchors fall on fixed step counts, so a resumed run re-anchors on the same
            // steps and the warm-up's frequent refreshes do not bring them closer together.
            newtonSchulz = _ewOptions.UseNewtonSchulzRefresh && !transportNow && st.HInv is not null && typeof(T) == typeof(float)
                && st.Seen % ((long)NewtonSchulzReanchorEvery * _ewOptions.FactorRefreshEvery) != 0;
        }
        // Only on the refresh schedule: a capture opened before restored state was bound to its weight requests a Gram
        // for a layer it has no count for, and that extra Gram must not change the factor.
        var gram = outF <= OutputFactorMaxDim && st.Seen % OutputFactorRefreshEvery == 1 ? s.OutputGradientGram : null;
        // The step count is kept on the device and advanced by the device half, so the prior t0 / t costs no upload: it
        // is written from the host only when the device copy is behind (a new or restored layer, a skipped device half).
        if (st.StepCount is null || st.StepCountOnDevice != st.Seen - 1)
            SetStepScalar(st.StepCount ??= new Tensor<T>(Array.Empty<int>()), st.Seen - 1);
        st.StepCountOnDevice = st.Seen;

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

        // The first inverse of each factor forms its regularized fallback too (SpdInverseOnDevice): a different sequence.
        _planKey.Append(st.HInv is null ? 'h' : '-').Append(gram is not null && st.SInv is null ? 's' : '-');
        _planKey.Append(refresh ? 'R' : '-').Append(newtonSchulz ? 'N' : '-').Append(gram is null ? '-' : 'S')
            .Append(below is null ? '-' : transportNow ? 'T' : 'K').Append(st.SInv is null ? '-' : 'I')
            .Append(x.Shape[0]).Append(':').Append(sw.ToString("R", System.Globalization.CultureInfo.InvariantCulture))
            .Append(':').Append(layerFactor.ToString("R", System.Globalization.CultureInfo.InvariantCulture));
        foreach (var (_, fresh) in recipients) _planKey.Append(fresh ? 'f' : 'a');
        _planKey.Append('|');
        _bound.Add(st.StepCount);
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
            gram, recipients, layerFactor));
    }

    // The device half of a layer's step.
    private void Apply(Tensor<T> w, LayerState st, Tensor<T> x, Tensor<T> g, Tensor<T> z, double sw, Tensor<T> grad,
        LayerState? below, Tensor<T>? xb, Tensor<T>? feederDerivative, bool transportNow, bool refresh, bool newtonSchulz,
        Tensor<T>? gram, List<(LayerState Above, bool Fresh)> recipients, double layerFactor)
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
        // Floored: an all-zero input history (a valid all-zero batch on the first captured step) has mean(diag A) = 0,
        // which left the ridge at zero (no positive-definite factor to invert) and rsc = 0/0. With the floor the factor
        // is a positive ridge; a zero input gives a zero dL/dW, so the write is a finite zero, and the warm-up refreshes
        // every step, so the next batch with data replaces that inverse.
        var meanDiag = e.TensorMax(MeanDiagonal(st.A, inF), NumOps.FromDouble(ZeroInputFactorFloor));
        var stepCount = e.TensorAddScalar(st.StepCount ?? throw new InvalidOperationException("Missing step count."), NumOps.One);
        e.TensorCopy(stepCount, st.StepCount);
        var lambda = e.TensorMultiply(meanDiag, e.TensorMultiplyScalar(e.TensorReciprocal(stepCount), NumOps.FromDouble(t0)));
        var hbar = e.TensorAdd(meanDiag, lambda);
        if (refresh)
        {
            var h = e.TensorAdd(st.A, e.TensorMultiply(Eye(inF), lambda));
            st.HInv = Persist(st.HInv, newtonSchulz && st.HInv is { } previous ? NewtonSchulzInverse(h, inF, previous) : SpdInverse(h, inF, st.HInv));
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
            st.SInv = Persist(st.SInv, SpdInverse(e.TensorAdd(sn, e.TensorMultiplyScalar(Eye(outF), NumOps.FromDouble(OutputFactorDamping))), outF, st.SInv));
        }

        // dW = eta t0 lrScale rsc gsc HInv (dL/dW) SInv, with the change the step finally applies (layerFactor dW, after the
        // base step's layer learning-rate rescale) capped at TrustRegion ||W||
        if (!grad._shape.SequenceEqual(w._shape)) grad = e.Reshape(grad, w._shape);
        var step = e.TensorMatMul(st.HInv ?? throw new InvalidOperationException("Missing factor."), grad);
        if (st.SInv is { } sInv) step = e.TensorMatMul(step, sInv);
        var coef = e.TensorMultiply(e.TensorMultiplyScalar(e.TensorMultiply(rsc, gsc), NumOps.FromDouble(_ewOptions.Eta * t0)),
            _lrScale ?? throw new InvalidOperationException("Missing step scalar."));
        step = e.TensorMultiply(step, coef);
        var wNorm = e.TensorSqrt(e.ReduceSum(e.TensorSquare(w), null));
        var dNorm = e.TensorAddScalar(
            e.TensorMultiplyScalar(e.TensorSqrt(e.ReduceSum(e.TensorSquare(step), null)), NumOps.FromDouble(Math.Abs(layerFactor))),
            NumOps.FromDouble(1e-30));
        var cap = e.TensorMin(e.TensorMultiplyScalar(e.TensorDivide(wNorm, dNorm), NumOps.FromDouble(_ewOptions.TrustRegion)), NumOps.One);
        step = e.TensorMultiply(step, cap);
        if (!TrySubtractFromParameterOnDevice(w, step)) e.TensorSubtractInPlace(w, step);

        // applied change = -layerFactor step
        var applied = layerFactor == 1.0 ? step : e.TensorMultiplyScalar(step, NumOps.FromDouble(layerFactor));
        foreach (var (above, fresh) in recipients)
        {
            if (fresh || above.Pending is null) above.Pending = Persist(above.Pending, e.TensorNegate(applied));
            else e.TensorSubtractInPlace(above.Pending, applied);
        }
    }

    // Every state tensor the device half writes.
    private List<Tensor<T>> StateTensors()
    {
        var state = new List<Tensor<T>>();
        foreach (var st in _layers.Values)
        {
            state.Add(st.A);
            foreach (var t in new[] { st.Compensation, st.HInv, st.HBar0, st.S, st.SInv, st.K, st.DSum, st.Pending, st.StepCount })
                if (t is not null) state.Add(t);
        }
        return state;
    }

    private const int LayerStateFormat = 2;

    private protected override bool SubclassExtensionDataFollows => true;

    // The exact-write state follows AdamW's extension payload: the warm-up flag and, for every written weight, its
    // position in the step's parameter list, counters and accumulated factors.
    private protected override void SerializeExtensionData(BinaryWriter writer)
    {
        base.SerializeExtensionData(writer);
        writer.Write(LayerStateFormat);
        writer.Write(_firstStepDone);
        var entries = new List<(int Index, LayerState State)>();
        foreach (var kv in _layers)
            if (TryGetTapeParameterIndex(kv.Key, out int index)) entries.Add((index, kv.Value));
        // State restored but not yet bound to a weight is carried as it was read.
        foreach (var kv in _restoredLayers)
            if (!entries.Any(e => e.Index == kv.Key)) entries.Add((kv.Key, kv.Value));
        writer.Write(entries.Count);
        foreach (var (index, st) in entries.OrderBy(e => e.Index))
        {
            writer.Write(index);
            writer.Write(st.Seen);
            writer.Write(st.DCount);
            // A transported change no longer pending is not carried (its buffer is reused by the next one).
            foreach (var t in new[] { st.A, st.Compensation, st.HInv, st.HBar0, st.S, st.SInv, st.K, st.DSum, st.PendingLive ? st.Pending : null })
                WriteStateTensor(writer, t);
        }
    }

    // Parsed and validated in full before anything live changes; the returned commit only installs it.
    private protected override Action StageExtensionData(BinaryReader reader, out bool hasFallibleCommit)
    {
        var applyBase = base.StageExtensionData(reader, out hasFallibleCommit);
        int format = reader.ReadInt32();
        if (format != LayerStateFormat)
            throw new InvalidDataException($"Unsupported exact-write optimizer state format {format}.");
        bool firstStepDone = reader.ReadBoolean();
        int count = reader.ReadInt32();
        if (count < 0) throw new InvalidDataException("Negative exact-write layer count.");
        var restored = new Dictionary<int, LayerState>(count);
        for (int i = 0; i < count; i++)
        {
            int index = reader.ReadInt32();
            int seen = reader.ReadInt32();
            double dCount = reader.ReadDouble();
            var a = ReadStateTensor(reader) ?? throw new InvalidDataException("Exact-write layer state without its input factor.");
            var st = new LayerState(a, ReadStateTensor(reader))
            {
                Seen = seen,
                DCount = dCount,
                HInv = ReadStateTensor(reader),
                HBar0 = ReadStateTensor(reader),
                S = ReadStateTensor(reader),
                SInv = ReadStateTensor(reader),
                K = ReadStateTensor(reader),
                DSum = ReadStateTensor(reader),
                Pending = ReadStateTensor(reader),
            };
            st.PendingLive = st.Pending is not null;
            if (index < 0 || restored.ContainsKey(index))
                throw new InvalidDataException($"Invalid exact-write layer index {index}.");
            restored[index] = st;
        }

        if (reader.BaseStream.Position < reader.BaseStream.Length)
            throw new InvalidDataException("Unexpected trailing exact-write optimizer checkpoint data.");
        return () =>
        {
            applyBase();
            // Recorded step graphs name the replaced state's buffers.
            ReleaseStepGraphs();
            _layers.Clear();
            _restoredLayers.Clear();
            foreach (var kv in restored) _restoredLayers[kv.Key] = kv.Value;
            _firstStepDone = firstStepDone;
        };
    }

    /// <inheritdoc />
    protected override void ValidateRestoredOptions(OptimizationAlgorithmOptions<T, TInput, TOutput> options)
    {
        base.ValidateRestoredOptions(options);
        if (options is not ExactWriteOptimizerOptions<T, TInput, TOutput> ew)
            throw new InvalidDataException("The checkpoint does not hold ExactWriteOptimizerOptions.");
        ew.Validate();
    }

    // Moves restored layer state onto the weights at the positions it was saved from.
    private void BindRestoredLayers(IReadOnlyList<Tensor<T>> parameters)
    {
        if (_restoredLayers.Count == 0) return;
        // Every match is validated before any is bound, so a mismatch leaves no partly bound state behind.
        var matches = new List<(Tensor<T> Weight, int Index, LayerState State)>();
        foreach (var p in parameters)
        {
            if (!TryGetTapeParameterIndex(p, out int index) || !_restoredLayers.TryGetValue(index, out var st)) continue;
            // The input factor fixes the input dimension; the output factor and its inverse, once formed, the output one.
            int? outputs = st.SInv?.Shape[0] ?? st.S?.Shape[0];
            if (p.Rank != 2 || st.A.Shape[0] != p.Shape[0] || (outputs is int o && o != p.Shape[1]))
                throw new InvalidOperationException(
                    $"Restored exact-write state for parameter {index} is for a [{st.A.Shape[0]}, {(outputs is int known ? known.ToString(System.Globalization.CultureInfo.InvariantCulture) : "?")}] " +
                    $"weight, but that parameter has shape [{string.Join(", ", p._shape)}].");
            matches.Add((p, index, st));
        }
        foreach (var (weight, index, st) in matches)
        {
            _layers[weight] = st;
            _restoredLayers.Remove(index);
        }
    }

    private static void WriteStateTensor(BinaryWriter writer, Tensor<T>? tensor)
    {
        writer.Write(tensor is not null);
        if (tensor is null) return;
        writer.Write(tensor.Rank);
        foreach (int d in tensor._shape) writer.Write(d);
        // Raw elements at T's width (the constructor admits only float and double).
        byte[] bytes = typeof(T) == typeof(float)
            ? System.Runtime.InteropServices.MemoryMarshal.AsBytes(((Tensor<float>)(object)tensor).ToArray().AsSpan()).ToArray()
            : System.Runtime.InteropServices.MemoryMarshal.AsBytes(((Tensor<double>)(object)tensor).ToArray().AsSpan()).ToArray();
        writer.Write(bytes);
    }

    private Tensor<T>? ReadStateTensor(BinaryReader reader)
    {
        if (!reader.ReadBoolean()) return null;
        int rank = reader.ReadInt32();
        if (rank < 0 || rank > 8) throw new InvalidDataException($"Invalid exact-write state rank {rank}.");
        var shape = new int[rank];
        long length = 1;
        for (int i = 0; i < rank; i++)
        {
            shape[i] = reader.ReadInt32();
            if (shape[i] < 0) throw new InvalidDataException("Negative exact-write state dimension.");
            length = checked(length * shape[i]);
        }
        int byteCount = checked((int)length * (typeof(T) == typeof(float) ? sizeof(float) : sizeof(double)));
        byte[] bytes = reader.ReadBytes(byteCount);
        if (bytes.Length != byteCount) throw new EndOfStreamException("Truncated exact-write optimizer state.");
        var host = new Tensor<T>(shape);
        if (typeof(T) == typeof(float))
            bytes.AsSpan().CopyTo(System.Runtime.InteropServices.MemoryMarshal.AsBytes(((Tensor<float>)(object)host).AsWritableSpan()));
        else
            bytes.AsSpan().CopyTo(System.Runtime.InteropServices.MemoryMarshal.AsBytes(((Tensor<double>)(object)host).AsWritableSpan()));
        return Persist(null, host);
    }

    private LayerState LayerFor(Tensor<T> w)
    {
        if (!_layers.TryGetValue(w, out var st))
        {
            int inF = w.Shape[0];
            st = new LayerState(State(new[] { inF, inF }), typeof(T) == typeof(float) ? State(new[] { inF, inF }) : null);
            _layers[w] = st;
        }
        return st;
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
    // is regularized by 1e-3 of its mean diagonal and refactorized (on the device: the previous inverse is kept instead,
    // when there is one).
    private Tensor<T> SpdInverse(Tensor<T> h, int n, Tensor<T>? previous)
    {
        if (typeof(T) == typeof(float) && Engine is AiDotNet.Tensors.Engines.DirectGpuTensorEngine)
            return SpdInverseOnDevice(h, n, previous);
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
    // stall the step behind every queued kernel. A failed factor leaves a zero pivot, which makes its inverse non-finite,
    // and a device-side selection then takes the fallback. The fallback is the previous inverse when there is one (the
    // same rule as a rejected Newton-Schulz refresh): the factor moves little between refreshes, and the prior keeps it
    // positive definite, so a failure is rare and a second factorization on every refresh would double the cost of the
    // most expensive part of the step. Only the first inverse of a factor, with nothing to keep, forms the regularized
    // inverse (the same matrix the retry loop would return) alongside.
    private Tensor<T> SpdInverseOnDevice(Tensor<T> h, int n, Tensor<T>? previous)
    {
        var e = Engine;
        var inverse = FloatSpdInverse(h);
        Tensor<T> fallback;
        if (previous is not null)
        {
            fallback = previous;
        }
        else
        {
            var md = e.TensorMultiplyScalar(MeanDiagonal(h, n), NumOps.FromDouble(1e-3));
            fallback = FloatSpdInverse(e.TensorAdd(h, e.TensorMultiply(Eye(n), md)));
        }
        // 0 when every entry of the inverse is finite, NaN otherwise; where() takes its first branch on a nonzero (NaN).
        var failed = e.TensorMultiplyScalar(e.ReduceSum(inverse, null), NumOps.Zero);
        return e.TensorWhere(e.TensorMultiply(OnesSquare(n), failed), fallback, inverse);
    }

    // Newton-Schulz steps per refresh: from a warm start with residual r = ||I - H X0|| the residual after k steps is
    // r^(2^k), so three steps take r = 0.1 to the fp32 floor.
    private const int NewtonSchulzSteps = 3;

    // Every this-many FactorRefreshEvery steps the refresh is an exact Cholesky inverse, so a rejected Newton-Schulz
    // refresh (which keeps the previous inverse) cannot leave a stale inverse in place for long, without a host read of
    // the verdict. A step count, not a refresh count: warming up, refreshes come every few steps, and a count of them
    // would put the costly exact inverse every few dozen steps.
    private const int NewtonSchulzReanchorEvery = 10;

    // Largest accepted residual ||I - H X||_F of a Newton-Schulz refresh; past it (or on a non-finite result) the
    // previous inverse is kept.
    private const double NewtonSchulzMaxResidual = 0.25;

    // Newton-Schulz refreshes the input factor only: the output factor, refreshed every OutputFactorRefreshEvery steps and
    // lightly damped, moves ||I - S X|| = 3..20 between refreshes even after warmup, outside the convergence region, so it
    // keeps Cholesky. The input factor H = A + lambda I moves little between refreshes from the first step on: A sums
    // the steps' statistics and lambda = t0 mean(diag A) / t stays near t0 times one step's mean, so a refresh k steps
    // after the last moves H by about k / (t + t0) of itself, and the refresh schedule keeps k <= t / WarmupRefreshMultiple.
    // Measured over 264 steps of a 256-512-512-512-64 regression MLP (361 refreshes), the warm start's
    // residual ||I - a H X0||_F stayed below 5 before and 3e-5 after the three steps, and no refresh was rejected.
    // A refresh is six fp32 GEMMs, against a Cholesky factorization whose one-block leaf kernels make it four times as
    // long on the device.

    // X <- X (2I - H X) from the previous inverse, in true fp32 (TF32 GEMMs would floor the residual near 1e-3 times
    // the condition number). The accept test runs on the device: no host read, so no stream synchronization.
    // Each step's residual R_k = I - H X_k is formed from the H X_k the step needs anyway, and R_{k+1} = R_k^2 exactly,
    // so the result's residual is bounded by ||R_last||_F^2 without another GEMM: 2 x NewtonSchulzSteps GEMMs in all
    // (the warm start's H X0 is the rescaled H X_prev).
    private Tensor<T> NewtonSchulzInverse(Tensor<T> h, int n, Tensor<T> previous)
    {
        var e = Engine;
        var mode = AiDotNet.Tensors.Helpers.BlasProvider.GetThreadLocalDeterministicMode();
        AiDotNet.Tensors.Helpers.BlasProvider.SetThreadLocalDeterministicMode(true);
        try
        {
            // Warm start rescaled by the scalar minimizing ||I - a H X||_F: a = tr(H X) / ||H X||_F^2.
            var hxPrev = e.TensorMatMul(h, previous);
            var alpha = e.TensorDivide(e.ReduceSum(e.TensorMultiply(hxPrev, Eye(n)), null),
                e.TensorAddScalar(e.ReduceSum(e.TensorSquare(hxPrev), null), NumOps.FromDouble(1e-30)));
            var x = e.TensorMultiply(previous, alpha);
            var hx = e.TensorMultiply(hxPrev, alpha);
            Tensor<T> residual = e.TensorSubtract(Eye(n), hx);
            for (int k = 0; k < NewtonSchulzSteps; k++)
            {
                x = e.TensorMatMul(x, e.TensorAdd(Eye(n), residual));   // X (2I - H X) = X (I + R)
                if (k + 1 < NewtonSchulzSteps) residual = e.TensorSubtract(Eye(n), e.TensorMatMul(h, x));
            }
            x = e.TensorMultiplyScalar(e.TensorAdd(x, e.TensorTranspose(x)), NumOps.FromDouble(0.5));
            var norm = e.ReduceSum(e.TensorSquare(residual), null);   // ||R_last||_F^2 >= ||R_final||_F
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
        public Tensor<T>? HBar0;
        public Tensor<T>? S;
        public Tensor<T>? SInv;
        public Tensor<T>? K;
        public Tensor<T>? DSum;
        public double DCount;
        public Tensor<T>? Pending;
        public bool PendingLive;               // Pending holds changes not yet transported
        public Tensor<T>? StepCount;           // Seen on the device, advanced by the device half
        public int StepCountOnDevice = -1;     // the count the device holds once the queued halves have run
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
