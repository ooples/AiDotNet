using System.Runtime.CompilerServices;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Validation;

namespace AiDotNet.Training;

/// <summary>
/// One training step for any model that trains on the gradient tape: the fused compiled plan when it applies (CPU
/// or GPU), otherwise the eager tape with the model's optimizer. Model base classes own one (or reach theirs through
/// <see cref="ForOwner"/>) and call <see cref="Step"/> per batch, so no model writes its own tape loop or its own
/// GPU-resident path.
/// </summary>
/// <remarks>
/// <para>
/// The eager branch is the loop the time-series, diffusion, VAE, vision and generative models each carried a copy
/// of: record the objective on a tape, take the gradients of the trained tensors, hand them to
/// <see cref="IGradientBasedOptimizer{T, TInput, TOutput}.Step(TapeStepContext{T})"/>, advance the optimizer's
/// schedule. It lives here once: <see cref="EagerStep"/> for a forward and a loss, and the
/// <c>EagerObjectiveStep</c> overloads for an objective that is not a forward of one input tensor. The CI ratchet
/// <c>TapeTrainingLoopRatchetTests</c> keeps new copies from appearing. The fused branch is
/// <see cref="FusedTrainingSession{T}"/>.
/// </para>
/// <para>
/// The eager update runs INSIDE the tape's scope. Disposing the outermost tape rewinds the active
/// <c>TensorArena</c> (per-step recycling, AiDotNet #1804) and the gradients live in that arena, so an update applied
/// after the dispose reads storage that the update's own temporaries are already being handed. The model builder
/// trains inside an arena, so every copy of this loop that disposed its tape first was exposed to that.
/// </para>
/// </remarks>
internal sealed class TapeTrainingStepper<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    // Steppers for models that do not hold one in a field: the static helpers (FusedTrainingStep, the vision
    // trainer) key them by the model so its plan, committed state and optimizer identity follow the model.
    private static readonly ConditionalWeakTable<object, TapeTrainingStepper<T>> ByOwner = new();

    /// <summary>Creates the stepper for one model, with its own fused session.</summary>
    /// <param name="owner">The model being trained; keys its compiled plan.</param>
    /// <param name="onReset">Owner cleanup when a committed fused plan is dropped.</param>
    public TapeTrainingStepper(object owner, Action? onReset = null)
    {
        Guard.NotNull(owner);
        _owner = owner;
        _onReset = onReset;
        Session = new FusedTrainingSession<T>(owner, onReset);
    }

    /// <summary>The stepper of <paramref name="owner"/>, created on first use and released with the owner.</summary>
    public static TapeTrainingStepper<T> ForOwner(object owner)
    {
        Guard.NotNull(owner);
        return ByOwner.GetValue(owner, static key => new TapeTrainingStepper<T>(key));
    }

    /// <summary>
    /// The fused lifecycle of the most recently stepped parameter group (the owner's only group for a model with one
    /// optimizer); exposed for diagnostics and explicit resets.
    /// </summary>
    public FusedTrainingSession<T> Session { get; private set; }

    private readonly object _owner;
    private readonly Action? _onReset;

    // One lane per parameter group the owner trains: a GAN steps its critic and its generator, each with its own
    // optimizer, through the same owner. Each lane holds its own compiled plan, committed state and optimizer
    // identity. With a single lane per owner, every alternation between the two optimizers dropped the other's plan
    // (and with it the fused optimizer's moments), so a GAN re-traced both plans and restarted Adam on every step.
    private sealed class Lane
    {
        public Lane(FusedTrainingSession<T> session) => Session = session;
        public FusedTrainingSession<T> Session { get; }
    }

    private Lane? _firstLane;
    private object? _firstLaneKey;
    private Dictionary<object, Lane>? _otherLanes;

    // The identity of a request's parameter group: its first trainable layer, else its first selected or extra tensor.
    private static object? ParameterGroupKey(FusedTrainingStepRequest<T> request)
    {
        if (request.Layers.Count > 0) return request.Layers[0];
        if (request.Selection is { Count: > 0 } selection) return selection[0];
        if (request.ExtraParameters is { Count: > 0 } extras) return extras[0];
        return null;
    }

    private Lane LaneFor(FusedTrainingStepRequest<T> request)
    {
        var key = ParameterGroupKey(request) ?? _owner;
        if (_firstLane is null)
        {
            // The first group keeps the owner as its plan key, exactly as a single-group model always has.
            _firstLane = new Lane(Session);
            _firstLaneKey = key;
            return _firstLane;
        }

        if (ReferenceEquals(key, _firstLaneKey))
            return _firstLane;

        _otherLanes ??= new Dictionary<object, Lane>(ReferenceKeyComparer.Instance);
        if (!_otherLanes.TryGetValue(key, out var lane))
        {
            // A distinct plan key per further group, so dropping one group's plan never drops another's.
            lane = new Lane(new FusedTrainingSession<T>(_owner, _onReset, stateKey: new object()));
            _otherLanes[key] = lane;
        }

        return lane;
    }

    private sealed class ReferenceKeyComparer : IEqualityComparer<object>
    {
        public static readonly ReferenceKeyComparer Instance = new();
        public new bool Equals(object? x, object? y) => ReferenceEquals(x, y);
        public int GetHashCode(object obj) => RuntimeHelpers.GetHashCode(obj);
    }

    /// <summary>Whether the most recent <see cref="Step"/> ran on the fused compiled plan.</summary>
    public bool LastStepFused { get; private set; }

    /// <summary>Steps this stepper ran on the fused compiled plan.</summary>
    public int FusedStepCount { get; private set; }

    /// <summary>Steps this stepper ran on the eager tape.</summary>
    public int EagerStepCount { get; private set; }

    /// <summary>Steps with explicitly permitted eager gradients applied by the existing compiled optimizer.</summary>
    internal int HybridStepCount { get; private set; }

    /// <summary>Whether the most recent successful step used the explicitly permitted hybrid route.</summary>
    internal bool LastStepHybrid { get; private set; }

    internal int OutsidePlanStepCount => HybridStepCount;

    private void RecordSuccessfulRoute()
    {
        LastStepHybrid = Session.LastStepRanOutsidePlan;
        LastStepFused = !LastStepHybrid;
        if (LastStepHybrid)
        {
            HybridStepCount++;
            using (EagerTrainingLog.Step(Session.LastMissReason)) { }
        }
        else FusedStepCount++;
    }

    /// <summary>Trains one batch and returns its loss.</summary>
    public T Step(FusedTrainingStepRequest<T> request)
    {
        Guard.NotNull(request);
        if (TryFusedStep(request, out T fusedLoss))
        {
            RecordSuccessfulRoute();
            return fusedLoss;
        }

        LastStepFused = false;
        LastStepHybrid = false;
        EagerStepCount++;
        using var eagerStep = EagerTrainingLog.Step(Session.LastMissReason);
        return EagerStep(request, _owner);
    }

    /// <summary>
    /// Runs the step on the fused compiled plan and returns true, or returns false when the fused path does not apply
    /// and the caller must take the eager step. Throws when a plan that already trained this owner cannot continue,
    /// unless the cause is a device out-of-memory or transient fault (then the plan is dropped and false returned).
    /// </summary>
    public bool TryFusedStep(FusedTrainingStepRequest<T> request, out T loss)
    {
        Guard.NotNull(request);
        // Each lane's session drops its plan when a different optimizer instance arrives (a new Train call builds a
        // fresh one), so a replacement never inherits the old plan's moments or reads as hyperparameter drift.
        LastStepFused = false;
        LastStepHybrid = false;
        var lane = LaneFor(request);
        var session = lane.Session;
        Session = session;

        var outcome = session.TryStep(request, out loss);
        if (outcome == FusedStepOutcome.Stepped)
            return true;

        // A device fault drops the plan and continues on the eager tape from the current weights; anything else
        // throws. The policy is the session's, shared with every other fused caller.
        if (outcome == FusedStepOutcome.CommittedFailure)
            session.DropAfterCommittedFailure();

        return false;
    }

    private bool _closureObjectiveWarmed;
    // Why the last closure objective step was left to the eager tape.
    private string? _closureMissReason;
    private AiDotNet.Optimizers.StochasticGradientDescentOptimizer<T, Tensor<T>, Tensor<T>>? _plainSgd;
    private double _plainSgdLearningRate = double.NaN;

    /// <summary>
    /// The plain SGD optimizer (no clipping, no regularization, no adaptive rate) this owner's SGD steps map to the
    /// fused SGD kernel through. A changed rate builds a new one, which the session treats as a new optimizer.
    /// </summary>
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> PlainSgd(T learningRate)
    {
        double lr = NumOps.ToDouble(learningRate);
        if (_plainSgd is null || !_plainSgdLearningRate.Equals(lr))
        {
            _plainSgd = new AiDotNet.Optimizers.StochasticGradientDescentOptimizer<T, Tensor<T>, Tensor<T>>(
                null,
                new AiDotNet.Models.Options.StochasticGradientDescentOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    InitialLearningRate = lr,
                    MinLearningRate = Math.Min(1e-6, lr),
                    MaxLearningRate = Math.Max(1.0, lr),
                    UseAdaptiveLearningRate = false,
                    EnableGradientClipping = false,
                });
            _plainSgdLearningRate = lr;
        }
        return _plainSgd;
    }

    /// <summary>
    /// Runs a closure objective (a loss that builds its per-step data inside itself) on this owner's fused compiled
    /// plan. The plan replays only when the closure traces to the structure it was compiled from, after this step's
    /// data is copied in (<see cref="FusedTrainingStepRequest{T}.ClosureObjective"/>). False when the compiled path
    /// does not apply; the caller then takes its eager step.
    /// </summary>
    /// <remarks>
    /// Before the first compiled step the closure runs once on a disposable tape (without consuming per-step random
    /// draws) so a lazily shaped layer allocates the weights the plan must train; the trained set is read after it.
    /// </remarks>
    private bool TryClosureObjectiveStep(
        Func<IReadOnlyList<Tensor<T>>> parameters,
        Func<Tensor<T>> objective,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer,
        Action<IReadOnlyDictionary<Tensor<T>, Tensor<T>>>? onGradients,
        double modelGradientClip,
        out T loss,
        out FusedTrainingStepRequest<T>? retry,
        string? graphBreakReason = null)
    {
        retry = null;
        loss = NumOps.Zero;
        _closureMissReason = null;
        if (!AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.Current.EnableCompilation)
        {
            _closureMissReason = EagerTrainingLog.CompilationTurnedOff;
            return false;
        }

        if (!_closureObjectiveWarmed)
        {
            // Objectives such as WGAN-GP need their own inner derivatives even during warmup.
            // Isolate the throwaway tape from the caller's arena: its captured batches must
            // remain alive for the real step, after warmup disposes its own intermediates.
            using (AiDotNet.Tensors.Helpers.TensorArena.Suspend())
            using (new GradientTape<T>())
            using (CompiledStepRandom<T>.SuppressDraws())
                objective();
            _closureObjectiveWarmed = true;
        }

        var trained = parameters();
        if (trained is null || trained.Count == 0)
            return false;

        var placeholder = new Tensor<T>(new[] { 1 });
        FusedTrainingStepRequest<T> Request(string? breakReason) => new()
        {
            Layers = Array.Empty<ITrainableLayer<T>>(),
            Input = placeholder,
            Target = placeholder,
            GraphBreakReason = breakReason,
            ClosureGraphBreakPolicy = breakReason is null
                ? ClosureGraphBreakPolicy.Disallow : ClosureGraphBreakPolicy.UseConfiguredOptimizer,
            // The eager fallback and any verification evaluate the same closure.
            Forward = _ => objective(),
            ComputeLoss = (value, _) => value,
            Optimizer = optimizer,
            ExtraParameters = trained,
            Selection = trained,
            ModelGradientClip = modelGradientClip,
            OnGradients = onGradients,
            ClosureObjective = objective,
        };

        var request = Request(null);
        if (graphBreakReason is not null && LaneFor(request).Session.IsCommitted) request = Request(graphBreakReason);
        if (!TryFusedStep(request, out loss))
        {
            retry = request;
            _closureMissReason = Session.LastMissReason;
            EagerStepCount++;
            LastStepFused = false;
            LastStepHybrid = false;
            return false;
        }

        RecordSuccessfulRoute();
        return true;
    }

    /// <summary>Forward, loss and backward on the tape, then the model's optimizer.</summary>
    public static T EagerStep(FusedTrainingStepRequest<T> request)
        => EagerStep(request, owner: null);

    /// <summary>Forward, loss and backward on the tape with explicit owner context for distributed/mixed-precision coordination.</summary>
    internal static T EagerStep(FusedTrainingStepRequest<T> request, object? owner,
        NeuralNetworks.TapeReachabilityProbe<T>? probe = null)
    {
        Guard.NotNull(request);
        using var replay = request.BeginEagerRetry();
        owner ??= ResolveOwnerForRequest(request);
        foreach (var layer in request.Layers)
            layer.ZeroGrad();

        // The request's members are init-only, so the lambdas read them directly rather than through copies.
        return EagerTapeStep(
            () => request.ComputeLoss(request.Forward(request.Input), request.Target),
            // Read after the forward: a lazily shaped layer allocates its weights on its first forward.
            () => TrainedParameters(request),
            OptimizerUpdate(request.Optimizer),
            request.Input,
            request.Target,
            (x, _) => request.Forward(x),
            (predicted, y) => request.ComputeLoss(predicted, y),
            new EagerStepHooks
            {
                Owner = owner,
                // EagerTapeStep filters these observations back to trained parameters before any
                // gradient publication, regularization, clipping or update.
                GradientSources = probe is null ? null : parameters =>
                {
                    var sources = new List<Tensor<T>>(parameters.Count + probe.Requested.Count);
                    sources.AddRange(parameters);
                    sources.AddRange(probe.Requested);
                    return sources;
                },
                OnTapeGradients = probe is null ? null : all => probe.Record(owner!, all),
                // The tape's gradients, which the clip below rewrites in place: never a plan's referenced buffers.
                OnGradients = request.OnEagerGradients ?? request.OnGradients,
                // The fused plan adds the optimizer's L2 on the same side of its clip; the eager step it falls back to
                // must too, or a model trains on a different objective whenever compilation declines.
                RegularizeGradients = request.RegularizeGradients ?? OptimizerRegularization(request.Optimizer),
                ModelGradientClip = request.ModelGradientClip,
                ModelGradientClipScope = request.ModelGradientClipScope,
                Optimizer = request.Optimizer,
                ReportsRetainedOutputOutcome = ReportsRetainedOutputOutcome(request.Optimizer),

            });
    }

    /// <summary>
    /// The optimizer's own regularization as a gradient update, applied the way its flat path applies it (L2 adds
    /// strength * theta), or null when it has none or applies it inside its own step.
    /// </summary>
    private static Action<IReadOnlyList<Tensor<T>>, Dictionary<Tensor<T>, Tensor<T>>>? OptimizerRegularization(
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer)
    {
        if (FusedTrainingSession<T>.OptimizerRegularizationOf(optimizer) is not { } regularization) return null;
        return (parameters, gradients) =>
        {
            var engine = AiDotNetEngine.Current;
            // Recording off: theta is a trainable parameter, and recording g + lambda * theta would join the
            // optimizer's arithmetic to the next step's graph.
            using var noGrad = new NoGradScope<T>();
            var exempt = (optimizer as Optimizers.GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>>)?.SteppedNetwork?.DecayExcludedParameters(optimizer);
            foreach (var parameter in parameters)
            {
                if (!gradients.TryGetValue(parameter, out var gradient) || gradient is null || exempt?.Contains(parameter) == true) continue;
                var theta = parameter._shape.SequenceEqual(gradient._shape) ? parameter : engine.Reshape(parameter, gradient._shape);
                gradients[parameter] = regularization is AiDotNet.Regularization.L2Regularization<T, Tensor<T>, Tensor<T>> l2
                    ? engine.TensorAdd(gradient, engine.TensorMultiplyScalar(theta, NumOps.FromDouble(l2.GetOptions().Strength)))
                    : regularization.Regularize(gradient, theta);
            }
        };
    }

    /// <summary>
    /// The value of an objective and its gradient with respect to each of <paramref name="parameters"/>, without
    /// stepping anything: for a trainer that combines the gradients of several objectives before one update (a
    /// meta-learner averaging its tasks' head gradients, or adding them to the embedding network's gradient).
    /// </summary>
    /// <param name="parameters">The tensors to differentiate with respect to.</param>
    /// <param name="objective">Builds the scalar loss (a one-element tensor) from the live parameters; it runs once,
    /// under the tape.</param>
    /// <returns>The objective's value and one gradient per parameter, in order: zeros of the parameter's shape for a
    /// parameter the objective does not reach. Each gradient is an owned copy, so it outlives the tape.</returns>
    internal static (T Loss, Tensor<T>[] Gradients) ObjectiveGradients(
        IReadOnlyList<Tensor<T>> parameters,
        Func<Tensor<T>> objective)
    {
        Guard.NotNull(parameters);
        Guard.NotNull(objective);
        var result = new Tensor<T>[parameters.Count];
        using var tape = new GradientTape<T>();
        var lossTensor = objective();
        T loss = lossTensor[0];
        if (parameters.Count == 0) return (loss, result);
        var gradients = tape.ComputeGradients(lossTensor, parameters.ToArray());
        for (int i = 0; i < parameters.Count; i++)
        {
            // The tape's gradients live in its arena, which rewinds when the tape is disposed at return; each is
            // copied into its own storage while the tape is still open.
            result[i] = gradients.TryGetValue(parameters[i], out var gradient) && gradient is not null
                ? new Tensor<T>(gradient.ToArray(), gradient.Shape.ToArray())
                : new Tensor<T>(parameters[i]._shape);
        }

        return (loss, result);
    }

    /// <summary>
    /// One eager update of <paramref name="parameters"/> against an objective that is not a forward of one input
    /// tensor: an adversarial or contrastive loss, a multi-term loss over several networks, a typed task loss.
    /// </summary>
    /// <param name="parameters">The tensors to update; only those the objective reaches are stepped.</param>
    /// <param name="objective">Builds the scalar loss from the live parameters. It runs once under the tape and again
    /// whenever the optimizer re-evaluates (line search), so it must replay the same random draws each time.</param>
    /// <param name="optimizer">The update rule; its moments are keyed by tensor reference.</param>
    /// <param name="onGradients">Receives the gradients before clipping (the model's public gradient surface).</param>
    /// <param name="modelGradientClip">The model's own global-norm clip (0 = none), applied before the optimizer's.</param>
    /// <param name="beforeUpdate">Runs after the gradients exist and before the update (e.g. restoring full-precision
    /// shadow weights for quantization-aware training).</param>
    /// <param name="applyOptimizerRegularization">Whether the optimizer's own configured regularization (a paper's
    /// coupled weight decay as L2) is added to the gradients before the clip, as the fused session and
    /// <see cref="EagerStep"/> add it. False only for an objective that already contains that term.</param>
    /// <returns>The objective's value before the update.</returns>
    public static T EagerObjectiveStep(
        IReadOnlyList<Tensor<T>> parameters,
        Func<Tensor<T>> objective,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer,
        Action<IReadOnlyDictionary<Tensor<T>, Tensor<T>>>? onGradients = null,
        double modelGradientClip = 0.0,
        Action? beforeUpdate = null,
        bool applyOptimizerRegularization = true)
    {
        Guard.NotNull(parameters);
        var owner = ResolveOwner(parameters, objective, onGradients, beforeUpdate);
        return EagerObjectiveStepCore(
            () => parameters,
            objective,
            optimizer,
            owner,
            onGradients,
            modelGradientClip,
            beforeUpdate,
            applyOptimizerRegularization);
    }

    /// <summary>
    /// The objective step with the parameters read AFTER the objective has run, for models whose lazy layers allocate
    /// their weights on the first forward.
    /// </summary>
    /// <param name="graphBreakReason">Why this one step should not add a compiled plan, or null. Once a plan holds the
    /// optimizer's state, such a step takes its gradients from the eager tape and that same optimizer applies them; a
    /// tensor the objective did not reach is left alone, with its moments and its decay.</param>
    public static T EagerObjectiveStep(
        Func<IReadOnlyList<Tensor<T>>> parameters,
        Func<Tensor<T>> objective,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer,
        Action<IReadOnlyDictionary<Tensor<T>, Tensor<T>>>? onGradients = null,
        double modelGradientClip = 0.0,
        Action? beforeUpdate = null,
        bool applyOptimizerRegularization = true,
        string? graphBreakReason = null)
    {
        Guard.NotNull(parameters);
        var owner = ResolveOwner(null, parameters, objective, onGradients, beforeUpdate)
            ?? TryResolveOwnerFromParameterProvider(parameters);
        return EagerObjectiveStepCore(
            parameters,
            objective,
            optimizer,
            owner,
            onGradients,
            modelGradientClip,
            beforeUpdate,
            applyOptimizerRegularization,
            graphBreakReason);
    }

    private static T EagerObjectiveStepCore(
        Func<IReadOnlyList<Tensor<T>>> parameters,
        Func<Tensor<T>> objective,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer,
        object? owner,
        Action<IReadOnlyDictionary<Tensor<T>, Tensor<T>>>? onGradients,
        double modelGradientClip,
        Action? beforeUpdate,
        bool applyOptimizerRegularization,
        string? graphBreakReason = null)
    {
        Guard.NotNull(parameters);
        Guard.NotNull(objective);
        Guard.NotNull(optimizer);
        // A compiled plan first (the shared base-class policy: eager only when compilation cannot apply). The plan and
        // its moments follow the optimizer instance, which every caller keeps for the lifetime of its parameter group.
        // A beforeUpdate hook (quantization-aware training restores shadow weights between backward and update) has no
        // place in a fused plan, and an objective that already contains the optimizer's regularization must not get
        // the plan's L2 on top.
        FusedTrainingStepRequest<T>? retry = null;
        if (beforeUpdate is null
            && (applyOptimizerRegularization || FusedTrainingSession<T>.OptimizerRegularizationOf(optimizer) is null)
            && ForOwner(optimizer).TryClosureObjectiveStep(parameters, objective, optimizer, onGradients,
                modelGradientClip, out T compiledLoss, out retry, graphBreakReason))
            return compiledLoss;

        using var replay = retry?.BeginEagerRetry();
        var placeholder = new Tensor<T>(new[] { 1 });
        return EagerTapeStep(
            objective,
            parameters,
            OptimizerUpdate(optimizer),
            placeholder,
            placeholder,
            (_, _) => objective(),
            (value, _) => value,
            new EagerStepHooks
            {
                Owner = owner,
                OnGradients = onGradients,
                RegularizeGradients = applyOptimizerRegularization ? OptimizerRegularization(optimizer) : null,
                ModelGradientClip = modelGradientClip,
                Optimizer = optimizer,
                EagerReason = beforeUpdate is not null
                    ? "the step restores its weights between the backward pass and the update"
                    : ForOwner(optimizer)._closureMissReason,
                ReportsRetainedOutputOutcome = ReportsRetainedOutputOutcome(optimizer),

                BeforeUpdate = beforeUpdate,
            });
    }

    /// <summary>
    /// One plain-SGD update (<c>p -= learningRate * grad</c>) of the tensors <paramref name="objective"/> reaches, for
    /// the trainers that have no optimizer object. Parameters are read after the objective runs.
    /// </summary>
    /// <param name="owner">The model being trained. When given, the step runs on a compiled plan kept for this owner
    /// (a plain SGD optimizer with this learning rate and no clipping or regularization, so the update is the same
    /// <c>p -= learningRate * grad</c>); null keeps the eager tape.</param>
    public static T EagerSgdObjectiveStep(
        Func<IReadOnlyList<Tensor<T>>> parameters,
        Func<Tensor<T>> objective,
        T learningRate,
        Action<IReadOnlyDictionary<Tensor<T>, Tensor<T>>>? onGradients = null,
        object? owner = null)
    {
        Guard.NotNull(parameters);
        Guard.NotNull(objective);
        FusedTrainingStepRequest<T>? retry = null;
        if (owner is not null)
        {
            var stepper = ForOwner(owner);
            if (stepper.TryClosureObjectiveStep(parameters, objective, stepper.PlainSgd(learningRate), onGradients,
                    modelGradientClip: 0.0, out T compiledLoss, out retry))
                return compiledLoss;
        }

        using var replay = retry?.BeginEagerRetry();
        var placeholder = new Tensor<T>(new[] { 1 });
        return EagerTapeStep(
            objective,
            parameters,
            context =>
            {
                var engine = AiDotNetEngine.Current;
                using var noGrad = new NoGradScope<T>();
                foreach (var parameter in context.Parameters)
                {
                    if (context.Gradients.TryGetValue(parameter, out var gradient))
                        engine.TensorSubtractInPlace(parameter, engine.TensorMultiplyScalar(gradient, learningRate));
                }
                RetainedOutputCapture<T>.MarkUpdateAccepted();
            },
            placeholder,
            placeholder,
            (_, _) => objective(),
            (value, _) => value,
            new EagerStepHooks
            {
                OnGradients = onGradients,
                ReportsRetainedOutputOutcome = true,
                EagerReason = owner is null ? null : ForOwner(owner)._closureMissReason,
            });
    }

    /// <summary>
    /// One update from the MEAN gradient of <paramref name="microBatchCount"/> objectives, each recorded and
    /// differentiated on its own tape: gradient accumulation, so peak memory holds one micro-batch's graph instead of
    /// the whole batch's, while the optimizer takes a single step (its moments see the exact mini-batch gradient).
    /// </summary>
    /// <param name="parameters">The tensors to update; only those some micro-objective reaches are stepped.</param>
    /// <param name="microBatchCount">How many micro-objectives make up the batch (at least one).</param>
    /// <param name="microObjective">Builds the scalar loss of micro-batch <c>i</c> from the live parameters.</param>
    /// <param name="optimizer">The update rule; its moments are keyed by tensor reference.</param>
    /// <param name="onGradients">Receives the averaged gradients before the update.</param>
    /// <param name="applyOptimizerRegularization">Whether the optimizer's own configured regularization is added to the
    /// averaged gradients before the update (see <see cref="EagerObjectiveStep(IReadOnlyList{Tensor{T}}, Func{Tensor{T}}, IGradientBasedOptimizer{T, Tensor{T}, Tensor{T}}, Action{IReadOnlyDictionary{Tensor{T}, Tensor{T}}}?, double, Action?, bool)"/>).</param>
    /// <returns>The mean micro-objective value before the update.</returns>
    /// <remarks>
    /// Each micro-batch's gradients are copied into owned accumulators before its tape is disposed (the dispose
    /// rewinds the arena the gradients live in), summed in place, and scaled by 1/count, so the result equals the
    /// sum-then-scale a hand-written accumulation loop computes.
    /// </remarks>
    [AiDotNet.Attributes.ScalarKernel("Per-micro-batch orchestration: the element work is engine ops; the loop reads one scalar loss per micro-batch.")]
    public static T EagerAccumulatedObjectiveStep(
        IReadOnlyList<Tensor<T>> parameters,
        int microBatchCount,
        Func<int, Tensor<T>> microObjective,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer,
        Action<IReadOnlyDictionary<Tensor<T>, Tensor<T>>>? onGradients = null,
        bool applyOptimizerRegularization = true)
    {
        Guard.NotNull(parameters);
        Guard.NotNull(microObjective);
        Guard.NotNull(optimizer);
        Guard.Positive(microBatchCount);
        using var eagerStep = EagerTrainingLog.Step("gradient accumulation over several objectives runs on the eager tape");

        var ownerNet = ResolveOwner(parameters, microObjective, onGradients) as NeuralNetworks.NeuralNetworkBase<T>;
        if (ownerNet?.DistributedCoordinator is { } preCoord)
        {
            preCoord.EnsureInitialParametersSynchronized(parameters, ownerNet.InvalidateLayerWeightCaches);
        }

        var mpCtx = ownerNet?.ActiveMixedPrecisionContext;
        List<float[]>? mpSnapshots = null;
        List<Tensor<T>>? mpTargets = null;
        bool mpRestored = true;

        try
        {
            if (ownerNet is not null && mpCtx is not null)
            {
                ownerNet.PrepareMixedPrecisionWorkingWeights(mpCtx, parameters, out mpSnapshots, out mpTargets, ref mpRestored);
            }

            var engine = AiDotNetEngine.Current;
            var accumulated = new Dictionary<Tensor<T>, Tensor<T>>(parameters.Count, TensorReferenceComparer<Tensor<T>>.Instance);
            var reached = new List<Tensor<T>>(parameters.Count);
            double lossSum = 0.0;
            // Give the partial tapes a shared set of scratch buffers, independent of the
            // caller's arena. Only owned gradient copies cross this scope.
            using (TensorArena.Create(poolWhenNested: true))
            {
                for (int i = 0; i < microBatchCount; i++)
                {
                    using var tape = new GradientTape<T>(TrainingTapeOptions.AccumulatedTerm);
                    var loss = microObjective(i);
                    if (loss is null)
                        throw new InvalidOperationException("A training objective returned null instead of a scalar loss tensor.");
                    lossSum += loss.Length > 0 ? NumOps.ToDouble(loss[0]) : 0.0;
                    var lossForBackward = ownerNet is not null ? ownerNet.ScaleLossForMixedPrecision(mpCtx, loss) : loss;
                    var gradients = tape.ComputeGradients(lossForBackward, parameters);
                    // Backward is complete. Recording the accumulator's in-place writes
                    // would snapshot every gradient again on the tape we are about to drop.
                    using var accumulation = new NoGradScope<T>();
                    foreach (var parameter in parameters)
                    {
                        if (parameter is null || !gradients.TryGetValue(parameter, out var gradient))
                            continue;
                        if (accumulated.TryGetValue(parameter, out var sum))
                        {
                            engine.TensorAddInPlace(sum, gradient);
                        }
                        else
                        {
                            accumulated[parameter] = new Tensor<T>(gradient.ToArray(), gradient.Shape.ToArray());
                            reached.Add(parameter);
                        }
                    }
                }
            }

            // The ranks of a distributed step agree on this in SynchronizeUnscaleClipAndStep.
            if (ownerNet?.DistributedCoordinator is null) EagerTrainingLog.RecordGradients(reached.Count > 0);
            T inverseCount = NumOps.FromDouble(1.0 / microBatchCount);
            foreach (var sum in accumulated.Values)
                engine.TensorMultiplyScalarInPlace(sum, inverseCount);

            T meanLoss = NumOps.FromDouble(lossSum / microBatchCount);
            if (ownerNet?.DistributedCoordinator is { } distCoord)
            {
                return ExecuteDistributedAccumulatedObjectiveStep(
                    ownerNet,
                    distCoord,
                    parameters,
                    microBatchCount,
                    microObjective,
                    optimizer,
                    onGradients,
                    applyOptimizerRegularization,
                    accumulated,
                    lossSum,
                    inverseCount,
                    () => NeuralNetworks.NeuralNetworkBase<T>.RestoreMixedPrecisionMasterWeights(mpSnapshots, mpTargets, ref mpRestored));
            }

            if (ownerNet is not null && mpCtx is not null)
            {
                bool hasOverflow = ownerNet.UnscaleAndCheckMixedPrecisionGradients(mpCtx, reached, accumulated);
                NeuralNetworks.NeuralNetworkBase<T>.RestoreMixedPrecisionMasterWeights(mpSnapshots, mpTargets, ref mpRestored);
                if (hasOverflow)
                {
                    onGradients?.Invoke(accumulated);
                    return meanLoss;
                }
            }

            onGradients?.Invoke(accumulated);
            RegularizeAndClip(optimizer, reached, accumulated,
                applyOptimizerRegularization ? OptimizerRegularization(optimizer) : null, modelClip: null);

            // A line-searching optimizer re-evaluates the batch objective: the mean of the micro-objectives.
            Tensor<T> MeanObjective()
            {
                Tensor<T>? total = null;
                for (int i = 0; i < microBatchCount; i++)
                {
                    var loss = microObjective(i);
                    total = total is null ? loss : engine.TensorAdd(total, loss);
                }
                return engine.TensorMultiplyScalar(total ?? new Tensor<T>(new[] { 1 }), inverseCount);
            }

            var placeholder = new Tensor<T>(new[] { 1 });
            OptimizerUpdate(optimizer)(new TapeStepContext<T>(
                StepParameters(parameters), accumulated, meanLoss, placeholder, placeholder,
                (_, _) => MeanObjective(), (value, _) => value, parameterBuffer: null));
            if (ownerNet is not null && mpCtx is not null)
            {
                ownerNet.InvalidateLayerWeightCaches();
            }

            return meanLoss;
        }
        finally
        {
            NeuralNetworks.NeuralNetworkBase<T>.RestoreMixedPrecisionMasterWeights(mpSnapshots, mpTargets, ref mpRestored);
        }
    }

    /// <summary>
    /// The parameters a step hands to its optimizer: every parameter being trained, also one without a gradient this
    /// step. The optimizer decides what a missing gradient means (torch.optim leaves the parameter alone, ScaledAdam
    /// takes it as zero), and it saves its state by position in this list, which must not depend on which parameters
    /// one batch reached.
    /// </summary>
    internal static IReadOnlyList<Tensor<T>> StepParameters(IReadOnlyList<Tensor<T>> parameters)
    {
        var seen = new HashSet<Tensor<T>>(TensorReferenceComparer<Tensor<T>>.Instance);
        var unique = new List<Tensor<T>>(parameters.Count);
        foreach (var parameter in parameters)
            if (parameter is not null && seen.Add(parameter)) unique.Add(parameter);
        return unique.Count == parameters.Count ? parameters : unique;
    }

    /// <summary>
    /// The one place a training step orders the optimizer's regularization against the clips, between the backward
    /// and the optimizer's <c>Step</c>. <see cref="Models.Options.RegularizationOrder.RegularizeThenClip"/> adds the
    /// regularization, then the model's clip, then <c>Step</c> applies the optimizer's own.
    /// <see cref="Models.Options.RegularizationOrder.ClipThenRegularize"/> (PyTorch: <c>clip_grad_norm_</c>, then
    /// <c>step()</c> adds <c>weight_decay * theta</c>) runs the model's clip and the optimizer's clip first and adds the
    /// regularization last; that <c>Step</c> then skips its clip on this dictionary.
    /// </summary>
    /// <param name="optimizer">The optimizer about to step, whose options choose the order. An optimizer outside
    /// <c>GradientBasedOptimizerBase</c> cannot be clipped ahead and keeps regularize-then-clip.</param>
    /// <param name="parameters">The parameters being stepped.</param>
    /// <param name="gradients">Their gradients, updated in place (entries may be replaced).</param>
    /// <param name="regularize">Adds the optimizer's regularization; null when it has none.</param>
    /// <param name="modelClip">The model's own clip over its gradients (MaxGradNorm); null when it has none.</param>
    internal static void RegularizeAndClip(
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer,
        IReadOnlyList<Tensor<T>> parameters,
        Dictionary<Tensor<T>, Tensor<T>> gradients,
        Action<IReadOnlyList<Tensor<T>>, Dictionary<Tensor<T>, Tensor<T>>>? regularize,
        Action<Dictionary<Tensor<T>, Tensor<T>>>? modelClip)
    {
        if (regularize is not null
            && optimizer is Optimizers.GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>> ordered
            && ordered.RegularizesAfterClip)
        {
            modelClip?.Invoke(gradients);
            ordered.ClipTapeGradientsAhead(parameters, gradients);
            regularize(parameters, gradients);
            return;
        }
        regularize?.Invoke(parameters, gradients);
        modelClip?.Invoke(gradients);
    }

    internal static bool ReportsRetainedOutputOutcome(IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer)
        => optimizer is Optimizers.GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>>
            { HasRetainedOutputOutcomeReporting: true };

    private static Action<TapeStepContext<T>> OptimizerUpdate(IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer)
        => context =>
        {
            optimizer.Step(context);
            if (optimizer is Optimizers.GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>> scheduled)
                scheduled.OnBatchEnd();
        };

    /// <summary>
    /// Extension points of the shared eager step, for a base class that layers its own bookkeeping onto the one loop
    /// (gradient publication, a diagnostic reachability probe, regularization, a precision restore) instead of
    /// writing its own copy of it.
    /// </summary>
    internal sealed class EagerStepHooks
    {
        /// <summary>Optional model owner whose distributed coordinator or mixed-precision context governs the step.</summary>
        public object? Owner { get; init; }
        /// <summary>Why the step runs on the eager tape; null when its training path has no compiled form.</summary>
        public string? EagerReason { get; init; }
        /// <summary>The callback owner guarantees explicit acceptance/rejection reporting; unknown callbacks are unsupported for handoffs.</summary>
        public bool ReportsRetainedOutputOutcome { get; init; }


        /// <summary>
        /// Widens the tensors the backward differentiates beyond the parameters (a diagnostic probe asking whether an
        /// input is reachable). Only the parameters are ever updated. Null differentiates exactly the parameters.
        /// </summary>
        public Func<IReadOnlyList<Tensor<T>>, IReadOnlyList<Tensor<T>>>? GradientSources { get; init; }

        /// <summary>Receives every gradient the backward produced, widened sources included, before any clip.</summary>
        public Action<IReadOnlyDictionary<Tensor<T>, Tensor<T>>>? OnTapeGradients { get; init; }

        /// <summary>Receives the parameters' gradients before clipping (the model's public gradient surface).</summary>
        public Action<IReadOnlyDictionary<Tensor<T>, Tensor<T>>>? OnGradients { get; init; }

        /// <summary>
        /// Adds the optimizer's regularization to the reached parameters' gradients, on the side of the clips
        /// <see cref="Optimizer"/>'s options choose (see <see cref="RegularizeAndClip"/>).
        /// </summary>
        public Action<IReadOnlyList<Tensor<T>>, Dictionary<Tensor<T>, Tensor<T>>>? RegularizeGradients { get; init; }

        /// <summary>The model's own global-norm clip (0 = none), applied before the update.</summary>
        public double ModelGradientClip { get; init; }

        /// <summary>The parameters <see cref="ModelGradientClip"/> covers; null = every gradient.</summary>
        public IReadOnlyList<Tensor<T>>? ModelGradientClipScope { get; init; }

        /// <summary>The optimizer the update steps, whose options order the regularization against the clips.</summary>
        public IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? Optimizer { get; init; }

        /// <summary>Regularizes and clips <paramref name="gradients"/> as <see cref="RegularizeAndClip"/> orders it.</summary>
        internal void RegularizeAndClip(IReadOnlyList<Tensor<T>> parameters, Dictionary<Tensor<T>, Tensor<T>> gradients)
        {
            double modelClip = ModelGradientClip;
            var scope = ModelGradientClipScope;
            TapeTrainingStepper<T>.RegularizeAndClip(Optimizer, parameters, gradients, RegularizeGradients,
                modelClip > 0.0 ? g => ClipByGlobalNorm(g, modelClip, scope) : null);
        }

        /// <summary>Runs after the gradients exist and before the update.</summary>
        public Action? BeforeUpdate { get; init; }
    }

    /// <summary>
    /// The single eager tape step every training path shares: record <paramref name="objective"/> on a tape, take the
    /// gradients of the parameters it reaches, and apply <paramref name="update"/>.
    /// </summary>
    /// <remarks>
    /// Everything from the backward to the update stays inside the tape's scope (see the type remarks: the outermost
    /// tape's dispose rewinds the arena holding the gradients). An optimizer's Step turns recording off itself and back
    /// on only while it re-evaluates the objective (line search), so it is not wrapped. The parameters are read AFTER
    /// the objective runs, so a lazily shaped layer's first-forward weights are trained on that same step.
    /// </remarks>
    /// <returns>The objective's value before the update.</returns>
    internal static T EagerTapeStep(
        Func<Tensor<T>> objective,
        Func<IReadOnlyList<Tensor<T>>> parameterProvider,
        Action<TapeStepContext<T>> update,
        Tensor<T> input,
        Tensor<T> target,
        Func<Tensor<T>, Tensor<T>, Tensor<T>> recomputeForward,
        Func<Tensor<T>, Tensor<T>, Tensor<T>> recomputeLoss,
        EagerStepHooks? hooks = null,
        IReadOnlyList<Func<Tensor<T>>>? objectiveTerms = null)
    {
        Guard.NotNull(objective);
        Guard.NotNull(parameterProvider);
        Guard.NotNull(update);
        using var eagerStep = EagerTrainingLog.Step(hooks?.EagerReason);
        RetainedOutputCapture<T>.RequireReportingUpdater(hooks?.ReportsRetainedOutputOutcome == true);

        if (objectiveTerms is not null)
            RetainedOutputCapture<T>.RejectUnsupportedRoute("summed-objective");
        if (hooks?.Owner is NeuralNetworks.NeuralNetworkBase<T> { DistributedCoordinator: { } distCoord } distNet)
        {
            RetainedOutputCapture<T>.RejectUnsupportedRoute("distributed");

            return ExecuteDistributedEagerTapeStep(
                distNet, distCoord, objective, parameterProvider, update,
                input, target, recomputeForward, recomputeLoss, hooks, objectiveTerms);
        }
        if (hooks?.Owner is NeuralNetworks.NeuralNetworkBase<T> { ActiveMixedPrecisionContext: { } mpCtx } mpNet)
        {
            return ExecuteMixedPrecisionEagerTapeStep(
                mpNet, mpCtx, objective, parameterProvider, update,
                input, target, recomputeForward, recomputeLoss, hooks, objectiveTerms);
        }
        if (objectiveTerms is not null)
            return SummedTapeObjective<T>.Step(objectiveTerms, parameterProvider, update,
                input, target, recomputeForward, recomputeLoss, hooks);
        using var tape = new GradientTape<T>(TrainingTapeOptions.Step);
        var loss = objective();
        if (loss is null)
            throw new InvalidOperationException("A training objective returned null instead of a scalar loss tensor.");
        var parameters = parameterProvider();
        if (parameters is null)
            throw new InvalidOperationException("A training step's parameter provider returned null.");

        var widenSources = hooks?.GradientSources;
        var sources = widenSources is null ? parameters : widenSources(parameters) ?? parameters;
        var all = tape.ComputeGradients(loss, sources);
        hooks?.OnTapeGradients?.Invoke(all);
        var reached = new List<Tensor<T>>(parameters.Count);
        var gradients = new Dictionary<Tensor<T>, Tensor<T>>(parameters.Count, TensorReferenceComparer<Tensor<T>>.Instance);
        foreach (var parameter in parameters)
        {
            if (parameter is not null && !gradients.ContainsKey(parameter) && all.TryGetValue(parameter, out var gradient))
            {
                gradients[parameter] = gradient;
                reached.Add(parameter);
            }
        }

        EagerTrainingLog.RecordGradients(reached.Count > 0);
        T lossValue = loss.Length > 0 ? loss[0] : NumOps.Zero;
        hooks?.OnGradients?.Invoke(gradients);
        hooks?.RegularizeAndClip(reached, gradients);
        hooks?.BeforeUpdate?.Invoke();

        using var updateOutcome = RetainedOutputCapture<T>.BeginEagerUpdate();

        update(new TapeStepContext<T>(
            StepParameters(parameters), gradients, lossValue, input, target, recomputeForward, recomputeLoss, parameterBuffer: null));
        if (updateOutcome?.Accepted == true)
            RetainedOutputCapture<T>.PublishEager(tape);

        return lossValue;
    }

    /// <summary>A device out-of-memory failure, possibly wrapped.</summary>
    internal static bool IsGpuOutOfMemoryFailure(Exception? exception)
    {
        for (var e = exception; e is not null; e = e.InnerException)
        {
            if (e is OutOfMemoryException or AiDotNet.Tensors.Engines.DirectGpu.GpuOutOfMemoryException)
                return true;
            var message = e.Message;
            if (message.Contains("Out of memory", StringComparison.OrdinalIgnoreCase)
                && (message.Contains("cuMem", StringComparison.Ordinal)
                    || message.Contains("CUDA", StringComparison.OrdinalIgnoreCase)
                    || message.Contains("GPU", StringComparison.OrdinalIgnoreCase)
                    || message.Contains("CL_OUT_OF", StringComparison.OrdinalIgnoreCase)))
            {
                return true;
            }
        }
        return false;
    }

    /// <summary>A transient device fault (driver, stream, launch, or a buffer released under the step).</summary>
    /// <remarks>
    /// The backends report most device faults as messages rather than typed exceptions, so this matches the
    /// driver-level markers, and first rules out the failures those markers also appear in that would fail again
    /// on the next step: a kernel that does not compile, an argument or shape the device rejects. Dropping a
    /// committed plan for one of those would hide a bug behind an optimizer switch.
    /// </remarks>
    internal static bool IsGpuTransientFailure(Exception? exception)
    {
        if (IsDeterministicDeviceFailure(exception))
            return false;

        for (var e = exception; e is not null; e = e.InnerException)
        {
            var message = e.Message;
            if (message.Contains("CUDA error", StringComparison.OrdinalIgnoreCase)
                || message.Contains("cuMem", StringComparison.Ordinal)
                || message.Contains("cuStream", StringComparison.Ordinal)
                || message.Contains("cuLaunch", StringComparison.Ordinal)
                || message.Contains("OpenCL", StringComparison.OrdinalIgnoreCase)
                || message.Contains("released before materialization", StringComparison.OrdinalIgnoreCase)
                || message.Contains("buffer was released", StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }
        }
        return false;
    }

    // A failure that recurs on every attempt: the step's own arguments or a kernel build, whichever backend reports it.
    private static bool IsDeterministicDeviceFailure(Exception? exception)
    {
        for (var e = exception; e is not null; e = e.InnerException)
        {
            if (e is ArgumentException or IndexOutOfRangeException or NotSupportedException
                or AiDotNet.Tensors.Engines.DirectGpu.HIP.HipKernelCompilationException)
            {
                return true;
            }

            var message = e.Message;
            if (message.Contains("CL_BUILD_PROGRAM_FAILURE", StringComparison.Ordinal)
                || message.Contains("CL_COMPILE_PROGRAM_FAILURE", StringComparison.Ordinal)
                || message.Contains("CL_INVALID_", StringComparison.Ordinal)
                || message.Contains("CUDA_ERROR_INVALID_VALUE", StringComparison.Ordinal)
                || message.Contains("CUDA_ERROR_INVALID_PTX", StringComparison.Ordinal)
                || message.Contains("CUDA_ERROR_NO_BINARY_FOR_GPU", StringComparison.Ordinal)
                || message.Contains("compilation failed", StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }
        }
        return false;
    }

    /// <summary>The error for a committed fused plan that cannot run the next step.</summary>
    internal static InvalidOperationException CommittedPlanCannotContinue(Exception? cause)
    {
        string rootCause = cause is not null
            ? $" Root-cause exception (caught in CompiledTapeTrainingStep): {cause.GetType().FullName}: {cause.Message}"
            : " (No exception was caught: the fused path returned false from one of the explicit refuse paths: plan "
              + "reference changed, optimizer hyperparameters drifted, TensorCodecOptions.EnableCompilation=false, or "
              + "numeric/optimizer type unsupported.)";
        return new InvalidOperationException(
            "Fused compiled training has already run successfully, but the current step cannot engage the fused "
            + "path. The plan-embedded optimizer state cannot be transferred to the eager optimizer, so falling back "
            + "silently would produce a trajectory that diverges from the previous fused steps. Common causes: "
            + "variable input/target shape (new compiled plan), LR scheduler or adaptive-rate changes, attached "
            + "AMSGrad, a step that declares a graph break after fused steps already ran, or a kernel-level exception "
            + "in plan.Step/ConfigureOptimizer that was caught and swallowed. "
            + "Resolution: keep shapes and optimizer hyperparameters stable across steps, OR reset the model's "
            + "training state, OR disable compilation "
            + "(AiModelBuilder.ConfigureJitCompilation(JitCompilationConfig.Disabled))." + rootCause,
            cause);
    }

    internal static IReadOnlyList<Tensor<T>> TrainedParameters(FusedTrainingStepRequest<T> request)
    {
        if (request.Selection is not null)
            return request.Selection;
        var seen = new HashSet<Tensor<T>>(TensorReferenceComparer<Tensor<T>>.Instance);
        var parameters = new List<Tensor<T>>();
        foreach (var layer in request.Layers)
        {
            if (layer is ILayer<T> compositeLayer)
            {
                TapeTrainingStep<T>.CollectLayerParameters(compositeLayer, parameters, seen, materializedOnly: false);
            }
            else
            {
                foreach (var parameter in layer.GetTrainableParameters())
                    if (parameter is not null && seen.Add(parameter))
                        parameters.Add(parameter);
            }
        }
        if (request.ExtraParameters is not null)
            foreach (var parameter in request.ExtraParameters)
                if (parameter is not null && seen.Add(parameter))
                    parameters.Add(parameter);
        return parameters;
    }

    // PyTorch clip_grad_norm_ on the engine: scale every gradient by max / (norm + 1e-6) when the norm exceeds max.
    internal static void ClipByGlobalNorm(Dictionary<Tensor<T>, Tensor<T>> gradients, double maxNorm)
        => ClipByGlobalNorm(gradients, maxNorm, null);

    /// <summary>
    /// Scales the gradients of <paramref name="scope"/> so their joint norm is at most <paramref name="maxNorm"/>;
    /// a null scope is every gradient. Gradients outside the scope neither enter the norm nor are scaled.
    /// </summary>
    internal static void ClipByGlobalNorm(Dictionary<Tensor<T>, Tensor<T>> gradients, double maxNorm,
        IReadOnlyList<Tensor<T>>? scope)
    {
        var engine = AiDotNetEngine.Current;
        using var noGrad = new NoGradScope<T>();
        var clipped = new List<Tensor<T>>(gradients.Count);
        if (scope is null) clipped.AddRange(gradients.Values);
        else
            foreach (var parameter in scope)
                if (gradients.TryGetValue(parameter, out var owned)) clipped.Add(owned);
        Tensor<T>? total = null;
        foreach (var gradient in clipped)
        {
            if (gradient.Length == 0) continue;
            var squares = engine.Reshape(engine.ReduceSum(engine.TensorMultiply(gradient, gradient), null), new[] { 1 });
            total = total is null ? squares : engine.TensorAdd(total, squares);
        }
        if (total is null) return;
        double norm = Math.Sqrt(NumOps.ToDouble(total[0]));
        // A NaN norm is left alone rather than spread to every gradient as a NaN scale.
        if (double.IsNaN(norm) || double.IsInfinity(norm) || norm <= maxNorm) return;
        T scale = NumOps.FromDouble(maxNorm / (norm + 1e-6));
        // A layer that published one of these by reference keeps the unclipped values before they are scaled in place.
        NeuralNetworks.Layers.LayerBase<T>.SnapshotPublishedGradientsBeforeInPlaceWrite(clipped);
        foreach (var gradient in clipped)
            engine.TensorMultiplyScalarInPlace(gradient, scale);
    }

    private static object? ResolveOwnerForRequest(FusedTrainingStepRequest<T> request)
    {
        if (ResolveOwner(null, request.Forward, request.ComputeLoss, request.OnGradients) is { } directOwner)
            return directOwner;

        if (request.Layers.Count > 0
            && NeuralNetworks.NeuralNetworkBase<T>.TryResolveOwnerForLayers(request.Layers, out var layerOwner))
        {
            return layerOwner;
        }

        if (request.Selection is { Count: > 0 } selection
            && NeuralNetworks.NeuralNetworkBase<T>.TryResolveOwnerForParameters(selection, out var selectionOwner))
        {
            return selectionOwner;
        }

        if (request.ExtraParameters is { Count: > 0 } extras
            && NeuralNetworks.NeuralNetworkBase<T>.TryResolveOwnerForParameters(extras, out var extrasOwner))
        {
            return extrasOwner;
        }

        var trained = TrainedParameters(request);
        if (trained.Count > 0
            && NeuralNetworks.NeuralNetworkBase<T>.TryResolveOwnerForParameters(trained, out var trainedOwner))
        {
            return trainedOwner;
        }

        return null;
    }

    private static object? ResolveOwner(IReadOnlyList<Tensor<T>>? parameters, params Delegate?[] delegates)
    {
        for (int i = 0; i < delegates.Length; i++)
        {
            if (delegates[i]?.Target is NeuralNetworks.NeuralNetworkBase<T> targetNet)
                return targetNet;
        }

        if (NeuralNetworks.NeuralNetworkBase<T>.ActiveTrainingNetwork is { } activeNet)
            return activeNet;

        if (parameters is { Count: > 0 }
            && NeuralNetworks.NeuralNetworkBase<T>.TryResolveOwnerForParameters(parameters, out var paramOwner))
        {
            return paramOwner;
        }

        return null;
    }

    private static object? TryResolveOwnerFromParameterProvider(Func<IReadOnlyList<Tensor<T>>> parameterProvider)
    {
        try
        {
            var currentParams = parameterProvider();
            if (currentParams is { Count: > 0 }
                && NeuralNetworks.NeuralNetworkBase<T>.TryResolveOwnerForParameters(currentParams, out var owner))
            {
                return owner;
            }
        }
        catch (Exception ex) when (ex is not OperationCanceledException && ex is not OutOfMemoryException)
        {
            System.Diagnostics.Trace.TraceWarning(
                $"Parameter-provider peek for owner resolution failed and will be deferred until post-forward: {ex.GetType().Name}: {ex.Message}");
        }

        return null;
    }

    private static T ExecuteDistributedAccumulatedObjectiveStep(
        NeuralNetworks.NeuralNetworkBase<T> ownerNet,
        DistributedTraining.DistributedTapeCoordinator<T> distCoord,
        IReadOnlyList<Tensor<T>> parameters,
        int microBatchCount,
        Func<int, Tensor<T>> microObjective,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer,
        Action<IReadOnlyDictionary<Tensor<T>, Tensor<T>>>? onGradients,
        bool applyOptimizerRegularization,
        Dictionary<Tensor<T>, Tensor<T>> accumulated,
        double lossSum,
        T inverseCount,
        Action? restoreFp32Masters)
    {
        var engine = AiDotNetEngine.Current;
        double localMeanLoss = lossSum / microBatchCount;
        var (rankWeight, globalLoss, _) = distCoord.SynchronizeStepMetadata(microBatchCount, localMeanLoss);
        T globalLossT = NumOps.FromDouble(globalLoss);
        ownerNet.SetLastLossFromStepper(globalLossT);
        distCoord.BeginBackwardStep(parameters, rankWeight);

        Tensor<T> MeanObjective()
        {
            Tensor<T>? total = null;
            for (int i = 0; i < microBatchCount; i++)
            {
                var loss = microObjective(i);
                total = total is null ? loss : engine.TensorAdd(total, loss);
            }
            return engine.TensorMultiplyScalar(total ?? new Tensor<T>(new[] { 1 }), inverseCount);
        }

        var regularizer = applyOptimizerRegularization
            ? (ownerNet.GetDistributedOptimizerRegularizer(optimizer) ?? OptimizerRegularization(optimizer))
            : null;
        var placeholder = new Tensor<T>(new[] { 1 });

        ownerNet.MarkDistributedMutationStarted();
        bool stepped = distCoord.SynchronizeUnscaleClipAndStep(
            parameters,
            accumulated,
            optimizer,
            ownerNet.ActiveMixedPrecisionContext,
            restoreFp32Masters,
            syncFp32MastersFromWorking: null,
            regularizer,
            ownerNet.StepMaxGradNorm(optimizer),
            ctx => OptimizerUpdate(optimizer)(new TapeStepContext<T>(
                ctx.Parameters,
                ctx.Gradients,
                globalLossT,
                placeholder,
                placeholder,
                (_, _) => MeanObjective(),
                (value, _) => value,
                parameterBuffer: null)),
            ownerNet.InvalidateLayerWeightCaches);

        onGradients?.Invoke(accumulated);
        if (stepped && distCoord.IsShardedStrategy)
        {
            ownerNet.FinalizeDistributedStepPostUpdate(optimizer);
        }

        return globalLossT;
    }

    private static T ExecuteDistributedEagerTapeStep(
        NeuralNetworks.NeuralNetworkBase<T> distNet,
        DistributedTraining.DistributedTapeCoordinator<T> distCoord,
        Func<Tensor<T>> objective,
        Func<IReadOnlyList<Tensor<T>>> parameterProvider,
        Action<TapeStepContext<T>> update,
        Tensor<T> input,
        Tensor<T> target,
        Func<Tensor<T>, Tensor<T>, Tensor<T>> recomputeForward,
        Func<Tensor<T>, Tensor<T>, Tensor<T>> recomputeLoss,
        EagerStepHooks hooks,
        IReadOnlyList<Func<Tensor<T>>>? objectiveTerms)
    {
        bool hasNonEmpty = input.Length > 0 && target.Length > 0;
        if (!distCoord.HasSynchronizedInitialParameters)
        {
            bool localNeedsWarmup = distNet.HasLazyUninitializedLayers();
            if (distCoord.CoordinateLazyWarmupShapes(
                    localNeedsWarmup,
                    hasNonEmpty ? input._shape : null,
                    hasNonEmpty ? target._shape : null,
                    out var donorInShape,
                    out var donorTgtShape)
                && localNeedsWarmup)
            {
                Tensor<T>? warmupIn = hasNonEmpty ? input : (donorInShape is not null ? new Tensor<T>(donorInShape) : null);
                Tensor<T>? warmupTgt = hasNonEmpty ? target : (donorTgtShape is not null ? new Tensor<T>(donorTgtShape) : null);
                if (warmupIn is not null && warmupTgt is not null)
                {
                    WarmupNetworkInInferenceMode(distNet, warmupIn, warmupTgt, recomputeForward);
                }
            }
        }
        else if (hasNonEmpty && distNet.HasLazyUninitializedLayers())
        {
            WarmupNetworkInInferenceMode(distNet, input, target, recomputeForward);
        }

        if (!hasNonEmpty)
        {
            var idleParameters = parameterProvider()
                ?? throw new InvalidOperationException("A training step's parameter provider returned null.");
            distCoord.EnsureInitialParametersSynchronized(idleParameters, distNet.InvalidateLayerWeightCaches);
            var (_, idleGlobalLoss, _) = distCoord.SynchronizeStepMetadata(0L, 0.0);
            T idleLossT = NumOps.FromDouble(idleGlobalLoss);
            distNet.SetLastLossFromStepper(idleLossT);
            distCoord.BeginBackwardStep(idleParameters, 0.0);

            var emptyGrads = new Dictionary<Tensor<T>, Tensor<T>>(idleParameters.Count, TensorReferenceComparer<Tensor<T>>.Instance);
            hooks.BeforeUpdate?.Invoke();
            distNet.MarkDistributedMutationStarted();
            bool idleStepped = distCoord.SynchronizeUnscaleClipAndStep(
                idleParameters,
                emptyGrads,
                hooks.Optimizer,
                distNet.ActiveMixedPrecisionContext,
                restoreFp32Masters: null,
                syncFp32MastersFromWorking: null,
                hooks.RegularizeGradients,
                hooks.ModelGradientClip,
                ctx => update(new TapeStepContext<T>(
                    ctx.Parameters,
                    ctx.Gradients,
                    idleLossT,
                    input,
                    target,
                    recomputeForward,
                    recomputeLoss,
                    parameterBuffer: null)),
                distNet.InvalidateLayerWeightCaches);

            hooks.OnGradients?.Invoke(emptyGrads);
            if (idleStepped && distCoord.IsShardedStrategy)
            {
                distNet.FinalizeDistributedStepPostUpdate(hooks.Optimizer);
            }
            return idleLossT;
        }

        var preParams = parameterProvider()
            ?? throw new InvalidOperationException("A training step's parameter provider returned null.");
        distCoord.EnsureInitialParametersSynchronized(preParams, distNet.InvalidateLayerWeightCaches);

        var mpCtx = distNet.ActiveMixedPrecisionContext;
        List<float[]>? mpSnapshots = null;
        List<Tensor<T>>? mpTargets = null;
        bool mpRestored = true;
        LossFunctions.MeanReductionCapture<T>.Scope? scoring = null;

        try
        {
            distNet.PrepareMixedPrecisionWorkingWeights(mpCtx, preParams, out mpSnapshots, out mpTargets, ref mpRestored);

            // Counted after the objective has run, with the reduction of the loss that scored it (reported as it
            // scored), not the model's default loss: the rank weight must describe the gradient's own denominator. An
            // all-ignored batch counts zero, and SynchronizeStepMetadata gives it zero weight.
            var scope = scoring = LossFunctions.MeanReductionCapture<T>.Begin();
            long CountLocalTokens()
            {
                var scored = scope.Captured;
                scope.Dispose();
                return DistributedTraining.DistributedTapeCoordinator<T>.CountValidElements(target, scored);
            }

            if (objectiveTerms is not null)
            {
                var (totalLoss, termSelected, allTermGrads) = SummedTapeObjective<T>.AccumulateTerms(
                    objectiveTerms,
                    parameterProvider,
                    hooks,
                    lossTensor => distNet.ScaleLossForMixedPrecision(mpCtx, lossTensor),
                    requireFiniteTotalLoss: mpCtx is null);

                hooks.OnTapeGradients?.Invoke(allTermGrads);
                var termParameters = parameterProvider() ?? termSelected;
                if (termParameters.Count == 0 && termSelected.Count > 0)
                {
                    termParameters = termSelected;
                }

                double localTermLoss = NumOps.ToDouble(totalLoss);
                var (termRankWeight, termGlobalLoss, _) = distCoord.SynchronizeStepMetadata(CountLocalTokens(), localTermLoss);
                T termGlobalLossT = NumOps.FromDouble(termGlobalLoss);
                distNet.SetLastLossFromStepper(termGlobalLossT);
                distCoord.BeginBackwardStep(termParameters, termRankWeight);

                var termGradients = new Dictionary<Tensor<T>, Tensor<T>>(termParameters.Count, TensorReferenceComparer<Tensor<T>>.Instance);
                CopySelectedParameterGradients(termParameters, allTermGrads, termGradients, out _);

                hooks.BeforeUpdate?.Invoke();
                distNet.MarkDistributedMutationStarted();
                bool termStepped = distCoord.SynchronizeUnscaleClipAndStep(
                    termParameters,
                    termGradients,
                    hooks.Optimizer,
                    mpCtx,
                    () => NeuralNetworks.NeuralNetworkBase<T>.RestoreMixedPrecisionMasterWeights(mpSnapshots, mpTargets, ref mpRestored),
                    syncFp32MastersFromWorking: null,
                    hooks.RegularizeGradients,
                    hooks.ModelGradientClip,
                    ctx => update(new TapeStepContext<T>(
                        ctx.Parameters,
                        ctx.Gradients,
                        termGlobalLossT,
                        input,
                        target,
                        recomputeForward,
                        recomputeLoss,
                        parameterBuffer: null)),
                    distNet.InvalidateLayerWeightCaches);

                hooks.OnGradients?.Invoke(termGradients);
                if (termStepped && distCoord.IsShardedStrategy)
                {
                    distNet.FinalizeDistributedStepPostUpdate(hooks.Optimizer);
                }

                return termGlobalLossT;
            }

            using var tape = new GradientTape<T>();
            var loss = objective();
            if (loss is null)
                throw new InvalidOperationException("A training objective returned null instead of a scalar loss tensor.");

            var parameters = parameterProvider()
                ?? throw new InvalidOperationException("A training step's parameter provider returned null.");

            double localUnscaledLoss = loss.Length > 0 ? NumOps.ToDouble(loss.Data.Span[0]) : 0.0;
            var lossForBackward = distNet.ScaleLossForMixedPrecision(mpCtx, loss);

            var (rankWeight, globalLoss, _) = distCoord.SynchronizeStepMetadata(CountLocalTokens(), localUnscaledLoss);
            T globalLossT = NumOps.FromDouble(globalLoss);
            distNet.SetLastLossFromStepper(globalLossT);
            distCoord.BeginBackwardStep(parameters, rankWeight);

            var widenSources = hooks.GradientSources;
            var gradients = new Dictionary<Tensor<T>, Tensor<T>>(parameters.Count, TensorReferenceComparer<Tensor<T>>.Instance);

            if (widenSources is null
                && hooks.OnTapeGradients is null
                && distCoord is { WorldSize: > 1, OverlapCommunication: true }
                && !distNet.IsGradientCheckpointingEnabled
                && !NeuralNetworks.NeuralNetworkBase<T>.HasDuplicateTensorReferences(parameters))
            {
                tape.ComputeGradientsStreaming(
                    lossForBackward,
                    parameters,
                    (param, grad) =>
                    {
                        if (param is null || grad is null || grad.Length == 0 || gradients.ContainsKey(param))
                            return;
                        distCoord.OnParameterGradientReady(param, grad);
                        gradients[param] = distCoord.GetOrCreateGradientSlot(param);
                    });
            }
            else
            {
                var sources = widenSources is null ? parameters : widenSources(parameters) ?? parameters;
                var all = tape.ComputeGradients(lossForBackward, sources);
                hooks.OnTapeGradients?.Invoke(all);
                CopySelectedParameterGradients(parameters, all, gradients, out _);
            }

            hooks.BeforeUpdate?.Invoke();
            distNet.MarkDistributedMutationStarted();
            bool stepped = distCoord.SynchronizeUnscaleClipAndStep(
                parameters,
                gradients,
                hooks.Optimizer,
                mpCtx,
                () => NeuralNetworks.NeuralNetworkBase<T>.RestoreMixedPrecisionMasterWeights(mpSnapshots, mpTargets, ref mpRestored),
                syncFp32MastersFromWorking: null,
                hooks.RegularizeGradients,
                hooks.ModelGradientClip,
                ctx => update(new TapeStepContext<T>(
                    ctx.Parameters,
                    ctx.Gradients,
                    globalLossT,
                    input,
                    target,
                    recomputeForward,
                    recomputeLoss,
                    parameterBuffer: null)),
                distNet.InvalidateLayerWeightCaches);

            hooks.OnGradients?.Invoke(gradients);
            if (stepped && distCoord.IsShardedStrategy)
            {
                distNet.FinalizeDistributedStepPostUpdate(hooks.Optimizer);
            }
            return globalLossT;
        }
        finally
        {
            scoring?.Dispose();
            NeuralNetworks.NeuralNetworkBase<T>.RestoreMixedPrecisionMasterWeights(mpSnapshots, mpTargets, ref mpRestored);
        }
    }

    private static T ExecuteMixedPrecisionEagerTapeStep(
        NeuralNetworks.NeuralNetworkBase<T> mpNet,
        MixedPrecision.MixedPrecisionContext mpCtx,
        Func<Tensor<T>> objective,
        Func<IReadOnlyList<Tensor<T>>> parameterProvider,
        Action<TapeStepContext<T>> update,
        Tensor<T> input,
        Tensor<T> target,
        Func<Tensor<T>, Tensor<T>, Tensor<T>> recomputeForward,
        Func<Tensor<T>, Tensor<T>, Tensor<T>> recomputeLoss,
        EagerStepHooks hooks,
        IReadOnlyList<Func<Tensor<T>>>? objectiveTerms)
    {
        if (input.Length > 0 && mpNet.HasLazyUninitializedLayers())
        {
            WarmupNetworkInInferenceMode(mpNet, input, target, recomputeForward);
        }

        var preParams = parameterProvider()
            ?? throw new InvalidOperationException("A training step's parameter provider returned null.");
        List<float[]>? mpSnapshots = null;
        List<Tensor<T>>? mpTargets = null;
        bool mpRestored = true;

        try
        {
            mpNet.PrepareMixedPrecisionWorkingWeights(mpCtx, preParams, out mpSnapshots, out mpTargets, ref mpRestored);

            if (objectiveTerms is not null)
            {
                var (totalLoss, termSelected, allTermGrads) = SummedTapeObjective<T>.AccumulateTerms(
                    objectiveTerms,
                    parameterProvider,
                    hooks,
                    lossTensor => mpNet.ScaleLossForMixedPrecision(mpCtx, lossTensor),
                    requireFiniteTotalLoss: false);

                hooks.OnTapeGradients?.Invoke(allTermGrads);
                var termParameters = parameterProvider() ?? termSelected;
                if (termParameters.Count == 0 && termSelected.Count > 0)
                {
                    termParameters = termSelected;
                }

                var termGradients = new Dictionary<Tensor<T>, Tensor<T>>(termParameters.Count, TensorReferenceComparer<Tensor<T>>.Instance);
                CopySelectedParameterGradients(termParameters, allTermGrads, termGradients, out var termReached);
                EagerTrainingLog.RecordGradients(termReached.Count > 0);

                bool termHasOverflow = mpNet.UnscaleAndCheckMixedPrecisionGradients(mpCtx, termReached, termGradients);
                NeuralNetworks.NeuralNetworkBase<T>.RestoreMixedPrecisionMasterWeights(mpSnapshots, mpTargets, ref mpRestored);

                if (termHasOverflow)
                {
                    hooks.OnGradients?.Invoke(termGradients);
                    return totalLoss;
                }

                hooks.OnGradients?.Invoke(termGradients);
                hooks.RegularizeAndClip(termReached, termGradients);
                hooks.BeforeUpdate?.Invoke();

                update(new TapeStepContext<T>(
                    StepParameters(termParameters), termGradients, totalLoss, input, target, recomputeForward, recomputeLoss, parameterBuffer: null));
                mpNet.InvalidateLayerWeightCaches();
                return totalLoss;
            }

            using var tape = new GradientTape<T>();
            var loss = objective();
            if (loss is null)
                throw new InvalidOperationException("A training objective returned null instead of a scalar loss tensor.");

            var parameters = parameterProvider()
                ?? throw new InvalidOperationException("A training step's parameter provider returned null.");
            var lossForBackward = mpNet.ScaleLossForMixedPrecision(mpCtx, loss);

            var widenSources = hooks.GradientSources;
            var sources = widenSources is null ? parameters : widenSources(parameters) ?? parameters;
            var all = tape.ComputeGradients(lossForBackward, sources);
            hooks.OnTapeGradients?.Invoke(all);

            var gradients = new Dictionary<Tensor<T>, Tensor<T>>(parameters.Count, TensorReferenceComparer<Tensor<T>>.Instance);
            CopySelectedParameterGradients(parameters, all, gradients, out var reached);
            EagerTrainingLog.RecordGradients(reached.Count > 0);

            T lossValue = loss.Length > 0 ? loss.Data.Span[0] : NumOps.Zero;
            bool hasOverflow = mpNet.UnscaleAndCheckMixedPrecisionGradients(mpCtx, reached, gradients);
            NeuralNetworks.NeuralNetworkBase<T>.RestoreMixedPrecisionMasterWeights(mpSnapshots, mpTargets, ref mpRestored);

            if (hasOverflow)
            {
                hooks.OnGradients?.Invoke(gradients);
                return lossValue;
            }

            hooks.OnGradients?.Invoke(gradients);
            hooks.RegularizeAndClip(reached, gradients);
            hooks.BeforeUpdate?.Invoke();

            using var updateOutcome = RetainedOutputCapture<T>.BeginEagerUpdate();

            update(new TapeStepContext<T>(
                StepParameters(parameters), gradients, lossValue, input, target, recomputeForward, recomputeLoss, parameterBuffer: null));
            mpNet.InvalidateLayerWeightCaches();
            if (updateOutcome?.Accepted == true)
                RetainedOutputCapture<T>.PublishEager(tape);

            return lossValue;
        }
        finally
        {
            NeuralNetworks.NeuralNetworkBase<T>.RestoreMixedPrecisionMasterWeights(mpSnapshots, mpTargets, ref mpRestored);
        }
    }

    private static void WarmupNetworkInInferenceMode(
        NeuralNetworks.NeuralNetworkBase<T> network,
        Tensor<T> input,
        Tensor<T> target,
        Func<Tensor<T>, Tensor<T>, Tensor<T>> recomputeForward)
    {
        bool wasTraining = network.IsTrainingMode;
        if (wasTraining) network.SetTrainingMode(false);
        try
        {
            using var noGrad = new NoGradScope<T>();
            recomputeForward(input, target);
        }
        catch (Exception ex) when (ex is not OperationCanceledException && ex is not OutOfMemoryException)
        {
            System.Diagnostics.Trace.TraceWarning(
                $"Lazy-layer warmup before training step failed and will be retried under the gradient tape: {ex.GetType().Name}: {ex.Message}");
        }
        finally
        {
            if (wasTraining) network.SetTrainingMode(true);
        }
    }

    private static void CopySelectedParameterGradients(
        IReadOnlyList<Tensor<T>> parameters,
        IReadOnlyDictionary<Tensor<T>, Tensor<T>> allGradients,
        Dictionary<Tensor<T>, Tensor<T>> selectedGradients,
        out List<Tensor<T>> reached)
    {
        reached = new List<Tensor<T>>(parameters.Count);
        for (int i = 0; i < parameters.Count; i++)
        {
            var parameter = parameters[i];
            if (parameter is not null
                && !selectedGradients.ContainsKey(parameter)
                && allGradients.TryGetValue(parameter, out var gradient)
                && gradient is not null)
            {
                selectedGradients[parameter] = gradient;
                reached.Add(parameter);
            }
        }
    }
}
