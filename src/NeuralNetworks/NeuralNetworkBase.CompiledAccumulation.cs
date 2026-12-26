using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using OptimizerType = AiDotNet.Tensors.Engines.Compilation.OptimizerType;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Compiled gradient accumulation: the forward and backward pass of each micro-batch of an accumulated step replays a
/// compiled plan, and the update after the last micro-batch is the same eager optimizer step the tape path takes (the
/// analogue of PyTorch's <c>no_sync</c> accumulation under <c>torch.compile</c>). Without it every model trained with
/// gradient accumulation ran every micro-batch on the eager tape, whatever its compiled-training support.
/// </summary>
public abstract partial class NeuralNetworkBase<T>
{
    // One gradient plan per (input shape, target shape, parameter set): a partial last accumulation group of an epoch
    // has its own shape and keeps its own plan instead of evicting the full-size one.
    private readonly Dictionary<string, AccumulationPlan> _accumulationPlans = new(StringComparer.Ordinal);
    private Tensor<T>[]? _accumulationPlanParameters;

    /// <summary>Micro-batches whose forward and backward ran on a compiled accumulation plan (diagnostic counter).</summary>
    internal long CompiledAccumulationMicroBatches { get; private set; }

    /// <summary>Why the last accumulated step did not run compiled, or null when it did (diagnostic).</summary>
    internal string? LastCompiledAccumulationMiss { get; private set; }

    private sealed class AccumulationPlan : IDisposable
    {
        public AccumulationPlan(ICompiledTrainingPlan<T> plan, Tensor<T> inputSlot, Tensor<T> targetSlot, int[] alignedTargetShape, Tensor<T>? scaleSlot)
        {
            ScaleSlot = scaleSlot;
            Plan = plan;
            InputSlot = inputSlot;
            TargetSlot = targetSlot;
            AlignedTargetShape = alignedTargetShape;
            AlignedTargetLength = alignedTargetShape.Aggregate(1, (a, b) => a * b);
        }

        public ICompiledTrainingPlan<T> Plan { get; }
        public Tensor<T> InputSlot { get; }
        public Tensor<T> TargetSlot { get; }
        public Tensor<T>? ScaleSlot { get; }
        public int[] AlignedTargetShape { get; }
        public int AlignedTargetLength { get; }
        public void Dispose() => Plan.Dispose();
    }

    /// <summary>
    /// Runs an accumulated step with compiled per-micro-batch forward/backward when the configuration allows it, and
    /// returns false (with <paramref name="refusedDraws"/> to replay when a trace was refused) when it does not, so the caller runs the eager tape path. Distributed ranks replay
    /// locally, then reduce their token-weighted gradients with the same coordinator as eager ranks. T = float
    /// and T = double both compile: the gradient plan uses no fused optimizer kernel, so it carries no float-only
    /// restriction. Mixed precision (FP16/BF16, float only) compiles under the GPU engine's matmul autocast, the
    /// precision the eager mixed-precision step multiplies in: the plan scales the loss by the step's loss scale (an
    /// input, so a changed scale needs no recompile), and the accumulated gradient is unscaled, checked for overflow
    /// and fed to the loss scaler once per step by the same code as the eager step, which skips the update on overflow.
    /// </summary>
    private bool TryTrainAccumulatedCompiled(
        IReadOnlyList<(Tensor<T> Input, Tensor<T> Target)> microBatches,
        LossFunctions.LossFunctionBase<T> loss,
        IReadOnlyList<Tensor<T>> selectedParameters,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer,
        out Training.CompiledStepRandom<T>.CaptureScope? refusedDraws)
    {
        refusedDraws = null;
        string? miss = CompiledAccumulationRefusal(selectedParameters);
        LastCompiledAccumulationMiss = miss;
        if (miss is not null) return false;

        var parameters = new Tensor<T>[selectedParameters.Count];
        for (int i = 0; i < parameters.Length; i++) parameters[i] = selectedParameters[i];
        if (!SameParameterSet(parameters)) ResetAccumulationPlans(parameters);

        // Every label is checked before the first micro-batch runs. Checked inside the loop, an invalid label in a later
        // micro-batch failed after earlier forwards had drawn their dropout masks and filled layer buffers, and the
        // eager fallback then ran those micro-batches again on advanced state.
        foreach (var (_, target) in microBatches)
            loss.ValidateIndexTargetOutsidePlan(target);

        var mpCtx = _mixedPrecisionContext;
        IDisposable? autocast = null;
        double lossScale = 1.0;
        string planFamily = "full";
        if (mpCtx is not null)
        {
            autocast = MixedPrecision.MixedPrecisionAutocast.TryEnter(mpCtx);
            if (autocast is null)
            {
                LastCompiledAccumulationMiss = "mixed precision compiles only under an engine's matmul autocast: "
                    + MixedPrecision.MixedPrecisionAutocast.Unavailable(mpCtx.Config);
                return false;
            }
            planFamily = MixedPrecision.MixedPrecisionAutocast.MatMulPrecision(mpCtx.Config) + "/" + mpCtx.Config.MatMulAutocastMode;
            lossScale = mpCtx.LossScaler.Scale;
        }
        T lossScaleT = NumOps.FromDouble(lossScale);

        var state = default(AccumulationStepState);
        Tensor<T>? lastAlignedTarget = null;
        // A refused trace sends the whole group to the eager path, so what its micro-batches advance is kept up to the
        // last one that traces.
        int lastTrace = -1;
        var planned = new HashSet<string>(_accumulationPlans.Keys, StringComparer.Ordinal);
        for (int k = 0; k < microBatches.Count; k++)
            if (planned.Add(AccumulationPlanKey(planFamily, microBatches[k].Input, microBatches[k].Target))) lastTrace = k;
        var undo = lastTrace >= 0 ? new Training.RefusedGroupUndo<T>(CollectRegisteredBuffers, parameters) : null;
        int microBatch = 0;
        try
        {
            foreach (var (input, target) in microBatches)
            {
                using var draws = microBatch++ <= lastTrace ? undo?.MicroBatch() : null;
                // Again per micro-batch: a fresh sparse loss learns its class count only on its first forward, so the
                // preflight above could not check any label then. The first micro-batch's trace initializes the loss;
                // without this check a later micro-batch replaying the cached plan turned an out-of-range label into
                // an all-zero one-hot row that contributed no loss.
                loss.ValidateIndexTargetOutsidePlan(target);
                var plan = GetOrCompileAccumulationPlan(input, target, loss, parameters, planFamily, scaled: mpCtx is not null,
                    out bool tracedNow);
                // The trace captured each stochastic layer's draw (a dropout mask) by reference. The micro-batch the
                // plan was traced on uses that draw; every later replay refills it from the layer's advancing counter,
                // as the eager tape draws once per micro-batch. A static replay would reuse the traced mask for every
                // micro-batch of every step, and a run resumed from a checkpoint (whose plan is traced at a later
                // counter) would train on different masks than the uninterrupted run.
                if (!tracedNow) Training.CompiledStepRandom<T>.RedrawFor(plan.Plan);
                if (plan.ScaleSlot is { } scaleSlot) scaleSlot.AsWritableSpan()[0] = lossScaleT;
                input.AsSpan().CopyTo(plan.InputSlot.AsWritableSpan());
                target.AsSpan().CopyTo(plan.TargetSlot.AsWritableSpan());
                var lossTensor = plan.Plan.Step();
                var aligned = target.Length == plan.AlignedTargetLength
                    ? Engine.Reshape(target, plan.AlignedTargetShape)
                    : target;
                lastAlignedTarget = aligned;
                long tokens = DistributedTraining.DistributedTapeCoordinator<T>.CountValidElements(aligned, loss);
                if (tokens <= 0) continue;
                // Under mixed precision the plan's output is the scaled loss; report the unscaled one, as the eager step does.
                double lossValue = ReadScalarLossAsDouble(lossTensor) / lossScale;
                var grads = new Dictionary<Tensor<T>, Tensor<T>>(parameters.Length, Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
                var planGrads = plan.Plan.Gradients;
                for (int i = 0; i < parameters.Length && i < planGrads.Length; i++)
                    if (planGrads[i] is { } g) grads[parameters[i]] = g;
                SparseEmbeddingOptimizerHelpers.MaterializeSparseGradients(selectedParameters, grads, Engine);
                // The plan reuses its gradient buffers on the next replay: accumulate (copy) now.
                state.LocalTotalTokens += tokens;
                state.LocalWeightedUnscaledLossSum += lossValue * tokens;
                using (TensorScope.Suspend())
                    AccumulateWeightedMicroBatchGradients(selectedParameters, grads, tokens, ref state.WeightedGrads);
            }
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            // No weight has been updated yet (the plan's optimizer is a zero-rate SGD), so the eager path can take the step,
            // with the running buffers as they were and the same draws.
            refusedDraws = undo?.Undo();
            ResetAccumulationPlans(null);
            _compiledAccumulationFailure = "compiled accumulation failed: " + ex.GetType().Name + ": " + ex.Message;
            LastCompiledAccumulationMiss = _compiledAccumulationFailure;
            return false;
        }
        finally
        {
            // The update runs outside the autocast scope, as the eager step's update does.
            autocast?.Dispose();
        }

        CompiledAccumulationMicroBatches += microBatches.Count;
        LastTrainingRoute = "compiled accumulation (per-micro-batch plan)";
        var lastInput = microBatches[microBatches.Count - 1].Input;
        var finalTarget = lastAlignedTarget ?? microBatches[microBatches.Count - 1].Target;
        var accumulated = state.WeightedGrads;
        double mean = state.LocalTotalTokens > 0 ? state.LocalWeightedUnscaledLossSum / state.LocalTotalTokens : 0;
        if (accumulated is not null)
        {
            T invTotal = NumOps.FromDouble(1.0 / state.LocalTotalTokens);
            using (new NoGradScope<T>())
                foreach (var kvp in accumulated) Engine.TensorMultiplyScalarInPlace(kvp.Value, invTotal);
        }

        var sample = microBatches[microBatches.Count - 1];
        bool reaches = accumulated is { Count: > 0 };
        if (reaches && accumulated is not null)
        {
            _accumulationReachesAWeight = PlanReachesAWeight(_accumulationReachesAWeight, accumulated.Values, selectedParameters,
                () => ComputeAccumulationMicroBatchObjective(sample.Input, sample.Target, loss).LossTensor);
            reaches = _accumulationReachesAWeight == true;
        }

        if (_distributedCoordinator is { } coord)
        {
            // A rank with no valid targets still participates in the global loss and gradient reductions.
            CompleteDistributedAccumulatedUpdate(coord, microBatches, loss, finalTarget, selectedParameters, optimizer,
                state.LocalTotalTokens, mean,
                () => accumulated ?? new Dictionary<Tensor<T>, Tensor<T>>(Helpers.TensorReferenceComparer<Tensor<T>>.Instance),
                restoreFp32Masters: null, gradientsPersist: false, lossReachesAWeight: reaches);
            return true;
        }

        Training.EagerTrainingLog.RecordGradients(reaches);
        if (accumulated is null) return true;
        bool skipUpdate = mpCtx is not null && UnscaleAndCheckMixedPrecisionGradients(mpCtx, selectedParameters, accumulated);
        T meanLoss = NumOps.FromDouble(mean);
        LastLoss = meanLoss;
        CompleteAccumulatedUpdate(optimizer, selectedParameters, accumulated, meanLoss,
            skipUpdate: skipUpdate,
            createContext: () => new TapeStepContext<T>(
                selectedParameters.ToList(),
                accumulated,
                meanLoss,
                lastInput,
                finalTarget,
                (_, _) => EvaluateAccumulatedMicroBatchesLoss(microBatches, loss, coord: null),
                (recomputedLoss, _) => recomputedLoss,
                parameterBuffer: null));
        return true;
    }

    // Null until a compiled accumulated step has shown whether the loss reaches a weight.
    private bool? _accumulationReachesAWeight;

    // Set once a compiled accumulation step has failed; later steps run eagerly instead of recompiling every step.
    private string? _compiledAccumulationFailure;

    // Mirrors the refusals of the single-step compiled path (TryTrainWithFusedOptimizer) that concern the forward and
    // the loss: what a plan cannot replay there, it cannot replay per micro-batch either. Refusals about the update
    // (layer learning rates, clipping groups) do not apply: the accumulated update is the eager one.
    private string? CompiledAccumulationRefusal(IReadOnlyList<Tensor<T>> selectedParameters)
    {
        if (_compiledAccumulationFailure is { } failure) return failure;
        if (typeof(T) != typeof(float) && typeof(T) != typeof(double)) return "numeric type is neither float nor double";
        if (!AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.Current.EnableCompilation) return "compilation disabled (TensorCodecOptions.EnableCompilation)";
        if (!SupportsFusedCompiledTraining || _parentOwnedTrainingGraph) return "model opts out of compiled training";
        // Its data (draws, normalized inputs) is computed on the host for each micro-batch; a plan would replay the first's.
        if (AccumulatesDeclaredObjective) return "the model's declared objective prepares each micro-batch on the host";
        if (StagesCompiledTrainingStep) return "each micro-batch of this model compiles through its staged objective instead";
        if (FusedTrainingDisabledByConfiguration) return "compiled training disabled by the model's configuration";
        if (TrainingForwardSkipsLayersPerStep) return PerStepLayerSkipReason;
        if (LossFunction is LossFunctions.LossFunctionBase<T> { ReadsTargetOnHost: true }) return "the loss decodes its target on the host";
        if (this is ICompositeLoss<T> { DeclaredOutputs: { } declaredTerms }
            && declaredTerms.Any(term => term.Loss is LossFunctions.LossFunctionBase<T> { ReadsTargetOnHost: true }))
            return "a declared term loss decodes its target on the host";
        if (IsGradientCheckpointingEnabled && Engine is not DirectGpuTensorEngine) return "gradient checkpointing on a host engine";
        if (AuxiliaryInput is not null) return "auxiliary-input training requires the eager tape";
        if (_mixedPrecisionContext is not null && typeof(T) != typeof(float)) return "mixed precision trains float models only";
        if (_creditRule is { IsExactBackprop: false }) return "non-backprop credit rule";
        if (_accumulationMicroBatchBinder is not null) return "per-micro-batch distillation targets run on the eager tape";
        if (selectedParameters.Count == 0) return "no trainable parameters";
        return null;
    }

    private static string AccumulationPlanKey(string planFamily, Tensor<T> input, Tensor<T> target)
        => planFamily + "|" + string.Join(",", input._shape) + "|" + string.Join(",", target._shape);

    private AccumulationPlan GetOrCompileAccumulationPlan(
        Tensor<T> input, Tensor<T> target, LossFunctions.LossFunctionBase<T> loss, Tensor<T>[] parameters, string planFamily, bool scaled,
        out bool tracedNow)
    {
        tracedNow = false;
        // The precision family is part of the key: a plan traced under one matmul autocast replays in that precision.
        string key = AccumulationPlanKey(planFamily, input, target);
        if (_accumulationPlans.TryGetValue(key, out var cached)) return cached;

        var inputSlot = new Tensor<T>((int[])input._shape.Clone());
        var targetSlot = new Tensor<T>((int[])target._shape.Clone());
        input.AsSpan().CopyTo(inputSlot.AsWritableSpan());
        target.AsSpan().CopyTo(targetSlot.AsWritableSpan());
        // The loss scale is an input, so a scale the loss scaler grows or backs off needs no recompile.
        Tensor<T>? scaleSlot = null;
        if (scaled)
        {
            scaleSlot = new Tensor<T>(new[] { 1 });
            scaleSlot.AsWritableSpan()[0] = NumOps.One;
        }
        ICompiledTrainingPlan<T> plan;
        int[] alignedShape;
        using var stepRandom = Training.CompiledStepRandom<T>.BeginRecording();
        using (TensorArena.Suspend())
        // A training trace: EnableTraining privatizes copy-on-write parameters before the graph can capture their storage.
        using (var scope = GraphMode.EnableTraining(parameters))
        {
            var (lossTensor, aligned) = ComputeAccumulationMicroBatchObjective(
                Training.CompiledStepInput<T>.Record(inputSlot, "StepInput"),
                Training.CompiledStepInput<T>.Record(targetSlot, "StepTarget"), loss);
            // A value read on the host while tracing would stay this micro-batch's in every replay: train eagerly.
            Training.CompiledTapeTrainingStep<T>.ThrowIfTraceReadStepValuesOnHost();
            alignedShape = (int[])aligned._shape.Clone();
            var root = scaleSlot is null ? lossTensor : Engine.TensorMultiply(lossTensor, Engine.Reshape(scaleSlot, lossTensor._shape));
            plan = scope.CompileTraining(parameters, root);
        }
        Training.CompiledStepRandom<T>.Attach(plan, stepRandom);
        tracedNow = true;
        // Gradients only: a zero-rate SGD keeps the weights fixed across the micro-batches, and the configured
        // optimizer applies the accumulated update once, after the last one (as DpSgdFusedStep does per example).
        plan.ConfigureOptimizer(OptimizerType.SGD, learningRate: 0.0, beta1: 0.9, beta2: 0.999, eps: 1e-8, weightDecay: 0);
        var entry = new AccumulationPlan(plan, inputSlot, targetSlot, alignedShape, scaleSlot);
        _accumulationPlans[key] = entry;
        return entry;
    }

    private bool SameParameterSet(Tensor<T>[] parameters)
    {
        var cached = _accumulationPlanParameters;
        if (cached is null || cached.Length != parameters.Length) return false;
        for (int i = 0; i < parameters.Length; i++)
            if (!ReferenceEquals(cached[i], parameters[i])) return false;
        return true;
    }

    private void ResetAccumulationPlans(Tensor<T>[]? parameters)
    {
        foreach (var entry in _accumulationPlans.Values) entry.Dispose();
        _accumulationPlans.Clear();
        _accumulationPlanParameters = parameters;
        _accumulationReachesAWeight = null;
    }
}
