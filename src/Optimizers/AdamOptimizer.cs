using AiDotNet.Tensors.Engines.DirectGpu;
using System.Collections.Concurrent;
using AiDotNet.Tensors.Engines.Autodiff;
using Newtonsoft.Json;
using AiDotNet.Helpers;

using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Optimizers;

/// <summary>
/// Implements the Adam (Adaptive Moment Estimation) optimization algorithm for gradient-based optimization.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Adam is an advanced optimization algorithm that combines ideas from RMSprop and Momentum optimization methods.
/// It adapts the learning rates for each parameter individually and is well-suited for problems with noisy or sparse gradients.
/// </para>
/// <para><b>For Beginners:</b> Adam is like a smart personal trainer for your machine learning model.
/// It helps your model learn efficiently by adjusting how it learns based on past experiences.
/// </para>
/// </remarks>
[ComponentType(ComponentType.Optimizer)]
[PipelineStage(PipelineStage.Training)]
public partial class AdamOptimizer<T, TInput, TOutput> : GradientBasedOptimizerBase<T, TInput, TOutput>, Fused.IFusedOptimizerSpec
{
    /// <summary>
    /// The options specific to the Adam optimizer.
    /// </summary>
    /// <summary>Read from the single instance OptimizerBase.Options holds, so there is
    /// no second copy that could disagree with it.</summary>
    private AdamOptimizerOptions<T, TInput, TOutput> _options => (AdamOptimizerOptions<T, TInput, TOutput>)Options;

    /// <summary>
    /// The first moment vector (moving average of gradients).
    /// </summary>
    private Vector<T> _m;

    /// <summary>
    /// The second moment vector (moving average of squared gradients).
    /// </summary>
    private Vector<T> _v;

    /// <summary>
    /// Running maximum of v̂ when AMSGrad is enabled, for the
    /// Vector-based UpdateParameters / UpdateSolution paths (the tape-based
    /// Step path tracks vMax per-tensor in <see cref="_tapeVMax"/>).
    /// Reddi, Kale, Kumar 2018 §4 — non-decreasing v̂_max prevents the
    /// post-convergence m / sqrt(v) drift Adam exhibits on fixed-input
    /// regression. Issue #1332 cluster 6.
    /// </summary>
    private Vector<T>? _vMaxVector;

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
    /// Stores the pre-update snapshot of first moment vector for accurate reverse updates.
    /// </summary>
    private Vector<T>? _previousM;

    /// <summary>
    /// Stores the pre-update snapshot of second moment vector for accurate reverse updates.
    /// </summary>
    private Vector<T>? _previousV;

    /// <summary>
    /// Stores the pre-update timestep for accurate reverse updates.
    /// </summary>
    private int _previousT;
    // Half parameters need FP32 moments and epsilon; rounding moments back to Half loses
    // small squared gradients even when the final parameter update is representable.
    // Native arrays are carried by the shared generated state envelope, including the
    // most recent update needed to reverse a quantized parameter step exactly.
    [Buffer] private float[]? _halfMaster;
    [Buffer] private float[]? _halfM;
    [Buffer] private float[]? _halfV;
    [Buffer] private float[]? _halfVMax;
    [Buffer] private float[]? _halfLastStep;
    [Buffer] private T[]? _halfPreviousParameters;
    [Buffer] private T[]? _halfUpdatedParameters;

    // The generated declaration of HalfTapeState is the sole checkpoint owner. These maps are
    // identity/index views of that same state, not additional serialized copies.
    [ParameterAlias(nameof(HalfTapeState))]
    private readonly Dictionary<Tensor<T>, HalfTapeSlot> _halfTapeSlots = new(TensorReferenceComparer<Tensor<T>>.Instance);
    [ParameterAlias(nameof(HalfTapeState))]
    private Dictionary<int, HalfTapeSlot>? _halfTapePending;
    [ParameterAlias(nameof(HalfTapeState))] private int _halfTapeVersion;
    [ParameterAlias(nameof(HalfTapeState))] private int _halfTapeParameterCount;

    private sealed class HalfTapeSlot
    {
        public int[] Shape { get; set; } = Array.Empty<int>();
        public float[] Master { get; set; } = Array.Empty<float>();
        public float[] M { get; set; } = Array.Empty<float>();
        public float[] V { get; set; } = Array.Empty<float>();
        public float[]? VMax { get; set; }
        public float[] Published { get; set; } = Array.Empty<float>();
        public long Age { get; set; }
    }

    private sealed class HalfTapeCheckpoint : AiDotNet.Models.IValidatableModelState
    {
        public int Version { get; set; }
        public int ParameterCount { get; set; }
        public Dictionary<int, HalfTapeSlot> Slots { get; set; } = new();

        public void ValidateModelState()
        {
            if (Version != 1 || ParameterCount < 0 || Slots is null)
                throw new InvalidOperationException("Invalid Half Adam tape checkpoint header.");
            foreach (var entry in Slots)
            {
                if (entry.Key < 0 || entry.Key >= ParameterCount || entry.Value is null)
                    throw new InvalidOperationException("Invalid Half Adam tape checkpoint parameter index.");
                ValidateHalfTapeSlot(entry.Value);
            }
        }
    }

    [Buffer]
    private HalfTapeCheckpoint? HalfTapeState
    {
        get
        {
            if (typeof(T) != typeof(Half)) return null;
            if ((_halfTapeVersion == 0 && _tapeStep != 0) || _tapeM.Any() || _tapeV.Any() || _tapeVMax.Any())
                throw new NotSupportedException("Unpromoted Half Adam tape state cannot be checkpointed without FP32 masters and moments.");
            var snapshot = new HalfTapeCheckpoint { Version = 1, ParameterCount = _halfTapeParameterCount };
            if (_halfTapePending is not null)
                foreach (var entry in _halfTapePending) snapshot.Slots.Add(entry.Key, entry.Value);
            foreach (var entry in _halfTapeSlots)
                if (TryGetTapeParameterIndex(entry.Key, out int index)) snapshot.Slots[index] = entry.Value;
            return snapshot;
        }
        set
        {
            value?.ValidateModelState();
            ResetHalfTapeState();
            if (value is null) return;
            _halfTapeVersion = value.Version;
            _halfTapeParameterCount = value.ParameterCount;
            _halfTapePending = value.Slots;
        }
    }

    // Sharded tape export currently transports Tensor<T> moments only. It cannot carry these
    // FP32 slots losslessly when T is Half, so the existing export capability gate must refuse it.
    internal override bool SupportsShardedTapeStateConsolidation => typeof(T) != typeof(Half);

    private protected override StagedRestore StageDeserialize(byte[] data)
    {
        var staged = base.StageDeserialize(data);
        if (typeof(T) != typeof(Half)) return staged;
        // Missing promoted state in an old payload must not reuse state from the target instance.
        // HalfTapeCheckpoint validates at stage time via IValidatableModelState, so commit stays snapshot-free.
        return new StagedRestore(staged.Options, () =>
        {
            ResetHalfTapeState();
            staged.Commit();
        }, staged.HasFallibleCommit);
    }

    private void ResetHalfTapeState()
    {
        _halfTapeSlots.Clear();
        _halfTapePending = null;
        _halfTapeVersion = 0;
        _halfTapeParameterCount = 0;
    }

    private static void ValidateHalfTapeSlot(HalfTapeSlot slot)
    {
        long length = 1;
        if (slot.Shape is null) throw new InvalidOperationException("Half Adam tape state has no shape.");
        foreach (int dimension in slot.Shape)
        {
            if (dimension < 0 || length > int.MaxValue / Math.Max(1, dimension))
                throw new InvalidOperationException("Half Adam tape state has an invalid shape.");
            length *= dimension;
        }
        if (slot.Age < 0 || slot.Age == long.MaxValue || slot.Master?.Length != length
            || slot.M?.Length != length || slot.V?.Length != length || slot.Published?.Length != length
            || (slot.VMax is not null && slot.VMax.Length != length))
            throw new InvalidOperationException("Half Adam tape state is incomplete or inconsistent; no update was applied.");
    }

    private void StepHalfTape(TapeStepContext<T> context)
    {
        if ((_halfTapeVersion == 0 && _tapeStep != 0) || _tapeM.Any() || _tapeV.Any() || _tapeVMax.Any())
            throw new NotSupportedException("Unpromoted Half Adam tape state cannot resume without FP32 masters and moments. Reset the optimizer before starting a new run.");
        if (_halfTapePending is not null && _halfTapeParameterCount != 0
            && _halfTapeParameterCount != context.Parameters.Count)
            throw new InvalidOperationException("Half Adam tape checkpoint parameter count does not match this step.");

        // Resolve and validate the entire binding batch before changing any slot, age or parameter.
        var bindings = new List<(Tensor<T> Parameter, Tensor<T> Gradient, HalfTapeSlot Slot, int[]? SparseRows)>();
        var restored = new List<(Tensor<T> Parameter, HalfTapeSlot Slot)>();
        var seen = new HashSet<Tensor<T>>(TensorReferenceComparer<Tensor<T>>.Instance);
        for (int index = 0; index < context.Parameters.Count; index++)
        {
            var parameter = context.Parameters[index];
            if (!seen.Add(parameter))
                throw new ArgumentException("Half Adam tape parameters must be unique.", nameof(context));
            if (!TryGetTapeParameterIndex(parameter, out int canonicalIndex) || canonicalIndex != index)
                throw new InvalidOperationException("Half Adam tape state requires the base canonical parameter order.");
            HalfTapeSlot? slot = null;
            if (_halfTapePending is not null && _halfTapePending.TryGetValue(canonicalIndex, out var pending))
            {
                slot = pending;
                restored.Add((parameter, pending));
            }
            else _halfTapeSlots.TryGetValue(parameter, out slot);
            if (slot is not null)
            {
                ValidateHalfTapeSlot(slot);
                if (!parameter.Shape.Span.SequenceEqual(slot.Shape) || (_options.UseAMSGrad && slot.VMax is null))
                    throw new InvalidOperationException("Half Adam tape parameter shape or AMSGrad state changed; no update was applied.");
            }
            int[]? sparseRows = null;
            Tensor<T> gradient;
            if (!TryGetHalfSparseRows(context, parameter, out gradient, out sparseRows))
            {
                if (!SparseEmbeddingOptimizerHelpers.TryGetEffectiveGradient(context, parameter, Engine, out var resolvedGradient)) continue;
                gradient = resolvedGradient ?? throw new InvalidOperationException("Half Adam gradient resolution returned no gradient.");
                if (!parameter.Shape.Equals(gradient.Shape))
                    throw new ArgumentException("Half Adam tape gradient shape must match its parameter.", nameof(context));
            }
            if (slot is null)
            {
                var published = parameter.Cast<float>().ToArray();
                slot = new HalfTapeSlot
                {
                    Shape = parameter.Shape.ToArray(), Master = (float[])published.Clone(), Published = published,
                    M = new float[parameter.Length], V = new float[parameter.Length],
                    VMax = _options.UseAMSGrad ? new float[parameter.Length] : null,
                };
            }
            bindings.Add((parameter, gradient, slot, sparseRows));
        }
        foreach (var binding in restored) _halfTapeSlots[binding.Parameter] = binding.Slot;
        _halfTapePending = null;
        _halfTapeVersion = 1;
        _halfTapeParameterCount = context.Parameters.Count;
        _tapeStep++;
        foreach (var binding in bindings)
        {
            var slot = binding.Slot;
            var current = binding.Parameter.Cast<float>().ToArray();
            if (!current.AsSpan().SequenceEqual(slot.Published)) current.CopyTo(slot.Master, 0);
            slot.Age++;
            if (binding.SparseRows is { } rows)
            {
                int width = slot.Shape[1];
                for (int position = 0; position < rows.Length; position++)
                {
                    if (rows[position] < 0) continue; // Preserve the existing sparse helper's ignored invalid-row contract.
                    var rowGradient = Engine.TensorSlice(binding.Gradient, new[] { position, 0 }, new[] { 1, width });
                    UpdateHalfTapeRegion(slot, rowGradient, rows[position] * width, new[] { 1, width });
                }
            }
            else UpdateHalfTapeRegion(slot, binding.Gradient, 0, slot.Shape);
            var master = Tensor<float>.FromMemory(slot.Master.AsMemory(), slot.Shape);
            var published = master.Cast<T>();
            if (binding.Parameter.IsContiguous)
                Engine.TensorCopy(published, binding.Parameter);
            else
                // TensorCopy requires contiguous output. The bulk logical writer preserves the
                // parameter view's strides and updates its storage version for GPU cache coherence.
                binding.Parameter.CopyFromArray(published.ToArray());
            binding.Parameter.Cast<float>().CopyLogicalTo(slot.Published);
            _halfTapeSlots[binding.Parameter] = slot;
        }
        ReportRetainedOutputUpdateAccepted();
    }

    private bool TryGetHalfSparseRows(TapeStepContext<T> context, Tensor<T> parameter,
        out Tensor<T> gradient, out int[]? rows)
    {
        gradient = parameter; rows = null;
        if (_options.UseAMSGrad || parameter.Rank != 2
            || !SparseEmbeddingOptimizerHelpers.HasUnprocessedSparseEmbeddingGrad(context, parameter)) return false;
        var sparse = DifferentiableOps.GetSparseEmbeddingGradsFor(parameter);
        if (sparse is null || sparse.Count != 1) return false;
        var contribution = sparse[0];
        var indices = contribution.Indices.ToArray();
        // The existing scatter helper declines duplicates/multiple chunks: their summed effective
        // gradient takes the dense path, including evolution of the other rows' moments.
        if (new HashSet<long>(indices).Count != indices.Length) return false;
        if (contribution.VocabSize != parameter.Shape[0] || contribution.EmbeddingDim != parameter.Shape[1]
            || contribution.Values.Rank != 2 || contribution.Values.Shape[0] != indices.Length
            || contribution.Values.Shape[1] != parameter.Shape[1])
            throw new ArgumentException("Half Adam sparse gradient metadata does not match its parameter.", nameof(context));
        rows = new int[indices.Length];
        for (int i = 0; i < indices.Length; i++)
            rows[i] = indices[i] >= 0 && indices[i] < parameter.Shape[0] ? (int)indices[i] : -1;
        gradient = contribution.Values;
        return true;
    }

    private void UpdateHalfTapeRegion(HalfTapeSlot slot, Tensor<T> sourceGradient, int offset, int[] shape)
    {
        int length = sourceGradient.Length;
        var master = Tensor<float>.FromMemory(slot.Master.AsMemory(offset, length), shape);
        var mState = Tensor<float>.FromMemory(slot.M.AsMemory(offset, length), shape);
        var vState = Tensor<float>.FromMemory(slot.V.AsMemory(offset, length), shape);
        var gradient = sourceGradient.Cast<float>();
        var m = Engine.TensorAdd(Engine.TensorMultiplyScalar(mState, (float)_options.Beta1),
            Engine.TensorMultiplyScalar(gradient, (float)(1 - _options.Beta1)));
        var v = Engine.TensorAdd(Engine.TensorMultiplyScalar(vState, (float)_options.Beta2),
            Engine.TensorMultiplyScalar(Engine.TensorMultiply(gradient, gradient), (float)(1 - _options.Beta2)));
        Engine.TensorCopy(m, mState); mState.CopyLogicalTo(slot.M.AsSpan(offset, length));
        Engine.TensorCopy(v, vState); vState.CopyLogicalTo(slot.V.AsSpan(offset, length));
        Tensor<float> secondMoment = v;
        if (_options.UseAMSGrad)
        {
            var maximumArray = slot.VMax ?? throw new InvalidOperationException("Missing Half AMSGrad state.");
            var maximum = Tensor<float>.FromMemory(maximumArray.AsMemory(offset, length), shape);
            secondMoment = Engine.TensorMax(maximum, v);
            Engine.TensorCopy(secondMoment, maximum); maximum.CopyLogicalTo(maximumArray.AsSpan(offset, length));
        }
        var mHat = Engine.TensorDivideScalar(m, (float)(1 - Math.Pow(_options.Beta1, slot.Age)));
        var vHat = Engine.TensorDivideScalar(secondMoment, (float)(1 - Math.Pow(_options.Beta2, slot.Age)));
        var denominator = Engine.TensorAddScalar(Engine.TensorSqrt(vHat), (float)_options.Epsilon);
        var update = Engine.TensorMultiplyScalar(Engine.TensorDivide(mHat, denominator),
            (float)NumOps.ToDouble(CurrentLearningRate));
        Engine.TensorCopy(Engine.TensorSubtract(master, update), master);
        master.CopyLogicalTo(slot.Master.AsSpan(offset, length));
    }


    /// <summary>
    /// Initializes a new instance of the AdamOptimizer class.
    /// </summary>
    /// <param name="model">The model to optimize.</param>
    /// <param name="options">The options for configuring the Adam optimizer.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This sets up the Adam optimizer with its initial configuration.
    /// You can customize various aspects of how it learns, or use default settings that work well for many problems.
    /// </para>
    /// </remarks>
    public AdamOptimizer(
        IFullModel<T, TInput, TOutput>? model,
        AdamOptimizerOptions<T, TInput, TOutput>? options = null)
        : base(model, options ?? new())
    {
        _m = Vector<T>.Empty();
        _v = Vector<T>.Empty();
        _t = 0;
        _currentBeta1 = NumOps.Zero;
        _currentBeta2 = NumOps.Zero;

        InitializeAdaptiveParameters();
    }

    /// <summary>
    /// Creates an Adam optimizer for minimizing a plain function, with no model attached.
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
    public static AdamOptimizer<T, TInput, TOutput> CreateForFunction(
        AdamOptimizerOptions<T, TInput, TOutput>? options = null)
        => new(null, options);

    /// <summary>
    /// Initializes the adaptive parameters used by the Adam optimizer.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This sets up the initial learning rate and momentum factors.
    /// These values will be adjusted as the optimizer learns more about the problem.
    /// </para>
    /// </remarks>
    protected override void InitializeAdaptiveParameters()
    {
        // Note: Learning rate is handled by the base class (GradientBasedOptimizerBase)
        // which syncs CurrentLearningRate with the scheduler. We don't set it here.
        _currentBeta1 = NumOps.FromDouble(_options.Beta1);
        _currentBeta2 = NumOps.FromDouble(_options.Beta2);
    }

    /// <inheritdoc/>
    bool Fused.IFusedOptimizerSpec.TryGetFusedOptimizerConfig(out Fused.FusedOptimizerConfig config)
    {
        config = default;
        // Adaptive LR mutates the rate between steps; the fused kernel bakes a
        // constant rate, so it can't reproduce that — fall back to eager.
        if (_options.UseAdaptiveLearningRate) return false;
        if (!TryGetFusedLrSchedule(out var schedule)) return false;
        // AMSGrad opt-in selects the AMSGrad kernel variant (max-second-moment),
        // which keeps the fast path instead of falling back.
        config = new Fused.FusedOptimizerConfig(
            _options.UseAMSGrad
                ? Tensors.Engines.Compilation.OptimizerType.AMSGrad
                : Tensors.Engines.Compilation.OptimizerType.Adam,
            GetCurrentLearningRate(),
            _options.Beta1, _options.Beta2, _options.Epsilon,
            0f, schedule);
        return true;
    }

    /// <inheritdoc/>
    /// <remarks>The global-norm clip shares its norm reduction with the anomaly guard (see <c>StepCore</c>).</remarks>
    private protected override bool ClipsGradientsInStepCore => true;

    /// <inheritdoc/>
    /// <remarks>The fp32 fast path caches each parameter's moment arrays; replaced moments must not be read through
    /// the cache.</remarks>
    private protected override void InvalidateTapeStateFastPathCache() => _fp32StepCache.Clear();

    /// <inheritdoc/>
    protected override bool SupportsModelOwnStep => true;

    /// <summary>
    /// Performs the optimization process using the Adam algorithm.
    /// </summary>
    /// <param name="inputData">The input data for optimization, including training data and targets.</param>
    /// <returns>The result of the optimization process, including the best solution found.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is the main learning process. It repeatedly tries to improve
    /// the model's parameters, using the Adam algorithm to decide how to change them.
    /// </para>
    /// <para><b>DataLoader Integration:</b>
    /// This optimizer now uses the DataLoader batching infrastructure which supports:
    /// - Custom samplers (weighted, stratified, curriculum, importance, active learning)
    /// - Reproducible shuffling via RandomSeed
    /// - Option to drop incomplete final batches
    /// Set these options via GradientBasedOptimizerOptions.DataSampler, ShuffleData, DropLastBatch, and RandomSeed.
    /// </para>
    /// </remarks>
    public override OptimizationResult<T, TInput, TOutput> Optimize(OptimizationInputData<T, TInput, TOutput> inputData)
    {
        // Initialize with random solution
        var currentSolution = InitializeWorkingSolution(inputData.XTrain);
        var bestStepData = new OptimizationStepData<T, TInput, TOutput>();

        // Issue #1221: defer _m/_v allocation. Lazy-shape models report a
        // truncated parameter count before the first Forward; UpdateSolution
        // right-sizes against the actual gradient.
        _m = Vector<T>.Empty();
        _v = Vector<T>.Empty();
        _t = 0;
        // Also reset the AMSGrad v̂_max buffer — reusing the optimizer
        // instance for a second Optimize() would otherwise carry the
        // previous run's running maximum as a lower bound and suppress
        // early updates in the new run. (PR #1350 round-2 review.)
        _vMaxVector = null;
        ResetHalfVectorState();
        ResetHalfTapeState();
        // Reset the NN tape-side state. The flat-vector path got reset
        // above; the tape path uses parameter-tensor-keyed dictionaries
        // (_tapeM, _tapeV, _tapeVMax) and a separate _tapeStep counter
        // that PERSIST across Optimize calls on the same optimizer
        // instance. Without this clear, a second Optimize call on the
        // same optimizer would carry the prior run's first/second moments
        // (and AMSGrad's running maximum) plus a pre-advanced bias-
        // correction counter, biasing every per-parameter step from
        // iteration 1.
        _tapeM.Clear();
        _tapeV.Clear();
        _tapeVMax.Clear();
        _fp32StepCache.Clear();
        DisposeCachedGpuGradBuffers();
        _tapeStep = 0;

        // Initialize parameters
        InitializeAdaptiveParameters();

        // Switch the model into training mode so dropout/batchnorm/etc. layers
        // behave correctly during gradient computation. Without this the
        // mini-batched Optimize path runs every forward pass in inference
        // mode (no dropout, BatchNorm with running stats) while still
        // applying gradient updates — the per-sample Train path already
        // sets training mode at the top of its TrainWithTape call, so the
        // batched Optimize path was the lone exception that produced
        // mode-collapsed Transformer training under BuildAsync. Restored
        // to eval mode in a finally so callers can immediately Predict
        // after Optimize without an extra SetTrainingMode(false) call —
        // mirrors the PyTorch contract that an optimizer.step() pass
        // leaves the model in train mode and the caller flips to eval
        // before validation.
        //
        // SetTrainingMode lives on INeuralNetwork, not IFullModel — for non-NN
        // models (regression, clustering, etc.) there's no training-mode
        // distinction so the gate is skipped.
        //
        // CRITICAL: must follow the LIVE currentSolution, not the original
        // pre-loop instance. UpdateSolution returns WithParameters(...)
        // replacements; if we toggle the pre-loop instance only, the
        // batch-N+1 model is in unknown mode. Sync the flag on every new
        // currentSolution and flip back to eval on the final live
        // instance in the finally block. (PR #1364 review.)
        (currentSolution as AiDotNet.Interfaces.INeuralNetwork<T>)?.SetTrainingMode(true);

        // MINI-BATCH-LM FITNESS MODE (Options.UseTrainingLossAsFitness): skip the redundant
        // full-dataset forward pass that EvaluateSolution runs every epoch. Instead accumulate
        // the loss the model already computes during each batch's forward/backward (GetLastLoss)
        // and use its epoch mean as the fitness. This eliminates (a) the O(N) extra forward,
        // (b) the per-epoch model DeepCopy, and (c) the O(N) prediction cache entry — the three
        // costs that made per-epoch wall-clock grow on large datasets. The returned model is the
        // in-place-trained working solution (Adam's single-trajectory contract), so no best-
        // solution deep copy is needed. See GradientBasedOptimizerOptions.UseTrainingLossAsFitness.
        bool useTrainingLoss = _options.UseTrainingLossAsFitness;

        try
        {
            // Baseline eval: the full-dataset PrepareAndEvaluateSolution also runs an initial
            // full Train pass and a full forward; skip it entirely in mini-batch-loss mode.
            var previousStepData = useTrainingLoss
                ? BuildTrainingLossStepData(currentSolution, NumOps.FromDouble(double.MaxValue))
                : PrepareAndEvaluateSolution(currentSolution, inputData);
            if (useTrainingLoss)
            {
                // Gradient-based optimizers skip Train() inside evaluation; mark the flag so any
                // shared code that consults it behaves as it would after the first real eval.
                OnInitialTrainingCompleted();
            }

            for (int epoch = 0; epoch < _options.MaxIterations; epoch++)
            {
                // Notify sampler of new epoch (for curriculum/self-paced learning)
                NotifyEpochStart(epoch);

                // Create batcher for the current epoch using DataLoader infrastructure
                var batcher = CreateBatcher(inputData, _options.BatchSize, epoch);

                double epochLossSum = 0.0;
                int epochBatchCount = 0;

                foreach (var (xBatch, yBatch, batchIndices) in batcher.GetBatches())
                {
                    _t++;
                    // Calculate gradient on the batch
                    if (TryModelOwnStep(currentSolution, xBatch, yBatch))
                    {
                        if (useTrainingLoss && currentSolution is AiDotNet.NeuralNetworks.NeuralNetworkBase<T> nnModelStep
                            && TryReadFiniteBatchLoss(nnModelStep, out double modelStepLoss))
                        {
                            epochLossSum += modelStepLoss;
                            epochBatchCount++;
                        }
                        (currentSolution as AiDotNet.Interfaces.INeuralNetwork<T>)?.SetTrainingMode(true);
                        OnBatchEnd();
                        continue;
                    }
                    var gradient = CalculateGradient(currentSolution, xBatch, yBatch);

                    // Mini-batch-loss mode: read the loss the model just computed on this batch
                    // (ComputeGradients/tape step sets LastLoss) BEFORE UpdateSolution swaps the
                    // live instance. Skipped and zero-cost when the mode is off.
                    if (useTrainingLoss && currentSolution is AiDotNet.NeuralNetworks.NeuralNetworkBase<T> nnLoss
                        && TryReadFiniteBatchLoss(nnLoss, out double batchLoss))
                    {
                        epochLossSum += batchLoss;
                        epochBatchCount++;
                    }

                    // Update solution using Adam algorithm
                    var newSolution = UpdateSolution(currentSolution, gradient);

                    // Sync training mode onto the new live instance —
                    // WithParameters(...) returns a fresh model that
                    // doesn't inherit the prior instance's training-mode flag.
                    (newSolution as AiDotNet.Interfaces.INeuralNetwork<T>)?.SetTrainingMode(true);

                    currentSolution = newSolution;

                    // Advance the scheduler's per-batch hook so StepPerBatch /
                    // WarmupThenEpoch schedulers actually progress. The
                    // batched Optimize loop previously never called
                    // OnBatchEnd, so any caller wiring an Adam-with-scheduler
                    // optimizer to BuildAsync got a flat learning rate
                    // regardless of configuration. (PR #1364 review.)
                    OnBatchEnd();
                }

                // Evaluate after processing all batches in the epoch. Mini-batch-loss mode uses
                // the accumulated per-batch training loss (no extra forward / no deep copy / no
                // cache entry); the default path runs the full-dataset fitness forward.
                OptimizationStepData<T, TInput, TOutput> currentStepData;
                if (useTrainingLoss)
                {
                    T epochLoss = MeanEpochLoss(epochLossSum, epochBatchCount);
                    FitnessList.Add(epochLoss);
                    currentStepData = BuildTrainingLossStepData(currentSolution, epochLoss);
                }
                else
                {
                    currentStepData = EvaluateSolution(currentSolution, inputData);
                }
                UpdateBestSolution(currentStepData, ref bestStepData);
                // Mini-batch-loss mode does not deep-copy the model per epoch, and each Adam
                // step returns a fresh WithParameters(...) instance, so the reference captured
                // by UpdateBestSolution on an earlier epoch would go stale. Point the best
                // solution at the current live (in-place-trained) instance every epoch — this
                // matches Adam's single-trajectory contract of returning the final trained
                // model. (Best-epoch weight restoration would require per-epoch deep copies,
                // which this mode deliberately avoids.)
                if (useTrainingLoss)
                {
                    bestStepData.Solution = currentSolution;
                }
                UpdateAdaptiveParameters(currentStepData, previousStepData);

                // Check early stopping criteria
                if (UpdateIterationHistoryAndCheckEarlyStopping(epoch, bestStepData))
                {
                    return CreateOptimizationResult(bestStepData, inputData);
                }

                // Check convergence against the PREVIOUS epoch, not against
                // bestStepData. UpdateBestSolution above copies currentStepData
                // into bestStepData on the first iteration (because bestStepData
                // starts uninitialised), so |best - current| would always be 0
                // < tolerance and the optimiser would exit after the first epoch
                // — observed as AiModelBuilder.BuildAsync producing uniform
                // (1/V) predictions because only ~3 batched Adam steps ran
                // before Optimize returned. The correct convergence signal is
                // "the fitness stopped changing from one epoch to the next",
                // i.e. |current - previous| < tolerance. Issue #1340.
                //
                // SKIP convergence check on epoch 0 (review #1364 C4nK1):
                // previousStepData at epoch 0 is the pre-training baseline
                // from PrepareAndEvaluateSolution (untrained model evaluation).
                // If the first epoch happens to produce a fitness change
                // smaller than Tolerance (e.g. a warmup scheduler that
                // starts with a very small LR, or a model that's already
                // near a local optimum at init), the optimizer would
                // false-positive-converge before training has actually
                // happened. From epoch 1 onward, previousStepData is the
                // PRIOR EPOCH's post-training fitness, so |current - previous|
                // is a meaningful per-epoch progress signal.
                if (IsConvergedAgainstPreviousEpoch(epoch, currentStepData, previousStepData, _options.Tolerance))
                {
                    return CreateOptimizationResult(bestStepData, inputData);
                }

                previousStepData = currentStepData;

                // The epoch-end event is now raised by NotifyEpochStart when the NEXT epoch
                // begins, which is what extends the epoch cadence to every optimizer rather than
                // this one. Calling it here as well would advance the schedule twice per epoch.
            }

            return CreateOptimizationResult(bestStepData, inputData);
        }
        finally
        {
            // Leave the LIVE model (not the original pre-loop instance) in
            // eval mode so the next Predict / evaluation call doesn't
            // accidentally engage dropout / batchnorm-train-stats.
            (currentSolution as AiDotNet.Interfaces.INeuralNetwork<T>)?.SetTrainingMode(false);
        }
    }

    /// <summary>
    /// Builds a lightweight step-data record for the mini-batch-loss fitness mode
    /// (<see cref="AdamOptimizerOptions{T, TInput, TOutput}.UseTrainingLossAsFitness"/>).
    /// It carries the live trained solution and the epoch's mean per-batch training loss as
    /// the fitness score, with no full-dataset <c>EvaluationData</c> and no model deep copy —
    /// the whole point of the mode is to avoid the per-epoch full-dataset forward pass and the
    /// unbounded prediction/model retention it drives.
    /// </summary>
    /// <summary>
    /// Reads the loss the model computed on its last batch, returning false when it is NaN or infinite.
    /// One scalar per batch (not per element).
    /// </summary>
    private bool TryReadFiniteBatchLoss(AiDotNet.NeuralNetworks.NeuralNetworkBase<T> model, out double loss)
    {
        loss = NumOps.ToDouble(model.GetLastLoss());
        return !double.IsNaN(loss) && !double.IsInfinity(loss);
    }

    /// <summary>
    /// Mean of the accumulated per-batch training losses, or <see cref="double.MaxValue"/> when no batch
    /// produced a finite loss.
    /// </summary>
    private T MeanEpochLoss(double lossSum, int batchCount)
    {
        return batchCount > 0
            ? NumOps.FromDouble(lossSum / batchCount)
            : NumOps.FromDouble(double.MaxValue);
    }

    private OptimizationStepData<T, TInput, TOutput> BuildTrainingLossStepData(
        IFullModel<T, TInput, TOutput> solution, T loss)
    {
        return new OptimizationStepData<T, TInput, TOutput>
        {
            Solution = solution,
            FitnessScore = loss,
            IsUninitializedPlaceholder = false
        };
    }

    /// <summary>
    /// Updates the adaptive parameters of the optimizer based on the current and previous optimization steps.
    /// </summary>
    /// <param name="currentStepData">Data from the current optimization step.</param>
    /// <param name="previousStepData">Data from the previous optimization step.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method adjusts how the optimizer learns based on its recent performance.
    /// It can change the learning rate and momentum factors to help the optimizer learn more effectively.
    /// </para>
    /// </remarks>
    protected override void UpdateAdaptiveParameters(OptimizationStepData<T, TInput, TOutput> currentStepData, OptimizationStepData<T, TInput, TOutput> previousStepData)
    {
        base.UpdateAdaptiveParameters(currentStepData, previousStepData);

        // Adam-specific adaptive parameter updates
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
    /// Updates the current solution using the Adam update rule. Kept for the
    /// non-NN code path (regression, clustering, classical models where the
    /// solution does NOT implement <see cref="AiDotNet.Interfaces.INeuralNetwork{T}"/>);
    /// the base-class <see cref="GradientBasedOptimizerBase{T,TInput,TOutput}.UpdateSolution"/>
    /// intercepts NN solutions and delegates to <see cref="Step(TapeStepContext{T})"/>
    /// via <see cref="GradientBasedOptimizerBase{T,TInput,TOutput}.SynthesizeTapeStepContext"/>,
    /// so the legacy flat-vector path here only runs for non-NN models — eliminating
    /// the historical two-Adam-implementations split (#1413). All NN training
    /// goes through Step, which has the anomaly guard + gradient clipping safeguards.
    /// </summary>
    /// <param name="currentSolution">The current solution being optimized.</param>
    /// <param name="gradient">The calculated gradient for the current solution.</param>
    /// <returns>A new solution with updated parameters.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method applies the Adam algorithm to adjust the model's parameters.
    /// It uses the current gradient and past information to decide how to change each parameter.
    /// </para>
    /// </remarks>
    // #1413 ARCHITECTURAL CONSOLIDATION: AdamOptimizer's flat-vector
    // UpdateSolution override is REMOVED. NN solutions go through the base
    // class's UpdateSolution which synthesizes a TapeStepContext from the
    // flat gradient and delegates to Step(TapeStepContext) — the SAME code
    // path the per-sample nn.Train bypass uses, with the SAME anomaly
    // guard, gradient clipping, AMSGrad, and float-loop fast path. Non-NN
    // solutions fall through to the base's UpdateParameters dispatch which
    // resolves to AdamOptimizer.UpdateParameters (still present below).
    // This is the elimination of the two-Adam-implementations split that
    // caused #1380.

    /// <summary>
    /// Updates a vector of parameters using the Adam optimization algorithm.
    /// </summary>
    /// <param name="parameters">The current parameter vector to be updated.</param>
    /// <param name="gradient">The gradient vector corresponding to the parameters.</param>
    /// <returns>The updated parameter vector.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method applies the Adam algorithm to a vector of parameters.
    /// It's like adjusting multiple knobs on a machine all at once, where each knob represents a parameter.
    /// The method decides how much to turn each knob based on past adjustments and the current gradient.
    /// </para>
    /// </remarks>
    public override Vector<T> UpdateParameters(Vector<T> parameters, Vector<T> gradient)
    {
        if (parameters.Length != gradient.Length)
        {
            throw new ArgumentException(
                $"Parameter vector length ({parameters.Length}) must match gradient vector length ({gradient.Length}).",
                nameof(gradient));
        }
        if (typeof(T) == typeof(Half))
            return UpdateHalfParameters(parameters, gradient);


        if (_m == null || _v == null || _m.Length != parameters.Length || _m.Length != gradient.Length)
        {
            _m = new Vector<T>(parameters.Length);
            _v = new Vector<T>(parameters.Length);
            _previousM = new Vector<T>(parameters.Length);
            _previousV = new Vector<T>(parameters.Length);
            _t = 0;
        }
        if (_options.UseAMSGrad && (_vMaxVector is null || _vMaxVector.Length != parameters.Length))
        {
            _vMaxVector = new Vector<T>(parameters.Length);
        }

        // Save pre-update state for accurate reverse updates. Allocated once, then copied
        // into IN PLACE.
        //
        // This runs on EVERY step, and `new Vector<T>(_m)` allocated two FULL-LENGTH vectors
        // each time. At FastText's paper scale -- a (10,000 + 2,000,000) x 100 embedding table,
        // ~201M parameters -- that is ~3.2 GB allocated and immediately discarded per optimizer
        // step, and Adam is the default optimizer for most models here, so every large model paid
        // it. The old comment called it a "vectorized copy"; `new Vector<T>(...)` is an allocation.
        //
        // The two allocations in the guard were dead for the same reason: whatever they produced
        // was overwritten by the next two lines before anything could read it.
        //
        // Worse than the allocation: `new Vector<T>(_m)` binds to Vector(IEnumerable<T>), so the
        // copy ran through an enumerator one element at a time -- 201M interface-dispatched reads
        // per step at that scale. Span.CopyTo is a single vectorized memmove, so this is faster as
        // well as allocation-free. skipZeroInit is safe because the CopyTo below overwrites every
        // element of the buffer it just created.
        if (_previousM == null || _previousM.Length != _m.Length)
        {
            _previousM = new Vector<T>(_m.Length, skipZeroInit: true);
        }
        if (_previousV == null || _previousV.Length != _v.Length)
        {
            _previousV = new Vector<T>(_v.Length, skipZeroInit: true);
        }

        _m.AsSpan().CopyTo(_previousM.AsWritableSpan());
        _v.AsSpan().CopyTo(_previousV.AsWritableSpan());
        _previousT = _t;

        _t++;

        // === Vectorized Adam Update using IEngine ===
        // Phase B: US-GPU-015 - GPU-accelerated gradient updates

        T beta1 = NumOps.FromDouble(_options.Beta1);
        T beta2 = NumOps.FromDouble(_options.Beta2);
        T oneMinusBeta1 = NumOps.FromDouble(1 - _options.Beta1);
        T oneMinusBeta2 = NumOps.FromDouble(1 - _options.Beta2);
        T epsilon = NumOps.FromDouble(_options.Epsilon);
        T biasCorrection1 = NumOps.FromDouble(1 - Math.Pow(_options.Beta1, _t));
        T biasCorrection2 = NumOps.FromDouble(1 - Math.Pow(_options.Beta2, _t));

        // Whole-vector engine ops in T: _m and _v (and the AMSGrad running max) are updated in place,
        // every constant stays a scalar operand, and `parameters` is not mutated.
        // m = (m*b1) + (g*(1-b1)); v = (v*b2) + ((g*g)*(1-b2));
        // out = p - ((m/bc1) / (sqrt(vHat) + eps)) * lr.
        var engine = Engine;
        var g = gradient.AsTensor();
        var mState = _m.AsTensor();
        var vState = _v.AsTensor();

        var m = engine.TensorAddScaled(mState, g, beta1, oneMinusBeta1);
        var v = engine.TensorAdd(
            engine.TensorMultiplyScalar(vState, beta2),
            engine.TensorMultiplyScalar(engine.TensorMultiply(g, g), oneMinusBeta2));
        engine.TensorCopy(m, mState);
        engine.TensorCopy(v, vState);

        Tensor<T> vHat;
        if (_options.UseAMSGrad)
        {
            // PyTorch amsgrad=True, which the fused kernel and the float tape path implement: the running max is
            // over the RAW second moment (Reddi 2018), and bias correction applies to that max.
            var vMaxState = (_vMaxVector ?? throw new InvalidOperationException("_vMaxVector is null where it is required.")).AsTensor();
            var vMaxNew = engine.TensorMax(vMaxState, v);
            engine.TensorCopy(vMaxNew, vMaxState);
            vHat = engine.TensorDivideScalar(vMaxNew, biasCorrection2);
        }
        else
        {
            vHat = engine.TensorDivideScalar(v, biasCorrection2);
        }

        var mHat = engine.TensorDivideScalar(m, biasCorrection1);
        var denominator = engine.TensorAddScalar(engine.TensorSqrt(vHat), epsilon);
        var update = engine.TensorDivide(mHat, denominator);
        return engine.TensorSubtract(
            parameters.AsTensor(),
            engine.TensorMultiplyScalar(update, CurrentLearningRate)).AsVector();
    }


    private static Tensor<float> HalfStateTensor(float[] values)
        => Tensor<float>.FromMemory(values.AsMemory(), new[] { values.Length });

    private void ValidateHalfVectorState()
    {
        if (_m.Length != 0 || _v.Length != 0 || (_vMaxVector?.Length ?? 0) != 0)
            throw new NotSupportedException("Legacy Half Adam moments cannot resume without FP32 master state. Reset the optimizer before starting a new run.");
        bool hasNativeState = _halfMaster is not null || _halfM is not null || _halfV is not null
            || _halfVMax is not null || _halfLastStep is not null
            || _halfPreviousParameters is not null || _halfUpdatedParameters is not null;
        if (!hasNativeState)
        {
            if (_t != 0)
                throw new NotSupportedException("Half Adam state has a step count but no FP32 master state. Reset the optimizer before starting a new run.");
            return;
        }
        int length = _halfMaster?.Length ?? -1;
        if (length < 0 || _halfM?.Length != length || _halfV?.Length != length
            || _halfLastStep?.Length != length || _halfPreviousParameters?.Length != length
            || _halfUpdatedParameters?.Length != length || _t <= 0 || _previousT != _t - 1
            || (_options.UseAMSGrad && _halfVMax?.Length != length)
            || (_halfVMax is not null && _halfVMax.Length != length))
            throw new InvalidOperationException("Half Adam checkpoint state is incomplete or inconsistent; no update was applied.");
    }


    private void ResetHalfVectorState()
    {
        _halfMaster = null;
        _halfM = null;
        _halfV = null;
        _halfVMax = null;
        _halfLastStep = null;
        _halfPreviousParameters = null;
        _halfUpdatedParameters = null;
    }

    private Vector<T> UpdateHalfParameters(Vector<T> parameters, Vector<T> gradient)
    {
        ValidateHalfVectorState();
        int length = parameters.Length;
        if (_halfM is null || _halfM.Length != length)
        {
            ResetHalfVectorState();
            _t = 0;
        }
        bool hasMaster = _halfMaster is not null;
        var masterArray = _halfMaster ??= new float[length];
        var master = HalfStateTensor(masterArray);
        var mArray = _halfM ??= new float[length];
        var vArray = _halfV ??= new float[length];
        var lastStep = _halfLastStep ??= new float[length];
        var previousParameters = _halfPreviousParameters ??= new T[length];
        var updatedParameters = _halfUpdatedParameters ??= new T[length];
        // A changed input is an explicit caller weight replacement. Rebase its master
        // weights while preserving optimizer moments; an unchanged published Half view
        // must retain the unrounded FP32 residual from previous updates.
        if (!hasMaster || !parameters.SequenceEqual(updatedParameters))
            Engine.TensorCopy(parameters.AsTensor().Cast<float>(), master);
        parameters.AsSpan().CopyTo(previousParameters);
        _previousT = _t;
        _t++;

        var engine = Engine;
        var g = gradient.AsTensor().Cast<float>();
        var mState = HalfStateTensor(mArray);
        var vState = HalfStateTensor(vArray);
        var m = engine.TensorAddScaled(mState, g, (float)_options.Beta1, (float)(1 - _options.Beta1));
        var v = engine.TensorAdd(engine.TensorMultiplyScalar(vState, (float)_options.Beta2),
            engine.TensorMultiplyScalar(engine.TensorMultiply(g, g), (float)(1 - _options.Beta2)));
        engine.TensorCopy(m, mState);
        engine.TensorCopy(v, vState);
        // Vector/matrix updates return host-owned values. Commit every native state
        // array at that same boundary; checkpoint serialization reads these arrays
        // directly, and later wrapper instances must never observe a stale GPU copy.
        mState.CopyLogicalTo(mArray);
        vState.CopyLogicalTo(vArray);
        Tensor<float> secondMoment = v;
        if (_options.UseAMSGrad)
        {
            var maximumArray = _halfVMax ??= new float[length];
            var maximum = HalfStateTensor(maximumArray);
            secondMoment = engine.TensorMax(maximum, v);
            engine.TensorCopy(secondMoment, maximum);
            maximum.CopyLogicalTo(maximumArray);
        }
        var mHat = engine.TensorDivideScalar(m, (float)(1 - Math.Pow(_options.Beta1, _t)));
        var vHat = engine.TensorDivideScalar(secondMoment, (float)(1 - Math.Pow(_options.Beta2, _t)));
        var denominator = engine.TensorAddScalar(engine.TensorSqrt(vHat), (float)_options.Epsilon);
        var step = engine.TensorMultiplyScalar(engine.TensorDivide(mHat, denominator),
            (float)NumOps.ToDouble(CurrentLearningRate));
        var stepState = HalfStateTensor(lastStep);
        engine.TensorCopy(step, stepState);
        stepState.CopyLogicalTo(lastStep);
        engine.TensorCopy(engine.TensorSubtract(master, step), master);
        master.CopyLogicalTo(masterArray);
        var updated = master.Cast<T>().AsVector();
        updated.AsSpan().CopyTo(updatedParameters);
        return updated;
    }


    /// <summary>
    /// Updates a matrix of parameters using the Adam optimization algorithm.
    /// </summary>
    /// <param name="parameters">The current parameter matrix to be updated.</param>
    /// <param name="gradient">The gradient matrix corresponding to the parameters.</param>
    /// <returns>The updated parameter matrix.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method is similar to UpdateVector, but it works on a 2D grid of parameters instead of a 1D list.
    /// It's like adjusting a whole panel of knobs, where each knob is positioned in a grid.
    /// </para>
    /// </remarks>
    public override Matrix<T> UpdateParameters(Matrix<T> parameters, Matrix<T> gradient)
    {
        if (typeof(T) == typeof(Half))
        {
            if (parameters.Rows != gradient.Rows || parameters.Columns != gradient.Columns)
                throw new ArgumentException("Parameter and gradient matrix shapes must match.", nameof(gradient));
            var updated = UpdateParameters(parameters.ToRowVector(), gradient.ToRowVector());
            var result = new Matrix<T>(parameters.Rows, parameters.Columns);
            updated.AsSpan().CopyTo(result.AsWritableSpan());
            return result;
        }

        int totalSize = parameters.Rows * parameters.Columns;

        if (_m == null || _v == null || _m.Length != totalSize)
        {
            _m = new Vector<T>(totalSize);
            _v = new Vector<T>(totalSize);
            _t = 0;
        }

        _t++;

        // === Vectorized Adam Update using IEngine ===
        // Phase B: US-GPU-015 - GPU-accelerated gradient updates
        // Flatten matrices to vectors for vectorized operations

        // Flatten matrix to vector
        var paramVec = parameters.ToRowVector();
        var gradVec = gradient.ToRowVector();

        T beta1 = NumOps.FromDouble(_options.Beta1);
        T beta2 = NumOps.FromDouble(_options.Beta2);
        T oneMinusBeta1 = NumOps.FromDouble(1 - _options.Beta1);
        T oneMinusBeta2 = NumOps.FromDouble(1 - _options.Beta2);
        T epsilon = NumOps.FromDouble(_options.Epsilon);
        T biasCorrection1 = NumOps.FromDouble(1 - Math.Pow(_options.Beta1, _t));
        T biasCorrection2 = NumOps.FromDouble(1 - Math.Pow(_options.Beta2, _t));

        // Update biased first moment: m = beta1 * m + (1 - beta1) * gradient
        var mScaled = (Vector<T>)Engine.Multiply(_m, beta1);
        var gradScaled = (Vector<T>)Engine.Multiply(gradVec, oneMinusBeta1);
        _m = (Vector<T>)Engine.Add(mScaled, gradScaled);

        // Update biased second moment: v = beta2 * v + (1 - beta2) * gradient^2
        var gradSquared = (Vector<T>)Engine.Multiply(gradVec, gradVec);
        var vScaled = (Vector<T>)Engine.Multiply(_v, beta2);
        var gradSquaredScaled = (Vector<T>)Engine.Multiply(gradSquared, oneMinusBeta2);
        _v = (Vector<T>)Engine.Add(vScaled, gradSquaredScaled);

        // Compute bias-corrected moments
        var mHat = (Vector<T>)Engine.Divide(_m, biasCorrection1);
        var vHat = (Vector<T>)Engine.Divide(_v, biasCorrection2);

        // AMSGrad: same v̂_max correction the Vector / UpdateSolution
        // paths apply. Without this branch the Matrix-parameter path
        // silently ran plain Adam even with UseAMSGrad=true. PR #1350 review.
        var vHatForDenominator = vHat;
        if (_options.UseAMSGrad)
        {
            if (_vMaxVector is null || _vMaxVector.Length != vHat.Length)
                _vMaxVector = new Vector<T>(vHat.Length);
            // Max over the raw second moment, then correct (PyTorch amsgrad=True; see the scalar path).
            _vMaxVector = (Vector<T>)Engine.Max(_vMaxVector, _v);
            vHatForDenominator = (Vector<T>)Engine.Divide(_vMaxVector, biasCorrection2);
        }

        // Compute update
        var vHatSqrt = (Vector<T>)Engine.Sqrt(vHatForDenominator);
        var denominator = Engine.TensorAddScalar(vHatSqrt.AsTensor(), epsilon).AsVector();
        var update = (Vector<T>)Engine.Divide(mHat, denominator);
        var scaledUpdate = (Vector<T>)Engine.Multiply(update, CurrentLearningRate);

        // Apply update
        var updatedVec = (Vector<T>)Engine.Subtract(paramVec, scaledUpdate);

        // Unflatten vector back to matrix
        var updatedMatrix = new Matrix<T>(parameters.Rows, parameters.Columns);
        updatedVec.AsSpan().CopyTo(updatedMatrix.AsWritableSpan());

        return updatedMatrix;
    }

    // Per-parameter Adam state for tape-based training (keyed by tensor reference identity).
    // ConcurrentDictionary so the per-tensor moments survive concurrent
    // TrainWithTape steps once HOGWILD! / DDP-shard trainers land (#1369);
    // until then the TrainWithTape sentinel serializes access. Never call
    // .Count or .IsEmpty on these — bucket-Monitor lock (2026-04-22
    // DeferredArrayMaterializer lesson).
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeM = new(TensorReferenceComparer<Tensor<T>>.Instance);
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeV = new(TensorReferenceComparer<Tensor<T>>.Instance);
    /// <summary>
    /// Per-parameter running maximum of v̂_t when AMSGrad is enabled
    /// (Reddi, Kale, Kumar 2018). Used as the denominator's
    /// second-moment estimate instead of v̂_t itself, which prevents
    /// the post-convergence m̂ / √v̂ drift that surfaces in
    /// MoreData_ShouldNotDegrade across NTM / GRU / DBM / etc.
    /// (#1332 cluster 6 + cluster 1.1).
    /// </summary>
    private readonly ConcurrentDictionary<Tensor<T>, Tensor<T>> _tapeVMax = new(TensorReferenceComparer<Tensor<T>>.Instance);
    private int _tapeStep;

    /// <summary>
    /// Steady-state per-parameter backing-array cache for the plain dense fp32 Adam
    /// step (re-profile #3). The hot path resolved m/v via two ConcurrentDictionary
    /// lookups + shape SequenceEqual + four <c>GetLiveBackingArrayOrNull</c> calls +
    /// a sparse-grad probe, every param every step (~90 params × ~500 steps for
    /// N-BEATS). Param / moment tensor refs and their backing arrays are stable
    /// across steps (the tape dicts only replace an entry on a shape change), so
    /// once resolved we cache {param, m, v arrays, length} keyed by param identity
    /// and the fast path below reuses them — only the fresh per-step gradient is
    /// resolved. Guarded so ANY deviation (AMSGrad, sparse-only grad, buffer-aliased
    /// view with null backing array, length change from lazy-init, gpu path) falls
    /// through to the fully-general resolution below; the numerics are the SAME SIMD
    /// kernel, so results are bit-identical. Cleared on Optimize() reset alongside
    /// the tape moment dicts.
    /// </summary>
    private sealed class Fp32AdamSlot
    {
        public float[] P = Array.Empty<float>();
        public float[] M = Array.Empty<float>();
        public float[] V = Array.Empty<float>();
        public int N;
    }
    private readonly ConcurrentDictionary<Tensor<T>, Fp32AdamSlot> _fp32StepCache =
        new(TensorReferenceComparer<Tensor<T>>.Instance);

    private static bool AnyStreamedParameter(System.Collections.Generic.IReadOnlyList<Tensor<T>> parameters)
    {
        for (int i = 0; i < parameters.Count; i++)
        {
            if (parameters[i].Lifetime == AiDotNet.Tensors.LinearAlgebra.WeightLifetime.Streaming) return true;
        }
        return false;
    }

    /// <inheritdoc />
    /// <summary>
    /// The parameter's own managed array for an in-place update, or null when it has none at offset 0 (a view, device
    /// storage). Privatizes copy-on-write peers first. The read accessor this replaced returned storage still shared
    /// with a snapshot copy (the per-epoch best-model DeepCopy shares parameters copy-on-write), so the update wrote
    /// into the snapshot as well - and once the parameter detached, into storage only the snapshot still used: its
    /// updates were lost. Measured: after an epoch-end evaluation copy, both bias tensors' cached arrays were no longer
    /// their live storage and the flat facade path trained a different model than the same run without the copy.
    /// </summary>
    private static TElement[]? WritableParameterArray<TElement>(Tensor<T> param)
    {
        var array = param.GetCpuBackingForContiguousWrite(out int storageOffset) as TElement[];
        return storageOffset == 0 && CoversHostRange(array, 0, param.Length) ? array : null;
    }

    /// <inheritdoc />
    protected override bool ReportsRetainedOutputUpdateOutcome => true;

    /// <inheritdoc />
    /// <remarks>The <see cref="Half"/> step keeps each parameter's count in its promoted state.</remarks>
    private protected override bool CountsStepsPerParameter => typeof(T) != typeof(Half);

    /// <inheritdoc />
    protected override void StepCore(TapeStepContext<T> context)
    {
        PrepareTapeState(context);

        // A value clip needs no norm; it runs first, so the guard and the update see clamped gradients. This step
        // used to clip only by norm and to ignore ByValue.
        // Gradients clipped ahead of the step (regularization after the clip) are not clipped again.
        bool valueClipped = GradientOptions.EnableGradientClipping && !GradientsClippedAhead
            && GradientOptions.GradientClippingMethod == AiDotNet.Models.Options.GradientClippingMethod.ByValue;
        if (valueClipped)
            ApplyTapeValueGradientClipping(context, GradientOptions.MaxGradientValue);

        // PyTorch GradScaler-style anomaly guard runs BEFORE advancing the
        // step counter or any other state. Otherwise a skipped step would
        // still bump _tapeStep, which advances bc1/bc2 on the NEXT real step
        // (Adam's bias correction is step-indexed) and silently distorts
        // the optimizer's adaptive scale. With this ordering, a skipped
        // step is a true no-op: no parameters, no moments, no step index.
        //
        // The guard is configurable via AdamOptimizerOptions.AnomalyGuardMode:
        //   Auto    (default for fp32/fp16): scan; rare with bf16/fp64.
        //   Always  : scan regardless of T.
        //   Never   : skip the scan (saves the O(total-grad-elements)
        //             per-Step cost; only safe when upstream NaN/Inf isn't
        //             expected, e.g. fully-deterministic regression tests).
        // Materialize sparse-embedding contributions into context.Gradients BEFORE
        // the anomaly + global-norm clipping pre-scans run. Both scanners walk
        // context.Gradients only — without this, a parameter whose entire
        // gradient lives in the sparse list would slip past the NaN/Inf check
        // and would not contribute to the global norm, so clipping would
        // undercount and bad sparse values could poison m/v on the scatter path.
        // The sparse fast path below skips the dense entry when it scatters (the
        // dense tensor is left in the dict but the sparse continue keeps m/v in
        // sync with it), so this materialization is a one-time cost paid only
        // when AnomalyGuard or clipping is active.
        if (ShouldRunAnomalyGuard() || GradientOptions.MaxGradientNorm > 0.0)
        {
            SparseEmbeddingOptimizerHelpers.MaterializeSparseIntoGradientsDict(context, Engine);
        }

        // The anomaly guard and global-norm clipping both need one number: the global squared norm of
        // every gradient. It is reduced on the engine and read back once. A host walk of each gradient's
        // Data, as before, forced every GPU-resident gradient to download separately, and on CPU cost a
        // virtual ToDouble per element; together they were most of a small model's step (#1804).
        bool guardActive = ShouldRunAnomalyGuard();
        bool clipActive = GradientOptions.EnableGradientClipping && !GradientsClippedAhead
            && GradientOptions.GradientClippingMethod == AiDotNet.Models.Options.GradientClippingMethod.ByNorm
            && GradientOptions.MaxGradientNorm > 0.0;
        double globalNormSq = 0.0;
        if ((guardActive || clipActive) && (clipActive || !TryGetClippedAheadGradNormSq(out globalNormSq)))
        {
            globalNormSq = GlobalGradientSquaredNorm(context);
            // Unclipped gradients: this is the step's pre-clip global norm, which training monitors read for free.
            // After a value clip it is the clamped norm, not the pre-clip one: keep the sample the base step took
            // before the clamp (if any) and never replace it with the post-clamp reduction.
            if (!GradientsClippedAhead && !valueClipped && TapeClipNormThreadCache.LastPreClipNormSq is null)
                TapeClipNormThreadCache.LastPreClipNormSq = globalNormSq;
        }

        // Any NaN or infinite gradient makes the sum of squares non-finite. NaN can only come from a NaN
        // gradient; +Infinity can also be a finite gradient whose square overflowed T, so that case alone
        // is settled by the exact element check.
        if (guardActive && !IsFiniteDouble(globalNormSq)
            && (double.IsNaN(globalNormSq) || AnyGradientIsAnomalous(context)))
        {
            ReportRetainedOutputUpdateRejected();

            return;
        }

        if (typeof(T) == typeof(Half))
        {
            // Keep the shared clipping/anomaly gates above, then update promoted per-parameter state.
            // Bias correction belongs to each enrolled parameter's accepted age, not the global step.
            if (clipActive)
                ApplyGlobalNormGradientClipping(context, GradientOptions.MaxGradientNorm, globalNormSq);
            StepHalfTape(context);
            return;
        }

        _tapeStep++;

        double b1 = _options.Beta1;
        double b2 = _options.Beta2;
        double oneMinusB1 = 1.0 - b1;
        double oneMinusB2 = 1.0 - b2;
        double eps = _options.Epsilon;
        double bc1 = 1.0 - Math.Pow(b1, _tapeStep);
        double bc2 = 1.0 - Math.Pow(b2, _tapeStep);
        double lr = NumOps.ToDouble(CurrentLearningRate);

        // Fast-path detection — for T=double / T=float we can apply the
        // entire Adam update as a single tight loop over the raw underlying
        // arrays, no per-step tensor allocations. The previous engine-op
        // chain allocated 15+ intermediate tensors per parameter group per
        // step; on Hawk-class models that meant ~165 allocations per Adam
        // step and dominated training cost (PerfView profile of Hawk train
        // step at #1224 showed AdamOptimizer.Step at 56% of train wall-time).
        // The slow generic-T path is preserved verbatim below for any T
        // that isn't double or float.
        bool isDouble = typeof(T) == typeof(double);
        bool isFloat = typeof(T) == typeof(float);

        // Pre-cast bias-correction / lr / eps / beta as T once (used by both
        // paths but only constructed here).
        T epsilon = NumOps.FromDouble(eps);
        T biasCorrection1 = NumOps.FromDouble(bc1);
        T biasCorrection2 = NumOps.FromDouble(bc2);
        T beta1 = NumOps.FromDouble(b1);
        T beta2 = NumOps.FromDouble(b2);
        T oneMinusBeta1 = NumOps.FromDouble(oneMinusB1);
        T oneMinusBeta2 = NumOps.FromDouble(oneMinusB2);

        // Global-norm gradient clipping (PyTorch's torch.nn.utils.clip_grad_norm_
        // semantics) before applying the Adam update. Compute the L2 norm
        // across every parameter's gradient, and if the global norm exceeds
        // the configured MaxGradientNorm threshold, scale every gradient by
        // (threshold / global_norm) so the global norm caps at the threshold.
        // Without this, Adam's first-step bias correction (biasC1 ≈ 0.1,
        // biasC2 ≈ 0.001) creates huge updates on randomly-initialised large
        // models — Hawk's 135M-parameter LM diverges from loss=0.43 to 6.97
        // over 10 iterations on default LR=1e-3 without clipping. With it
        // (or with the canonical PyTorch default MaxGradientNorm=1.0) the
        // first-step update is bounded and training converges.
        if (clipActive)
        {
            ApplyGlobalNormGradientClipping(context, GradientOptions.MaxGradientNorm, globalNormSq);
        }

        // The gradient dictionary identifies the step: the context itself is a part of it when step counts differ.
        if (_rankInvariantContext is { } rankInvariant && ReferenceEquals(context.Gradients, rankInvariant.Gradients))
        {
            try
            {
                ApplyRankInvariantUpdate(context, (float)b1, (float)b2, (float)oneMinusB1, (float)oneMinusB2,
                    (float)(1.0 / bc1), (float)(1.0 / bc2), (float)lr, (float)eps);
            }
            catch
            {
                _tapeStep--;
                throw;
            }
            ReportRetainedOutputUpdateAccepted();
            return;
        }

        // PyTorch GradScaler-style anomaly guard is already enforced at the
        // top of Step() via ShouldRunAnomalyGuard() + AnyGradientIsAnomalous().
        // That single gate respects AnomalyGuardMode and runs BEFORE
        // _tapeStep++ so a skipped step is a true no-op.

        // GPU-RESIDENT ADAM: on a GPU engine + float, run the Adam update on the GPU (GpuOptimizer.TryAdamStep ->
        // backend.AdamUpdate) so gradients never download and weights/moments update in place, instead of the
        // per-step grad download + weight re-upload of the host path. Moments are allocated GPU-resident
        // (CreateOptimizerStateTensor: device-resident on any GPU backend) so TryGetGpuBuffer resolves them. Falls back to the CPU SIMD path per parameter
        // whenever a tensor is not GPU-resident. AMSGrad uses the CPU path (no GPU vMax yet).
        // The anomaly guard and global-norm clipping above read one scalar back to the host. That keeps this eager
        // tape step out of CUDA-graph capture, but it is not a reason to update on the host: graph capture is the
        // compiled plan's path, which has its own fused optimizer, and this step is never captured.
        AiDotNet.Tensors.Engines.DirectGpuTensorEngine? gpuEngine = isFloat && !_options.UseAMSGrad
            ? AiDotNet.Tensors.Engines.AiDotNetEngine.Current as AiDotNet.Tensors.Engines.DirectGpuTensorEngine
            : null;
        IDirectGpuBackend? gpuBackend = gpuEngine?.GetBackend();
        bool gpuAdam = gpuEngine is not null && gpuBackend is not null;

        // Per-parameter Adam updates are fully INDEPENDENT: each param's m/v/vMax
        // live in the _tapeM/_tapeV/_tapeVMax ConcurrentDictionaries keyed by tensor
        // identity, and ProcessParam writes only to that param's own storage (param,
        // m, v, vMax). No two params share any mutable state, so processing them
        // concurrently is deterministic and bit-identical to the serial version.
        // Parallelizing this loop across CPU threads closes the gap with PyTorch's
        // multi-tensor eager Adam kernel (issue 1 of 3 in #1804). The gpuAdam case
        // stays on the serial path to preserve GPU stream ordering.
        var __params = context.Parameters as System.Collections.Generic.IReadOnlyList<Tensor<T>>
            ?? System.Linq.Enumerable.ToList(context.Parameters);

        // #3 steady-state fast path is engaged only for the plain dense fp32, non-AMSGrad,
        // CPU step. Precompute the per-step float constants once (they're identical across
        // all params) so the cached fast path can call AdamMomentKernels.AdamStep directly.
        bool useStepCache = isFloat && !gpuAdam && !_options.UseAMSGrad;
        float cfb1 = (float)b1, cfb2 = (float)b2, cf1mb1 = (float)oneMinusB1, cf1mb2 = (float)oneMinusB2;
        float cfbc1 = (float)bc1, cfbc2 = (float)bc2, cflr = (float)lr, cfeps = (float)eps;

        var multiAdam = gpuAdam ? Training.GpuMultiTensorAdamBridge.TryAdamMultiTensor : null;
        List<Tensor<float>>? mtParams = null;
        List<Tensor<float>>? mtGrads = null;
        List<Tensor<float>>? mtMs = null;
        List<Tensor<float>>? mtVs = null;
        List<Tensor<T>>? mtFallbackParams = null;

        void ProcessParam(Tensor<T> param, bool bypassMultiTensorBatch = false)
        {
            // #3 STEADY-STATE FAST PATH (plain dense fp32, non-AMSGrad, CPU): once a param's
            // backing arrays are cached, skip the two ConcurrentDictionary lookups, the m/v
            // shape checks, the three GetLiveBackingArrayOrNull resolutions and the sparse
            // probe. Only the fresh per-step gradient is resolved. Guarded so any deviation
            // (length change from lazy-init, buffer-aliased grad with null backing, sparse-
            // only grad, missing dense grad) falls through to the fully-general path below;
            // the arithmetic is the SAME AdamMomentKernels.AdamStep, so this is bit-identical.
            if (useStepCache
                && _fp32StepCache.TryGetValue(param, out var slot)
                && slot.N == param.Length
                // The cached array must still be the parameter's own storage: a snapshot DeepCopy shares it
                // copy-on-write, and once the parameter detaches, the cached array belongs to the snapshot alone.
                && ReferenceEquals(slot.P, WritableParameterArray<float>(param))
                && context.Gradients.TryGetValue(param, out var fastGradObj) && fastGradObj is not null)
            {
                var fastGrad = (Tensor<T>)fastGradObj;
                if (!param._shape.SequenceEqual(fastGrad._shape) && param.Length == fastGrad.Length)
                    fastGrad = Engine.Reshape(fastGrad, param._shape);
                float[]? fastGradArr = (float[]?)(object?)fastGrad.GetLiveBackingArrayOrNull();
                if (fastGradArr is not null && fastGradArr.Length >= slot.N)
                {
                    AiDotNet.Tensors.Engines.Simd.AdamMomentKernels.AdamStep(
                        slot.P.AsSpan(0, slot.N), fastGradArr.AsSpan(0, slot.N),
                        slot.M.AsSpan(0, slot.N), slot.V.AsSpan(0, slot.N), System.Span<float>.Empty,
                        cfb1, cfb2, cf1mb1, cf1mb2, cfbc1, cfbc2, cflr, cfeps, false);
                    return;
                }
                // else: fall through to the general path (buffer-aliased grad view, etc.)
            }

            // Cheap presence check — do NOT materialize sparse→dense yet. When only
            // sparse embedding grads exist, eagerly resolving the "effective" gradient
            // here would ToDense the whole [vocab, dim] table and then the sparse fast
            // path below would scatter + `continue`, throwing the dense tensor away and
            // defeating the entire sparse optimization. Defer materialization until
            // after the sparse path declines (review #1526).
            bool hasDenseGrad = context.Gradients.TryGetValue(param, out var denseGradLookup) && denseGradLookup is not null;
            bool hasSparseGrad = SparseEmbeddingOptimizerHelpers.HasSparseEmbeddingGrad(param);
            if (!hasDenseGrad && !hasSparseGrad)
                return;

            // Sparse-aware fast path for embedding-table parameters: when the
            // backward came from a SparseEmbeddingGradient (Tensors PR #553),
            // only the gathered rows received non-zero gradients — typically
            // ~16 rows out of a 250 002-vocab table. Touching m/v/θ across all
            // 250 002 rows is the actual bottleneck (~192 M cells of memory
            // traffic per step on LayoutXLM-class models). Scatter the Adam
            // update onto only the indexed rows; if there are no sparse
            // contributions, this is a one-look no-op and the dense path
            // below runs unchanged. Lazy m/v init below the GPU branch still
            // handles the first-step allocation — call this AFTER the m/v
            // resolution so we know they share shape with param.
            // (Re-checked again after m/v init; see the post-init call below.)

            // Lazily initialize per-parameter moment tensors. If the parameter
            // was first seen while a lazy-init layer (e.g.
            // MultiHeadAttentionLayer with IsLazy: true initialization
            // strategy) still had its weights allocated as a placeholder
            // [0, 0] tensor, our cached m / v captured the placeholder shape.
            // Once the layer materializes real weights, the gradient arrives
            // at the real shape — m / v need to be re-allocated to match,
            // otherwise TensorAdd's result has a length larger than m and
            // TensorCopy throws "Destination array was not long enough".
            bool createStateOnDevice = gpuAdam;
            var m = GetOrCreateShapedOptimizerStateTensor(_tapeM, param, createStateOnDevice);
            var v = GetOrCreateShapedOptimizerStateTensor(_tapeV, param, createStateOnDevice);
            // AMSGrad running max of v̂. Initialised to a fresh zero tensor on
            // first encounter of `param`; the max-accumulation guarantees the
            // denominator √v̂_max is non-decreasing once gradients have been
            // seen, which is the Reddi 2018 fix for Adam's m̂ / √v̂ drift on
            // sparse-gradient and post-convergence regimes.
            Tensor<T>? vMax = null;
            bool useAmsgrad = _options.UseAMSGrad;
            if (useAmsgrad)
            {
                vMax = GetOrCreateShapedOptimizerStateTensor(_tapeVMax, param, createStateOnDevice: false);
            }

            // Sparse-embedding scatter path FIRST — before materializing any dense
            // gradient. Tensors#553 ships a sparse representation of the
            // embedding-lookup backward alongside the dense seeding; on a hit we
            // update m/v/θ only on the accessed rows (~16 out of 250 002 for a
            // typical BERT/XLM-R batch) and skip the dense traversal that would read
            // + write all the zero rows. It reads the sparse grads directly (not the
            // dense `grad`), so running it here avoids the full-tensor ToDense for the
            // sparse-only case. Plain Adam here (weightDecay=0); AdamW passes its own
            // configured weight-decay rate. AMSGrad's running max v̂ is intentionally
            // not maintained on the sparse path — vMax is dense and the scatter only
            // touches the indexed rows, which would let the AMSGrad invariant drift.
            // Take the dense path for AMSGrad to keep its monotonic-v̂ guarantee.
            if (SparseEmbeddingOptimizerHelpers.HasUnprocessedSparseEmbeddingGrad(context, param) && !useAmsgrad
                && SparseEmbeddingOptimizerHelpers.TryApplyAdamSparse(
                    param, m, v, lr, b1, b2, bc1, bc2, eps, weightDecay: 0.0))
            {
                return;
            }

            // Sparse path declined (AMSGrad, non-rank-2 layout, or no sparse grads) —
            // now resolve the dense gradient. For a sparse-only param this is where
            // the ToDense finally happens, and only because a dense update genuinely
            // needs it. Reuse the lookup we already did above.
            if (!SparseEmbeddingOptimizerHelpers.TryGetEffectiveGradient(context, param, Engine, out var grad))
                return;

            // Reshape gradient to match parameter shape if element counts match
            // (can happen when Reshape adds/removes batch dimensions in forward pass)
            if (!param._shape.SequenceEqual(grad._shape) && param.Length == grad.Length)
            {
                grad = Engine.Reshape(grad, param._shape);
            }

            // GPU-resident Adam update: places host-initialized parameters on GPU via AcquireParameterBuffer,
            // promotes deserialized/host m and v to GPU once via BindResidentBuffer, uploads host-only gradients
            // in-place into reusable per-parameter GPU buffers, updates weights + moments in place on device,
            // and commits parameter residency via CommitParameterUpdatedOnDevice.
            if (gpuEngine is not null && gpuBackend is not null)
            {
                var pf = (Tensor<float>)(object)param;
                var gf = (Tensor<float>)(object)grad;
                var mf = (Tensor<float>)(object)m;
                var vf = (Tensor<float>)(object)v;
                if (!bypassMultiTensorBatch && multiAdam is not null && pf.Length > 0 && pf.Length == gf.Length)
                {
                    (mtParams ??= new List<Tensor<float>>(__params.Count)).Add(pf);
                    (mtGrads ??= new List<Tensor<float>>(__params.Count)).Add(gf);
                    (mtMs ??= new List<Tensor<float>>(__params.Count)).Add(mf);
                    (mtVs ??= new List<Tensor<float>>(__params.Count)).Add(vf);
                    (mtFallbackParams ??= new List<Tensor<T>>(__params.Count)).Add(param);
                    return;
                }
                if (TryExecuteGpuAdamOrAdamWStep(
                        gpuEngine, gpuBackend, param,
                        pf, gf, mf, vf,
                        (float)lr, (float)b1, (float)b2, (float)eps,
                        weightDecay: 0f, _tapeStep, decoupledWeightDecay: false))
                    return;   // weights/moments updated in place on GPU; skip the CPU SIMD path for this param
            }

            int n = param.Length;
            // Buffer-aliased parameter views (NeuralNetworkBase wires every
            // trainable layer's weight tensor as a slice into a shared
            // ParameterBuffer<T> at non-zero _storageOffset) cannot use
            // GetDataArray() — for non-zero-offset tensors that path falls
            // back to ToArray() and returns a COPY, so an in-place
            // mutation on the returned array silently throws away every
            // Adam update and the buffer (the actual single source of
            // truth) never sees the new weights. Symptom on BiomedCLIP /
            // DFNCLIP / any model that goes through GetOrCreateParameterBuffer:
            // train completes with non-zero loss but
            // GradientFlow_ShouldBeNonZeroAndFinite reports "no parameters
            // changed" because the post-Train chunk read returns the same
            // pre-Train values. AsWritableSpan() returns a writable Span
            // sliced at the correct offset into the live storage; mutations
            // through it land on the buffer and are visible to subsequent
            // reads through any view of the same slice.
            if (isDouble)
            {
                // Hybrid fast-path: when the parameter tensor is stored at
                // offset 0 with full storage length (the common case for
                // models that don't go through ParameterBuffer<T> aliasing
                // — every model whose layers own their weight tensors
                // outright), GetLiveBackingArrayOrNull returns the live
                // backing array and we run the original raw-array Adam
                // loop the JIT auto-vectorizes most aggressively. When
                // the tensor is a non-zero-offset view (CLIP-family vision
                // encoders go through GetOrCreateParameterBuffer which
                // hands out per-parameter views as slices into a single
                // contiguous ParameterBuffer<T> at non-zero offsets), the
                // fast array path returns null and we fall back to
                // AsWritableSpan which correctly slices into the buffer
                // at the right offset. Both paths execute the same
                // numerics — only the destination of writes differs.
                bool bypassRawDoubleArrays = AiDotNet.Tensors.Engines.AiDotNetEngine.Current is AiDotNet.Tensors.Engines.DirectGpuTensorEngine
                    || param.HasPendingGpuData
                    || grad.HasPendingGpuData
                    || m.HasPendingGpuData
                    || v.HasPendingGpuData
                    || (useAmsgrad && vMax is not null && vMax.HasPendingGpuData);
                double[]? paramArr = bypassRawDoubleArrays ? null : WritableParameterArray<double>(param);
                double[]? gradArr = bypassRawDoubleArrays ? null : (double[]?)(object?)((Tensor<T>)grad).GetLiveBackingArrayOrNull();
                double[]? mArr = bypassRawDoubleArrays ? null : (double[]?)(object?)m.GetLiveBackingArrayOrNull();
                double[]? vArr = bypassRawDoubleArrays ? null : (double[]?)(object?)v.GetLiveBackingArrayOrNull();
                double[]? vMaxArr = !bypassRawDoubleArrays && useAmsgrad
                    ? (double[]?)(object?)(vMax ?? throw new InvalidOperationException("vMax is null where it is required.")).GetLiveBackingArrayOrNull()
                    : null;
                if (!bypassRawDoubleArrays
                    && CoversHostRange(paramArr, 0, n) && CoversHostRange(gradArr, 0, n)
                    && CoversHostRange(mArr, 0, n) && CoversHostRange(vArr, 0, n)
                    && (!useAmsgrad || CoversHostRange(vMaxArr, 0, n)))
                {
                    for (int i = 0; i < n; i++)
                    {
                        double g = gradArr[i];
                        double mNew = b1 * mArr[i] + oneMinusB1 * g;
                        double vNew = b2 * vArr[i] + oneMinusB2 * g * g;
                        mArr[i] = mNew;
                        vArr[i] = vNew;
                        double mHat = mNew / bc1;
                        double vHatEff;
                        if (useAmsgrad)
                        {
                            // AMSGrad (PyTorch amsgrad=True): running max of the RAW second moment, corrected after.
                            double vMaxPrev = (vMaxArr ?? throw new InvalidOperationException("vMaxArr is null where it is required."))[i];
                            double vMaxNew = vNew > vMaxPrev ? vNew : vMaxPrev;
                            vMaxArr[i] = vMaxNew;
                            vHatEff = vMaxNew / bc2;
                        }
                        else
                        {
                            vHatEff = vNew / bc2;
                        }
                        paramArr[i] -= lr * mHat / (Math.Sqrt(vHatEff) + eps);
                    }
                }
                else
                {
                    // Buffer-aliased view path. Use ref-T arithmetic via
                    // MemoryMarshal + Unsafe.Add to avoid Span<T>'s
                    // per-iteration bounds check while still slicing into
                    // the real backing storage at the right offset (so
                    // mutations land on the buffer).
                    var paramD = (Tensor<double>)(object)param;
                    var gradD = (Tensor<double>)(object)grad;
                    var mD = (Tensor<double>)(object)m;
                    var vD = (Tensor<double>)(object)v;
                    System.Span<double> paramSpan = paramD.AsWritableSpan();
                    System.ReadOnlySpan<double> gradSpan = gradD.AsSpan();
                    System.Span<double> mSpan = mD.AsWritableSpan();
                    System.Span<double> vSpan = vD.AsWritableSpan();
                    ref double paramR = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(paramSpan);
                    ref double gradR = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(gradSpan);
                    ref double mR = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(mSpan);
                    ref double vR = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(vSpan);
                    ref double vMaxR = ref System.Runtime.CompilerServices.Unsafe.NullRef<double>();
                    Tensor<double>? vMaxD = null;
                    if (useAmsgrad)
                    {
                        vMaxD = (object?)vMax as Tensor<double>
                            ?? throw new InvalidOperationException("AMSGrad's running maximum of the second moment is not allocated.");
                        System.Span<double> vMaxSpan = vMaxD.AsWritableSpan();
                        vMaxR = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(vMaxSpan);
                    }
                    for (int i = 0; i < n; i++)
                    {
                        double g = System.Runtime.CompilerServices.Unsafe.Add(ref gradR, i);
                        double mPrev = System.Runtime.CompilerServices.Unsafe.Add(ref mR, i);
                        double vPrev = System.Runtime.CompilerServices.Unsafe.Add(ref vR, i);
                        double mNew = b1 * mPrev + oneMinusB1 * g;
                        double vNew = b2 * vPrev + oneMinusB2 * g * g;
                        System.Runtime.CompilerServices.Unsafe.Add(ref mR, i) = mNew;
                        System.Runtime.CompilerServices.Unsafe.Add(ref vR, i) = vNew;
                        double mHat = mNew / bc1;
                        double vHatEff;
                        if (useAmsgrad)
                        {
                            double vMaxPrev = System.Runtime.CompilerServices.Unsafe.Add(ref vMaxR, i);
                            double vMaxNew = vNew > vMaxPrev ? vNew : vMaxPrev;
                            System.Runtime.CompilerServices.Unsafe.Add(ref vMaxR, i) = vMaxNew;
                            vHatEff = vMaxNew / bc2;
                        }
                        else
                        {
                            vHatEff = vNew / bc2;
                        }
                        System.Runtime.CompilerServices.Unsafe.Add(ref paramR, i) -=
                            lr * mHat / (Math.Sqrt(vHatEff) + eps);
                    }
                    paramD.IncrementVersion();
                    mD.IncrementVersion();
                    vD.IncrementVersion();
                    if (useAmsgrad && vMaxD is not null)
                    {
                        vMaxD.IncrementVersion();
                    }
                    if (AiDotNet.Tensors.Engines.AiDotNetEngine.Current is AiDotNet.Tensors.Engines.DirectGpuTensorEngine residentGpuD)
                    {
                        residentGpuD.InvalidateResidentWeightBuffer(paramD);
                        residentGpuD.InvalidateResidentWeightBuffer(mD);
                        residentGpuD.InvalidateResidentWeightBuffer(vD);
                        if (useAmsgrad && vMaxD is not null)
                        {
                            residentGpuD.InvalidateResidentWeightBuffer(vMaxD);
                        }
                    }
                }
            }
            else if (isFloat)
            {
                bool bypassRawFloatArrays = gpuAdam
                    || AiDotNet.Tensors.Engines.AiDotNetEngine.Current is AiDotNet.Tensors.Engines.DirectGpuTensorEngine
                    || param.HasPendingGpuData
                    || grad.HasPendingGpuData
                    || m.HasPendingGpuData
                    || v.HasPendingGpuData
                    || (useAmsgrad && vMax is not null && vMax.HasPendingGpuData);
                float[]? paramArr = bypassRawFloatArrays ? null : WritableParameterArray<float>(param);
                float[]? gradArr = bypassRawFloatArrays ? null : (float[]?)(object?)((Tensor<T>)grad).GetLiveBackingArrayOrNull();
                float[]? mArr = bypassRawFloatArrays ? null : (float[]?)(object?)m.GetLiveBackingArrayOrNull();
                float[]? vArr = bypassRawFloatArrays ? null : (float[]?)(object?)v.GetLiveBackingArrayOrNull();
                float[]? vMaxArr = !bypassRawFloatArrays && useAmsgrad
                    ? (float[]?)(object?)(vMax ?? throw new InvalidOperationException("vMax is null where it is required.")).GetLiveBackingArrayOrNull()
                    : null;
                float fb1 = (float)b1, fb2 = (float)b2;
                float f1mb1 = (float)oneMinusB1, f1mb2 = (float)oneMinusB2;
                float fbc1 = (float)bc1, fbc2 = (float)bc2;
                float feps = (float)eps, flr = (float)lr;
                if (!bypassRawFloatArrays
                    && CoversHostRange(paramArr, 0, n) && CoversHostRange(gradArr, 0, n)
                    && CoversHostRange(mArr, 0, n) && CoversHostRange(vArr, 0, n)
                    && (!useAmsgrad || CoversHostRange(vMaxArr, 0, n)))
                {
                    // SIMD (AVX2/FMA) Adam/AMSGrad step — single source of truth in
                    // AdamMomentKernels (InternalsVisibleTo "AiDotNet"). Replaces the
                    // hand-rolled scalar loop; numerics are bit-near (FMA moment update).
                    AiDotNet.Tensors.Engines.Simd.AdamMomentKernels.AdamStep(
                        paramArr.AsSpan(0, n), gradArr.AsSpan(0, n), mArr.AsSpan(0, n), vArr.AsSpan(0, n),
                        useAmsgrad ? vMaxArr.AsSpan(0, n) : System.Span<float>.Empty,
                        fb1, fb2, f1mb1, f1mb2, fbc1, fbc2, flr, feps, useAmsgrad);

                    // #3: memoize the resolved backing arrays for the steady-state fast path
                    // above (only the plain dense non-AMSGrad case; all arrays are the live
                    // backing storage that the tape dicts keep stable across steps).
                    if (useStepCache && !useAmsgrad)
                    {
                        _fp32StepCache[param] = new Fp32AdamSlot { P = paramArr, M = mArr, V = vArr, N = n };
                    }
                }
                else
                {
                    var paramF = (Tensor<float>)(object)param;
                    var gradF = (Tensor<float>)(object)grad;
                    var mF = (Tensor<float>)(object)m;
                    var vF = (Tensor<float>)(object)v;
                    // Buffer-aliased view path (non-zero storage offset): AsWritableSpan
                    // slices into the live backing at the correct offset so mutations land
                    // on the shared ParameterBuffer. Same SIMD kernel as the array path.
                    System.Span<float> paramSpan = paramF.AsWritableSpan();
                    System.ReadOnlySpan<float> gradSpan = gradF.AsSpan();
                    System.Span<float> mSpan = mF.AsWritableSpan();
                    System.Span<float> vSpan = vF.AsWritableSpan();
                    Tensor<float>? vMaxF = useAmsgrad
                        ? ((object?)vMax as Tensor<float>
                            ?? throw new InvalidOperationException("AMSGrad's running maximum of the second moment is not allocated."))
                        : null;
                    System.Span<float> vMaxSpan = vMaxF is not null
                        ? vMaxF.AsWritableSpan()
                        : System.Span<float>.Empty;
                    AiDotNet.Tensors.Engines.Simd.AdamMomentKernels.AdamStep(
                        paramSpan, gradSpan, mSpan, vSpan, vMaxSpan,
                        fb1, fb2, f1mb1, f1mb2, fbc1, fbc2, flr, feps, useAmsgrad);
                    paramF.IncrementVersion();
                    mF.IncrementVersion();
                    vF.IncrementVersion();
                    if (useAmsgrad)
                    {
                        vMaxF?.IncrementVersion();
                    }
                    if (AiDotNet.Tensors.Engines.AiDotNetEngine.Current is AiDotNet.Tensors.Engines.DirectGpuTensorEngine residentGpuF)
                    {
                        residentGpuF.InvalidateResidentWeightBuffer(paramF);
                        residentGpuF.InvalidateResidentWeightBuffer(mF);
                        residentGpuF.InvalidateResidentWeightBuffer(vF);
                        if (vMaxF is not null)
                        {
                            residentGpuF.InvalidateResidentWeightBuffer(vMaxF);
                        }
                    }
                }
            }
            else
            {
                // Generic-T fallback (Half / Decimal / etc.) — use the
                // engine-op chain. Preserves correctness for non-fp T at
                // the cost of the per-step allocations identified above.
                var mScaled = Engine.TensorMultiplyScalar(m, beta1);
                var gradScaled = Engine.TensorMultiplyScalar(grad, oneMinusBeta1);
                var mNew = Engine.TensorAdd(mScaled, gradScaled);
                Engine.TensorCopy(mNew, m);

                var gradSquared = Engine.TensorMultiply(grad, grad);
                var vScaled = Engine.TensorMultiplyScalar(v, beta2);
                var gradSqScaled = Engine.TensorMultiplyScalar(gradSquared, oneMinusBeta2);
                var vNew = Engine.TensorAdd(vScaled, gradSqScaled);
                Engine.TensorCopy(vNew, v);

                var mHat = Engine.TensorDivideScalar(m, biasCorrection1);
                var vHat = Engine.TensorDivideScalar(v, biasCorrection2);
                Tensor<T> vHatEffective;
                if (useAmsgrad && vMax is not null)
                {
                    // vMax := max(vMax, v) over the RAW second moment, then bias-corrected (PyTorch amsgrad=True,
                    // as the fused kernel and the float path do). Element-wise max via (a + b + |a - b|) / 2
                    // because IEngine doesn't ship a generic element-wise Max kernel; for the rare types that hit
                    // this path (Half / Decimal / etc.) the extra ops are negligible vs the model's matmul cost.
                    var diff = Engine.TensorSubtract(v, vMax);
                    var absDiff = Engine.TensorAbs(diff);
                    var sum = Engine.TensorAdd(v, vMax);
                    var maxPlusSum = Engine.TensorAdd(sum, absDiff);
                    var vMaxNew = Engine.TensorMultiplyScalar(maxPlusSum, NumOps.FromDouble(0.5));
                    Engine.TensorCopy(vMaxNew, vMax);
                    vHatEffective = Engine.TensorDivideScalar(vMax, biasCorrection2);
                }
                else
                {
                    vHatEffective = vHat;
                }
                var vHatSqrt = Engine.TensorSqrt(vHatEffective);
                var denom = Engine.TensorAddScalar(vHatSqrt, epsilon);
                var update = Engine.TensorDivide(mHat, denom);
                var scaledUpdate = Engine.TensorMultiplyScalar(update, CurrentLearningRate);
                Engine.TensorSubtractInPlace(param, scaledUpdate);
            }
        }

        // Fan the independent per-parameter updates across CPU threads. Skipped for
        // the GPU-resident path (gpuAdam) to keep the single GPU stream ordered, and
        // for the trivial single-parameter case where thread dispatch is pure overhead.
        // Also skipped when any parameter is a streamed weight: it holds an empty vector until the pool pages it back,
        // and paging one in can evict another, so a parallel fan-out could evict a weight another thread is updating
        // and that thread's AsWritableSpan would throw on the empty placeholder.
        bool __canParallel = !gpuAdam && __params.Count > 1 && !AnyStreamedParameter(__params);
        if (__canParallel)
        {
            System.Threading.Tasks.Parallel.For(0, __params.Count,
                new System.Threading.Tasks.ParallelOptions { MaxDegreeOfParallelism = Environment.ProcessorCount },
                __i => ProcessParam(__params[__i]));
        }
        else
        {
            for (int __i = 0; __i < __params.Count; __i++) ProcessParam(__params[__i]);
            if (mtParams is { Count: > 0 }
                && mtGrads is not null
                && mtMs is not null
                && mtVs is not null
                && mtFallbackParams is not null
                && multiAdam is not null)
            {
                if (!multiAdam(mtParams, mtGrads, mtMs, mtVs, cflr, cfb1, cfb2, cfeps, 0f, _tapeStep))
                {
                    for (int __i = 0; __i < mtFallbackParams.Count; __i++)
                        ProcessParam(mtFallbackParams[__i], bypassMultiTensorBatch: true);
                }
            }
        }
        ReportRetainedOutputUpdateAccepted();

    }

    /// <summary>
    /// Reverses an Adam gradient update to recover original parameters.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This override provides accurate reversal for Adam's adaptive update rule:
    /// params_old = params_new + lr * m_hat / (sqrt(v_hat) + epsilon)
    /// </para>
    /// <para>
    /// Uses the current moment estimates (_m, _v, _t) to reconstruct the exact
    /// update that was applied, accounting for bias correction and adaptive learning rates.
    /// </para>
    /// <para><b>For Beginners:</b> This accurately undoes an Adam update by accounting
    /// for all of Adam's special features (momentum, adaptive learning rate, bias correction).
    /// </para>
    /// </remarks>
    public override Vector<T> ReverseUpdate(Vector<T> updatedParameters, Vector<T> appliedGradients)
    {
        if (updatedParameters == null)
            throw new ArgumentNullException(nameof(updatedParameters));
        if (appliedGradients == null)
            throw new ArgumentNullException(nameof(appliedGradients));

        if (updatedParameters.Length != appliedGradients.Length)
        {
            throw new ArgumentException(
                $"Updated parameters size ({updatedParameters.Length}) must match applied gradients size ({appliedGradients.Length})",
                nameof(appliedGradients));
        }

        if (typeof(T) == typeof(Half)) ValidateHalfVectorState();
        // ReverseUpdate reconstructs the forward step from m / v / bias-
        // correction state. Under UseAMSGrad the forward step divides by
        // sqrt(v̂_max) instead of sqrt(v̂), and the running v̂_max from
        // before the step isn't snapshotted on _previousM / _previousV.
        // A naive reverse pass would use the post-update _vMaxVector and
        // produce wrong parameters. Until a snapshot is added (the
        // larger fix), fail fast so callers get a clear error instead
        // of silently incorrect rollback. PR #1350 review.
        if (_options.UseAMSGrad)
        {
            throw new NotSupportedException(
                "ReverseUpdate is not supported when UseAMSGrad is enabled — the AMSGrad " +
                "v̂_max state at the time of the forward step is not snapshotted, so the " +
                "reverse pass cannot reconstruct the original parameters exactly.");
        }

        if (typeof(T) == typeof(Half) && _halfLastStep is not null
            && _halfPreviousParameters is not null && _halfUpdatedParameters is not null)
        {
            if (updatedParameters.Length != _halfLastStep.Length)
                throw new ArgumentException("The parameter shape differs from the most recent Adam step.", nameof(updatedParameters));
            // Quantization is not invertible. For the actual last result retain the exact input;
            // otherwise preserve ReverseUpdate's additive correction of the supplied vector.
            if (updatedParameters.SequenceEqual(_halfUpdatedParameters))
                return new Vector<T>((T[])_halfPreviousParameters.Clone());
            return Engine.TensorAdd(updatedParameters.AsTensor().Cast<float>(), HalfStateTensor(_halfLastStep))
                .Cast<T>().AsVector();
        }

        // Ensure previous moment buffers are initialized
        if (_previousM == null || _previousV == null || _previousM.Length != updatedParameters.Length || _previousT == 0)
        {
            // If moments aren't initialized, fall back to SGD-style reversal
            // This shouldn't happen in normal usage but provides a safe fallback
            return base.ReverseUpdate(updatedParameters, appliedGradients);
        }

        // === Vectorized Reverse Adam Update using IEngine (Phase B: US-GPU-015) ===
        // Recompute the moments that were used during the update
        var beta1Vec = Vector<T>.CreateDefault(_previousM.Length, NumOps.FromDouble(_options.Beta1));
        var oneMinusBeta1Vec = Vector<T>.CreateDefault(_previousM.Length, NumOps.FromDouble(1 - _options.Beta1));
        var beta2Vec = Vector<T>.CreateDefault(_previousV.Length, NumOps.FromDouble(_options.Beta2));
        var oneMinusBeta2Vec = Vector<T>.CreateDefault(_previousV.Length, NumOps.FromDouble(1 - _options.Beta2));

        var mAtUpdateTime = (Vector<T>)Engine.Add(
            (Vector<T>)Engine.Multiply(_previousM, beta1Vec),
            (Vector<T>)Engine.Multiply(appliedGradients, oneMinusBeta1Vec)
        );

        var gradSquared = (Vector<T>)Engine.Multiply(appliedGradients, appliedGradients);
        var vAtUpdateTime = (Vector<T>)Engine.Add(
            (Vector<T>)Engine.Multiply(_previousV, beta2Vec),
            (Vector<T>)Engine.Multiply(gradSquared, oneMinusBeta2Vec)
        );

        // Compute bias-corrected moments
        T biasCorrection1 = NumOps.FromDouble(1 - Math.Pow(_options.Beta1, _previousT + 1));
        T biasCorrection2 = NumOps.FromDouble(1 - Math.Pow(_options.Beta2, _previousT + 1));
        var biasCorrection1Vec = Vector<T>.CreateDefault(mAtUpdateTime.Length, biasCorrection1);
        var biasCorrection2Vec = Vector<T>.CreateDefault(vAtUpdateTime.Length, biasCorrection2);

        var mHat = (Vector<T>)Engine.Divide(mAtUpdateTime, biasCorrection1Vec);
        var vHat = (Vector<T>)Engine.Divide(vAtUpdateTime, biasCorrection2Vec);

        // Compute the update that was applied
        var vHatSqrt = (Vector<T>)Engine.Sqrt(vHat);
        var epsilonVec = Vector<T>.CreateDefault(vHatSqrt.Length, NumOps.FromDouble(_options.Epsilon));
        var denominator = (Vector<T>)Engine.Add(vHatSqrt, epsilonVec);
        var update = (Vector<T>)Engine.Divide(mHat, denominator);
        var currentLrVec = Vector<T>.CreateDefault(update.Length, CurrentLearningRate);
        var scaledUpdate = (Vector<T>)Engine.Multiply(update, currentLrVec);

        // Reverse: params_old = params_new + scaled_update
        return (Vector<T>)Engine.Add(updatedParameters, scaledUpdate);
    }

    /// <summary>
    /// Resets the optimizer's internal state.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is like resetting the optimizer's memory.
    /// It forgets all past adjustments and starts fresh, which can be useful when you want to reuse the optimizer for a new problem.
    /// </para>
    /// </remarks>
    public override void Reset()
    {
        base.Reset();
        _m = Vector<T>.Empty();
        _v = Vector<T>.Empty();
        _t = 0;
        // Also clear the AMSGrad per-coord v̂_max so reuse after Reset
        // doesn't carry a stale upper bound into the next training run.
        ResetHalfVectorState();
        ResetHalfTapeState();
        _vMaxVector = null;
        // Tape-step moment dictionaries + tape step counter: same
        // rationale — reusing the optimizer with WithParameters-cloned
        // models post-Reset would otherwise leak per-tensor moments
        // from the prior run keyed on stale tensor refs. PR #1350 review.
        _tapeM.Clear();
        _tapeV.Clear();
        _tapeVMax.Clear();
        _fp32StepCache.Clear();
        DisposeCachedGpuGradBuffers();
        _tapeStep = 0;
    }


    /// <summary>
    /// Gets the current optimizer options.
    /// </summary>
    /// <returns>The current AdamOptimizerOptions.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method lets you check what settings the optimizer is currently using.
    /// It's like asking your personal trainer about their current training plan for you.
    /// </para>
    /// </remarks>
    public override OptimizationAlgorithmOptions<T, TInput, TOutput> GetOptions()
    {
        return _options;
    }

    /// <summary>
    /// Generates a unique key for caching gradients.
    /// </summary>
    /// <param name="model">The symbolic model.</param>
    /// <param name="X">The input matrix.</param>
    /// <param name="y">The target vector.</param>
    /// <returns>A string key for gradient caching.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method creates a unique identifier for a specific optimization scenario.
    /// It's like creating a label for a particular training session, which helps in efficiently storing and retrieving calculated gradients.
    /// </para>
    /// </remarks>
    protected override string GenerateGradientCacheKey(IFullModel<T, TInput, TOutput> model, TInput X, TOutput y)
    {
        var baseKey = base.GenerateGradientCacheKey(model, X, y);
        return $"{baseKey}_Adam_{_options.InitialLearningRate}_{_options.MaxIterations}";
    }

    #region GPU Optimizer Support

    /// <summary>
    /// GPU buffer for first moment estimates (m).
    /// </summary>
    private IGpuBuffer? _gpuM;

    /// <summary>
    /// GPU buffer for second moment estimates (v).
    /// </summary>
    private IGpuBuffer? _gpuV;

    /// <summary>
    /// Gets whether this optimizer supports GPU-accelerated parameter updates.
    /// </summary>
    public override bool SupportsGpuUpdate => true;

    /// <summary>
    /// Initializes Adam optimizer state on the GPU.
    /// </summary>
    /// <param name="parameterCount">Number of parameters.</param>
    /// <param name="backend">GPU backend for memory allocation.</param>
    public override void InitializeGpuState(int parameterCount, IDirectGpuBackend backend)
    {
        if (_gpuStateInitialized && _gpuM != null && _gpuV != null)
            return;

        // Allocate GPU buffers for first and second moment estimates (initialized to zero)
        var zeros = new float[parameterCount];
        _gpuM = backend.AllocateBuffer(zeros);
        _gpuV = backend.AllocateBuffer(zeros);

        _t = 0;
        _gpuStateInitialized = true;
    }

    /// <summary>
    /// Updates parameters on the GPU using the Adam kernel.
    /// </summary>
    /// <param name="parameters">GPU buffer containing parameters to update (modified in-place).</param>
    /// <param name="gradients">GPU buffer containing gradients.</param>
    /// <param name="parameterCount">Number of parameters.</param>
    /// <param name="backend">The GPU backend to use for execution.</param>
    public override void UpdateParametersGpu(IGpuBuffer parameters, IGpuBuffer gradients, int parameterCount, IDirectGpuBackend backend)
    {
        if (!_gpuStateInitialized || _gpuM == null || _gpuV == null)
        {
            InitializeGpuState(parameterCount, backend);
        }

        _t++;

        // Call the Adam GPU kernel
        // Note: Adam (unlike AdamW) doesn't use weight decay, so pass 0.0f
        backend.AdamUpdate(
            parameters,
            gradients,
            (_gpuM ?? throw new InvalidOperationException("_gpuM is null where it is required.")),
            (_gpuV ?? throw new InvalidOperationException("_gpuV is null where it is required.")),
            (float)_options.InitialLearningRate,
            (float)_options.Beta1,
            (float)_options.Beta2,
            (float)_options.Epsilon,
            0.0f, // Adam doesn't use weight decay (use AdamW for that)
            _t,
            parameterCount
        );
    }

    /// <summary>
    /// Disposes GPU-allocated optimizer state.
    /// </summary>
    public override void DisposeGpuState()
    {
        _gpuM?.Dispose();
        _gpuM = null;
        _gpuV?.Dispose();
        _gpuV = null;
        _gpuStateInitialized = false;
        base.DisposeGpuState();
    }

    private readonly List<Tensor<float>> _deviceGradsScratch = new();

    /// <summary>
    /// Applies PyTorch-style global-norm gradient clipping across every
    /// gradient in the tape step's <see cref="TapeStepContext{T}.Gradients"/>
    /// dictionary. Computes the global L2 norm
    /// <c>sqrt(Σ_p ‖grad_p‖²)</c> across all parameter gradients; if that
    /// norm exceeds <paramref name="maxNorm"/>, every gradient is scaled
    /// by <c>maxNorm / (globalNorm + 1e-6)</c> (PyTorch clip_grad_norm_) in place so the post-clip global norm
    /// is exactly <paramref name="maxNorm"/>. Mirrors
    /// <c>torch.nn.utils.clip_grad_norm_(params, max_norm)</c>.
    /// </summary>
    /// <remarks>
    /// Without global-norm clipping, Adam's first-step bias correction
    /// (<c>biasC1 ≈ 0.1</c>, <c>biasC2 ≈ 0.001</c>) creates huge updates on
    /// randomly-initialised large models — Hawk's 135M-parameter LM diverges
    /// from loss 0.43 to 6.97 over 10 iterations on default LR=1e-3
    /// (issue #1275 acceptance criterion 3). With clipping at the canonical
    /// PyTorch transformer-training default <c>MaxGradientNorm=1.0</c>, the
    /// first-step update is bounded and training converges.
    /// </remarks>
    /// <summary>
    /// Returns true iff the anomaly guard's configured mode says to run
    /// the per-step gradient scan. Default <see cref="AdamAnomalyGuardMode.Auto"/>
    /// currently behaves identically to <c>Always</c>; reserved for a future
    /// numeric-type-aware heuristic.
    /// </summary>
    private bool ShouldRunAnomalyGuard()
    {
        return _options.AnomalyGuardMode switch
        {
            AdamAnomalyGuardMode.Never => false,
            AdamAnomalyGuardMode.Always => true,
            AdamAnomalyGuardMode.Auto => true,
            // Unknown values (corrupted config, future enum additions not
            // yet handled here) fail loudly instead of silently enabling
            // the guard. Detecting misconfiguration deterministically beats
            // running with the wrong policy and reporting wrong gradients
            // downstream.
            _ => throw new ArgumentOutOfRangeException(
                nameof(AdamOptimizerOptions<T, TInput, TOutput>.AnomalyGuardMode),
                _options.AnomalyGuardMode,
                $"Unknown AdamAnomalyGuardMode value: {_options.AnomalyGuardMode}. " +
                "Expected one of: Auto, Always, Never."),
        };
    }

    /// <summary>
    /// Scans every gradient tensor for NaN/Inf entries and returns true on
    /// the first sighting. PyTorch GradScaler-style anomaly guard for the
    /// Adam <c>m</c>/<c>v</c> moment accumulators: a single NaN gradient
    /// poisons them permanently, so callers must skip the entire step
    /// (parameters, moments, AND step index) on a positive return.
    /// </summary>
    private bool AnyGradientIsAnomalous(TapeStepContext<T> context)
    {
        bool devicePendingVerifiedFinite = false;
        if (typeof(T) == typeof(float)
            && AiDotNet.Tensors.Engines.AiDotNetEngine.Current is AiDotNet.Tensors.Engines.DirectGpuTensorEngine)
        {
            _deviceGradsScratch.Clear();
            try
            {
                foreach (var kvp in context.Gradients)
                {
                    if (kvp.Value is { Length: > 0, HasPendingGpuData: true } g)
                    {
                        _deviceGradsScratch.Add((Tensor<float>)(object)g);
                    }
                }

                if (_deviceGradsScratch.Count > 0)
                {
                    using var deviceSum = AiDotNet.Tensors.Engines.Gpu.GpuOptimizer.TryGradientSumOfSquares(_deviceGradsScratch);
                    if (deviceSum is not null)
                    {
                        if (!deviceSum.IsFinite) return true;
                        devicePendingVerifiedFinite = true;
                    }
                }
            }
            finally
            {
                _deviceGradsScratch.Clear();
            }
        }

        foreach (var kvp in context.Gradients)
        {
            var grad = kvp.Value;
            if (grad is null || grad.Length == 0) continue;
            if (grad.HasPendingGpuData && devicePendingVerifiedFinite) continue;
            if (HasNonFiniteElement(grad)) return true;
        }
        return false;
    }

    /// <summary>
    /// Flat-vector overload of <see cref="AnyGradientIsAnomalous(TapeStepContext{T})"/>
    /// for the Optimize / UpdateSolution path (#1380 part 2). Iterates the
    /// gradient Vector directly since UpdateSolution doesn't have a
    /// TapeStepContext to walk.
    /// </summary>
    private bool AnyGradientIsAnomalous(Vector<T> gradient)
    {
        return HasNonFiniteElement(gradient.AsTensor());
    }

    /// <summary>
    /// True when any element of <paramref name="tensor"/> is NaN or infinite: one engine isfinite mask and one
    /// min-reduction read back as a single scalar.
    /// </summary>
    private bool HasNonFiniteElement(Tensor<T> tensor)
    {
        if (tensor.Length == 0) return false;
        if (!tensor.HasPendingGpuData)
        {
            double sq = TrySumOfSquaresHostSimd(tensor, out double hostSq)
                ? hostSq
                : SumOfSquares(ContiguousSpan(tensor));
            if (IsFiniteDouble(sq)) return false;
            if (typeof(T) == typeof(float) || double.IsNaN(sq)) return true;
        }
        using var finiteMask = Engine.TensorIsFinite(tensor);
        return Engine.TensorMinValue(finiteMask) == AiDotNet.Tensors.Bit.False;
    }

    /// <summary>
    /// The squared L2 norm of every gradient together: computed directly in double on host when gradients are
    /// already host-current (zero PCIe traffic, zero GPU allocations), via <see cref="AiDotNet.Tensors.Engines.Gpu.GpuOptimizer.TryGradientSumOfSquares"/>
    /// when gradients are device-resident, or via engine reductions for generic numeric types.
    /// </summary>
    private double GlobalGradientSquaredNorm(TapeStepContext<T> context)
    {
        double hostSum = 0.0;
        bool hasUnresolvedGpuGrad = false;

        if (typeof(T) == typeof(float)
            && AiDotNet.Tensors.Engines.AiDotNetEngine.Current is AiDotNet.Tensors.Engines.DirectGpuTensorEngine)
        {
            _deviceGradsScratch.Clear();
            try
            {
                foreach (var kvp in context.Gradients)
                {
                    var grad = kvp.Value;
                    if (grad is null || grad.Length == 0) continue;
                    if (grad.HasPendingGpuData)
                    {
                        _deviceGradsScratch.Add((Tensor<float>)(object)grad);
                    }
                    else if (TrySumOfSquaresHostSimd(grad, out double sq))
                    {
                        hostSum += sq;
                    }
                    else
                    {
                        hostSum += SumOfSquares(ContiguousSpan(grad));
                    }
                }

                if (_deviceGradsScratch.Count == 0)
                {
                    return hostSum;
                }

                using var deviceNorm = AiDotNet.Tensors.Engines.Gpu.GpuOptimizer.TryGradientSumOfSquares(_deviceGradsScratch);
                if (deviceNorm is not null)
                {
                    if (!deviceNorm.IsFinite)
                    {
                        return deviceNorm.NanCount > 0 ? double.NaN : double.PositiveInfinity;
                    }
                    return hostSum + deviceNorm.TotalNormSquared;
                }
            }
            finally
            {
                _deviceGradsScratch.Clear();
            }
        }
        else
        {
            foreach (var kvp in context.Gradients)
            {
                var grad = kvp.Value;
                if (grad is null || grad.Length == 0) continue;
                if (grad.HasPendingGpuData)
                {
                    hasUnresolvedGpuGrad = true;
                    break;
                }
                if (TrySumOfSquaresHostSimd(grad, out double sq))
                {
                    hostSum += sq;
                }
                else
                {
                    hostSum += SumOfSquares(ContiguousSpan(grad));
                }
            }

            if (!hasUnresolvedGpuGrad)
            {
                return hostSum;
            }
        }

        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        // The norm's temporaries must not come from the training step's arena. Renting them there advanced the
        // arena's tensor ring, so a later rent in the same step reissued a wrapper a caller's tape still held,
        // reshaped: credit-rule training then failed with "Tensor shapes must match. Got [16, 6, 48] and
        // [96, 48]". Optimizer bookkeeping is not part of the step's graph, so it allocates outside the arena.
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        Tensor<T>? total = null;
        foreach (var kvp in context.Gradients)
        {
            var grad = kvp.Value;
            if (grad is null || grad.Length == 0) continue;
            var squares = Engine.Reshape(Engine.ReduceSum(Engine.TensorMultiply(grad, grad), null), new[] { 1 });
            total = total is null ? squares : Engine.TensorAdd(total, squares);
        }

        return total is null ? 0.0 : NumOps.ToDouble(total[0]);
    }

    /// <summary>
    /// The squared global norm summed in double on the host: the exact fallback for a T-precision sum
    /// that overflowed to infinity although every gradient is finite. Through the vectorized
    /// <see cref="SumOfSquares"/> (#2087), since this reads every gradient back to the host.
    /// </summary>
    private static double HostGlobalGradientSquaredNorm(TapeStepContext<T> context)
    {
        double sum = 0.0;
        foreach (var kvp in context.Gradients)
        {
            var grad = kvp.Value;
            if (grad is null || grad.Length == 0) continue;
            sum += SumOfSquares(ContiguousSpan(grad));
        }

        return sum;
    }

    private static Span<T> ContiguousSpan(Tensor<T> tensor)
        => (tensor.IsContiguous ? tensor : tensor.Contiguous()).Data.Span;

    private static bool IsFiniteDouble(double value) => !double.IsNaN(value) && !double.IsInfinity(value);

    /// <summary>
    /// PyTorch clip_grad_norm_: scales every gradient by maxNorm / (‖g‖ + 1e-6) when the global norm exceeds
    /// maxNorm, in place on the engine.
    /// </summary>
    private void ApplyGlobalNormGradientClipping(
        TapeStepContext<T> context,
        double maxNorm,
        double globalNormSq)
    {
        if (maxNorm <= 0.0) return;

        // A NaN norm means a NaN gradient: nothing meaningful to scale (the anomaly guard, when on, has
        // already skipped the step). +Infinity may be T-precision overflow of finite gradients, so the
        // norm is recomputed exactly in double before deciding.
        if (double.IsNaN(globalNormSq)) return;
        if (double.IsPositiveInfinity(globalNormSq)) globalNormSq = HostGlobalGradientSquaredNorm(context);
        double globalNorm = Math.Sqrt(globalNormSq);

        // maxNorm > 0 here, so a zero norm already returns through the first test.
        if (globalNorm <= maxNorm || !IsFiniteDouble(globalNorm))
            return;

        // Scale every gradient in place by PyTorch's clip_grad_norm_ coefficient,
        // max_norm / (total_norm + 1e-6), the same one the network clip and the fused plan apply.
        double scaleFactor = maxNorm / (globalNorm + 1e-6);
        T scale = NumOps.FromDouble(scaleFactor);
        AiDotNet.Tensors.Engines.DirectGpuTensorEngine? gpuEngine =
            typeof(T) == typeof(float)
                ? AiDotNet.Tensors.Engines.AiDotNetEngine.Current as AiDotNet.Tensors.Engines.DirectGpuTensorEngine
                : null;
        IDirectGpuBackend? gpuBackend = gpuEngine?.GetBackend();
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var multiScale = gpuEngine is not null && gpuBackend is not null
            ? Training.GpuMultiTensorAdamBridge.TryScaleGradientsMultiTensor
            : null;
        List<Tensor<float>>? pendingGpuGrads = null;
        List<Tensor<T>>? pendingGpuOrig = null;
        foreach (var kvp in context.Gradients)
        {
            var grad = kvp.Value;
            if (grad is null || grad.Length == 0) continue;
            if (!grad.HasPendingGpuData && AiDotNet.Tensors.Engines.Compilation.FusedOptimizer.TryScaleHost(grad, scaleFactor))
            {
                if (gpuEngine is not null && gpuBackend is not null)
                {
                    var gf = (Tensor<float>)(object)grad;
                    if (gf._gpuBuffer is { } syncedGpuBuf
                        && syncedGpuBuf.Handle != IntPtr.Zero
                        && (gf._gpuBackend is null || ReferenceEquals(gf._gpuBackend, gpuBackend))
                        && syncedGpuBuf.Size >= gf.Length
                        && gf._gpuBufferVersion == gf.GpuCacheVersion)
                    {
                        using var __gpuOp = gpuEngine.EnterGpuOp();
                        gpuBackend.Scale(syncedGpuBuf, syncedGpuBuf, (float)scaleFactor, gf.Length);
                        gf._gpuBufferVersion = gf.GpuCacheVersion;
                    }
                }
                continue;
            }
            if (multiScale is not null && grad.HasPendingGpuData)
            {
                (pendingGpuGrads ??= new List<Tensor<float>>(context.Gradients.Count)).Add((Tensor<float>)(object)grad);
                (pendingGpuOrig ??= new List<Tensor<T>>(context.Gradients.Count)).Add(grad);
                continue;
            }
            Engine.TensorMultiplyScalarInPlace(grad, scale);
        }
        if (pendingGpuGrads is { Count: > 0 } && pendingGpuOrig is not null && multiScale is not null)
        {
            if (!multiScale(pendingGpuGrads, (float)scaleFactor))
            {
                for (int i = 0; i < pendingGpuOrig.Count; i++)
                    Engine.TensorMultiplyScalarInPlace(pendingGpuOrig[i], scale);
            }
        }
    }

    // Both passes went through numOps.ToDouble/FromDouble per element: on a 477.6M-parameter
    // U-Net that was 1.75 s of a 14 s training step, five times the Adam update itself (#2087).
    // Float and double now take a vectorized path. The scaling is bit-identical to the scalar
    // definition, (T)((double)x * scale). The sum of squares is still accumulated in double but
    // per vector lane, so its rounding differs slightly from a sequential sum; it is single-threaded
    // in a fixed lane order, so it is deterministic and independent of thread count, and the clip
    // threshold is not sensitive to that last-bit difference. Other element types keep the generic
    // loop.
    internal static double SumOfSquares(Span<T> span)
    {
#if NET7_0_OR_GREATER
        if (typeof(T) == typeof(float))
            return SumOfSquaresFloat(System.Runtime.InteropServices.MemoryMarshal.CreateReadOnlySpan(
                ref System.Runtime.CompilerServices.Unsafe.As<T, float>(
                    ref System.Runtime.InteropServices.MemoryMarshal.GetReference(span)), span.Length));
        if (typeof(T) == typeof(double))
            return SumOfSquaresDouble(System.Runtime.InteropServices.MemoryMarshal.CreateReadOnlySpan(
                ref System.Runtime.CompilerServices.Unsafe.As<T, double>(
                    ref System.Runtime.InteropServices.MemoryMarshal.GetReference(span)), span.Length));
#endif
        var numOps = MathHelper.GetNumericOperations<T>();
        double total = 0.0;
        for (int i = 0; i < span.Length; i++)
        {
            double v = numOps.ToDouble(span[i]);
            total += v * v;
        }

        return total;
    }

    internal static void ScaleInPlace(Span<T> span, double scale)
    {
#if NET7_0_OR_GREATER
        if (typeof(T) == typeof(float))
        {
            ScaleFloat(System.Runtime.InteropServices.MemoryMarshal.CreateSpan(
                ref System.Runtime.CompilerServices.Unsafe.As<T, float>(
                    ref System.Runtime.InteropServices.MemoryMarshal.GetReference(span)), span.Length), scale);
            return;
        }

        if (typeof(T) == typeof(double))
        {
            ScaleDouble(System.Runtime.InteropServices.MemoryMarshal.CreateSpan(
                ref System.Runtime.CompilerServices.Unsafe.As<T, double>(
                    ref System.Runtime.InteropServices.MemoryMarshal.GetReference(span)), span.Length), scale);
            return;
        }
#endif
        var numOps = MathHelper.GetNumericOperations<T>();
        for (int i = 0; i < span.Length; i++)
            span[i] = numOps.FromDouble(numOps.ToDouble(span[i]) * scale);
    }

#if NET7_0_OR_GREATER
    private static double SumOfSquaresFloat(ReadOnlySpan<float> values)
    {
        int i = 0;
        double total = 0.0;
        int width = System.Numerics.Vector<float>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && values.Length >= width)
        {
            var acc = System.Numerics.Vector<double>.Zero;
            for (; i <= values.Length - width; i += width)
            {
                System.Numerics.Vector.Widen(new System.Numerics.Vector<float>(values.Slice(i, width)),
                    out System.Numerics.Vector<double> lo, out System.Numerics.Vector<double> hi);
                acc += lo * lo + hi * hi;
            }

            total = System.Numerics.Vector.Sum(acc);
        }

        for (; i < values.Length; i++)
        {
            double v = values[i];
            total += v * v;
        }

        return total;
    }

    private static double SumOfSquaresDouble(ReadOnlySpan<double> values)
    {
        int i = 0;
        double total = 0.0;
        int width = System.Numerics.Vector<double>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && values.Length >= width)
        {
            var acc = System.Numerics.Vector<double>.Zero;
            for (; i <= values.Length - width; i += width)
            {
                var v = new System.Numerics.Vector<double>(values.Slice(i, width));
                acc += v * v;
            }

            total = System.Numerics.Vector.Sum(acc);
        }

        for (; i < values.Length; i++) total += values[i] * values[i];
        return total;
    }

    private static void ScaleFloat(Span<float> values, double scale)
    {
        int i = 0;
        int width = System.Numerics.Vector<float>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && values.Length >= width)
        {
            var factor = new System.Numerics.Vector<double>(scale);
            for (; i <= values.Length - width; i += width)
            {
                var slice = values.Slice(i, width);
                System.Numerics.Vector.Widen(new System.Numerics.Vector<float>(slice),
                    out System.Numerics.Vector<double> lo, out System.Numerics.Vector<double> hi);
                System.Numerics.Vector.Narrow(lo * factor, hi * factor).CopyTo(slice);
            }
        }

        for (; i < values.Length; i++) values[i] = (float)(values[i] * scale);
    }

    private static void ScaleDouble(Span<double> values, double scale)
    {
        int i = 0;
        int width = System.Numerics.Vector<double>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && values.Length >= width)
        {
            var factor = new System.Numerics.Vector<double>(scale);
            for (; i <= values.Length - width; i += width)
            {
                var slice = values.Slice(i, width);
                (new System.Numerics.Vector<double>(slice) * factor).CopyTo(slice);
            }
        }

        for (; i < values.Length; i++) values[i] *= scale;
    }
#endif

    #endregion
}
