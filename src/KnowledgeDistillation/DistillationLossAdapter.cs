using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Interfaces;
using AiDotNet.KnowledgeDistillation.Strategies;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.KnowledgeDistillation;

/// <summary>
/// Presents an <see cref="IDistillationStrategy{T}"/> as a tape- and compiled-plan-capable <see cref="LossFunctionBase{T}"/>
/// so reverse-mode autodiff, <c>CompiledTapeTrainingStep</c> (<c>GraphMode</c>), and non-backprop <see cref="ICreditRule{T}"/>
/// trainers can optimize student models directly on device without host matrix conversions or one-hot expansions.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public sealed class DistillationLossAdapter<T> : LossFunctionBase<T>
{
    private enum PreparedLabelLayout
    {
        None = 0,
        Dense2D = 1,
        ClassIndices = 2,
    }

    private sealed class PersistentStepSlot
    {
        public int Rows { get; set; }
        public int Cols { get; set; }
        public int SparseK { get; set; }
        public PreparedLabelLayout LabelLayout { get; set; }
        public Tensor<T>? TrueLabels2D { get; set; }
        public Tensor<T>? TrueLabelIndicesAsT { get; set; }
        public Tensor<int>? TrueLabelIndicesInt { get; set; }
        public Tensor<int>? SparseTopIndices2D { get; set; }
        public Tensor<int>? SparseFlatIndices1D { get; set; }
        public Tensor<int>? RowOffsets2D { get; set; }
        public object? LastLabelStorageIdentity { get; set; }
        public int LastLabelStorageOffset { get; set; } = -1;
        public bool LastLabelIsIntSource { get; set; }
        public int LastLabelVersion { get; set; } = -1;
        public int LastLabelGpuVersion { get; set; } = -1;
    }

    private const int MaxCachedShapeSlots = 8;
    private readonly IDistillationStrategy<T> _strategy;
    private readonly List<PersistentStepSlot> _slots = new();
    private PersistentStepSlot? _activeSlot;
    private int _preparedStepScopeDepth;
    private PreparedLabelLayout? _committedLabelLayout;
    private bool? _committedPreExtractedSparse;
    private int? _committedSparseK;
    private Tensor<int>? _preExtractedTopIndices;
    private int _preExtractedOutputClasses;

    /// <summary>Creates an adapter over a distillation strategy.</summary>
    /// <param name="strategy">The strategy that computes the distillation loss and its gradient.</param>
    public DistillationLossAdapter(IDistillationStrategy<T> strategy)
        => _strategy = strategy ?? throw new ArgumentNullException(nameof(strategy));

    /// <summary>
    /// Gets the underlying distillation strategy wrapped by this adapter.
    /// </summary>
    public IDistillationStrategy<T> Strategy => _strategy;

    /// <summary>
    /// Gets a value indicating whether the wrapped strategy evaluates distillation loss directly over <see cref="Tensor{T}"/> batches.
    /// </summary>
    public bool SupportsTensorExecution => _strategy is ITensorDistillationStrategy<T> { SupportsTensorExecution: true };

    /// <summary>
    /// Gets a value indicating whether this adapter can be traced and replayed inside a compiled training plan.
    /// </summary>
    public bool SupportsCompiledTrainingPlan =>
        AuxiliaryObjective is null && _strategy is ITensorDistillationStrategy<T> { SupportsCompiledTrainingPlan: true };

    /// <summary>
    /// The auxiliary objective (multi-token prediction, feature distillation, or both) added to every training-step loss
    /// (<see cref="ComputeTapeLoss"/>), or null. It reads the student's intermediate states from the step's forward, so a
    /// step that carries it runs on the eager tape. Its <see cref="IDistillationAuxiliaryObjective{T}.MainLossWeight"/>
    /// weights the strategy's own loss.
    /// </summary>
    internal IDistillationAuxiliaryObjective<T>? AuxiliaryObjective { get; set; }

    /// <inheritdoc />
    internal override bool ReadsTargetOnHost => !SupportsCompiledTrainingPlan;

    /// <summary>
    /// The true label vector for a single sample, or null when labels are unavailable or supplied via <see cref="CurrentTrueLabelBatch"/>
    /// or <see cref="CurrentTrueLabelIndices"/>.
    /// </summary>
    public Vector<T>? CurrentTrueLabel { get; set; }

    /// <summary>
    /// The true label tensor for the current mini-batch (either <c>[batchSize, numClasses]</c> probabilities/one-hot,
    /// <c>[batchSize, seqLen, numClasses]</c>, or integer class indices of length <c>rows</c>), or null when distilling from teacher logits alone.
    /// </summary>
    public Tensor<T>? CurrentTrueLabelBatch { get; set; }

    /// <summary>
    /// Optional integer class/token indices tensor of length <c>rows</c> (for example <c>[batchSize]</c> or <c>[batchSize, seqLen]</c>)
    /// for hard-label cross-entropy supervision without one-hot expansion.
    /// </summary>
    public Tensor<int>? CurrentTrueLabelIndices { get; set; }

    /// <summary>
    /// The label-smoothing factor <c>e</c>: every true label <c>y</c> over <c>K</c> classes is read as
    /// <c>(1 - e) y + e / K</c> (Szegedy et al. 2016; PyTorch's <c>CrossEntropyLoss(label_smoothing)</c>). The teacher's
    /// targets are never smoothed. 0 leaves the labels, and class indices, as they are.
    /// </summary>
    internal double LabelSmoothing { get; set; }

    // The labels as smoothed [rows, cols] distributions. One class has nothing to spread the mass over.
    private bool TrySmoothLabels(Tensor<T>? labels, Tensor<int>? indices, int rows, int cols, out Tensor<T>? smoothed)
    {
        smoothed = null;
        if (LabelSmoothing <= 0.0 || cols < 2)
            return false;

        using var noGrad = new NoGradScope<T>();
        Tensor<T> distributions;
        if (indices is not null)
            distributions = Engine.TensorOneHot<T>(indices, cols);
        else if (labels is null)
            return false;
        else if (labels.Length == rows * cols)
            distributions = Engine.Reshape(labels, new[] { rows, cols });
        else
            distributions = Engine.TensorOneHot<T>(Engine.Reshape(labels, new[] { rows }).Cast<int>(), cols);

        smoothed = Engine.TensorAddScalar(
            Engine.TensorMultiplyScalar(distributions, NumOps.FromDouble(1.0 - LabelSmoothing)),
            NumOps.FromDouble(LabelSmoothing / cols));
        return true;
    }

    internal void SetPreExtractedSparseTeacherTargets(Tensor<int> topIndices, int outputClasses)
    {
        if (topIndices is null) throw new ArgumentNullException(nameof(topIndices));
        if (outputClasses <= 0)
            throw new ArgumentOutOfRangeException(nameof(outputClasses), outputClasses, "Output class count must be positive.");
        _preExtractedTopIndices = topIndices;
        _preExtractedOutputClasses = outputClasses;
    }

    /// <summary>The pre-extracted top-K class ids the next loss call scores against, or null.</summary>
    internal Tensor<int>? PreExtractedTopIndices => _preExtractedTopIndices;

    /// <summary>The class count <see cref="PreExtractedTopIndices"/> indexes (0 when none are set).</summary>
    internal int PreExtractedOutputClasses => _preExtractedOutputClasses;

    /// <summary>Whether the teacher output this adapter is handed is pre-extracted sparse top-K probabilities.</summary>
    internal bool HasPreExtractedSparseTeacherTargets => _preExtractedTopIndices is not null;

    internal void ClearPreExtractedSparseTeacherTargets()
    {
        _preExtractedTopIndices = null;
        _preExtractedOutputClasses = 0;
    }

    internal void EnterPreparedStepScope() => _preparedStepScopeDepth++;

    internal void ExitPreparedStepScope()
    {
        if (_preparedStepScopeDepth > 0)
        {
            _preparedStepScopeDepth--;
        }
    }

    internal void ResetCompiledState()
    {
        _activeSlot = null;
        _preparedStepScopeDepth = 0;
        _committedLabelLayout = null;
        _committedPreExtractedSparse = null;
        _committedSparseK = null;
        _slots.Clear();
    }

    /// <summary>
    /// Updates persistent device/host leaf buffers in-place for the upcoming training step so a compiled training plan
    /// (<c>CompiledTapeTrainingStep</c>) reads fresh <see cref="CurrentTrueLabelBatch"/>, <see cref="CurrentTrueLabelIndices"/>,
    /// and sparse Top-K indices on every replay. Returns <c>true</c> if the structural auxiliary layout changed and any
    /// prior compiled plan must be re-traced.
    /// </summary>
    internal bool PreparePersistentStepInputs(Tensor<T> teacherOutput)
    {
        if (!SupportsCompiledTrainingPlan)
        {
            _activeSlot = null;
            return false;
        }

        bool isPreExtractedSparse = _preExtractedTopIndices is not null
            && _strategy is SparseTopKTailBucketDistillationStrategy<T> { SupportsTensorExecution: true };

        int cols;
        int sparseK;
        int rows;
        if (isPreExtractedSparse)
        {
            cols = _preExtractedOutputClasses;
            sparseK = teacherOutput.Rank <= 1
                ? Math.Max(1, teacherOutput.Length)
                : Math.Max(1, teacherOutput.Shape[teacherOutput.Rank - 1]);
            rows = Math.Max(1, teacherOutput.Length / sparseK);
        }
        else
        {
            cols = teacherOutput.Rank <= 1
                ? Math.Max(1, teacherOutput.Length)
                : Math.Max(1, teacherOutput.Shape[teacherOutput.Rank - 1]);
            sparseK = 0;
            rows = Math.Max(1, teacherOutput.Length / cols);
        }

        using var noGrad = new NoGradScope<T>();
        var engine = Engine;

        PreparedLabelLayout layout = ResolveCurrentLabelLayout(
            rows,
            cols,
            out Tensor<T>? resolvedDense2D,
            out Tensor<T>? resolvedIndicesAsT,
            out Tensor<int>? resolvedIndicesInt);

        // A different label layout, sparse mode or Top-K count gives the plan different auxiliary leaves (the Top-K count
        // sizes the sparse index buffers), so each is a structural change the caller must re-trace for.
        bool layoutChanged = (_committedLabelLayout.HasValue && _committedLabelLayout.Value != layout)
            || (_committedPreExtractedSparse.HasValue && _committedPreExtractedSparse.Value != isPreExtractedSparse)
            || (_committedSparseK.HasValue && _committedSparseK.Value != sparseK);
        if (layoutChanged)
        {
            _slots.Clear();
        }

        var slot = GetOrCreateSlot(rows, cols, sparseK, layout);

        if (layout == PreparedLabelLayout.Dense2D && resolvedDense2D is not null)
        {
            slot.TrueLabels2D ??= AllocateMatchingDeviceResidency<T>(new[] { rows, cols }, resolvedDense2D);
            CopyTensorData(engine, resolvedDense2D, slot.TrueLabels2D);
        }
        else if (layout == PreparedLabelLayout.ClassIndices)
        {
            object? labelStorageId = resolvedIndicesInt is not null
                ? (resolvedIndicesInt.StorageIdentity ?? resolvedIndicesInt)
                : (resolvedIndicesAsT is not null ? (resolvedIndicesAsT.StorageIdentity ?? resolvedIndicesAsT) : null);
            int labelOffset = resolvedIndicesInt?._storageOffset ?? resolvedIndicesAsT?._storageOffset ?? -1;
            bool isIntSource = resolvedIndicesInt is not null;
            bool sourceOnGpu = (resolvedIndicesInt is not null && (resolvedIndicesInt.IsGpuResident || resolvedIndicesInt.HasPendingGpuData))
                || (resolvedIndicesAsT is not null && (resolvedIndicesAsT.IsGpuResident || resolvedIndicesAsT.HasPendingGpuData));
            int labelVer = resolvedIndicesInt?.Version ?? resolvedIndicesAsT?.Version ?? -1;
            int labelGpuVer = resolvedIndicesInt?.GpuCacheVersion ?? resolvedIndicesAsT?.GpuCacheVersion ?? -1;

            if (DistillationTensorEngineBridge<T>.HasEngineKlCrossEntropy
                || (isPreExtractedSparse && DistillationTensorEngineBridge<T>.HasEngineSparseTopKTail))
            {
                bool unchanged = slot.TrueLabelIndicesInt is not null
                    && sourceOnGpu
                    && engine is DirectGpuTensorEngine
                    && labelStorageId is not null
                    && ReferenceEquals(slot.LastLabelStorageIdentity, labelStorageId)
                    && slot.LastLabelStorageOffset == labelOffset
                    && slot.LastLabelIsIntSource == isIntSource
                    && slot.LastLabelVersion == labelVer
                    && slot.LastLabelGpuVersion == labelGpuVer;

                if (!unchanged)
                {
                    if (resolvedIndicesInt is not null)
                    {
                        slot.TrueLabelIndicesInt ??= AllocateMatchingIntResidency(new[] { rows }, resolvedIndicesInt);
                        CopyIntTensorData(engine, resolvedIndicesInt, slot.TrueLabelIndicesInt);
                    }
                    else if (resolvedIndicesAsT is not null)
                    {
                        var contigAsT = resolvedIndicesAsT.IsContiguous ? resolvedIndicesAsT : resolvedIndicesAsT.Contiguous();
                        slot.TrueLabelIndicesInt ??= AllocateMatchingIntResidencyFromGeneric(new[] { rows }, contigAsT);
                        if (!DistillationTensorEngineBridge<T>.TryCopyFloatIndicesToInt32OnDevice(engine, contigAsT, slot.TrueLabelIndicesInt))
                        {
                            CopyIntTensorData(engine, contigAsT.Cast<int>(), slot.TrueLabelIndicesInt);
                        }
                    }
                    else
                    {
                        slot.TrueLabelIndicesInt ??= new Tensor<int>(new[] { rows });
                    }

                    slot.LastLabelStorageIdentity = labelStorageId;
                    slot.LastLabelStorageOffset = labelOffset;
                    slot.LastLabelIsIntSource = isIntSource;
                    slot.LastLabelVersion = labelVer;
                    slot.LastLabelGpuVersion = labelGpuVer;
                }
            }
            else
            {
                var srcT = resolvedIndicesAsT
                    ?? (resolvedIndicesInt is not null ? resolvedIndicesInt.Cast<T>() : new Tensor<T>(new[] { rows }));
                slot.TrueLabelIndicesAsT ??= AllocateMatchingDeviceResidency<T>(new[] { rows }, srcT);
                CopyTensorData(engine, srcT, slot.TrueLabelIndicesAsT);
            }
        }

        if (isPreExtractedSparse && _preExtractedTopIndices is not null)
        {
            var srcTopIdx = (_preExtractedTopIndices.Rank == 2
                    && _preExtractedTopIndices.Shape[0] == rows
                    && _preExtractedTopIndices.Shape[1] == sparseK)
                || _preExtractedTopIndices.IsContiguous
                ? _preExtractedTopIndices
                : _preExtractedTopIndices.Reshape(new[] { rows, sparseK });

            slot.SparseTopIndices2D ??= AllocateMatchingIntResidency(new[] { rows, sparseK }, srcTopIdx);
            CopyIntTensorData(engine, srcTopIdx, slot.SparseTopIndices2D);

            if (!DistillationTensorEngineBridge<T>.HasEngineSparseTopKTail)
            {
                if (slot.RowOffsets2D is null)
                {
                    var offsets = engine.TensorBroadcastTo(
                        engine.Reshape(engine.TensorArange<int>(0, rows * cols, cols), new[] { rows, 1 }),
                        new[] { rows, sparseK });
                    slot.RowOffsets2D = offsets.IsContiguous ? offsets : offsets.Contiguous();
                    if ((srcTopIdx.IsGpuResident || srcTopIdx.HasPendingGpuData)
                        && engine is DirectGpuTensorEngine)
                    {
                        slot.RowOffsets2D.Gpu();
                    }
                }

                var flatComputed = engine.Reshape(
                    engine.TensorAdd(slot.RowOffsets2D, slot.SparseTopIndices2D),
                    new[] { rows * sparseK });
                slot.SparseFlatIndices1D ??= AllocateMatchingIntResidency(new[] { rows * sparseK }, flatComputed);
                CopyIntTensorData(engine, flatComputed, slot.SparseFlatIndices1D);
            }
        }

        // Committed only once the copies succeeded: a failed preparation leaves the previous layout committed, so the
        // retry still reports the change and the caller resets its fused session.
        _committedLabelLayout = layout;
        _committedPreExtractedSparse = isPreExtractedSparse;
        _committedSparseK = sparseK;
        _activeSlot = slot;
        return layoutChanged;
    }

    /// <inheritdoc />
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        int predCols = Math.Max(1, predicted.Length);
        if (_preExtractedTopIndices is not null && _preExtractedOutputClasses != predCols)
        {
            throw new ArgumentException("Pre-extracted teacher targets must match the student class count.", nameof(predicted));
        }

        using var _ = new NoGradScope<T>();
        if (_strategy is ITensorDistillationStrategy<T> { SupportsTensorExecution: true } tensorStrategy)
        {
            var predRow = Engine.Reshape(Tensor<T>.FromVector(predicted), [1, predCols]);
            var actualRow = Engine.Reshape(Tensor<T>.FromVector(actual), [1, Math.Max(1, actual.Length)]);
            ResolveDirectLabelsForTensor(1, predRow.Shape[1], out var trueLabels, out var trueIndices);
            var lossTensor = tensorStrategy.ComputeLossTensor(predRow, actualRow, trueLabels, trueIndices);
            return lossTensor.Length > 0 ? lossTensor.GetFlat(0) : NumOps.Zero;
        }

        var predMat = ToSingleRow(predicted);
        var actualMat = ToSingleRow(actual);
        return _strategy.ComputeLoss(predMat, actualMat, ResolveLabelsMatrix(rows: 1, numClasses: predMat.Columns));
    }

    /// <summary>
    /// Computes the true distillation loss over a mini-batch tensor without reshaping multiple rows into one class axis.
    /// </summary>
    public T CalculateBatchLoss(Tensor<T> predicted, Tensor<T> teacherOutput)
    {
        if (predicted is null) throw new ArgumentNullException(nameof(predicted));
        if (teacherOutput is null) throw new ArgumentNullException(nameof(teacherOutput));

        int cols = predicted.Rank <= 1 ? Math.Max(1, predicted.Length) : Math.Max(1, predicted.Shape[predicted.Rank - 1]);
        int rows = Math.Max(1, predicted.Length / cols);
        if (_preExtractedTopIndices is not null && _preExtractedOutputClasses != cols)
        {
            throw new ArgumentException("Pre-extracted teacher targets must match the student class count.", nameof(predicted));
        }

        using var _ = new NoGradScope<T>();
        if (_strategy is ITensorDistillationStrategy<T> { SupportsTensorExecution: true } tensorStrategy)
        {
            if (_preExtractedTopIndices is not null
                && _strategy is SparseTopKTailBucketDistillationStrategy<T> { SupportsTensorExecution: true } sparseStrategy)
            {
                ResolveDirectLabelsForTensor(rows, cols, out var sparseLabels, out var sparseIndices);
                var sparseLoss = sparseStrategy.ComputeLossFromSparseTargetsTensorCore(
                    predicted,
                    teacherOutput,
                    _preExtractedTopIndices,
                    sparseLabels,
                    sparseIndices,
                    precomputedFlatTopIndices: null,
                    validateContents: sparseStrategy.ValidateSparseTargetsEachStep);
                return sparseLoss.Length > 0 ? sparseLoss.GetFlat(0) : NumOps.Zero;
            }

            ResolveDirectLabelsForTensor(rows, cols, out var trueLabels, out var trueIndices);
            var lossTensor = tensorStrategy.ComputeLossTensor(predicted, teacherOutput, trueLabels, trueIndices);
            return lossTensor.Length > 0 ? lossTensor.GetFlat(0) : NumOps.Zero;
        }

        var predMat = ToBatchMatrix(predicted);
        var teacherMat = ToBatchMatrix(teacherOutput);
        return _strategy.ComputeLoss(predMat, teacherMat, ResolveLabelsMatrix(predMat.Rows, predMat.Columns));
    }

    /// <summary>
    /// When set, each training step's loss adds its components (soft KL, hard CE, teacher entropy, top-1 agreement and
    /// row counts, indexed by <see cref="DistillationComponentSlots"/>) into this rank-1 tensor. Only the training-step
    /// loss (<see cref="ComputeTapeLoss"/>) accumulates; <see cref="CalculateBatchLoss"/> evaluations do not.
    /// </summary>
    internal Tensor<T>? ComponentAccumulator { get; set; }

    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        var loss = ComputeDistillationTapeLoss(predicted, target);
        if (AuxiliaryObjective is not { } objective)
            return loss;

        double mainWeight = objective.MainLossWeight;
        if (mainWeight != 1.0)
            loss = Engine.TensorMultiplyScalar(loss, NumOps.FromDouble(mainWeight));
        if (objective.ComputeTapeLoss(predicted) is not { } auxiliary)
            return loss;

        return Engine.TensorAdd(loss, Engine.Reshape(auxiliary, loss.Shape.ToArray()));
    }

    private Tensor<T> ComputeDistillationTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        if (ComponentAccumulator is null
            || Training.CompiledStepRandom<T>.IsHoldingRunningStats
            || _strategy is not DistillationStrategyBase<T> reporting)
            return ComputeTapeLossCore(predicted, target);

        reporting.ComponentAccumulator = ComponentAccumulator;
        try
        {
            return ComputeTapeLossCore(predicted, target);
        }
        finally
        {
            reporting.ComponentAccumulator = null;
        }
    }

    private Tensor<T> ComputeTapeLossCore(Tensor<T> predicted, Tensor<T> target)
    {
        if (predicted is null) throw new ArgumentNullException(nameof(predicted));
        if (target is null) throw new ArgumentNullException(nameof(target));

        int cols = predicted.Rank <= 1
            ? Math.Max(1, predicted.Length)
            : Math.Max(1, predicted.Shape[predicted.Rank - 1]);
        int rows = Math.Max(1, predicted.Length / cols);
        if (_preExtractedTopIndices is not null && _preExtractedOutputClasses != cols)
        {
            throw new ArgumentException("Pre-extracted teacher targets must match the student class count.", nameof(predicted));
        }

        if (_strategy is ITensorDistillationStrategy<T> { SupportsTensorExecution: true } tensorStrategy)
        {
            if (_preparedStepScopeDepth > 0 && _activeSlot is { } slot && slot.Rows == rows && slot.Cols == cols)
            {
                Tensor<T>? slotLabels = slot.LabelLayout switch
                {
                    PreparedLabelLayout.Dense2D => slot.TrueLabels2D,
                    PreparedLabelLayout.ClassIndices => slot.TrueLabelIndicesAsT,
                    _ => null,
                };
                Tensor<int>? slotIndices = slot.LabelLayout == PreparedLabelLayout.ClassIndices
                    ? slot.TrueLabelIndicesInt
                    : null;

                if (slot.SparseK > 0
                    && slot.SparseTopIndices2D is not null
                    && _strategy is SparseTopKTailBucketDistillationStrategy<T> { SupportsTensorExecution: true } sparsePrepared)
                {
                    return sparsePrepared.ComputeLossFromSparseTargetsTensorCore(
                        predicted,
                        topProbabilities: target,
                        topIndices: slot.SparseTopIndices2D,
                        trueLabelsBatch: slotLabels,
                        trueLabelIndices: slotIndices,
                        precomputedFlatTopIndices: slot.SparseFlatIndices1D,
                        validateContents: false);
                }

                return tensorStrategy.ComputeLossTensor(predicted, target, slotLabels, slotIndices);
            }

            if (_preExtractedTopIndices is not null
                && _strategy is SparseTopKTailBucketDistillationStrategy<T> { SupportsTensorExecution: true } sparseDirect)
            {
                ResolveDirectLabelsForTensor(rows, cols, out var sparseLabels, out var sparseIndices);
                return sparseDirect.ComputeLossFromSparseTargetsTensorCore(
                    predicted,
                    topProbabilities: target,
                    topIndices: _preExtractedTopIndices,
                    trueLabelsBatch: sparseLabels,
                    trueLabelIndices: sparseIndices,
                    precomputedFlatTopIndices: null,
                    validateContents: sparseDirect.ValidateSparseTargetsEachStep);
            }

            ResolveDirectLabelsForTensor(rows, cols, out var directLabels, out var directIndices);
            return tensorStrategy.ComputeLossTensor(predicted, target, directLabels, directIndices);
        }

        Matrix<T> g;
        T scalarLoss;
        using (new NoGradScope<T>())
        {
            var predMat = ToBatchMatrix(predicted);
            var teacherMat = ToBatchMatrix(target);
            var labelsMat = ResolveLabelsMatrix(predMat.Rows, predMat.Columns);
            scalarLoss = _strategy.ComputeLoss(predMat, teacherMat, labelsMat);
            g = _strategy.ComputeGradient(predMat, teacherMat, labelsMat);
        }

        var gConst = Engine.Reshape(Tensor<T>.FromMatrix(g), predicted.Shape.ToArray());
        var product = Engine.TensorMultiply(gConst, predicted);
        var allAxes = Enumerable.Range(0, product.Shape.Length).ToArray();
        var surrogate = Engine.ReduceSum(product, allAxes, keepDims: false);
        Tensor<T> detachedNegSurrogate;
        using (new NoGradScope<T>())
        {
            detachedNegSurrogate = Engine.TensorNegate(surrogate);
        }

        // Cancel the surrogate first, then add the loss, so a large surrogate cannot round the loss away.
        return Engine.TensorAddScalar(Engine.TensorAdd(surrogate, detachedNegSurrogate), scalarLoss);
    }

    private PersistentStepSlot GetOrCreateSlot(int rows, int cols, int sparseK, PreparedLabelLayout layout)
    {
        for (int i = 0; i < _slots.Count; i++)
        {
            var existing = _slots[i];
            if (existing.Rows == rows
                && existing.Cols == cols
                && existing.SparseK == sparseK
                && existing.LabelLayout == layout)
            {
                return existing;
            }
        }

        if (_slots.Count >= MaxCachedShapeSlots)
        {
            _slots.RemoveAt(0);
        }

        var created = new PersistentStepSlot
        {
            Rows = rows,
            Cols = cols,
            SparseK = sparseK,
            LabelLayout = layout,
        };
        _slots.Add(created);
        return created;
    }

    // A leaf strategy with no hard-label weight never reads labels. A hybrid's own Alpha says nothing about its children,
    // each of which decides for itself, so a hybrid always receives the supplied labels.
    private bool StrategyMayUseLabels => _strategy.Alpha > 0.0 || _strategy is HybridDistillationStrategy<T>;

    private PreparedLabelLayout ResolveCurrentLabelLayout(
        int rows,
        int cols,
        out Tensor<T>? dense2D,
        out Tensor<T>? indicesAsT,
        out Tensor<int>? indicesInt)
    {
        var layout = ResolveRawLabelLayout(rows, cols, out dense2D, out indicesAsT, out indicesInt);
        if (!TrySmoothLabels(dense2D ?? indicesAsT, indicesInt, rows, cols, out var smoothed))
            return layout;

        dense2D = smoothed;
        indicesAsT = null;
        indicesInt = null;
        return PreparedLabelLayout.Dense2D;
    }

    private PreparedLabelLayout ResolveRawLabelLayout(
        int rows,
        int cols,
        out Tensor<T>? dense2D,
        out Tensor<T>? indicesAsT,
        out Tensor<int>? indicesInt)
    {
        dense2D = null;
        indicesAsT = null;
        indicesInt = null;

        if (!StrategyMayUseLabels)
        {
            return PreparedLabelLayout.None;
        }

        if (CurrentTrueLabelIndices is { Length: > 0 } batchInt && batchInt.Length == rows)
        {
            indicesInt = batchInt.Rank == 1 ? batchInt : batchInt.Reshape(new[] { rows });
            return PreparedLabelLayout.ClassIndices;
        }

        if (CurrentTrueLabelBatch is { Length: > 0 } batchLabels)
        {
            if (batchLabels.Length == rows * cols)
            {
                dense2D = batchLabels.Rank == 2 && batchLabels.Shape[0] == rows && batchLabels.Shape[1] == cols
                    ? batchLabels
                    : Engine.Reshape(batchLabels, new[] { rows, cols });
                return PreparedLabelLayout.Dense2D;
            }

            if (cols > 1 && batchLabels.Length == rows)
            {
                indicesAsT = batchLabels.Rank == 1 || batchLabels.IsContiguous
                    ? batchLabels
                    : Engine.Reshape(batchLabels, new[] { rows });
                return PreparedLabelLayout.ClassIndices;
            }
        }

        if (CurrentTrueLabel is { Length: > 0 } singleLabel)
        {
            var labelTensor = Tensor<T>.FromVector(singleLabel);
            if (singleLabel.Length == rows * cols)
            {
                dense2D = Engine.Reshape(labelTensor, new[] { rows, cols });
                return PreparedLabelLayout.Dense2D;
            }

            if (cols > 1 && singleLabel.Length == rows)
            {
                indicesAsT = Engine.Reshape(labelTensor, new[] { rows });
                return PreparedLabelLayout.ClassIndices;
            }
        }

        return PreparedLabelLayout.None;
    }

    private void ResolveDirectLabelsForTensor(
        int rows,
        int cols,
        out Tensor<T>? labelsTensor,
        out Tensor<int>? labelIndices)
    {
        ResolveRawLabelsForTensor(rows, cols, out labelsTensor, out labelIndices);
        if (TrySmoothLabels(labelsTensor, labelIndices, rows, cols, out var smoothed))
        {
            labelsTensor = smoothed;
            labelIndices = null;
        }
    }

    private void ResolveRawLabelsForTensor(
        int rows,
        int cols,
        out Tensor<T>? labelsTensor,
        out Tensor<int>? labelIndices)
    {
        labelsTensor = null;
        labelIndices = null;
        if (!StrategyMayUseLabels)
            return;

        if (CurrentTrueLabelIndices is { Length: > 0 } batchInt && batchInt.Length == rows)
        {
            labelIndices = batchInt.Rank == 1 ? batchInt : batchInt.Reshape(new[] { rows });
            return;
        }

        if (CurrentTrueLabelBatch is { Length: > 0 } batchLabels)
        {
            if (batchLabels.Length == rows * cols || (cols > 1 && batchLabels.Length == rows))
            {
                labelsTensor = batchLabels;
                return;
            }
        }

        if (CurrentTrueLabel is { Length: > 0 } singleLabel)
        {
            var labelTensor = Tensor<T>.FromVector(singleLabel);
            if (singleLabel.Length == rows * cols)
            {
                labelsTensor = Engine.Reshape(labelTensor, new[] { rows, cols });
                return;
            }

            if (cols > 1 && singleLabel.Length == rows)
            {
                labelsTensor = Engine.Reshape(labelTensor, new[] { rows });
            }
        }
    }

    private static Tensor<TElement> AllocateMatchingDeviceResidency<TElement>(int[] shape, Tensor<TElement> reference)
    {
        var allocated = new Tensor<TElement>(shape);
        if ((reference.IsGpuResident || reference.HasPendingGpuData)
            && AiDotNetEngine.Current is DirectGpuTensorEngine)
        {
            allocated.Gpu();
        }
        return allocated;
    }

    private static Tensor<int> AllocateMatchingIntResidency(int[] shape, Tensor<int> reference)
    {
        var allocated = new Tensor<int>(shape);
        if ((reference.IsGpuResident || reference.HasPendingGpuData)
            && AiDotNetEngine.Current is DirectGpuTensorEngine)
        {
            allocated.Gpu();
        }
        return allocated;
    }

    private static Tensor<int> AllocateMatchingIntResidencyFromGeneric<TSource>(int[] shape, Tensor<TSource> reference)
    {
        var allocated = new Tensor<int>(shape);
        if ((reference.IsGpuResident || reference.HasPendingGpuData)
            && AiDotNetEngine.Current is DirectGpuTensorEngine)
        {
            allocated.Gpu();
        }
        return allocated;
    }

    private static void CopyTensorData(IEngine engine, Tensor<T> source, Tensor<T> destination)
    {
        var contig = source.IsContiguous ? source : source.Contiguous();
        if ((contig.IsGpuResident || contig.HasPendingGpuData || destination.IsGpuResident || destination.HasPendingGpuData)
            && engine is DirectGpuTensorEngine)
        {
            engine.TensorCopy(contig, destination);
            return;
        }

        contig.AsSpan().CopyTo(destination.AsWritableSpan());
        // A write through the raw span does not advance the tensor's version, and a GPU engine keys its device copy of a
        // host tensor on that version: without the bump, every compiled replay after the first kept reading the first
        // step's values (the teacher's top-K class ids in particular) from the stale device copy.
        destination.IncrementVersion();
    }

    private static void CopyIntTensorData(IEngine engine, Tensor<int> source, Tensor<int> destination)
    {
        var contig = source.IsContiguous ? source : source.Contiguous();
        if ((contig.IsGpuResident || contig.HasPendingGpuData || destination.IsGpuResident || destination.HasPendingGpuData)
            && engine is DirectGpuTensorEngine)
        {
            engine.TensorCopy(contig, destination);
            return;
        }

        contig.AsSpan().CopyTo(destination.AsWritableSpan());
        // A write through the raw span does not advance the tensor's version, and a GPU engine keys its device copy of a
        // host tensor on that version: without the bump, every compiled replay after the first kept reading the first
        // step's values (the teacher's top-K class ids in particular) from the stale device copy.
        destination.IncrementVersion();
    }

    private Matrix<T> ToBatchMatrix(Tensor<T> tensor)
    {
        if (tensor.Shape.Length <= 1)
        {
            return Engine.Reshape(tensor, [1, Math.Max(1, tensor.Length)]).ToMatrix();
        }

        if (tensor.Shape.Length == 2)
        {
            return tensor.ToMatrix();
        }

        int cols = Math.Max(1, tensor.Shape[tensor.Shape.Length - 1]);
        int rows = Math.Max(1, tensor.Length / cols);
        return Engine.Reshape(tensor, [rows, cols]).ToMatrix();
    }

    private Matrix<T>? ResolveLabelsMatrix(int rows, int numClasses)
    {
        var labels = ResolveRawLabelsMatrix(rows, numClasses);
        return labels is not null
            && TrySmoothLabels(Tensor<T>.FromMatrix(labels), null, rows, numClasses, out var smoothed)
            && smoothed is not null
                ? smoothed.ToMatrix()
                : labels;
    }

    private Matrix<T>? ResolveRawLabelsMatrix(int rows, int numClasses)
    {
        if (CurrentTrueLabelIndices is { Length: > 0 } intLabels && intLabels.Length == rows)
        {
            var flatInt = intLabels.Rank == 1 ? intLabels : intLabels.Reshape([rows]);
            return Engine.TensorOneHot<T>(flatInt, numClasses).ToMatrix();
        }

        if (CurrentTrueLabelBatch is { Length: > 0 } batchLabels)
        {
            if (batchLabels.Length == rows * numClasses)
            {
                return batchLabels.Shape.Length == 2 && batchLabels.Shape[0] == rows && batchLabels.Shape[1] == numClasses
                    ? batchLabels.ToMatrix()
                    : Engine.Reshape(batchLabels, [rows, numClasses]).ToMatrix();
            }

            if (numClasses > 1 && batchLabels.Length == rows)
            {
                var flatIndices = Engine.Reshape(batchLabels, [rows]).Cast<int>();
                return Engine.TensorOneHot<T>(flatIndices, numClasses).ToMatrix();
            }
        }

        if (CurrentTrueLabel is { Length: > 0 } singleLabel)
        {
            var labelTensor = Tensor<T>.FromVector(singleLabel);
            if (singleLabel.Length == rows * numClasses)
            {
                return Engine.Reshape(labelTensor, [rows, numClasses]).ToMatrix();
            }

            if (numClasses > 1 && singleLabel.Length == rows)
            {
                var flatIndices = Engine.Reshape(labelTensor, [rows]).Cast<int>();
                return Engine.TensorOneHot<T>(flatIndices, numClasses).ToMatrix();
            }

            if (rows == 1)
            {
                return ToSingleRow(singleLabel);
            }
        }

        return null;
    }

    private Matrix<T> ToSingleRow(Vector<T> v)
        => Engine.Reshape(Tensor<T>.FromVector(v), [1, v.Length]).ToMatrix();
}
