using System.IO;
using System;
using System.Collections.Generic;
using AiDotNet.Interfaces;
using AiDotNet.KnowledgeDistillation;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks;

public abstract partial class NeuralNetworkBase<T>
{
    private object? _activeDistillationObjectiveIdentity;
    private List<LayerBase<T>>? _auxiliaryTrainingHeads;

    /// <summary>
    /// The training-only auxiliary heads (for example multi-token prediction modules) attached by knowledge
    /// distillation. They are model-owned trainable layers outside <see cref="Layers"/>: their parameters receive
    /// gradients on every tape step, are stepped by the configured optimizer (with its state, such as Adam moments)
    /// and are part of the parameter vector while attached, but they never take part in <c>Predict</c>.
    /// </summary>
    internal IReadOnlyList<LayerBase<T>?> AttachedAuxiliaryTrainingHeads
        => (IReadOnlyList<LayerBase<T>?>?)_auxiliaryTrainingHeads ?? Array.Empty<LayerBase<T>?>();

    /// <summary>Attaches training-only auxiliary heads; see <see cref="AttachedAuxiliaryTrainingHeads"/>.</summary>
    internal void AttachAuxiliaryTrainingHeads(IEnumerable<LayerBase<T>> heads)
    {
        if (heads is null) throw new ArgumentNullException(nameof(heads));
        var list = _auxiliaryTrainingHeads ?? new List<LayerBase<T>>();
        foreach (var head in heads)
        {
            if (head is null) throw new ArgumentException("Auxiliary heads cannot be null.", nameof(heads));
            if (!list.Contains(head)) list.Add(head);
        }

        _auxiliaryTrainingHeads = list.Count > 0 ? list : null;
        InvalidateParameterCountCache();
    }

    /// <summary>Replaces the attached auxiliary heads with restored ones (deserialization of a retained-head model).</summary>
    private void ReplaceAuxiliaryTrainingHeads(IReadOnlyList<ILayer<T>> heads)
    {
        var restored = new List<LayerBase<T>>(heads.Count);
        foreach (var head in heads)
        {
            restored.Add(head as LayerBase<T>
                ?? throw new InvalidDataException($"Auxiliary head '{head?.GetType().Name}' is not a LayerBase<{typeof(T).Name}>."));
        }
        DetachAuxiliaryTrainingHeads();
        if (restored.Count > 0) AttachAuxiliaryTrainingHeads(restored);
    }

    /// <summary>
    /// Removes every attached auxiliary head, restoring the model's own parameter set, and disposes the heads: they are
    /// owned by this model (outside <see cref="Layers"/>), so nothing else returns their pool-rented buffers.
    /// </summary>
    internal void DetachAuxiliaryTrainingHeads()
    {
        var heads = _auxiliaryTrainingHeads;
        if (heads is null) return;
        _auxiliaryTrainingHeads = null;
        InvalidateParameterCountCache();
        foreach (var head in heads)
        {
            (head as IDisposable)?.Dispose();
        }
    }
    private int _currentDistillationCompiledSteps;
    private int _currentDistillationEagerSteps;

    /// <summary>
    /// Gets the observed execution route for the current or most recently completed distillation training session
    /// (<c>"compiled_plan"</c>, <c>"eager_tape"</c>, <c>"mixed"</c>, or <c>"none"</c>), preserved across
    /// <see cref="EndDistillationTrainingSession"/> resets.
    /// </summary>
    internal string LastDistillationExecutionRoute { get; private set; } = "none";

    private void RecordDistillationStepExecutionRoute(bool usedCompiledPlan)
    {
        if (usedCompiledPlan)
        {
            _currentDistillationCompiledSteps++;
        }
        else
        {
            _currentDistillationEagerSteps++;
        }

        LastDistillationExecutionRoute = (_currentDistillationCompiledSteps, _currentDistillationEagerSteps) switch
        {
            (> 0, 0) => "compiled_plan",
            (0, > 0) => "eager_tape",
            (> 0, > 0) => "mixed",
            _ => "none",
        };
    }

    /// <summary>
    /// Executes one teacher-student distillation mini-batch step through the network's full training funnel
    /// (compiled <c>GraphMode</c> fused plan when the distillation strategy supports tensor execution, eager reverse-mode tape,
    /// gradient checkpointing with segment streaming flush, or configured <see cref="ICreditRule{T}"/>) while stepping
    /// the supplied <see cref="IGradientBasedOptimizer{T, TInput, TOutput}"/> directly on device, returning the step's scalar loss.
    /// </summary>
    private T TrainDistillationBatchCore(
        Tensor<T> input,
        Tensor<T> teacherOutput,
        LossFunctions.LossFunctionBase<T> distillationLoss,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (teacherOutput is null) throw new ArgumentNullException(nameof(teacherOutput));
        if (distillationLoss is null) throw new ArgumentNullException(nameof(distillationLoss));

        bool objectiveChanged = !ReferenceEquals(_activeDistillationObjectiveIdentity, distillationLoss);
        if (objectiveChanged)
        {
            _currentDistillationCompiledSteps = 0;
            _currentDistillationEagerSteps = 0;
        }

        bool supportsCompiledPlan = true;
        bool layoutChanged = false;
        bool enteredPreparedScope = false;
        if (distillationLoss is DistillationLossAdapter<T> kdAdapter)
        {
            supportsCompiledPlan = kdAdapter.SupportsCompiledTrainingPlan;
            if (supportsCompiledPlan)
            {
                layoutChanged = kdAdapter.PreparePersistentStepInputs(teacherOutput);
                kdAdapter.EnterPreparedStepScope();
                enteredPreparedScope = true;
            }
        }
        else if (distillationLoss.ReadsTargetOnHost)
        {
            supportsCompiledPlan = false;
        }

        if (objectiveChanged || layoutChanged)
        {
            if (FusedSession.IsCommitted || _activeDistillationObjectiveIdentity is not null || layoutChanged)
            {
                FusedSession.Reset(stickyDisable: false);
            }
            _activeDistillationObjectiveIdentity = distillationLoss;
        }

        var previousLoss = LossFunction;
        bool previousFusedDisabled = IsFusedTrainingDisabled;
        try
        {
            LossFunction = distillationLoss;
            if (!supportsCompiledPlan)
            {
                IsFusedTrainingDisabled = true;
            }

            TrainWithTape(input, teacherOutput, optimizer);
            RecordDistillationStepExecutionRoute(FusedSession.IsCommitted);
            return GetLastLoss();
        }
        finally
        {
            if (enteredPreparedScope && distillationLoss is DistillationLossAdapter<T> activeAdapter)
            {
                activeAdapter.ExitPreparedStepScope();
            }

            LossFunction = previousLoss;
            if (!supportsCompiledPlan)
            {
                IsFusedTrainingDisabled = previousFusedDisabled;
            }
        }
    }

    /// <summary>
    /// Releases any compiled training plan bound to a temporary <see cref="DistillationLossAdapter{T}"/> once a distillation
    /// training run finishes, ensuring subsequent standard <see cref="Train"/> calls trace against the model's primary loss function.
    /// </summary>
    internal void EndDistillationTrainingSession()
    {
        if (_activeDistillationObjectiveIdentity is null)
            return;

        if (_activeDistillationObjectiveIdentity is DistillationLossAdapter<T> adapter)
        {
            adapter.ResetCompiledState();
        }

        _currentDistillationCompiledSteps = 0;
        _currentDistillationEagerSteps = 0;
        _activeDistillationObjectiveIdentity = null;
        if (!ReferenceEquals(LossFunction, _activeDistillationObjectiveIdentity))
        {
            FusedSession.Reset(stickyDisable: false);
        }
    }
}
