using System;
using AiDotNet.Interfaces;
using AiDotNet.KnowledgeDistillation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks;

public abstract partial class NeuralNetworkBase<T>
{
    private object? _activeDistillationObjectiveIdentity;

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

        bool supportsCompiledPlan = true;
        bool layoutChanged = false;
        if (distillationLoss is DistillationLossAdapter<T> kdAdapter)
        {
            supportsCompiledPlan = kdAdapter.SupportsCompiledTrainingPlan;
            if (supportsCompiledPlan)
            {
                layoutChanged = kdAdapter.PreparePersistentStepInputs(teacherOutput);
            }
        }
        else if (distillationLoss.ReadsTargetOnHost)
        {
            supportsCompiledPlan = false;
        }

        if (!ReferenceEquals(_activeDistillationObjectiveIdentity, distillationLoss) || layoutChanged)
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
            return GetLastLoss();
        }
        finally
        {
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

        _activeDistillationObjectiveIdentity = null;
        if (!ReferenceEquals(LossFunction, _activeDistillationObjectiveIdentity))
        {
            FusedSession.Reset(stickyDisable: false);
        }
    }
}
