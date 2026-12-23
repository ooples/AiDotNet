using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Gradient accumulation and caller-supplied losses of a model that stages its training step
/// (<see cref="StagesCompiledTrainingStep"/>): the forward and backward run on a compiled plan, and the enclosing eager
/// step sees one tape operation from the parameters to the loss. Clipping, regularization, data parallelism and the
/// update are therefore the eager step's own.
/// </summary>
public abstract partial class NeuralNetworkBase<T>
{
    private Training.StagedObjectivePlans<T>? _stagedObjectivePlans;
    private string? _stagedObjectiveFailure;

    /// <summary>Objectives evaluated on a staged gradient plan (diagnostic counter).</summary>
    internal long CompiledStagedObjectives { get; private set; }

    /// <summary>Why the last such objective ran eagerly, or null when it ran on a plan (diagnostic).</summary>
    internal string? LastStagedObjectiveMiss { get; private set; }

    /// <summary>The gradient plans of this model's staged objectives, or null before the first one.</summary>
    internal Training.StagedObjectivePlans<T>? StagedObjectivePlans => _stagedObjectivePlans;

    /// <summary>
    /// As <see cref="StageCompiledTrainingStep"/>, for an objective that sees only the real rows: the input count is padded
    /// whatever the loss is.
    /// </summary>
    private protected virtual Training.StagedTrainingStep<T>? StageCompiledForward(Tensor<T> input) => null;

    /// <summary>
    /// <paramref name="loss"/> of the training forward of <paramref name="input"/>, recorded on the current tape. Null when
    /// the caller should run the forward itself; no random number has been drawn then.
    /// </summary>
    private Tensor<T>? StagedObjective(Tensor<T> input, Func<Tensor<T>, Tensor<T>> loss)
    {
        if (!StagesCompiledTrainingStep) return null;
        LastStagedObjectiveMiss = StagedObjectiveRefusal();
        if (LastStagedObjectiveMiss is not null) return null;
        using (GradientTape<T>.RecordOn(null))
            SizeLazyLayers(input);
        var staged = StageCompiledForward(input);
        if (staged is null)
        {
            LastStagedObjectiveMiss = "the model's layers cannot compute their structure before the step";
            return null;
        }

        try
        {
            var parameters = StagedStepParameters();
            var plans = _stagedObjectivePlans ??= new Training.StagedObjectivePlans<T>();
            var (value, gradients) = plans.Evaluate(staged, () => GuardedTrainingForward(staged.Input), loss,
                parameters, CollectModelTrainableTensors());
            CompiledStagedObjectives++;
            var inputs = new Tensor<T>[gradients.Count];
            var saved = new Tensor<T>[gradients.Count];
            for (int i = 0; i < inputs.Length; i++) (inputs[i], saved[i]) = gradients[i];
            var output = new Tensor<T>(new[] { value }, new[] { 1 });
            if (inputs.Length > 0)
                DifferentiableOps.RecordIfActive("StagedObjective", output, inputs, StagedObjectiveBackward, new object[] { saved });
            return output;
        }
        catch (Training.StagedObjectivePlans<T>.ObjectiveFailedException failure)
        {
            failure.Rethrow();
            throw;
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            // The step's own structure and draws, on the enclosing tape; later steps do not try the plan again.
            _stagedObjectivePlans?.Clear();
            _stagedObjectiveFailure = "the staged gradient plan failed: " + ex.GetType().Name + ": " + ex.Message;
            LastStagedObjectiveMiss = _stagedObjectiveFailure;
        }
        finally
        {
            staged.Dispose();
        }

        using var again = staged.ResumeWithRealShape();
        return loss(GuardedTrainingForward(input));
    }

    private static void StagedObjectiveBackward(Tensor<T> gradOutput, Tensor<T>[] inputs, Tensor<T> output,
        object[] savedState, IEngine engine, Dictionary<Tensor<T>, Tensor<T>> gradients)
    {
        // Scaled copies: the plan writes the next micro-batch's gradients into the same tensors.
        var saved = (Tensor<T>[])savedState[0];
        T scale = gradOutput[0];
        for (int i = 0; i < inputs.Length; i++)
            DifferentiableOps.AccumulateGrad(gradients, inputs[i], engine.TensorMultiplyScalar(saved[i], scale), engine);
    }

    private string? StagedObjectiveRefusal()
    {
        if (_stagedObjectiveFailure is { } failure) return failure;
        if (!IsTrainingMode || !DifferentiableOps.IsRecording<T>()) return "no gradient is taken of this evaluation";
        if (typeof(T) != typeof(float) && typeof(T) != typeof(double)) return "numeric type is neither float nor double";
        if (!AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.Current.EnableCompilation)
            return "compilation disabled (TensorCodecOptions.EnableCompilation)";
        if (!SupportsFusedCompiledTraining || _parentOwnedTrainingGraph) return "model opts out of compiled training";
        if (FusedTrainingDisabledByConfiguration) return "compiled training disabled by the model's configuration";
        if (TrainingForwardSkipsLayersPerStep) return PerStepLayerSkipReason;
        if (IsGradientCheckpointingEnabled && Engine is not DirectGpuTensorEngine) return "gradient checkpointing on a host engine";
        if (AuxiliaryInput is not null) return "auxiliary-input training requires the eager tape";
        if (DistributedTraining.SyncBatchNormStep<T>.Current is not null) return "synchronized batch normalization exchanges values between processes";
        if (_mixedPrecisionContext is not null) return "mixed precision runs these objectives on the eager tape";
        if (TapeReachabilityProbe<T>.Current is not null) return "a reachability probe reads the tape's intermediate tensors";
        return null;
    }

    // The staged forward runs only as the step itself, so lazy layers are sized first, as the eager step sizes them.
    private void SizeLazyLayers(Tensor<T> input)
    {
        if (!HasLazyUninitializedLayers()) return;
        bool wasTraining = IsTrainingMode;
        if (wasTraining) SetTrainingMode(false);
        try
        {
            using (new NoGradScope<T>())
                ForwardForTraining(input);
        }
        finally
        {
            if (wasTraining) SetTrainingMode(true);
            AfterShapeWarmupForward?.Invoke();
        }
    }
}
