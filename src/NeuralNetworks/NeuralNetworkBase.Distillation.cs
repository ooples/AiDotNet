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
                // Same objective, different auxiliary leaves (labels present or not, another label layout, another
                // top-K width): the plan re-traces, but the optimizer continues, as it does on the eager path.
                if (!objectiveChanged
                    && optimizer is Optimizers.GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>> continuing)
                {
                    continuing.CarryLiveFusedStateToNextPlan();
                }

                FusedSession.Reset(stickyDisable: false);
            }
            _activeDistillationObjectiveIdentity = distillationLoss;
        }

        var previousLoss = LossFunction;
        bool previousFusedDisabled = IsFusedTrainingDisabled;
        // The adapter's auxiliary objective (multi-token prediction, feature distillation) reads this step's forward:
        // it is bound to the step's input before the forward and released after the step, whichever path runs it.
        var auxiliary = (distillationLoss as DistillationLossAdapter<T>)?.AuxiliaryObjective;
        try
        {
            LossFunction = distillationLoss;
            if (!supportsCompiledPlan)
            {
                IsFusedTrainingDisabled = true;
            }

            auxiliary?.BeginStep(input, (distillationLoss as DistillationLossAdapter<T>)?.CurrentTrueLabelBatch);
            TrainWithTape(input, teacherOutput, optimizer);
            RecordDistillationStepExecutionRoute(FusedSession.IsCommitted);
            return GetLastLoss();
        }
        finally
        {
            auxiliary?.EndStep();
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
    /// Called with each micro-batch's index before its forward and loss inside an accumulated step, so a loss whose
    /// targets live outside the (input, target) pair - a distillation adapter's sparse teacher ids and true labels - is
    /// rebound to that micro-batch. Null outside <see cref="TrainDistillationAccumulated"/>.
    /// </summary>
    private Action<int>? _accumulationMicroBatchBinder;

    /// <summary>One micro-batch of an accumulated distillation step.</summary>
    internal readonly struct DistillationMicroBatch
    {
        internal DistillationMicroBatch(Tensor<T> input, Tensor<T> teacherTarget, Tensor<T>? trueLabels, Tensor<int>? topIndices, int outputClasses)
        {
            Input = input;
            TeacherTarget = teacherTarget;
            TrueLabels = trueLabels;
            TopIndices = topIndices;
            OutputClasses = outputClasses;
        }

        /// <summary>The student input.</summary>
        internal Tensor<T> Input { get; }

        /// <summary>The teacher target the adapter scores against (logits, or top-K probabilities with <see cref="TopIndices"/>).</summary>
        internal Tensor<T> TeacherTarget { get; }

        /// <summary>The hard labels for the adapter's hard-loss term, or null.</summary>
        internal Tensor<T>? TrueLabels { get; }

        /// <summary>Pre-extracted top-K class ids of <see cref="TeacherTarget"/>, or null for a full-width target.</summary>
        internal Tensor<int>? TopIndices { get; }

        /// <summary>The class count the top-K ids index (with <see cref="TopIndices"/>).</summary>
        internal int OutputClasses { get; }
    }

    /// <summary>
    /// One optimizer step of teacher-student distillation over several micro-batches: each micro-batch's loss is the
    /// adapter bound to that micro-batch's teacher targets and labels, the gradients are token-weighted into one mean
    /// (as <see cref="TrainWithTapeAccumulated"/> does for a plain loss), and the step - including a distributed group
    /// update when a coordinator is set - runs once. Returns the step's mean loss. Runs on the eager tape.
    /// </summary>
    internal T TrainDistillationAccumulated(
        IReadOnlyList<DistillationMicroBatch> microBatches,
        DistillationLossAdapter<T> adapter,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer)
    {
        if (microBatches is null) throw new ArgumentNullException(nameof(microBatches));
        if (adapter is null) throw new ArgumentNullException(nameof(adapter));
        using var ownCompilation = PushOwnCompilationSettings();

        var bound = new List<DistillationMicroBatch>(microBatches.Count);
        var pairs = new List<(Tensor<T> Input, Tensor<T> Target)>(microBatches.Count);
        foreach (var mb in microBatches)
        {
            if (mb.Input is null || mb.TeacherTarget is null || mb.Input.Length == 0 || mb.TeacherTarget.Length == 0) continue;
            bound.Add(mb);
            pairs.Add((mb.Input, mb.TeacherTarget));
        }

        if (!ReferenceEquals(_activeDistillationObjectiveIdentity, adapter))
        {
            _currentDistillationCompiledSteps = 0;
            _currentDistillationEagerSteps = 0;
            if (FusedSession.IsCommitted || _activeDistillationObjectiveIdentity is not null)
                FusedSession.Reset(stickyDisable: false);
            _activeDistillationObjectiveIdentity = adapter;
        }

        var previousLoss = LossFunction;
        var previousBinder = _accumulationMicroBatchBinder;
        try
        {
            LossFunction = adapter;
            _accumulationMicroBatchBinder = index =>
            {
                var mb = bound[index];
                adapter.CurrentTrueLabel = null;
                adapter.CurrentTrueLabelIndices = null;
                adapter.CurrentTrueLabelBatch = mb.TrueLabels;
                if (mb.TopIndices is { } ids)
                    adapter.SetPreExtractedSparseTeacherTargets(ids, mb.OutputClasses);
                else
                    adapter.ClearPreExtractedSparseTeacherTargets();
                adapter.AuxiliaryObjective?.BeginStep(mb.Input, mb.TrueLabels);
            };
            TrainWithTapeAccumulated(pairs, optimizer: optimizer);
            RecordDistillationStepExecutionRoute(usedCompiledPlan: false);
            return GetLastLoss();
        }
        finally
        {
            adapter.AuxiliaryObjective?.EndStep();
            _accumulationMicroBatchBinder = previousBinder;
            LossFunction = previousLoss;
            adapter.ClearPreExtractedSparseTeacherTargets();
            adapter.CurrentTrueLabelBatch = null;
        }
    }

    /// <summary>
    /// Draws this network's weights again, as a new instance of it with another seed would: the start of a born-again
    /// generation (Furlanello et al. 2018). The layers and their tensors stay; layer state is reset.
    /// </summary>
    /// <param name="sampleInput">A batch of the training input, which sizes the new instance's lazily shaped layers.</param>
    /// <param name="generation">
    /// The generation about to train. A seeded network derives the new seed from its own and this number; an unseeded one
    /// draws fresh randomness.
    /// </param>
    internal void ReinitializeParameters(Tensor<T> sampleInput, int generation)
    {
        if (sampleInput is null) throw new ArgumentNullException(nameof(sampleInput));
        var architecture = Architecture;
        bool ownSeed = architecture.HasExplicitRandomSeed;
        int? seed = architecture.RandomSeed;
        int? drawSeed = EffectiveRandomSeed is int current ? unchecked(current + generation * 1_000_003) : null;
        IFullModel<T, Tensor<T>, Tensor<T>> fresh;
        // The new instance rebuilds its layers before its own constructor arms its seed, and a layer whose shape is known
        // draws its weights right then. It drew from whatever sequence the last model built on this thread had left, so
        // the student ignored the generation's seed and started from different weights depending on what had run there.
        // Those layers draw from a sequence of this seed. The student is sized first, so that a student restored from a
        // checkpoint and one that has just trained rebuild the same layers with known shapes.
        if (HasUninitializedParameters)
        {
            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
                _ = Predict(sampleInput);
        }

        var enclosing = LayerInitializationSeedScope.CaptureScope();
        try
        {
            LayerInitializationSeedScope.ResumeSequence(
                LayerInitializationSeedScope.ComponentSequence(drawSeed, "reinitialized-layers"));
            // The new instance copies the architecture, seed included.
            if (drawSeed is int next) architecture.RandomSeed = next;
            fresh = CreateNewInstance();
        }
        finally
        {
            architecture.RandomSeed = ownSeed ? seed : null;
            LayerInitializationSeedScope.RestoreScope(enclosing);
        }

        try
        {
            if (fresh is NeuralNetworkBase<T> network)
            {
                network.DisableAutoStreaming();
                network.SetTrainingMode(false);
            }

            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
                _ = fresh.Predict(sampleInput);
            if (fresh is NeuralNetworkBase<T> drawn)
                RestoreWeights(drawn.CaptureWeights());
            else
                SetParameters(AiDotNet.Helpers.InterfaceGuard.Parameterizable(fresh).GetParameters());
            ResetState();
        }
        finally
        {
            (fresh as IDisposable)?.Dispose();
        }
    }

    /// <summary>
    /// A network's parameters and what its layers keep beside them: batch-normalization statistics, and the frozen
    /// layers under LoRA adapters.
    /// </summary>
    internal sealed class WeightSnapshot
    {
        internal WeightSnapshot(Vector<T> parameters, Vector<T>[] layerExtras)
        {
            Parameters = parameters;
            LayerExtras = layerExtras;
        }

        internal Vector<T> Parameters { get; }

        /// <summary>One entry per layer of <see cref="Layers"/>; empty for a layer that keeps nothing.</summary>
        internal Vector<T>[] LayerExtras { get; }
    }

    /// <summary>Copies the weights; <see cref="RestoreWeights"/> puts them back.</summary>
    internal WeightSnapshot CaptureWeights()
    {
        var extras = new Vector<T>[Layers.Count];
        for (int i = 0; i < extras.Length; i++)
        {
            extras[i] = Layers[i] is ILayerSerializationExtras<T> { ExtraParameterCount: > 0 } layer
                ? new Vector<T>(layer.GetExtraParameters().ToArray())
                : Vector<T>.Empty();
        }

        return new WeightSnapshot(new Vector<T>(GetParameters().ToArray()), extras);
    }

    /// <summary>Writes weights that <see cref="CaptureWeights"/> copied from this network or from a copy of it.</summary>
    internal void RestoreWeights(WeightSnapshot weights)
    {
        if (weights is null) throw new ArgumentNullException(nameof(weights));
        if (weights.LayerExtras.Length != Layers.Count)
        {
            throw new ArgumentException(
                $"The weights are those of a network of {weights.LayerExtras.Length} layers; this one has {Layers.Count}.", nameof(weights));
        }

        for (int i = 0; i < weights.LayerExtras.Length; i++)
        {
            if (weights.LayerExtras[i].Length > 0 && Layers[i] is ILayerSerializationExtras<T> layer)
                layer.SetExtraParameters(weights.LayerExtras[i]);
        }

        // Last: it also drops everything the network derived from its earlier weights.
        SetParameters(weights.Parameters);
    }

    /// <summary>
    /// Wraps layers in LoRA adapters. Each adapter draws from a sequence derived from this network's seed and the
    /// generation, so a seeded network gets the same adapters in every run and other ones in every generation.
    /// </summary>
    internal void WithAdapterSeeds(int generation, Action wrapLayers)
    {
        if (wrapLayers is null) throw new ArgumentNullException(nameof(wrapLayers));
        var sequence = LayerInitializationSeedScope.ComponentSequence(EffectiveRandomSeed, $"lora-adapters-{generation}");
        if (sequence is null)
        {
            wrapLayers();
            return;
        }

        var scope = LayerInitializationSeedScope.CaptureScope();
        try
        {
            LayerInitializationSeedScope.ResumeSequence(sequence);
            wrapLayers();
        }
        finally
        {
            LayerInitializationSeedScope.RestoreScope(scope);
        }
    }

    /// <summary>
    /// Starts a LoRA student over for a born-again generation: the pretrained weights return to
    /// <paramref name="start"/> and every adapter is replaced by a newly drawn one.
    /// </summary>
    internal void ReinitializeAdapters(ILoRAConfiguration<T> configuration, WeightSnapshot start, int generation)
    {
        if (configuration is null) throw new ArgumentNullException(nameof(configuration));
        // Before the adapters are replaced: some are initialized from the layer they wrap.
        RestoreWeights(start);
        WithAdapterSeeds(generation, () =>
        {
            for (int i = 0; i < Layers.Count; i++)
            {
                // A new adapter, not only new weights: adapters also keep state such as ranks, masks and step counts.
                if (Layers[i] is ILoRAAdapter<T> adapter && configuration.ApplyLoRA(adapter.BaseLayer) is ILoRAAdapter<T> redrawn)
                    Layers[i] = redrawn;
                else if (LoRA.LoRAAdapterSlots.HasAdapters(Layers[i]))
                {
                    var redrawnProjections = new List<(LoRA.LoRAAdapterSlots.Slot<T> Slot, LayerBase<T> Adapter)>();
                    foreach (var slot in LoRA.LoRAAdapterSlots.In(Layers[i]))
                    {
                        if (slot.Get() is not ILoRAAdapter<T> nested) continue;
                        var redrawnProjection = configuration is LoRA.DefaultLoRAConfiguration<T> standard
                            ? standard.CreateAdapter(nested.BaseLayer)
                            : configuration.ApplyLoRA(nested.BaseLayer);
                        // Keeping the old adapter would start the generation with what the last one learned.
                        if (redrawnProjection is not (LayerBase<T> and ILoRAAdapter<T>))
                            throw new NotSupportedException(
                                $"{configuration.GetType().Name} adapts '{slot.Module}' inside a decoder block but not on its own, so its adapters cannot be drawn again for another generation.");
                        redrawnProjections.Add((slot, (LayerBase<T>)redrawnProjection));
                    }

                    foreach (var (slot, redrawnAdapter) in redrawnProjections) slot.Replace(redrawnAdapter);
                }
            }
        });
        InvalidateParameterCountCache();
        InvalidateCachesAfterParameterWrite();
        ResetState();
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
