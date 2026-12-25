using System;
using System.Collections.Generic;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.KnowledgeDistillation;
using AiDotNet.KnowledgeDistillation.Strategies;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet;

public partial class AiModelBuilder<T, TInput, TOutput>
{
    /// <summary>
    /// Attaches the multi-token prediction heads <see cref="KnowledgeDistillationOptions{T, TInput, TOutput}.MultiTokenLookaheadSteps"/>
    /// asks for to the student, or returns <c>null</c> when multi-token prediction is off. Shared by the in-memory and
    /// streaming distillation loops.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">The multi-token options are out of range.</exception>
    /// <exception cref="NotSupportedException">The student cannot train multi-token prediction heads.</exception>
    private static MultiTokenPredictionObjective<T>? AttachMultiTokenPrediction(
        KnowledgeDistillationOptions<T, TInput, TOutput> kd,
        object student,
        bool tapeStepAvailable)
    {
        if (kd.MultiTokenLookaheadSteps < 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(kd.MultiTokenLookaheadSteps), kd.MultiTokenLookaheadSteps, "MultiTokenLookaheadSteps cannot be negative.");
        }

        if (kd.MultiTokenLookaheadSteps == 0)
            return null;

        double weight = kd.MultiTokenLossWeight;
        if (double.IsNaN(weight) || double.IsInfinity(weight) || weight < 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(kd.MultiTokenLossWeight), weight, "MultiTokenLossWeight must be finite and non-negative.");
        }

        if (!tapeStepAvailable)
        {
            throw new NotSupportedException(
                "KnowledgeDistillationOptions.MultiTokenLookaheadSteps trains its heads on the student's gradient tape, which needs "
                + "a neural-network student and a gradient-based optimizer over Tensor<T>.");
        }

        return MultiTokenPredictionObjective<T>.Attach(student, kd.MultiTokenLookaheadSteps, weight);
    }

    /// <summary>
    /// The objective <see cref="KnowledgeDistillationOptions{T, TInput, TOutput}.FeatureLayerPairs"/> and
    /// <see cref="KnowledgeDistillationOptions{T, TInput, TOutput}.AttentionLayers"/> ask for, or <c>null</c> when neither
    /// is set. Shared by the in-memory and streaming distillation loops; the
    /// student's <see cref="NeuralNetworks.NeuralNetworkBase{T}"/> distillation step runs it on every step.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException"><c>FeatureWeight</c> or <c>AttentionWeight</c> is out of range.</exception>
    /// <exception cref="ArgumentException"><c>AttentionWeightSchedule</c> follows a metric.</exception>
    /// <exception cref="NotSupportedException">The student or the teacher cannot provide features.</exception>
    private static FeatureDistillationObjective<T>? AttachFeatureDistillation(
        KnowledgeDistillationOptions<T, TInput, TOutput> kd,
        object student,
        bool tapeStepAvailable)
    {
        var pairs = kd.FeatureLayerPairs?.ToArray() ?? Array.Empty<string>();
        var attentionLayers = kd.AttentionLayers?.ToArray() ?? Array.Empty<string>();
        kd.ValidateAttentionWeightSchedule();
        if (pairs.Length == 0 && attentionLayers.Length == 0)
            return null;

        if (student is not NeuralNetworks.NeuralNetworkBase<T> network || !tapeStepAvailable)
        {
            throw new NotSupportedException(
                "KnowledgeDistillationOptions.FeatureLayerPairs and AttentionLayers match the student's intermediate features on "
                + "its gradient tape, which needs a neural-network student and a gradient-based optimizer over Tensor<T>.");
        }

        if (typeof(TInput) != typeof(Tensor<T>) || typeof(TOutput) != typeof(Tensor<T>))
        {
            throw new NotSupportedException(
                "KnowledgeDistillationOptions.FeatureLayerPairs and AttentionLayers need tensor-shaped training data (Tensor<T> inputs and outputs).");
        }

        // The same teacher the response loss reads (ResolveRawTeacherForward): TeacherForward, then TeacherModel, then
        // Teacher, so the two losses never supervise from different teachers when more than one source is set.
        Func<Tensor<T>, Tensor<T>> teacher;
        NeuralNetworks.NeuralNetworkBase<T>? teacherNetwork = null;
        if (kd.TeacherForward is { } teacherForward)
        {
            teacher = x => (object?)teacherForward((TInput)(object)x) as Tensor<T>
                ?? throw new InvalidOperationException("The teacher forward returned no tensor output.");
        }
        else if (kd.TeacherModel is { } teacherModel)
        {
            teacherNetwork = teacherModel as NeuralNetworks.NeuralNetworkBase<T>;
            teacher = x => (object?)teacherModel.Predict((TInput)(object)x) as Tensor<T>
                ?? throw new InvalidOperationException("The teacher model returned no tensor prediction.");
        }
        else if (kd.Teacher is { } teacherWrapper)
        {
            teacher = x => (object?)teacherWrapper.GetLogits((TInput)(object)x) as Tensor<T>
                ?? throw new InvalidOperationException("The teacher returned no tensor logits.");
        }
        else
        {
            throw new NotSupportedException(
                "KnowledgeDistillationOptions.FeatureLayerPairs and AttentionLayers need one teacher to read features from: set TeacherModel, "
                + "Teacher or TeacherForward (an ensemble of Teachers or a sparse teacher has no single set of features).");
        }

        return new FeatureDistillationObjective<T>(
            network, teacher, teacherNetwork, pairs, kd.FeatureWeight, attentionLayers, kd.AttentionWeightAt(0));
    }

    /// <summary>
    /// The prompt loop of a <see cref="PromptInTheLoopDistillationStrategy{T}"/> (EdgeSAM), or <c>null</c> for another
    /// strategy. Shared by the in-memory and streaming distillation loops.
    /// </summary>
    /// <exception cref="NotSupportedException">The student or the teacher is not a SAM-family model, or the strategy's
    /// settings need a part of the prompt loop that is not available in this version.</exception>
    private static IDistillationAuxiliaryObjective<T>? AttachPromptInTheLoop(
        KnowledgeDistillationOptions<T, TInput, TOutput> kd,
        object student,
        bool tapeStepAvailable)
    {
        if (kd.Strategy is not PromptInTheLoopDistillationStrategy<T> strategy)
            return null;
        if (student is not ComputerVision.Segmentation.Foundation.ISamFamilyModel<T> samStudent
            || kd.TeacherModel is not ComputerVision.Segmentation.Foundation.ISamFamilyModel<T> samTeacher)
        {
            throw new NotSupportedException(
                "PromptInTheLoopDistillationStrategy distills a SAM-family student (SAM, MobileSAM, EdgeSAM, SlimSAM, "
                + "EfficientSAM or MedSAM) from a SAM-family TeacherModel.");
        }
        if (!tapeStepAvailable)
        {
            throw new NotSupportedException(
                "PromptInTheLoopDistillationStrategy trains on the student's gradient tape, which needs a gradient-based "
                + "optimizer over Tensor<T>.");
        }
        return new ComputerVision.Segmentation.Foundation.PromptInTheLoopObjective<T>(samStudent, samTeacher, strategy.Options);
    }

    /// <summary>The student as the network that several generations of distillation need.</summary>
    private NeuralNetworks.NeuralNetworkBase<T> GenerationStudent(object student)
    {
        if (student is not NeuralNetworks.NeuralNetworkBase<T> network || typeof(TInput) != typeof(Tensor<T>)
            || typeof(TOutput) != typeof(Tensor<T>))
        {
            throw new NotSupportedException(
                "SelfDistillationGenerations above 1 draws the student's weights again for each generation, which needs a "
                + $"neural-network student over Tensor<T>; got '{student.GetType().Name}'.");
        }

        if (_configuredModelCompressionStrategy is ModelCompression.PruningCompressionStrategy<T>
            && network is Pruning.IStructuredSlimmingNetwork<T>)
        {
            throw new NotSupportedException(
                $"SelfDistillationGenerations above 1 is not supported when pruning {network.GetType().Name}: it is narrowed from "
                + "pretrained weights, which a generation's newly drawn weights would discard.");
        }

        return network;
    }

    /// <summary>What a student was before its first training step and a later generation needs again.</summary>
    private sealed class GenerationStart
    {
        internal GenerationStart(NeuralNetworks.NeuralNetworkBase<T>.WeightSnapshot? weights, NeuralNetworks.NeuralNetworkBase<T>? unpruned)
        {
            Weights = weights;
            Unpruned = unpruned;
        }

        /// <summary>The weights every generation of a LoRA student returns to; null without LoRA.</summary>
        internal NeuralNetworks.NeuralNetworkBase<T>.WeightSnapshot? Weights { get; }

        /// <summary>A copy at the full width every generation of a pruned student starts from; null without pruning.</summary>
        internal NeuralNetworks.NeuralNetworkBase<T>? Unpruned { get; }
    }

    /// <summary>Keeps what a later generation needs of the untrained student, or null when it draws all weights again.</summary>
    private GenerationStart? CaptureGenerationStart(NeuralNetworks.NeuralNetworkBase<T> student, Tensor<T> sampleInput)
    {
        bool pruned = student.PruningSchedule is not null;
        if (_loraConfiguration is null && !pruned) return null;
        // Layers without an adapter may still be waiting for their first input.
        using (new NoGradScope<T>())
            _ = student.Predict(sampleInput);
        // Multi-token heads may be attached already; they belong to one generation, not to its start.
        var copy = (NeuralNetworks.NeuralNetworkBase<T>)student.DeepCopy();
        bool keepsCopy = false;
        try
        {
            copy.DetachAuxiliaryTrainingHeads();
            var start = new GenerationStart(_loraConfiguration is null ? null : copy.CaptureWeights(), pruned ? copy : null);
            keepsCopy = pruned;
            return start;
        }
        finally
        {
            if (!keepsCopy) (copy as IDisposable)?.Dispose();
        }
    }

    /// <summary>
    /// Copies the trained student as the next generation's teacher, then draws the student's weights again (under LoRA
    /// only its adapters, on the pretrained weights) and starts the optimizer over. A pruned student ends its pruning
    /// first, so the teacher is the pruned network, and starts the next generation at full width with the schedule at its
    /// first step. Returns the teacher.
    /// </summary>
    private IFullModel<T, TInput, TOutput> BeginNextGeneration(
        NeuralNetworks.NeuralNetworkBase<T> student, IOptimizer<T, TInput, TOutput>? optimizer, Tensor<T> sampleInput,
        GenerationStart? start, int generation)
    {
        var pruning = student.PruningSchedule;
        CompleteConfiguredPruning(pruning, student);
        var teacher = (IFullModel<T, TInput, TOutput>)(object)student.DeepCopy();
        if (pruning is not null)
        {
            student.RestorePrunedChannels(
                start?.Unpruned ?? throw new InvalidOperationException("The student's full width was not kept."));
        }

        if (_loraConfiguration is { } lora)
        {
            student.ReinitializeAdapters(
                lora,
                start?.Weights ?? throw new InvalidOperationException("The weights the LoRA student started from were not kept."),
                generation);
        }
        else
        {
            student.ReinitializeParameters(sampleInput, generation);
        }

        pruning?.Restart(student);
        // The next step gives every rank the weights rank 0 drew.
        student.DistributedCoordinator?.ResetParameterSync();
        optimizer?.Reset();
        return teacher;
    }

    /// <summary>The checkpoint this streaming run resumed from (rank 0 only when distributed), or null.</summary>
    private string? _resumedCheckpointId;

    /// <summary>The generation a streaming run trains, its teacher, and one input row, when it trains several.</summary>
    private int _distillationGeneration;
    private IFullModel<T, TInput, TOutput>? _generationTeacher;
    private Tensor<T>? _generationSample;
    private GenerationStart? _generationStart;

    private const int DistillationStateVersion = 1;

    /// <summary>What a streaming distillation checkpoint holds beyond the student and its optimizer.</summary>
    private sealed class DistillationRunState
    {
        internal Vector<T>[]? Average { get; set; }
        internal long AverageUpdates { get; set; }
        internal int? Generation { get; set; }
        internal Tensor<T>? Sample { get; set; }
        internal NeuralNetworks.NeuralNetworkBase<T>.WeightSnapshot? Start { get; set; }
        internal NeuralNetworks.NeuralNetworkBase<T>.WeightSnapshot? Teacher { get; set; }
    }

    private static void WriteSample(BinaryWriter writer, Tensor<T>? sample)
    {
        writer.Write(sample is not null);
        if (sample is null) return;
        writer.Write(sample.Rank);
        foreach (int dimension in sample.Shape.ToArray()) writer.Write(dimension);
        SerializationHelper<T>.SerializeVector(writer, new Vector<T>(sample.ToArray()));
    }

    private static Tensor<T>? ReadSample(BinaryReader reader)
    {
        if (!reader.ReadBoolean()) return null;
        var shape = new int[reader.ReadInt32()];
        for (int i = 0; i < shape.Length; i++) shape[i] = reader.ReadInt32();
        return new Tensor<T>(shape, SerializationHelper<T>.DeserializeVector(reader));
    }

    /// <summary>
    /// The first row of the batch, or null when it is empty. With several ranks it is rank 0's row on all of them, so a
    /// rank without data of its own can size its student too; every rank must call this for the same batch.
    /// </summary>
    private static Tensor<T>? FirstRow(TInput[] inputs, DistributedTraining.DistributedTapeCoordinator<T>? coordinator)
    {
        Tensor<T>? row = inputs.Length > 0 && inputs[0] is Tensor<T> first && TryStackTensorBatch(new[] { first }, out var stacked)
            ? stacked
            : null;
        if (coordinator is null) return row;

        byte[]? bytes = null;
        if (coordinator.Rank == 0)
        {
            using var written = new MemoryStream();
            using (var writer = new BinaryWriter(written, System.Text.Encoding.UTF8, leaveOpen: true)) WriteSample(writer, row);
            bytes = written.ToArray();
        }

        using var reader = new BinaryReader(new MemoryStream(coordinator.BroadcastBytePayload(bytes, root: 0)), System.Text.Encoding.UTF8);
        return ReadSample(reader);
    }

    private static void WriteWeights(BinaryWriter writer, NeuralNetworks.NeuralNetworkBase<T>.WeightSnapshot? weights)
    {
        writer.Write(weights is not null);
        if (weights is null) return;
        SerializationHelper<T>.SerializeVector(writer, weights.Parameters);
        writer.Write(weights.LayerExtras.Length);
        foreach (var extras in weights.LayerExtras) SerializationHelper<T>.SerializeVector(writer, extras);
    }

    private static NeuralNetworks.NeuralNetworkBase<T>.WeightSnapshot? ReadWeights(BinaryReader reader)
    {
        if (!reader.ReadBoolean()) return null;
        var parameters = SerializationHelper<T>.DeserializeVector(reader);
        var extras = new Vector<T>[reader.ReadInt32()];
        for (int i = 0; i < extras.Length; i++) extras[i] = SerializationHelper<T>.DeserializeVector(reader);
        return new NeuralNetworks.NeuralNetworkBase<T>.WeightSnapshot(parameters, extras);
    }

    /// <summary>Writes the averaged weights, their step count, and the current generation with its teacher.</summary>
    private void WriteDistillationState(Stream stream, bool generations)
    {
        using var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true);
        writer.Write(DistillationStateVersion);
        var average = _studentWeightAverage;
        writer.Write(average is not null);
        if (average is not null)
        {
            writer.Write(average.Updates);
            writer.Write(average.Parameters.Count);
            foreach (var group in average.Parameters) SerializationHelper<T>.SerializeVector(writer, group);
        }

        writer.Write(generations);
        if (!generations) return;
        writer.Write(_distillationGeneration);
        WriteSample(writer, _generationSample);
        WriteWeights(writer, _generationStart?.Weights);
        WriteWeights(writer, (_generationTeacher as NeuralNetworks.NeuralNetworkBase<T>)?.CaptureWeights());
    }

    /// <summary>Reads what <see cref="WriteDistillationState"/> wrote with the resumed checkpoint.</summary>
    private DistillationRunState ReadDistillationState(bool needsAverage, bool needsGeneration)
    {
        string checkpoint = _resumedCheckpointId ?? throw new InvalidOperationException("No checkpoint was resumed.");
        using var stream = (_checkpointManager as CheckpointManagement.CheckpointManager<T, TInput, TOutput>)?.OpenTrainingState(checkpoint);
        return ReadDistillationState(stream, checkpoint, needsAverage, needsGeneration);
    }

    /// <summary>Gives every rank the state rank 0 read from the resumed checkpoint.</summary>
    private DistillationRunState ShareDistillationState(
        DistillationRunState? state, DistributedTraining.DistributedTapeCoordinator<T> coordinator, bool needsAverage)
    {
        byte[]? bytes = null;
        if (coordinator.Rank == 0)
        {
            string checkpoint = _resumedCheckpointId ?? throw new InvalidOperationException("No checkpoint was resumed.");
            using var saved = (_checkpointManager as CheckpointManagement.CheckpointManager<T, TInput, TOutput>)?.OpenTrainingState(checkpoint)
                ?? throw new InvalidOperationException($"Checkpoint '{checkpoint}' holds no distillation state.");
            using var copy = new MemoryStream();
            saved.CopyTo(copy);
            bytes = copy.ToArray();
        }

        bytes = coordinator.BroadcastBytePayload(bytes, root: 0);
        return state ?? ReadDistillationState(new MemoryStream(bytes), "from rank 0", needsAverage, needsGeneration: true);
    }

    private DistillationRunState ReadDistillationState(Stream? stream, string checkpoint, bool needsAverage, bool needsGeneration)
    {
        var state = new DistillationRunState();
        if (stream is not null)
        {
            using var reader = new BinaryReader(stream, System.Text.Encoding.UTF8);
            int version = reader.ReadInt32();
            if (version != DistillationStateVersion)
                throw new InvalidOperationException(
                    $"Checkpoint '{checkpoint}' holds distillation state version {version}; this build reads version {DistillationStateVersion} only.");
            if (reader.ReadBoolean())
            {
                state.AverageUpdates = reader.ReadInt64();
                state.Average = new Vector<T>[reader.ReadInt32()];
                for (int i = 0; i < state.Average.Length; i++) state.Average[i] = SerializationHelper<T>.DeserializeVector(reader);
            }

            if (reader.ReadBoolean())
            {
                state.Generation = reader.ReadInt32();
                state.Sample = ReadSample(reader);
                state.Start = ReadWeights(reader);
                state.Teacher = ReadWeights(reader);
            }
        }

        if (needsAverage && state.Average is not { Length: > 0 })
            throw new InvalidOperationException(
                $"Cannot resume from checkpoint '{checkpoint}' with UseEMA: it holds no averaged student weights. It was "
                + "written without UseEMA, or by a version that did not save them. Restart the run, or turn UseEMA off.");
        if (needsGeneration && (state.Generation is not { } generation || state.Sample is null || (generation > 0 && state.Teacher is null)
            || (_loraConfiguration is not null && state.Start is null)))
            throw new InvalidOperationException(
                $"Cannot resume from checkpoint '{checkpoint}' with SelfDistillationGenerations above 1: it does not hold the "
                + "generation in progress and its teacher. It was written by a run with one generation, or by a version that "
                + "did not save them. Restart the run.");
        return state;
    }

    /// <summary>
    /// Gives a resumed run's average the values rank 0 read from the checkpoint; the other ranks receive them from it.
    /// </summary>
    private void RestoreStudentWeightAverage(DistillationRunState? state, DistributedTraining.ICommunicationBackend<T>? backend)
    {
        if (_studentWeightAverage is not { } average) return;
        if (backend is not { WorldSize: > 1 })
        {
            if (state?.Average is { } saved) average.Load(saved, state.AverageUpdates);
            return;
        }

        var numOps = MathHelper.GetNumericOperations<T>();
        var updates = new Vector<T>(10);
        if (state is not null) WriteLongAsU7Chunks(numOps, updates.AsWritableSpan(), 0, state.AverageUpdates);
        updates = backend.Broadcast(updates, root: 0);
        // The builder averages the student as one parameter group.
        var values = state?.Average is { Length: > 0 } root
            ? root[0]
            : new Vector<T>(InterfaceGuard.Parameterizable(
                _model ?? throw new InvalidOperationException("Streaming training requires a configured model.")).GetParameters().Length);
        average.Load(new[] { backend.Broadcast(values, root: 0) }, ReadLongFromU7Chunks(numOps, updates.AsSpan(), 0));
    }

    /// <summary>The averaged weights of the streaming run's student, which its validation reads, or null when off.</summary>
    private VisionLanguage.EmaTeacher<T>? _studentWeightAverage;

    /// <summary>Sets what the streaming distillation step changes from epoch to epoch, given the epoch in its generation.</summary>
    private Action<int>? _startDistillationEpoch;

    /// <summary>The average of the student's weights that <c>UseEMA</c> asks for, or null when it is off.</summary>
    private static VisionLanguage.EmaTeacher<T>? CreateStudentWeightAverage(
        KnowledgeDistillationOptions<T, TInput, TOutput> kd, IFullModel<T, TInput, TOutput>? student)
    {
        if (!kd.UseEMA) return null;
        if (InterfaceGuard.TryParameterizable(student) is not { } parameters)
            throw new NotSupportedException("UseEMA averages the student's weights; this student does not expose them.");
        return new VisionLanguage.EmaTeacher<T>(
            AiDotNetEngine.Current,
            new (Func<Vector<T>> Read, Action<Vector<T>> Write)[] { (parameters.GetParameters, parameters.SetParameters) },
            kd.EMADecay);
    }

    /// <summary>
    /// Builds the per-batch training step for a streaming run configured with
    /// <see cref="ConfigureKnowledgeDistillation"/>, or returns <c>null</c> when distillation is not configured.
    /// </summary>
    /// <exception cref="NotSupportedException">The student does not expose its gradient.</exception>
    private Func<TInput[], TOutput[], long, (T Loss, int Updates)>? CreateStreamingDistillationStep(
        DistillationTrainingMetrics<T>? componentMetrics,
        out Action? endDistillationSession,
        out StreamingDistillationAccumulator? accumulator,
        int? rolloutSeed = null,
        long rolloutStartBatch = 0,
        StreamingQatSession? streamingQat = null,
        KnowledgeDistillationOptions<T, TInput, TOutput>? generationOptions = null)
    {
        endDistillationSession = null;
        accumulator = null;
        _studentWeightAverage = null;
        _startDistillationEpoch = null;
        if (_configuredDistillationStrategy is not null && _knowledgeDistillationOptions is null)
        {
            _knowledgeDistillationOptions = new KnowledgeDistillationOptions<T, TInput, TOutput>
            {
                Strategy = _configuredDistillationStrategy,
            };
        }

        var kd = generationOptions ?? _knowledgeDistillationOptions;
        if (kd is null)
        {
            return null;
        }

        // Privileged distillation reads the privileged columns of the in-memory training split; a streamed batch has
        // no such split, and a plain distillation step would train the student on the privileged columns too.
        if (kd.PrivilegedTeacher is not null || kd.PrivilegedFeatureCount > 0
            || kd.Strategy is IImitationGapWeightedDistillationStrategy<T>)
        {
            throw new NotSupportedException(
                "Privileged (imitation-gap weighted) distillation runs on in-memory training data; it is not supported "
                + "with a streaming data loader.");
        }

        if (kd.ValidationInputs is not null || kd.ValidationLabels is not null)
        {
            throw new NotSupportedException(
                "KnowledgeDistillationOptions.ValidationInputs and ValidationLabels are read by in-memory distillation "
                + "only. With a streaming data loader, set StreamingTrainingOptions.ValidationLoader instead.");
        }

        var model = _model ?? throw new InvalidOperationException("Streaming training requires a configured model.");
        if (model is not IGradientComputable<T, TInput, TOutput> student)
        {
            throw new NotSupportedException(
                $"ConfigureKnowledgeDistillation requires a gradient-computable student, but model " +
                $"'{model.GetType().Name}' does not implement IGradientComputable<T, TInput, TOutput>. " +
                "Use a neural-network student, or drive distillation manually post-build via " +
                "AiModelResult.KnowledgeDistillationOptions.");
        }

        kd.ValidateTeacherSources();
        var sparseTeacherForward = kd.SparseTeacherForward;
        var (teacherForward, scopedTeacherForward, teacherUsesCompiledPlan) = sparseTeacherForward is null
            ? ResolveTeacherForward(kd)
            : (new Func<Tensor<T>, Tensor<T>>(NoFullWidthTeacher), (Action<Tensor<T>, Action<Tensor<T>>>?)null, false);
        double labelSmoothing = kd.ResolveLabelSmoothing();
        DistillationLossAdapter<T>? lossAdapterSlot = null;
        DistillationLossAdapter<T> AdapterForClasses(int outputClasses)
            => lossAdapterSlot ??= new DistillationLossAdapter<T>(
                DistillationStrategyFactory<T>.ResolveStrategyForOutputWidth(
                    kd.Strategy, kd.Temperature, kd.Alpha,
                    outputClasses: outputClasses,
                    kd.SparseTopK, kd.SparseTopKMinimumClasses))
            {
                ComponentAccumulator = componentMetrics?.Accumulator,
                LabelSmoothing = labelSmoothing,
            };

        var numOps = MathHelper.GetNumericOperations<T>();
        double effectiveLr = _optimizer?.GetOptions()?.InitialLearningRate ?? kd.LearningRate;
        T learningRate = numOps.FromDouble(effectiveLr);
        int maxSubBatchSize = DistillationBatchSize(kd);

        var nnStudent = student as NeuralNetworks.NeuralNetworkBase<T>;
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? tensorGradOptimizer =
            (object?)_optimizer as IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>;
        if (nnStudent is not null && _optimizer is null)
        {
            tensorGradOptimizer = new Optimizers.AdamOptimizer<T, Tensor<T>, Tensor<T>>(
                nnStudent,
                new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    InitialLearningRate = effectiveLr,
                    UseAMSGrad = false,
                });
        }

        var weightAverage = CreateStudentWeightAverage(kd, model);
        _studentWeightAverage = weightAverage;

        // Every check that can refuse the configuration runs before the multi-token heads are attached: attaching them
        // adds layers and forward taps to the caller's student, which only the session's end removes again.
        if (sparseTeacherForward is not null && (nnStudent is null || tensorGradOptimizer is null))
            throw new NotSupportedException(
                "SparseTeacherForward needs a neural-network student trained by a gradient-based optimizer.");
        var featureObjective = AttachFeatureDistillation(kd, student, nnStudent is not null && tensorGradOptimizer is not null);
        if (featureObjective is not null)
            _startDistillationEpoch = epoch => featureObjective.AttentionWeight = kd.AttentionWeightAt(epoch);
        var promptObjective = AttachPromptInTheLoop(kd, student, nnStudent is not null && tensorGradOptimizer is not null);
        // A resumed run restarts the batch count where the saved one stopped, so its rollouts are the uninterrupted
        // run's (each batch's sampling noise is seeded from the seed and the batch index).
        var rollout = kd.EnableOnPolicyRollouts
            ? new OnPolicyRollout<T>(kd.OnPolicyRolloutInterval, kd.OnPolicyRolloutTokens, rolloutSeed, rolloutStartBatch)
            : null;
        var multiTokenObjective = AttachMultiTokenPrediction(kd, student, tensorGradOptimizer is not null);
        IDistillationAuxiliaryObjective<T>? auxiliaryObjective;
        try
        {
            auxiliaryObjective = CompositeDistillationObjective<T>.Combine(multiTokenObjective, featureObjective, promptObjective);
        }
        catch
        {
            // The multi-token heads are already on the student and the completion callback is not registered yet; a
            // failed setup must not leave them (and their taps) attached to the caller's model.
            multiTokenObjective?.Finish(discard: true);
            throw;
        }
        if (nnStudent is not null)
        {
            endDistillationSession = () =>
            {
                nnStudent.EndDistillationTrainingSession();
                if (lossAdapterSlot is not null) lossAdapterSlot.AuxiliaryObjective = null;
                multiTokenObjective?.Finish(kd.DiscardAuxiliaryHeadsOnExport);
            };
        }

        var typedGradOptimizer = _optimizer as IGradientBasedOptimizer<T, TInput, TOutput>;
        bool allowSparsePreExtraction = kd.FreezeTeacher && nnStudent is not null && tensorGradOptimizer is not null;
        bool teacherWarmedUp = false;

        // Runs the teacher over one call's inputs, kd.BatchSize rows at a time, and hands each sub-batch's stacked input,
        // its teacher target and the adapter bound to that sub-batch (labels and any pre-extracted top-K ids) to consume.
        // The sub-batch's targets are released when consume returns.
        // maxSubBatches: a step budget that ends inside this loader batch stops after that many sub-batches (each one
        // optimizer step).
        void ForEachSubBatch(TInput[] inputs, TOutput[] targets, Action<Tensor<T>, Tensor<T>, DistillationLossAdapter<T>> consume,
            long maxSubBatches = long.MaxValue)
        {
            // A frozen sequential teacher with sparse targets runs once over every input of this call, layer by layer
            // (see LayerMajorTeacherTargets); each sub-batch then takes its slice of the targets.
            var layerMajor = kd.TeacherForward is null && sparseTeacherForward is null && inputs.Length > 0 && inputs[0] is Tensor<T>
                ? TryLayerMajorTeacherTargets(
                    kd.TeacherModel, kd.FreezeTeacher, allowSparsePreExtraction, AdapterForClasses,
                    () => TryStackTensorBatch(Array.ConvertAll(inputs, i => i as Tensor<T> ?? throw new NotSupportedException(
                        "Knowledge distillation requires tensor-shaped training data (Tensor<T> inputs).")), out var all) ? all : null,
                    maxSubBatchSize, StudentOutputClasses(nnStudent))
                : null;
            try
            {
                long subBatches = 0;
                for (int start = 0; start < inputs.Length && subBatches < maxSubBatches; start += maxSubBatchSize, subBatches++)
                {
                    int count = Math.Min(maxSubBatchSize, inputs.Length - start);
                    var sampleInputs = new Tensor<T>[count];
                    var sampleTargets = new Tensor<T>[count];
                    for (int j = 0; j < count; j++)
                    {
                        if (inputs[start + j] is not Tensor<T> si || targets[start + j] is not Tensor<T> st)
                        {
                            throw new NotSupportedException(
                                "Knowledge distillation requires tensor-shaped training data (Tensor<T> inputs and " +
                                $"targets); this build supplied {typeof(TInput).Name}/{typeof(TOutput).Name}.");
                        }
                        sampleInputs[j] = si;
                        sampleTargets[j] = st;
                    }

                    Tensor<T> inputBatch = TryStackTensorBatch(sampleInputs, out var stackedInputs) && stackedInputs is not null
                        ? stackedInputs
                        : sampleInputs[0];
                    Tensor<T>? targetBatch = TryStackTensorBatch(sampleTargets, out var stackedTargets) && stackedTargets is not null
                        ? stackedTargets
                        : (count == 1 ? sampleTargets[0] : null);
                    bool onPolicy = rollout?.NextBatchIsRollout() == true;
                    if (onPolicy)
                    {
                        inputBatch = rollout!.RollOut(x => PredictTensor(model, x), inputBatch);
                        targetBatch = null;   // the student's own text has no ground-truth labels
                    }

                    var (effectiveTeacherOutput, lossAdapter, disposeEffectiveTarget, disposableTopIndices) = layerMajor is { } lm && !onPolicy
                        ? SliceLayerMajorTargets(lm, start, count)
                        : sparseTeacherForward is not null
                        ? ExecuteSparseTeacherForward(sparseTeacherForward, AdapterForClasses, inputBatch, StudentOutputClasses(nnStudent))
                        : ExecuteTeacherForDistillationBatch(
                        teacherForward,
                        scopedTeacherForward,
                        teacherUsesCompiledPlan,
                        AdapterForClasses,
                        inputBatch,
                        kd.FreezeTeacher,
                        allowSparsePreExtraction,
                        ref teacherWarmedUp,
                        StudentOutputClasses(nnStudent));

                    try
                    {
                        lossAdapter.CurrentTrueLabel = null;
                        lossAdapter.CurrentTrueLabelIndices = null;
                        lossAdapter.CurrentTrueLabelBatch = targetBatch;
                        var lossTeacherTarget = AsConstantSparseTeacherTargets(effectiveTeacherOutput, lossAdapter);

                        consume(inputBatch, lossTeacherTarget, lossAdapter);
                    }
                    finally
                    {
                        if (disposableTopIndices is not null)
                        {
                            lossAdapter.ClearPreExtractedSparseTeacherTargets();
                            disposableTopIndices.Dispose();
                        }

                        if (disposeEffectiveTarget && !ReferenceEquals(effectiveTeacherOutput, inputBatch))
                        {
                            effectiveTeacherOutput.Dispose();
                        }
                    }
                }

            }
            finally
            {
                if (layerMajor is { } done)
                {
                    done.TopProbs.Dispose();
                    done.TopIndices.Dispose();
                }
            }
        }

        if (nnStudent is not null && tensorGradOptimizer is not null)
        {
            // Gradient accumulation and data-parallel ranks: the sub-batches of several loader batches (or of this
            // rank's shard) become the micro-batches of one optimizer step. Each keeps its own copy of its teacher target,
            // labels and top-K ids, since the per-sub-batch targets are released as soon as the teacher pass moves on.
            var pending = new List<NeuralNetworks.NeuralNetworkBase<T>.DistillationMicroBatch>();
            DistillationLossAdapter<T>? pendingAdapter = null;
            void DisposePending()
            {
                foreach (var mb in pending)
                {
                    mb.TeacherTarget.Dispose();
                    mb.TopIndices?.Dispose();
                }
                pending.Clear();
            }

            accumulator = new StreamingDistillationAccumulator(
                append: (inputs, targets) =>
                {
                    if (inputs.Length == 0) return;
                    ForEachSubBatch(inputs, targets, (inputBatch, effectiveTeacherOutput, lossAdapter) =>
                    {
                        pendingAdapter = lossAdapter;
                        pending.Add(new NeuralNetworks.NeuralNetworkBase<T>.DistillationMicroBatch(
                            inputBatch,
                            effectiveTeacherOutput.Clone(),
                            lossAdapter.CurrentTrueLabelBatch,
                            lossAdapter.PreExtractedTopIndices?.Clone(),
                            lossAdapter.PreExtractedOutputClasses));
                    });
                },
                step: () =>
                {
                    try
                    {
                        // A rank with no samples this step still joins the group update (its adapter is the shared one).
                        var adapter = pendingAdapter ?? AdapterForClasses(StudentOutputClasses(nnStudent));
                        // Each micro-batch's forward rebinds the auxiliary objective to that micro-batch's inputs.
                        adapter.AuxiliaryObjective = auxiliaryObjective;
                        // The accumulated step is one optimizer update: under QAT it runs on fake-quantized weights.
                        T loss = streamingQat is null
                            ? nnStudent.TrainDistillationAccumulated(pending, adapter, tensorGradOptimizer)
                            : streamingQat.RunUpdate(model, () => nnStudent.TrainDistillationAccumulated(pending, adapter, tensorGradOptimizer));
                        weightAverage?.Update();
                        return loss;
                    }
                    finally
                    {
                        DisposePending();
                    }
                },
                discard: DisposePending);
        }

        // Each sub-batch is one optimizer step: the step returns how many it took (at most maxUpdates, the steps left in
        // the budget), so the loop's step count, budget and reporting count optimizer steps, not loader batches.
        return (inputs, targets, maxUpdates) =>
        {
            if (inputs.Length == 0 || maxUpdates <= 0)
            {
                return (numOps.Zero, 0);
            }

            T lossSum = numOps.Zero;
            int lossBatches = 0, updates = 0;
            ForEachSubBatch(inputs, targets, (inputBatch, effectiveTeacherOutput, lossAdapter) =>
            {
                updates++;
                // Each sub-batch is its own optimizer update, so under QAT each starts from freshly fake-quantized
                // weights.
                var qatStep = streamingQat?.BeginStep(model);
                try
                {
                    TrainSubBatch(inputBatch, effectiveTeacherOutput, lossAdapter);
                }
                finally
                {
                    streamingQat?.CommitStep(model, qatStep);
                }

                weightAverage?.Update();
            }, maxUpdates);

            return (lossBatches > 0 ? numOps.Divide(lossSum, numOps.FromDouble(lossBatches)) : numOps.Zero, updates);

            void TrainSubBatch(Tensor<T> inputBatch, Tensor<T> effectiveTeacherOutput, DistillationLossAdapter<T> lossAdapter)
            {
                if (nnStudent is not null && tensorGradOptimizer is not null)
                {
                    // The student's distillation step binds the auxiliary objective to this sub-batch's input.
                    lossAdapter.AuxiliaryObjective = auxiliaryObjective;

                    T stepLoss = nnStudent.TrainDistillationBatch(
                        inputBatch,
                        effectiveTeacherOutput,
                        lossAdapter,
                        tensorGradOptimizer);
                    lossSum = AddLossScalars(lossSum, stepLoss);
                    lossBatches++;
                }
                else
                {
                    var typedInput = (TInput)(object)inputBatch;
                    if (model.Predict(typedInput) is Tensor<T> predictedBatch)
                    {
                        lossSum = AddLossScalars(lossSum, lossAdapter.CalculateBatchLoss(predictedBatch, effectiveTeacherOutput));
                        lossBatches++;
                    }

                    var gradients = student.ComputeGradients(typedInput, (TOutput)(object)effectiveTeacherOutput, lossAdapter);
                    if (typedGradOptimizer is not null)
                    {
                        StepDistilledModel(typedGradOptimizer, model, gradients);
                    }
                    else
                    {
                        student.ApplyGradients(gradients, learningRate);
                    }
                }
            }
        };
    }

    /// <summary>
    /// The streaming distillation step's accumulating form: <see cref="Append"/> buffers a loader batch's sub-batches
    /// (with their teacher targets) as micro-batches, and <see cref="Step"/> takes one optimizer step over all of them.
    /// </summary>
    private sealed class StreamingDistillationAccumulator
    {
        private readonly Action<TInput[], TOutput[]> _append;
        private readonly Func<T> _step;
        private readonly Action _discard;

        internal StreamingDistillationAccumulator(Action<TInput[], TOutput[]> append, Func<T> step, Action discard)
        {
            _append = append;
            _step = step;
            _discard = discard;
        }

        /// <summary>Buffers one loader batch's sub-batches as micro-batches of the next step.</summary>
        internal void Append(TInput[] inputs, TOutput[] targets) => _append(inputs, targets);

        /// <summary>Takes one optimizer step over the buffered micro-batches and returns its mean loss.</summary>
        internal T Step() => _step();

        /// <summary>Drops the buffered micro-batches without a step.</summary>
        internal void Discard() => _discard();
    }

    // Batches whose teacher targets the in-memory loop computes in one layer-major run (the run itself splits them into
    // groups that fit the device).
    private const int LayerMajorGroupBatches = 64;

    /// <summary>
    /// Sparse targets for every sample of a step at once, from a frozen plain <see cref="NeuralNetworks.NeuralNetwork{T}"/>
    /// teacher run layer by layer over all of them (<see cref="LayerMajorTeacherTargets{T}"/>): its weights stream to the
    /// device once per group of samples rather than once per sub-batch, and its head's full output is never held.
    /// Null, and nothing run, unless the teacher is such a network, it is frozen, and the targets would be pre-extracted
    /// sparse top-K targets anyway (the same conditions, and the same targets, as the per-batch path).
    /// </summary>
    private static (Tensor<T> TopProbs, Tensor<int> TopIndices, DistillationLossAdapter<T> Adapter, int TargetClasses)?
        TryLayerMajorTeacherTargets(
            object? teacherModel,
            bool freezeTeacher,
            bool allowSparsePreExtraction,
            Func<int, DistillationLossAdapter<T>> adapterFactory,
            Func<Tensor<T>?> stackInputs,
            int subBatch,
            int studentClasses)
    {
        if (!freezeTeacher || !allowSparsePreExtraction) return null;
        if (LayerMajorTeacherTargets<T>.Runnable(teacherModel) is not { } teacher) return null;
        int teacherClasses = LayerMajorTeacherTargets<T>.OutputClasses(teacher);
        if (teacherClasses <= 0) return null;
        int target = studentClasses > 0 && studentClasses < teacherClasses ? studentClasses : teacherClasses;
        var adapter = adapterFactory(target);
        if (adapter.Strategy is not SparseTopKTailBucketDistillationStrategy<T> { SupportsTensorExecution: true } sparse
            || !(sparse.TopK < target || target < teacherClasses))
            return null;
        if (stackInputs() is not { } all) return null;
        if (LayerMajorTeacherTargets<T>.TryRun(teacher, all, sparse, target, subBatch) is not { } targets) return null;
        return (targets.TopProbs, targets.TopIndices, adapter, target);
    }

    // One sub-batch's slice of layer-major targets, as ExecuteTeacherForDistillationBatch returns its sparse targets: the
    // probabilities as the effective teacher output and the indices set on the adapter, both owned by the caller.
    private static (Tensor<T> EffectiveTeacherTarget, DistillationLossAdapter<T> Adapter, bool DisposeEffectiveTarget,
        Tensor<int>? DisposableTopIndices) SliceLayerMajorTargets(
            (Tensor<T> TopProbs, Tensor<int> TopIndices, DistillationLossAdapter<T> Adapter, int TargetClasses) all,
            int start, int count)
    {
        var engine = AiDotNetEngine.Current;
        var probs = engine.TensorNarrow(all.TopProbs, 0, start, count).Contiguous();
        Tensor<int>? indices = null;
        try
        {
            indices = engine.TensorNarrow(all.TopIndices, 0, start, count).Contiguous();
            all.Adapter.SetPreExtractedSparseTeacherTargets(indices, all.TargetClasses);
            var result = (probs, all.Adapter, true, indices);
            indices = null;
            return result;
        }
        catch
        {
            indices?.Dispose();
            probs.Dispose();
            throw;
        }
    }

    /// <summary>
    /// One batch's targets from <see cref="KnowledgeDistillationOptions{T, TInput, TOutput}.SparseTeacherForward"/>,
    /// returned as <see cref="ExecuteTeacherForDistillationBatch"/> returns extracted sparse targets: the probabilities
    /// as the effective teacher output and the class ids set on the adapter. The tensors are the caller's and are not
    /// disposed.
    /// </summary>
    private static (Tensor<T> EffectiveTeacherTarget, DistillationLossAdapter<T> Adapter, bool DisposeEffectiveTarget,
        Tensor<int>? DisposableTopIndices) ExecuteSparseTeacherForward(
            Func<TInput, (Tensor<T> TopProbabilities, Tensor<int> TopIndices)> sparseTeacherForward,
            Func<int, DistillationLossAdapter<T>> adapterFactory,
            Tensor<T> inputBatch,
            int studentClasses)
    {
        if (studentClasses <= 0)
            throw new NotSupportedException(
                "SparseTeacherForward needs a student whose architecture states its output class count (OutputSize).");
        var adapter = adapterFactory(studentClasses);
        if (adapter.Strategy is not SparseTopKTailBucketDistillationStrategy<T> { SupportsTensorExecution: true })
            throw new InvalidOperationException(
                "SparseTeacherForward needs the sparse top-K tail-bucket distillation strategy, but " +
                $"{adapter.Strategy.GetType().Name} is in use for {studentClasses} classes. Leave Strategy unset with " +
                $"SparseTopKMinimumClasses at most {studentClasses}, or set a SparseTopKTailBucketDistillationStrategy.");

        var (probs, ids) = sparseTeacherForward((TInput)(object)inputBatch);
        if (probs is null || ids is null)
            throw new InvalidOperationException("SparseTeacherForward returned a null probability or class-id tensor.");
        int rows = inputBatch.Rank >= 2 ? inputBatch.Shape[0] : 1;
        int probRows = probs.Rank >= 2 ? probs.Shape[0] : 1;
        int k = probs.Rank >= 1 ? probs.Shape[probs.Rank - 1] : 0;
        if (k < 1 || k > studentClasses || probRows != rows || !probs.Shape.ToArray().SequenceEqual(ids.Shape.ToArray()))
            throw new InvalidOperationException(
                $"SparseTeacherForward must return probabilities and class ids of one shape [{rows}, ..., K] with K in " +
                $"[1, {studentClasses}] for a batch of {rows} rows; got probabilities " +
                $"[{string.Join(",", probs.Shape.ToArray())}] and class ids [{string.Join(",", ids.Shape.ToArray())}].");
        adapter.SetPreExtractedSparseTeacherTargets(ids, studentClasses);
        return (probs, adapter, false, null);
    }

    /// <summary>
    /// The teacher target the student's loss reads. Pre-extracted sparse top-K probabilities (SparseTeacherForward's, or
    /// a frozen teacher's) are constants: they are flattened to the [rows, K] layout the sparse loss reads, under no-grad,
    /// so the loss does not reshape them on the student's tape. A recorded reshape gave the constant targets a gradient
    /// function, and a backward could then treat them as needing a gradient and take its far more expensive path.
    /// Any other target (full-width teacher logits) is returned as it is.
    /// </summary>
    private static Tensor<T> AsConstantSparseTeacherTargets(Tensor<T> target, DistillationLossAdapter<T> adapter)
    {
        if (!adapter.HasPreExtractedSparseTeacherTargets || target.Rank == 2 || target.Length == 0)
            return target;
        int k = target.Rank == 0 ? 1 : target.Shape[target.Rank - 1];
        if (k <= 0 || target.Length % k != 0)
            return target;
        using (new NoGradScope<T>())
            return AiDotNetEngine.Current.Reshape(target, new[] { target.Length / k, k });
    }

    // Stands in for the full-width teacher when SparseTeacherForward supplies the targets; never called.
    private static Tensor<T> NoFullWidthTeacher(Tensor<T> input) =>
        throw new InvalidOperationException("SparseTeacherForward supplies the teacher targets; there is no full-width teacher.");

    /// <summary>
    /// The student's class count (its architecture's output size), or 0 when unknown. A teacher whose output is wider
    /// (a head padded past the shared class set) then has its sparse targets restricted to the student's classes.
    /// </summary>
    private static int StudentOutputClasses(NeuralNetworks.NeuralNetworkBase<T>? student)
        => student?.Architecture is { OutputSize: > 0 } architecture ? architecture.OutputSize : 0;

    /// <summary>
    /// Executes the teacher forward pass (under <see cref="NoGradScope{T}"/> when frozen) and, when sparse Top-K
    /// distillation is active, extracts compact <c>(topProbs, topIndices)</c> immediately so full-vocabulary
    /// teacher logits are recycled before student forward+backward executes.
    /// </summary>
    private static (
        Tensor<T> EffectiveTeacherTarget,
        DistillationLossAdapter<T> Adapter,
        bool DisposeEffectiveTarget,
        Tensor<int>? DisposableTopIndices)
        ExecuteTeacherForDistillationBatch(
        Func<Tensor<T>, Tensor<T>> teacherForward,
        Action<Tensor<T>, Action<Tensor<T>>>? scopedTeacherForward,
        bool teacherUsesCompiledPlan,
        Func<int, DistillationLossAdapter<T>> adapterFactory,
        Tensor<T> inputBatch,
        bool freezeTeacher,
        bool allowSparsePreExtraction,
        ref bool teacherWarmedUp,
        int studentClasses = 0)
    {
        // A teacher wider than the student (an output padded past the shared class set): sparse targets come from the
        // teacher's full-width softmax with indices below the student's width, the excluded mass left to the tail bucket.
        int TargetClasses(int teacherClasses) =>
            studentClasses > 0 && studentClasses < teacherClasses ? studentClasses : teacherClasses;
        // Sparse targets are extracted up front when they are a strict subset of the teacher's classes: either TopK is
        // below the target width, or the teacher is wider than the student. In the second case the full-width logits
        // cannot reach the strategy (its loss requires matching widths), even when TopK covers every student class.
        bool PreExtracts(int topK, int teacherClasses) =>
            topK < TargetClasses(teacherClasses) || TargetClasses(teacherClasses) < teacherClasses;

        if (!freezeTeacher)
        {
            var unFrozenLogits = teacherForward(inputBatch);
            int classes = unFrozenLogits.Shape.Length > 0
                ? unFrozenLogits.Shape[unFrozenLogits.Shape.Length - 1]
                : unFrozenLogits.Length;
            var adapter = adapterFactory(classes);
            adapter.ClearPreExtractedSparseTeacherTargets();
            return (unFrozenLogits, adapter, false, null);
        }

        using var noGrad = new NoGradScope<T>();
        if (teacherUsesCompiledPlan && scopedTeacherForward is not null)
        {
            Tensor<T>? scopedTarget = null;
            DistillationLossAdapter<T>? scopedAdapter = null;
            bool disposeScopedTarget = false;
            Tensor<int>? scopedTopIndices = null;

            bool outerCommitted = false;
            try
            {
                scopedTeacherForward(inputBatch, rawLogits =>
                {
                    int classes = rawLogits.Shape.Length > 0
                        ? rawLogits.Shape[rawLogits.Shape.Length - 1]
                        : rawLogits.Length;
                    var adp = adapterFactory(TargetClasses(classes));
                    scopedAdapter = adp;
                    if (allowSparsePreExtraction
                        && adp.Strategy is SparseTopKTailBucketDistillationStrategy<T> { SupportsTensorExecution: true } sparse
                        && PreExtracts(sparse.TopK, classes))
                    {
                        var (topProbs, topIndices) = sparse.ExtractTopKTargetsTensor(rawLogits, TargetClasses(classes));
                        bool innerCommitted = false;
                        try
                        {
                            adp.SetPreExtractedSparseTeacherTargets(topIndices, TargetClasses(classes));
                            innerCommitted = true;
                        }
                        finally
                        {
                            if (!innerCommitted)
                            {
                                topIndices.Dispose();
                                topProbs.Dispose();
                            }
                        }

                        scopedTarget = topProbs;
                        disposeScopedTarget = true;
                        scopedTopIndices = topIndices;
                        return;
                    }

                    adp.ClearPreExtractedSparseTeacherTargets();
                    scopedTarget = Inference.CompiledNeuralPredictor<T>.ClonePlanOutput(rawLogits);
                    disposeScopedTarget = true;
                });

                outerCommitted = true;
            }
            finally
            {
                if (!outerCommitted)
                {
                    scopedTopIndices?.Dispose();
                    if (disposeScopedTarget && scopedTarget is not null && !ReferenceEquals(scopedTarget, inputBatch))
                    {
                        scopedTarget.Dispose();
                    }
                }
            }

            teacherWarmedUp = true;
            if (scopedTarget is not null && scopedAdapter is not null)
            {
                return (scopedTarget, scopedAdapter, disposeScopedTarget, scopedTopIndices);
            }
        }

        if (!teacherWarmedUp || teacherUsesCompiledPlan)
        {
            bool ownsCompiledLogits = teacherUsesCompiledPlan;
            var directLogits = teacherForward(inputBatch);
            teacherWarmedUp = true;
            bool disposeDirectLogitsOnAbort = ownsCompiledLogits && !ReferenceEquals(directLogits, inputBatch);
            try
            {
                int directClasses = directLogits.Shape.Length > 0
                    ? directLogits.Shape[directLogits.Shape.Length - 1]
                    : directLogits.Length;
                var directAdapter = adapterFactory(TargetClasses(directClasses));
                if (allowSparsePreExtraction
                    && directAdapter.Strategy is SparseTopKTailBucketDistillationStrategy<T> { SupportsTensorExecution: true } directSparse
                    && PreExtracts(directSparse.TopK, directClasses))
                {
                    var (topProbs, topIndices) = directSparse.ExtractTopKTargetsTensor(directLogits, TargetClasses(directClasses));
                    bool sparseCommitted = false;
                    try
                    {
                        if (disposeDirectLogitsOnAbort && !ReferenceEquals(directLogits, topProbs))
                        {
                            directLogits.Dispose();
                        }

                        disposeDirectLogitsOnAbort = false;
                        directAdapter.SetPreExtractedSparseTeacherTargets(topIndices, TargetClasses(directClasses));
                        sparseCommitted = true;
                        return (topProbs, directAdapter, true, topIndices);
                    }
                    finally
                    {
                        if (!sparseCommitted)
                        {
                            topIndices.Dispose();
                            topProbs.Dispose();
                        }
                    }
                }

                directAdapter.ClearPreExtractedSparseTeacherTargets();
                bool callerDisposes = disposeDirectLogitsOnAbort;
                disposeDirectLogitsOnAbort = false;
                return (directLogits, directAdapter, callerDisposes, null);
            }
            finally
            {
                if (disposeDirectLogitsOnAbort)
                {
                    directLogits.Dispose();
                }
            }
        }

        using var teacherScope = TensorScope.Begin();
        var teacherLogits = teacherForward(inputBatch);
        int outClasses = teacherLogits.Shape.Length > 0
            ? teacherLogits.Shape[teacherLogits.Shape.Length - 1]
            : teacherLogits.Length;
        var resolvedAdapter = adapterFactory(TargetClasses(outClasses));
        if (allowSparsePreExtraction
            && resolvedAdapter.Strategy is SparseTopKTailBucketDistillationStrategy<T> { SupportsTensorExecution: true } sparseStrategy
            && PreExtracts(sparseStrategy.TopK, outClasses))
        {
            var (topProbs, topIndices) = sparseStrategy.ExtractTopKTargetsTensor(teacherLogits, TargetClasses(outClasses));
            teacherScope.Keep(topProbs);
            teacherScope.Keep(topIndices);
            bool sparseCommitted = false;
            try
            {
                resolvedAdapter.SetPreExtractedSparseTeacherTargets(topIndices, TargetClasses(outClasses));
                sparseCommitted = true;
                return (topProbs, resolvedAdapter, true, topIndices);
            }
            finally
            {
                if (!sparseCommitted)
                {
                    topIndices.Dispose();
                    topProbs.Dispose();
                }
            }
        }

        teacherScope.Keep(teacherLogits);
        resolvedAdapter.ClearPreExtractedSparseTeacherTargets();
        return (teacherLogits, resolvedAdapter, false, null);
    }
}
