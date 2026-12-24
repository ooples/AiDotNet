using AiDotNet.DistributedTraining;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;

namespace AiDotNet;

/// <content>
/// Training on several processes with data that is held in memory.
/// </content>
public partial class AiModelBuilder<T, TInput, TOutput>
{
    /// <summary>
    /// How the rows of an in-memory build were shared between the processes, or <c>null</c> for one process.
    /// </summary>
    internal string? InMemoryDistributionNote { get; private set; }

    /// <summary>The processes of the running in-memory build, or <c>null</c> when it trains in one.</summary>
    private FailureSharingBackend<T>? _inMemoryProcesses;

    /// <summary>The processes of the running streaming build, or <c>null</c> when it trains in one.</summary>
    private FailureSharingBackend<T>? _streamingProcesses;

    /// <summary>
    /// Runs an in-memory or streaming build. With several processes, an error in one ends the build in all of them.
    /// </summary>
    private async Task<AiModelResult<T, TInput, TOutput>> BuildOnAllProcessesAsync(
        Func<Task<AiModelResult<T, TInput, TOutput>>> build, bool streaming = false)
    {
        var backend = _federatedLearningOptions is null ? ResolveConfiguredBackend() : null;
        if (backend is { IsInitialized: false }) backend.Initialize();
        if (backend is null || backend.WorldSize <= 1) return await build().ConfigureAwait(false);

        var processes = new FailureSharingBackend<T>(backend);
        if (streaming) _streamingProcesses = processes;
        else _inMemoryProcesses = processes;
        try
        {
            var result = await build().ConfigureAwait(false);
            processes.Check();
            return result;
        }
        catch (Exception ex)
        {
            processes.ReportFailure(ex);
            throw;
        }
        finally
        {
            _inMemoryProcesses = null;
            _streamingProcesses = null;
            processes.Shutdown();
        }
    }

    /// <summary>
    /// Refuses distributed settings that this version would ignore, or that would train a different model.
    /// </summary>
    /// <exception cref="NotSupportedException">One or more such settings.</exception>
    private void RejectUnappliedDistributedSettings()
    {
        var refused = new List<string>();
        if (_distributedStrategy is DistributedStrategy.PipelineParallel or DistributedStrategy.TensorParallel)
        {
            refused.Add($"{nameof(DistributedStrategy)}.{_distributedStrategy}: dividing one model between processes does " +
                "not train correctly yet. Use DDP, FSDP, ZeRO1, ZeRO2, ZeRO3 or Hybrid.");
        }

        if (_distributedConfiguration is { } settings)
        {
            var defaults = new ShardingConfiguration<T>(settings.CommunicationBackend);
            var ops = MathHelper.GetNumericOperations<T>();
            if (!settings.AutoSyncGradients)
            {
                refused.Add($"{nameof(settings.AutoSyncGradients)} = false: the processes would train different models.");
            }

            if (settings.EnableGradientCompression)
            {
                refused.Add($"{nameof(settings.EnableGradientCompression)} (which {nameof(ShardingConfiguration<T>.CreateForLowBandwidth)} " +
                    "sets) has no effect yet.");
            }

            if (settings.MinimumParameterGroupSize != defaults.MinimumParameterGroupSize
                && !settings.EnableGradientCompression)
            {
                refused.Add($"{nameof(settings.MinimumParameterGroupSize)} has no effect yet.");
            }

            if (!ops.Equals(settings.LearningRate, defaults.LearningRate))
            {
                refused.Add($"{nameof(settings.LearningRate)} is not used by the builder. Set the learning rate on the optimizer.");
            }

            if (settings.CpuOffloadOptimizer || settings.CpuOffloadGradients || settings.CpuOffloadParams)
            {
                refused.Add($"{nameof(settings.CpuOffloadOptimizer)}, {nameof(settings.CpuOffloadGradients)} and " +
                    $"{nameof(settings.CpuOffloadParams)} have no effect in the builder yet.");
            }

            if (_model is not NeuralNetworkBase<T>
                && (settings.OverlapCommunication != defaults.OverlapCommunication
                    || settings.GradientBucketSizeBytes != defaults.GradientBucketSizeBytes))
            {
                refused.Add($"{nameof(settings.OverlapCommunication)} and {nameof(settings.GradientBucketSizeBytes)} only " +
                    "affect neural networks.");
            }
        }

        ThrowIfRefused(refused, "These distributed training settings are not supported by the builder. Remove them:");
    }

    /// <summary>Refuses what an in-memory build cannot train the same way on every process.</summary>
    private void RejectInMemoryTrainersOnMultipleProcesses(ICommunicationBackend<T>? processes)
    {
        if (_model is IShardedModel<T, TInput, TOutput> || _optimizer is IShardedOptimizer<T, TInput, TOutput>)
        {
            throw new NotSupportedException(
                "The builder wraps the model and the optimizer for distributed training itself. Pass the plain model and " +
                $"optimizer, and choose the strategy with {nameof(ConfigureDistributedTraining)}.");
        }

        if (processes is null) return;
        RejectUnsynchronizedTrainersOnMultipleRanks(processes);
        var refused = new List<string>();
        var optimizerLoss = (_optimizer as GradientBasedOptimizerBase<T, TInput, TOutput>)?.CurrentLossFunction;
        var coupled = new[] { _configuredLossFunction, optimizerLoss, _model?.DefaultLossFunction }
            .OfType<LossFunctions.LossFunctionBase<T>>().FirstOrDefault(loss => loss.CouplesRows);
        if (processes.WorldSize > 1 && coupled is not null)
            refused.Add($"{coupled.GetType().Name} couples rows across processes. Use one process or a per-row loss.");

        if (_model is null or IAutoMLModel<T, TInput, TOutput>)
        {
            refused.Add("AutoML: each process would choose its own model. Choose one with ConfigureModel.");
        }

        if (_knowledgeDistillationOptions is not null || _configuredDistillationStrategy is not null)
        {
            refused.Add($"{nameof(ConfigureKnowledgeDistillation)}: use a streaming data loader, which supports it for " +
                "neural networks.");
        }

        if (_uncertaintyQuantificationOptions is { Enabled: true, Method: UncertaintyQuantificationMethod.DeepEnsemble })
        {
            refused.Add($"{nameof(UncertaintyQuantificationMethod)}.{nameof(UncertaintyQuantificationMethod.DeepEnsemble)}: " +
                "each process would train other members.");
        }

        if (_continualLearningEnabled) refused.Add(nameof(ConfigureContinualLearning));
        if (_imageDataLoader is not null) refused.Add("An image data loader.");
        if (ConfiguredRowData() is not null) refused.Add("Training row data.");
        if (_optimizer is not null and not GradientBasedOptimizerBase<T, TInput, TOutput>
            && _model is not null && !UseDirectTrainingPath(_model)
            && _model is not IDirectFitModel { FitsInTrain: true })
        {
            refused.Add($"{_optimizer.GetType().Name}: only gradient-based optimizers can share their work.");
        }

        ThrowIfRefused(refused, $"In-memory training on {processes.WorldSize} processes does not support:");
    }

    private static void ThrowIfRefused(IReadOnlyList<string> refused, string heading)
    {
        if (refused.Count == 0) return;
        throw new NotSupportedException(
            heading + Environment.NewLine + string.Join(Environment.NewLine, refused.Select(reason => " - " + reason)));
    }

    /// <summary>
    /// Gives every process the same rows: rows that are already the same everywhere stay as they are, and rows that
    /// differ are joined in the order of the processes.
    /// </summary>
    /// <remarks>
    /// After this, every process prepares, splits and scores the same data and only the training work is divided. Every
    /// process therefore holds the rows of all others in memory; data that must stay apart, or does not fit, belongs in a
    /// streaming loader.
    /// </remarks>
    /// <exception cref="InvalidOperationException">
    /// Only some of the processes hold the same rows, or they hold the same rows in a different order.
    /// </exception>
    private (TInput X, TOutput Y) ShareInMemoryRows(ICommunicationBackend<T>? processes, TInput x, TOutput y)
    {
        InMemoryDistributionNote = null;
        if (processes is null) return (x, y);

        var features = ShareableRows.Read(x);
        var targets = ShareableRows.Read(y);
        bool readable = features is not null && targets is not null && features.Rows == targets.Rows && features.Rows > 0;
        if (CollectiveValues<T>.Any(processes, !readable))
        {
            throw new NotSupportedException(
                $"In-memory training on several processes needs the same number of feature and target rows, in matrices, " +
                $"vectors or tensors; process {processes.Rank} holds {typeof(TInput).Name} features and " +
                $"{typeof(TOutput).Name} targets.");
        }

        if (features is null || targets is null) return (x, y);

        long shape = CollectiveValues<T>.Combine(features.RowShapeHash, targets.RowShapeHash);
        if (!CollectiveValues<T>.AllEqual(processes, shape))
        {
            throw new InvalidOperationException(
                "The processes hold data with different columns or shapes. Load data with the same columns on every process.");
        }

        long[] rowHashes = RowHashes(features, targets);
        long[] ordered = CollectiveValues<T>.GatherLongs(
            processes, rowHashes.Aggregate((long)rowHashes.Length, CollectiveValues<T>.Combine));
        long[] unordered = CollectiveValues<T>.GatherLongs(
            processes, rowHashes.Aggregate((long)rowHashes.Length, (sum, hash) => unchecked(sum + hash)));
        long[] counts = CollectiveValues<T>.GatherLongs(processes, features.Rows);
        if (ordered.All(hash => hash == ordered[0]))
        {
            NoteDistribution(
                $"All {processes.WorldSize} processes loaded the same {features.Rows} rows, so each trains on its share of them.");
            return (x, y);
        }

        if (unordered.Distinct().Count() < unordered.Length)
        {
            throw new InvalidOperationException(
                "Some processes hold the same rows and others do not, or the same rows are in a different order, so it is " +
                "unclear which rows belong together. Load the same rows in the same order on every process, or different " +
                $"rows on each. Rows per process: {string.Join(", ", counts)}.");
        }

        if (_model is SurvivalAnalysis.SurvivalModelBase<T> { HasSuppliedEvents: true }
            or CausalInference.CausalModelBase<T> { HasSuppliedTreatment: true })
        {
            throw new NotSupportedException(
                "The processes hold different rows, and the events or treatments that belong to the rows cannot be joined. " +
                "Load all rows on every process.");
        }

        var joinedFeatures = features.Join(processes, counts);
        var joinedTargets = targets.Join(processes, counts);
        int repeated = CountRowsOnSeveralProcesses(joinedFeatures, joinedTargets, counts);
        NoteDistribution(
            $"The {processes.WorldSize} processes loaded different rows ({string.Join(", ", counts)}). Their {joinedFeatures.Rows} " +
            "rows were joined on every process, and each trains on its share of them." +
            (repeated == 0 ? string.Empty
                : $" {repeated} rows occur on more than one process; if a process loaded rows of another by mistake, they count twice."));
        return ((TInput)joinedFeatures.ToData(), (TOutput)joinedTargets.ToData());
    }

    private void NoteDistribution(string note)
    {
        InMemoryDistributionNote = note;
        System.Diagnostics.Trace.TraceInformation("[AiDotNet] " + note);
    }

    private static long[] RowHashes(ShareableRows features, ShareableRows targets)
    {
        var hashes = new long[features.Rows];
        for (int row = 0; row < hashes.Length; row++) hashes[row] = targets.HashRow(row, features.HashRow(row, 1));
        return hashes;
    }

    private static int CountRowsOnSeveralProcesses(ShareableRows features, ShareableRows targets, long[] counts)
    {
        long[] hashes = RowHashes(features, targets);
        var firstOwner = new Dictionary<long, int>();
        int repeated = 0, row = 0;
        for (int process = 0; process < counts.Length; process++)
        {
            for (long i = 0; i < counts[process]; i++, row++)
            {
                if (!firstOwner.TryGetValue(hashes[row], out int owner)) firstOwner[hashes[row]] = process;
                else if (owner != process) repeated++;
            }
        }

        return repeated;
    }

    /// <summary>
    /// Fails on every process when a preparation step or the split gave them different rows, because they could not
    /// divide the batches then.
    /// </summary>
    private static void RequireSamePreparedRows(
        ICommunicationBackend<T>? processes, TInput? xTrain, TOutput? yTrain, TInput? xValidation, TOutput? yValidation)
    {
        if (processes is null) return;
        long hash = 1;
        foreach (var part in new[]
        {
            ShareableRows.Read(xTrain), ShareableRows.Read(yTrain), ShareableRows.Read(xValidation), ShareableRows.Read(yValidation),
        })
        {
            hash = CollectiveValues<T>.Combine(hash, part?.Hash() ?? 0);
        }

        if (CollectiveValues<T>.AllEqual(processes, hash)) return;
        throw new InvalidOperationException(
            "The data preparation, preprocessing or split gave the processes different rows. Give every random step a seed.");
    }

    /// <summary>
    /// Connects <paramref name="optimizer"/> with the other processes until the result is disposed; <c>null</c> when the
    /// model fits completely by itself, which every process then does on all rows.
    /// </summary>
    private DataParallelRun<T, TInput, TOutput>? ConnectOptimizer(
        ICommunicationBackend<T>? processes, IOptimizer<T, TInput, TOutput> optimizer, bool fitsInTrain)
    {
        if (processes is null || fitsInTrain || _model is null || UseDirectTrainingPath(_model)
            || optimizer is not GradientBasedOptimizerBase<T, TInput, TOutput> gradient)
        {
            return null;
        }

        ConfigureStochasticStreams(processes, null);
        var run = new DataParallelRun<T, TInput, TOutput>(processes, _distributedStrategy, _distributedConfiguration);
        run.Connect(gradient);
        return run;
    }

    /// <summary>
    /// Gives every process process 0's starting weights before copies of the untrained model are made. A model without
    /// weights yet gets them from process 0 when its training starts.
    /// </summary>
    private static void ShareStartingWeights(ICommunicationBackend<T>? processes, IFullModel<T, TInput, TOutput> model)
    {
        if (processes is null) return;
        var parameterizable = InterfaceGuard.TryParameterizable(model);
        Vector<T> weights = parameterizable?.GetParameters() ?? new Vector<T>(0);
        if (!CollectiveValues<T>.AllEqual(processes, weights.Length) || weights.Length == 0
            || CollectiveValues<T>.AllEqual(processes, CollectiveValues<T>.Fingerprint(weights.AsSpan())))
        {
            return;
        }

        Vector<T> first = processes.Broadcast(weights, root: 0);
        if (processes.Rank != 0) parameterizable?.SetParameters(first);
    }

    /// <summary>
    /// Gives every process process 0's trained model, for models that each process fitted by itself and for training
    /// stages with random steps of their own. Models that are already the same are left alone.
    /// </summary>
    private static void ShareTrainedModel(
        ICommunicationBackend<T>? processes, IFullModel<T, TInput, TOutput>? model, bool trainedTogether)
    {
        if (processes is null) return;
        if (CollectiveValues<T>.Any(processes, model is null))
        {
            throw new InvalidOperationException("A process has no trained model.");
        }

        if (model is null) return;
        if (trainedTogether && InterfaceGuard.TryParameterizable(model) is { } trained
            && CollectiveValues<T>.AllEqual(processes, CollectiveValues<T>.Fingerprint(trained.GetParameters().AsSpan())))
        {
            return;
        }

        using var internalCopy = ModelPersistenceGuard.InternalOperation();
        byte[] first = BroadcastByteArray(processes, processes.Rank == 0 ? model.Serialize() : null, root: 0);
        if (processes.Rank != 0) model.Deserialize(first);
    }

    /// <summary>The trained model as the sharded model of the configured strategy.</summary>
    private IFullModel<T, TInput, TOutput>? WrapInMemoryModel(IFullModel<T, TInput, TOutput>? model)
        => model is null || InterfaceGuard.TryParameterizable(model) is null
            || (_distributedBackend is null && _distributedConfiguration is null)
            ? model
            : WrapStreamingModelForDistributed(model, ResolveConfiguredBackend());

    /// <summary>The rows of a matrix, vector or tensor as one block of values.</summary>
    private sealed class ShareableRows
    {
        private readonly Func<int, Vector<T>, object> _build;
        private readonly Vector<T> _values;

        private ShareableRows(int rows, long rowShapeHash, Vector<T> values, Func<int, Vector<T>, object> build)
        {
            Rows = rows;
            RowShapeHash = rowShapeHash;
            _values = values;
            _build = build;
        }

        public int Rows { get; }

        public long RowShapeHash { get; }

        private int RowLength => Rows == 0 ? 0 : _values.Length / Rows;

        public static ShareableRows? Read(object? data)
        {
            switch (data)
            {
                case Vector<T> vector:
                    return new ShareableRows(vector.Length, 1, vector, (_, values) => values);
                case Matrix<T> matrix:
                    int columns = matrix.Columns;
                    return new ShareableRows(
                        matrix.Rows, CollectiveValues<T>.Combine(2, columns), new Vector<T>(matrix.AsSpan().ToArray()),
                        (rows, values) =>
                        {
                            var result = new Matrix<T>(rows, columns);
                            values.AsSpan().CopyTo(result.AsWritableSpan());
                            return result;
                        });
                case Tensor<T> tensor when tensor.Rank >= 1:
                    int[] shape = tensor.Shape.ToArray();
                    long hash = shape.Skip(1).Aggregate(3L, (sum, size) => CollectiveValues<T>.Combine(sum, size));
                    return new ShareableRows(shape[0], hash, tensor.ToVector(), (rows, values) =>
                    {
                        var joined = (int[])shape.Clone();
                        joined[0] = rows;
                        return new Tensor<T>(joined, values);
                    });
                default:
                    return null;
            }
        }

        public long HashRow(int row, long seed)
            => CollectiveValues<T>.Fingerprint(_values.AsSpan().Slice(row * RowLength, RowLength), seed);

        public long Hash() => CollectiveValues<T>.Fingerprint(_values.AsSpan(), CollectiveValues<T>.Combine(RowShapeHash, Rows));

        public ShareableRows Join(ICommunicationBackend<T> processes, long[] counts)
        {
            int rows = checked((int)counts.Sum());
            var joined = new Vector<T>(checked(rows * RowLength));
            int offset = 0;
            for (int process = 0; process < counts.Length; process++)
            {
                int length = checked((int)counts[process] * RowLength);
                Vector<T> part = processes.Broadcast(
                    process == processes.Rank ? _values : new Vector<T>(length), process);
                part.AsSpan().CopyTo(joined.AsWritableSpan().Slice(offset, length));
                offset += length;
            }

            return new ShareableRows(rows, RowShapeHash, joined, _build);
        }

        public object ToData() => _build(Rows, _values);
    }
}
