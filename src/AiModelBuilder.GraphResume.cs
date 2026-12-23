using AiDotNet.CheckpointManagement;
using AiDotNet.HyperparameterOptimization;
using AiDotNet.Interfaces;
using AiDotNet.Models.Inputs;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;

namespace AiDotNet;

/// <content>
/// Continues an interrupted training on graphs from its latest checkpoint
/// (<see cref="GraphTrainingOptions.ResumeFromLatestCheckpoint"/>).
/// </content>
public partial class AiModelBuilder<T, TInput, TOutput>
{
    private const string GraphRunFormat = "graph-training-1";

    /// <summary>Where a training on graphs stood when its latest checkpoint was saved.</summary>
    private sealed class SavedGraphRun(
        string checkpointId, CheckpointManager<T, TInput, TOutput> manager, int dataSeed, int epochsDone, int stepsDone,
        SortedDictionary<string, string> settings, byte[] state)
    {
        internal string CheckpointId { get; } = checkpointId;

        internal CheckpointManager<T, TInput, TOutput> Manager { get; } = manager;

        /// <summary>The seed of the split, the order of the batches and the sampling.</summary>
        internal int DataSeed { get; } = dataSeed;

        internal int EpochsDone { get; } = epochsDone;

        internal int StepsDone { get; } = stepsDone;

        internal SortedDictionary<string, string> Settings { get; } = settings;

        /// <summary>The random numbers, the optimizer and the best epoch, as <see cref="WriteGraphRun"/> wrote them.</summary>
        internal byte[] State { get; } = state;
    }

    /// <summary>
    /// Reads where the latest checkpoint stands, or null when resuming is off or nothing has been saved yet.
    /// </summary>
    private SavedGraphRun? FindSavedGraphRun(GraphTrainingOptions options)
    {
        if (!options.ResumeFromLatestCheckpoint) return null;
        const string Option = nameof(GraphTrainingOptions.ResumeFromLatestCheckpoint);
        if (_checkpointManager is null)
            throw new InvalidOperationException($"{Option} needs a checkpoint manager. Set one with {nameof(ConfigureCheckpointManager)}.");
        if (_checkpointManager is not CheckpointManager<T, TInput, TOutput> manager)
        {
            throw new NotSupportedException(
                $"{Option} needs {nameof(CheckpointManager<T, TInput, TOutput>)}, because {ModelName(_checkpointManager)} does not keep the "
                + "state of the training.");
        }

        if (_hyperparameterOptimizer is not null && _hyperparameterSearchSpace is { Parameters.Count: > 0 })
        {
            throw new NotSupportedException(
                $"{Option} continues one training, not a hyperparameter search. Remove {nameof(ConfigureHyperparameterOptimizer)} and set the "
                + "values the search found on the optimizer's options.");
        }

        if (manager.LoadLatestCheckpoint() is not { } latest) return null;
        string id = latest.CheckpointId;
        using var file = manager.OpenTrainingState(id)
            ?? throw new InvalidOperationException(
                $"The latest checkpoint '{id}' does not hold the state of a training on graphs, so it cannot be continued. Use a folder of "
                + $"its own for this training, or turn {Option} off.");
        using var reader = new BinaryReader(file);
        try
        {
            if (reader.ReadString() != GraphRunFormat)
                throw new InvalidDataException($"The latest checkpoint '{id}' was not saved by a training on graphs.");
            string reason = reader.ReadString();
            if (reason.Length > 0)
                throw new NotSupportedException($"The latest checkpoint '{id}' cannot be continued: {reason}.");

            int seed = reader.ReadInt32(), epochs = reader.ReadInt32(), steps = reader.ReadInt32();
            var settings = new SortedDictionary<string, string>(StringComparer.Ordinal);
            for (int count = reader.ReadInt32(); count > 0; count--) settings[reader.ReadString()] = reader.ReadString();
            return new SavedGraphRun(id, manager, seed, epochs, steps, settings, ReadBlock(reader));
        }
        catch (EndOfStreamException ex)
        {
            throw new InvalidDataException($"The latest checkpoint '{id}' is incomplete.", ex);
        }
    }

    /// <summary>
    /// Writes everything that decides how a training goes on. A state that cannot be saved is replaced by the reason, so
    /// that the checkpoint still holds the weights.
    /// </summary>
    private void WriteGraphRun(
        Stream file, GraphTraining training, GraphTrainingRecord record, DirectTrainingRun run, int epochsDone, int stepsDone)
    {
        byte[] state = [];
        string reason = string.Empty;
        try
        {
            state = GraphRunState(training, record, run);
        }
        catch (NotSupportedException ex)
        {
            reason = ex.Message;
            string notice = $"The checkpoints of this training hold its weights, but it cannot be continued from them: {reason}.";
            if (!_trainingNotices.Contains(notice)) _trainingNotices.Add(notice);
        }

        using var writer = new BinaryWriter(file, System.Text.Encoding.UTF8, leaveOpen: true);
        writer.Write(GraphRunFormat);
        writer.Write(reason);
        if (reason.Length > 0) return;
        writer.Write(training.Data.Seed);
        writer.Write(epochsDone);
        writer.Write(stepsDone);
        writer.Write(training.Settings.Count);
        foreach (var setting in training.Settings)
        {
            writer.Write(setting.Key);
            writer.Write(setting.Value);
        }

        WriteBlock(writer, state);
    }

    private byte[] GraphRunState(GraphTraining training, GraphTrainingRecord record, DirectTrainingRun run)
    {
        if (training.Optimizer is not OptimizerBase<T, TInput, TOutput> optimizer)
            throw new NotSupportedException($"{ModelName(training.Optimizer)} cannot save its state");

        using var state = new MemoryStream();
        using var writer = new BinaryWriter(state);
        using (ModelPersistenceGuard.InternalOperation())
        {
            TrainingState<T>.Save(writer, training.Model, optimizer);
            optimizer.SaveRun(writer, (_, _) => throw new NotSupportedException($"{ModelName(optimizer)} is in the middle of a run of its own"));
        }

        run.Save(writer);
        writer.Write(_stoppingLossHistory.Count);
        foreach (T loss in _stoppingLossHistory) SerializationHelper<T>.WriteValue(writer, loss);
        record.SaveHistory(writer);
        writer.Flush();
        return state.ToArray();
    }

    /// <summary>Puts the model, its random numbers, the optimizer and the best epoch back to where the checkpoint was saved.</summary>
    private void ContinueGraphRun(SavedGraphRun saved, GraphTraining training, GraphTrainingRecord record, DirectTrainingRun run)
    {
        RequireSameGraphRun(saved, training);
        if (training.Optimizer is not OptimizerBase<T, TInput, TOutput> optimizer || training.Network is not NeuralNetworkBase<T> network)
            throw new NotSupportedException($"{ModelName(training.Optimizer)} cannot load its state.");

        using var reader = new BinaryReader(new MemoryStream(saved.State));
        bool wasTraining = network.IsTrainingMode;
        using (ModelPersistenceGuard.InternalOperation())
        {
            if (!saved.Manager.RestoreModelState(saved.CheckpointId, network))
                throw new InvalidOperationException($"The latest checkpoint '{saved.CheckpointId}' holds no weights.");
            if (network.IsTrainingMode != wasTraining) network.SetTrainingMode(wasTraining);

            // Loading may build the layers anew, so what belongs to them and to the optimizer comes after the weights.
            TrainingState<T>.Load(reader, network);
            network.InvalidateLayerWeightCaches();
            InstallTrainingOptimizer(network, training.GradientOptimizer);
            optimizer.LoadRun(
                reader, (_, _) => throw new InvalidDataException($"{ModelName(optimizer)} was saved in the middle of a run of its own."),
                new OptimizationInputData<T, TInput, TOutput>());
        }

        run.Load(reader);
        _stoppingLossHistory.Clear();
        for (int count = reader.ReadInt32(); count > 0; count--) _stoppingLossHistory.Add(SerializationHelper<T>.ReadValue(reader));
        record.LoadHistory(reader);
        record.CheckpointId = saved.CheckpointId;

        var ownRandom = PartsWithRandomNumbersOfTheirOwn(network, _graphTrainingOptions).ToList();
        if (ownRandom.Count == 0) return;
        string notice =
            $"The training went on from checkpoint '{saved.CheckpointId}', but its result can differ from that of an uninterrupted training, "
            + $"because a checkpoint cannot hold the random numbers of: {string.Join(", ", ownRandom)}. Set a seed on the layers named here, "
            + "and let a sampler or clusterer of your own take all its random numbers from the generator it is given.";
        _trainingNotices.Add(notice);
        System.Diagnostics.Trace.TraceWarning("[AiDotNet] " + notice);
    }

    /// <summary>
    /// The layers without a seed that draw from random numbers a checkpoint does not hold, and samplers of the user's own,
    /// which may keep a state that is not known here.
    /// </summary>
    private static IEnumerable<string> PartsWithRandomNumbersOfTheirOwn(NeuralNetworkBase<T> network, GraphTrainingOptions? options)
    {
        var seen = new HashSet<ILayer<T>>(TensorReferenceComparer<ILayer<T>>.Instance);
        var pending = new Stack<ILayer<T>>(Enumerable.Reverse(network.Layers));
        var names = new List<string>();
        while (pending.Count > 0)
        {
            var layer = pending.Pop();
            if (!seen.Add(layer)) continue;
            foreach (var part in layer.GetSubLayers()) pending.Push(part);
            bool isOwn = LayerCloning.IsDeclaredOutsideAiDotNet(layer.GetType());
            if (layer is not LayerBase<T> known)
            {
                if (isOwn) names.Add(ModelName(layer));
                continue;
            }

            if (known.RandomSeed is not null || known.StochasticDrawCounter is not null) continue;
            if (isOwn || LayerCloning.RandomStateFields<T>(known.GetType())
                .Any(field => ReferenceEquals(field.GetValue(known), RandomHelper.ThreadSafeRandom)))
            {
                names.Add(ModelName(layer));
            }
        }

        if (options?.CustomSampler is { } sampler) names.Add(ModelName(sampler));
        if (options?.Clusterer is { } clusterer) names.Add(ModelName(clusterer));
        return names.Distinct();
    }

    private static void RequireSameGraphRun(SavedGraphRun saved, GraphTraining training)
    {
        var changed = saved.Settings.Keys.Union(training.Settings.Keys)
            .Where(name => !saved.Settings.TryGetValue(name, out var before) || !training.Settings.TryGetValue(name, out var now) || before != now)
            .ToList();
        if (changed.Count == 0) return;
        const int Named = 5;
        string more = changed.Count > Named ? $" and {changed.Count - Named} more" : string.Empty;
        throw new InvalidOperationException(
            $"The latest checkpoint '{saved.CheckpointId}' belongs to a training with other settings or data, so it cannot be continued exactly. "
            + $"Different: {string.Join(", ", changed.Take(Named))}{more}. Put them back, or use a new checkpoint folder. Only the number of "
            + $"epochs ({nameof(OptimizationAlgorithmOptions<T, TInput, TOutput>.MaxIterations)}) may change.");
    }

    /// <summary>Everything that decides what a training on graphs does, except its length and its first weights.</summary>
    private SortedDictionary<string, string> DescribeGraphRun(GraphTraining training, GraphTrainingOptions options)
    {
        var settings = new SettingsDescription<T>();
        settings.Add("number type", typeof(T));
        settings.Add("model", training.Model.GetType());
        settings.Add("model options", (training.Model as IConfigurableModel<T>)?.GetOptions());
        if (training.Network is NeuralNetworkBase<T> network)
        {
            for (int i = 0; i < network.Layers.Count; i++) settings.Add($"model layer {i}", network.Layers[i].GetType());
        }

        settings.Add("optimizer", training.Optimizer.GetType());
        settings.Add("optimizer options", training.Optimizer.GetOptions());
        settings.Values.Remove($"optimizer options.{nameof(OptimizationAlgorithmOptions<T, TInput, TOutput>.MaxIterations)}");
        settings.Values.Remove($"optimizer options.{nameof(OptimizationAlgorithmOptions<T, TInput, TOutput>.ConfiguredMaxIterations)}");
        settings.Add("graphs in a step", GraphBatchSize);
        settings.Add("loss", _configuredLossFunction);
        settings.Add("credit rule", _creditRule);
        settings.Add("LoRA", _loraConfiguration);
        settings.Add("mixed precision", _mixedPrecisionConfig);
        settings.Add("regularization", _regularization);
        settings.Add("learning rate schedule", _configuredLearningRateScheduler);
        settings.Add("stopping criterion", _configuredStoppingCriterion);

        var graphOptions = new GraphTrainingOptions(options) { ClusterAssignments = null, ResumeFromLatestCheckpoint = false };
        settings.Add("graph training options", graphOptions);
        settings.Add("cluster assignments", options.ClusterAssignments is null ? null : string.Join(",", options.ClusterAssignments));
        training.Data.Describe(settings);
        return settings.Values;
    }

    private static void WriteBlock(BinaryWriter writer, byte[] content)
    {
        writer.Write(content.Length);
        writer.Write(content);
    }

    private static byte[] ReadBlock(BinaryReader reader)
    {
        int length = reader.ReadInt32();
        byte[] content = reader.ReadBytes(length);
        return content.Length == length ? content : throw new EndOfStreamException();
    }
}
