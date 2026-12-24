using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using Newtonsoft.Json;

namespace AiDotNet.CheckpointManagement;

/// <summary>
/// Implementation of checkpoint management for saving and restoring training state.
/// </summary>
/// <remarks>
/// <b>For Beginners:</b> This manages checkpoints (save points) of your model training,
/// allowing you to save progress, resume training, and keep track of the best models.
/// </remarks>
/// <typeparam name="T">The numeric data type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type for models.</typeparam>
/// <typeparam name="TOutput">The output data type for models.</typeparam>
public class CheckpointManager<T, TInput, TOutput> : CheckpointManagerBase<T, TInput, TOutput>
{
    private readonly Dictionary<string, CheckpointMetadata<T>> _checkpoints;

    /// <summary>
    /// Initializes a new instance of the CheckpointManager class.
    /// </summary>
    /// <param name="checkpointDirectory">Directory to store checkpoints. Defaults to "./checkpoints".</param>
    public CheckpointManager(string? checkpointDirectory = null) : base(checkpointDirectory)
    {
        _checkpoints = new Dictionary<string, CheckpointMetadata<T>>();

        // Load existing checkpoints
        LoadExistingCheckpoints();
    }

    /// <summary>
    /// Suffix for the sidecar file that holds the model's own <see cref="ICheckpointableModel"/>
    /// state next to the checkpoint JSON. The JSON only round-trips the model as an untyped JSON
    /// object (models are not JSON-round-trippable); this sidecar is what <see cref="RestoreModelState(string, ICheckpointableModel)"/>
    /// reads to bring a real, typed model back to the exact saved state.
    /// </summary>
    private const string StateSuffix = ".state";
    private const string OptimizerSuffix = ".optim";

    /// <summary>
    /// The sidecar of a fused-plan optimizer state too large for the optimizer payload (one array), written only when
    /// a checkpoint has one.
    /// </summary>
    private const string FusedOptimizerSuffix = ".optfused";

    /// <summary>The sidecar of the training run's own state.</summary>
    private const string TrainingSuffix = ".train";

    /// <summary>Opens the training state written with a checkpoint, or null when it has none.</summary>
    internal Stream? OpenTrainingState(string checkpointId)
    {
        lock (SyncLock)
        {
            if (!_checkpoints.TryGetValue(checkpointId, out var metadata) || metadata.FilePath == null) return null;
            var path = metadata.FilePath + TrainingSuffix;
            if (!File.Exists(path)) return null;
            ValidatePathWithinDirectory(path, CheckpointDirectory);
            return File.OpenRead(path);
        }
    }

    private static void WriteJsonFile(object value, Stream file)
    {
        using var text = new StreamWriter(file, new System.Text.UTF8Encoding(encoderShouldEmitUTF8Identifier: false), 1024, leaveOpen: true);
        using var json = new JsonTextWriter(text);
        JsonSerializer.Create(JsonSettings).Serialize(json, value);
    }

    private static TResult? ReadJsonFile<TResult>(string path) where TResult : class
    {
        using var text = File.OpenText(path);
        using var json = new JsonTextReader(text);
        return JsonSerializer.Create(JsonSettings).Deserialize<TResult>(json);
    }

    /// <summary>
    /// Saves a checkpoint of the current training state.
    /// </summary>
    public override string SaveCheckpoint<TMetadata>(
        IModel<TInput, TOutput, TMetadata> model,
        IOptimizer<T, TInput, TOutput> optimizer,
        int epoch,
        int step,
        Dictionary<string, T> metrics,
        Dictionary<string, object>? metadata = null)
    {
        if (model == null)
            throw new ArgumentNullException(nameof(model));

        if (optimizer == null)
            throw new ArgumentNullException(nameof(optimizer));

        return Save(new Checkpoint<T, TInput, TOutput>(model, optimizer, epoch, step, metrics, metadata), model);
    }

    // Keep the writer local to the save: independent runs may share this manager.
    internal string SaveWithTrainingState<TMetadata>(
        IModel<TInput, TOutput, TMetadata> model, IOptimizer<T, TInput, TOutput> optimizer,
        int epoch, int step, Dictionary<string, T> metrics, Dictionary<string, object>? metadata, Action<Stream> writer)
        where TMetadata : class
        => Save(new Checkpoint<T, TInput, TOutput>(model, optimizer, epoch, step, metrics, metadata), model, writer);

    /// <summary>
    /// Saves a model that keeps its optimizer state itself, such as a reinforcement learning agent, which trains several
    /// networks with an optimizer each.
    /// </summary>
    internal string SaveModelCheckpoint(ICheckpointableModel model, int epoch, int step, Dictionary<string, T> metrics,
        Action<Stream>? trainingState = null)
    {
        if (model == null)
            throw new ArgumentNullException(nameof(model));

        // The state goes into its own file, so the JSON names the model's type and does not repeat its fields.
        return Save(
            new Checkpoint<T, TInput, TOutput>(model.GetType().Name, new Dictionary<string, object>(), null, epoch, step, metrics), model, trainingState);
    }

    private string Save(Checkpoint<T, TInput, TOutput> checkpoint, object model, Action<Stream>? trainingState = null)
    {
        lock (SyncLock)
        {
            var checkpointPath = GetCheckpointFilePath(checkpoint.CheckpointId);

            // Stage all payloads, then publish the JSON last. File.Move never overwrites an
            // existing checkpoint; rollback owns only files created by this attempt.
            var stagedPath = checkpointPath + "." + Guid.NewGuid().ToString("N") + ".tmp";
            var ownedPaths = new List<string>();
            try
            {
                void Stage(string suffix, Action<Stream> write)
                {
                    var path = stagedPath + suffix;
                    using var stream = new FileStream(path, FileMode.CreateNew, FileAccess.Write);
                    ownedPaths.Add(path);
                    write(stream);
                }

                void Publish(string suffix)
                {
                    var destination = checkpointPath + suffix;
                    File.Move(stagedPath + suffix, destination);
                    ownedPaths.Add(destination);
                }

                if (checkpoint.OptimizerData.Length > 0)
                {
                    Stage(OptimizerSuffix, stream => stream.Write(checkpoint.OptimizerData, 0, checkpoint.OptimizerData.Length));
                    checkpoint.OptimizerDataInSidecar = true;
                }
                // Optimizer state blocks too large for the payload (fused-plan state, eager moments, or both), one after
                // another in block order; the JSON records their lengths.
                var outOfBandBlocks = checkpoint.OutOfBandOptimizerBlocks;
                bool hasOutOfBandBlocks = outOfBandBlocks is { Count: > 0 };
                if (outOfBandBlocks is { Count: > 0 })
                    Stage(FusedOptimizerSuffix, stream =>
                    {
                        foreach (var block in outOfBandBlocks)
                            block.CopyTo(stream);
                    });
                if (model is ICheckpointableModel checkpointable)
                    Stage(StateSuffix, checkpointable.SaveState);
                if (trainingState is not null)
                    Stage(TrainingSuffix, trainingState);
                Stage(string.Empty, stream => WriteJsonFile(checkpoint, stream));

                if (checkpoint.OptimizerDataInSidecar)
                    Publish(OptimizerSuffix);
                if (hasOutOfBandBlocks)
                    Publish(FusedOptimizerSuffix);
                if (model is ICheckpointableModel)
                    Publish(StateSuffix);
                if (trainingState is not null)
                    Publish(TrainingSuffix);
                Publish(string.Empty);
            }
            catch
            {
                foreach (var path in ownedPaths)
                {
                    try { File.Delete(path); }
                    catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
                    {
                        System.Diagnostics.Trace.TraceWarning($"[CheckpointManager] Failed to roll back '{path}': {ex}");
                    }
                }
                throw;
            }

            checkpoint.FilePath = checkpointPath;

            // Store metadata
            var checkpointMetadata = new CheckpointMetadata<T>
            {
                CheckpointId = checkpoint.CheckpointId,
                Epoch = checkpoint.Epoch,
                Step = checkpoint.Step,
                Metrics = new Dictionary<string, T>(checkpoint.Metrics),
                CreatedAt = checkpoint.CreatedAt,
                FilePath = checkpointPath,
                FileSizeBytes = new FileInfo(checkpointPath).Length
            };

            _checkpoints[checkpoint.CheckpointId] = checkpointMetadata;

            // Auto-cleanup if configured
            if (AutoConfig != null && AutoConfig.KeepLast > 0)
            {
                CleanupOldCheckpoints(AutoConfig.KeepLast);
            }

            return checkpoint.CheckpointId;
        }
    }

    /// <summary>
    /// Loads a checkpoint and restores the training state.
    /// </summary>
    public override Checkpoint<T, TInput, TOutput> LoadCheckpoint(string checkpointId)
    {
        lock (SyncLock)
        {
            if (!_checkpoints.TryGetValue(checkpointId, out var metadata))
                throw new ArgumentException($"Checkpoint with ID '{checkpointId}' not found.", nameof(checkpointId));

            if (metadata.FilePath == null || !File.Exists(metadata.FilePath))
                throw new FileNotFoundException($"Checkpoint file not found: {metadata.FilePath}");

            // Validate the path is within the checkpoint directory
            ValidatePathWithinDirectory(metadata.FilePath, CheckpointDirectory);

            var checkpoint = ReadJsonFile<Checkpoint<T, TInput, TOutput>>(metadata.FilePath);

            if (checkpoint == null)
                throw new InvalidOperationException($"Failed to deserialize checkpoint: {checkpointId}");

            if (checkpoint.OptimizerDataInSidecar)
            {
                // A checkpoint whose optimizer file is gone must not resume with fresh moments as if nothing were lost.
                var optimizerPath = metadata.FilePath + OptimizerSuffix;
                ValidatePathWithinDirectory(optimizerPath, CheckpointDirectory);
                if (!File.Exists(optimizerPath))
                    throw new FileNotFoundException(
                        $"Checkpoint '{checkpointId}' keeps its optimizer state in '{optimizerPath}', which is missing.",
                        optimizerPath);
                checkpoint.OptimizerData = File.ReadAllBytes(optimizerPath);
                if (checkpoint.OptimizerState is null
                    || !checkpoint.OptimizerState.TryGetValue("SerializedStateLengthBytes", out var savedLength)
                    || savedLength is null
                    || !long.TryParse(Convert.ToString(savedLength, System.Globalization.CultureInfo.InvariantCulture),
                        System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out var expectedLength)
                    || expectedLength != checkpoint.OptimizerData.LongLength)
                    throw new InvalidDataException($"Checkpoint '{checkpointId}' has an invalid optimizer sidecar length.");
            }

            if (checkpoint.OptimizerState is not null
                && checkpoint.OptimizerState.TryGetValue(Checkpoint<T, TInput, TOutput>.OutOfBandFusedStateLengthKey, out var fusedLengthValue))
            {
                // The optimizer state blocks that did not fit in the optimizer payload: without them the restore would
                // refuse, so a missing or short file fails here, naming the file.
                var fusedPath = metadata.FilePath + FusedOptimizerSuffix;
                ValidatePathWithinDirectory(fusedPath, CheckpointDirectory);
                if (fusedLengthValue is null
                    || !long.TryParse(Convert.ToString(fusedLengthValue, System.Globalization.CultureInfo.InvariantCulture),
                        System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out var fusedLength))
                    throw new InvalidDataException($"Checkpoint '{checkpointId}' has an invalid fused optimizer state length.");
                if (!File.Exists(fusedPath))
                    throw new FileNotFoundException(
                        $"Checkpoint '{checkpointId}' keeps its fused optimizer state in '{fusedPath}', which is missing.",
                        fusedPath);
                using var fusedFile = new FileStream(fusedPath, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20);
                if (fusedFile.Length != fusedLength)
                    throw new InvalidDataException(
                        $"Checkpoint '{checkpointId}' fused optimizer state is {fusedFile.Length} bytes; {fusedLength} were saved.");
                var blockLengths = ReadOutOfBandBlockLengths(checkpoint.OptimizerState, fusedLength, checkpointId);
                var blocks = new AiDotNet.Optimizers.FusedPlanStateBuffer[blockLengths.Length];
                for (int i = 0; i < blocks.Length; i++)
                    blocks[i] = AiDotNet.Optimizers.FusedPlanStateBuffer.ReadFrom(fusedFile, blockLengths[i]);
                checkpoint.OutOfBandOptimizerBlocks = blocks;
            }

            return checkpoint;
        }
    }

    /// <summary>
    /// The length of each out-of-band optimizer block in a sidecar of <paramref name="totalLength"/> bytes: the recorded
    /// list when the checkpoint has several blocks, or one block of the whole length (every checkpoint written before
    /// blocks could be several, and every one with a single block).
    /// </summary>
    private static long[] ReadOutOfBandBlockLengths(Dictionary<string, object> optimizerState, long totalLength, string checkpointId)
    {
        if (!optimizerState.TryGetValue(Checkpoint<T, TInput, TOutput>.OutOfBandBlockLengthsKey, out var listValue))
            return new[] { totalLength };

        var text = listValue is null ? null : Convert.ToString(listValue, System.Globalization.CultureInfo.InvariantCulture);
        if (text is null || text.Length == 0)
            throw new InvalidDataException($"Checkpoint '{checkpointId}' has an invalid out-of-band optimizer block list.");
        var parts = text.Split(',');
        var lengths = new long[parts.Length];
        long sum = 0;
        for (int i = 0; i < parts.Length; i++)
        {
            if (!long.TryParse(parts[i], System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out lengths[i])
                || lengths[i] > totalLength - sum)
                throw new InvalidDataException($"Checkpoint '{checkpointId}' has an invalid out-of-band optimizer block list.");
            sum += lengths[i];
        }
        if (sum != totalLength)
            throw new InvalidDataException(
                $"Checkpoint '{checkpointId}' out-of-band optimizer blocks add up to {sum} bytes; the sidecar holds {totalLength}.");
        return lengths;
    }

    /// <summary>
    /// Loads the most recent checkpoint.
    /// </summary>
    public override Checkpoint<T, TInput, TOutput>? LoadLatestCheckpoint()
    {
        lock (SyncLock)
        {
            var latest = _checkpoints.Values
                .OrderByDescending(c => c.CreatedAt)
                .FirstOrDefault();

            return latest != null ? LoadCheckpoint(latest.CheckpointId) : null;
        }
    }

    /// <summary>
    /// Restores a checkpoint's saved model state into <paramref name="target"/> — a live model of
    /// the matching type — via the <see cref="ICheckpointableModel"/> contract. This is the TYPED
    /// counterpart to <see cref="LoadCheckpoint"/>, whose <c>Model</c> deserializes only to an
    /// un-rehydrated JSON object. After a successful call, <paramref name="target"/> is at the exact
    /// state that was saved (parameters + configuration), so it reproduces the checkpointed model's
    /// predictions.
    /// </summary>
    /// <param name="checkpointId">The checkpoint to restore from.</param>
    /// <param name="target">A model instance (matching architecture) to load the state into.</param>
    /// <returns>
    /// <c>true</c> if the state was restored; <c>false</c> if the checkpoint has no saved-state
    /// sidecar (e.g. a legacy checkpoint written before this feature).
    /// </returns>
    public bool RestoreModelState(string checkpointId, ICheckpointableModel target)
    {
        if (target == null)
            throw new ArgumentNullException(nameof(target));

        lock (SyncLock)
        {
            if (!_checkpoints.TryGetValue(checkpointId, out var metadata) || metadata.FilePath == null)
                throw new ArgumentException($"Checkpoint with ID '{checkpointId}' not found.", nameof(checkpointId));

            var statePath = metadata.FilePath + StateSuffix;
            if (!File.Exists(statePath))
                return false;

            ValidatePathWithinDirectory(statePath, CheckpointDirectory);
            using var stateStream = File.OpenRead(statePath);
            target.LoadState(stateStream);
            return true;
        }
    }

    /// <summary>
    /// Restores the most recent checkpoint's saved model state into <paramref name="target"/>.
    /// This is the typed resume counterpart to <see cref="LoadLatestCheckpoint"/>.
    /// </summary>
    /// <param name="target">A model instance (matching architecture) to load the state into.</param>
    /// <returns>
    /// <c>true</c> if the latest checkpoint's state was restored; <c>false</c> if there are no
    /// checkpoints, or the latest one has no saved-state sidecar.
    /// </returns>
    public bool RestoreLatestModelState(ICheckpointableModel target)
    {
        if (target == null)
            throw new ArgumentNullException(nameof(target));

        lock (SyncLock)
        {
            var latest = _checkpoints.Values
                .OrderByDescending(c => c.CreatedAt)
                .FirstOrDefault();

            return latest != null && RestoreModelState(latest.CheckpointId, target);
        }
    }

    /// <summary>
    /// Loads the checkpoint with the best metric value.
    /// </summary>
    public override Checkpoint<T, TInput, TOutput>? LoadBestCheckpoint(string metricName, MetricOptimizationDirection direction)
    {
        lock (SyncLock)
        {
            var checkpointsWithMetric = _checkpoints.Values
                .Where(c => c.Metrics.ContainsKey(metricName))
                .ToList();

            if (checkpointsWithMetric.Count == 0)
                return null;

            var best = direction == MetricOptimizationDirection.Minimize
                ? checkpointsWithMetric.OrderBy(c => c.Metrics[metricName]).First()
                : checkpointsWithMetric.OrderByDescending(c => c.Metrics[metricName]).First();

            return LoadCheckpoint(best.CheckpointId);
        }
    }

    /// <summary>
    /// Lists all available checkpoints.
    /// </summary>
    public override List<CheckpointMetadata<T>> ListCheckpoints(string? sortBy = null, bool descending = true)
    {
        lock (SyncLock)
        {
            IEnumerable<CheckpointMetadata<T>> checkpoints = _checkpoints.Values;

            if (sortBy != null && !string.IsNullOrWhiteSpace(sortBy))
            {
                var sortKey = sortBy;
                if (sortKey.Equals("created", StringComparison.OrdinalIgnoreCase))
                {
                    checkpoints = descending
                        ? checkpoints.OrderByDescending(c => c.CreatedAt)
                        : checkpoints.OrderBy(c => c.CreatedAt);
                }
                else if (sortKey.Equals("step", StringComparison.OrdinalIgnoreCase))
                {
                    checkpoints = descending
                        ? checkpoints.OrderByDescending(c => c.Step)
                        : checkpoints.OrderBy(c => c.Step);
                }
                else if (_checkpoints.Values.Any(c => c.Metrics.ContainsKey(sortKey)))
                {
                    checkpoints = descending
                        ? checkpoints.OrderByDescending(c => { c.Metrics.TryGetValue(sortKey, out var value); return value; })
                        : checkpoints.OrderBy(c => { c.Metrics.TryGetValue(sortKey, out var value); return value; });
                }
            }

            return checkpoints.ToList();
        }
    }

    /// <summary>
    /// Deletes a specific checkpoint.
    /// </summary>
    public override void DeleteCheckpoint(string checkpointId)
    {
        lock (SyncLock)
        {
            if (!_checkpoints.TryGetValue(checkpointId, out var metadata))
                return;

            // Delete file
            if (metadata.FilePath != null && File.Exists(metadata.FilePath))
            {
                File.Delete(metadata.FilePath);
            }

            // Delete the model-state and optimizer sidecars written by SaveCheckpoint, if present.
            if (metadata.FilePath != null)
            {
                foreach (var suffix in new[] { StateSuffix, OptimizerSuffix, FusedOptimizerSuffix, TrainingSuffix })
                {
                    var sidecarPath = metadata.FilePath + suffix;
                    if (File.Exists(sidecarPath))
                    {
                        File.Delete(sidecarPath);
                    }
                }
            }

            // Remove from tracking
            _checkpoints.Remove(checkpointId);
        }
    }

    /// <summary>
    /// Deletes old checkpoints, keeping only the most recent ones.
    /// </summary>
    public override int CleanupOldCheckpoints(int keepLast = 5)
    {
        lock (SyncLock)
        {
            var checkpointsToDelete = _checkpoints.Values
                .OrderByDescending(c => c.CreatedAt)
                .Skip(keepLast)
                .ToList();

            foreach (var checkpoint in checkpointsToDelete)
            {
                DeleteCheckpoint(checkpoint.CheckpointId);
            }

            return checkpointsToDelete.Count;
        }
    }

    /// <summary>
    /// Deletes checkpoints except the best N according to a metric.
    /// </summary>
    public override int CleanupKeepBest(string metricName, int keepBest = 3, MetricOptimizationDirection direction = MetricOptimizationDirection.Minimize)
    {
        lock (SyncLock)
        {
            var checkpointsWithMetric = _checkpoints.Values
                .Where(c => c.Metrics.ContainsKey(metricName))
                .ToList();

            var checkpointsToKeep = direction == MetricOptimizationDirection.Minimize
                ? checkpointsWithMetric.OrderBy(c => c.Metrics[metricName]).Take(keepBest).ToList()
                : checkpointsWithMetric.OrderByDescending(c => c.Metrics[metricName]).Take(keepBest).ToList();

            var keepIds = checkpointsToKeep.Select(c => c.CheckpointId).ToHashSet();
            // Only delete from checkpoints that have the metric (preserve those without it)
            var checkpointsToDelete = checkpointsWithMetric
                .Where(c => !keepIds.Contains(c.CheckpointId))
                .ToList();

            foreach (var checkpoint in checkpointsToDelete)
            {
                DeleteCheckpoint(checkpoint.CheckpointId);
            }

            return checkpointsToDelete.Count;
        }
    }

    /// <summary>
    /// Attempts to save a checkpoint automatically based on configured auto-checkpoint settings.
    /// This method is called internally by training facades - users don't need to call it directly.
    /// </summary>
    public override string? TryAutoSaveCheckpoint<TMetadata>(
        IModel<TInput, TOutput, TMetadata> model,
        IOptimizer<T, TInput, TOutput> optimizer,
        int epoch,
        int step,
        Dictionary<string, T> metrics,
        double? metricValue = null,
        bool shouldMinimize = true,
        Dictionary<string, object>? metadata = null)
        => TryAutoSaveWithTrainingState(model, optimizer, epoch, step, metrics, metricValue, shouldMinimize, metadata, null);

    internal string? TryAutoSaveWithTrainingState<TMetadata>(
        IModel<TInput, TOutput, TMetadata> model, IOptimizer<T, TInput, TOutput> optimizer,
        int epoch, int step, Dictionary<string, T> metrics, double? metricValue, bool shouldMinimize,
        Dictionary<string, object>? metadata, Action<Stream>? writer)
        where TMetadata : class
    {
        if (model == null)
            throw new ArgumentNullException(nameof(model));

        if (optimizer == null)
            throw new ArgumentNullException(nameof(optimizer));

        double? effectiveMetricValue = ResolveConfiguredMetricValue(metrics, metricValue);

        // Check if we should save based on configured criteria (SaveFrequency, SaveInterval, SaveOnImprovement)
        if (!ShouldAutoSaveCheckpoint(step, effectiveMetricValue, shouldMinimize))
        {
            return null;
        }

        // Save the checkpoint
        var checkpointId = writer is null
            ? SaveCheckpoint(model, optimizer, epoch, step, metrics, metadata)
            : SaveWithTrainingState(model, optimizer, epoch, step, metrics, metadata, writer);

        // Update auto-save state for future checks
        UpdateAutoSaveState(step, effectiveMetricValue, shouldMinimize);

        return checkpointId;
    }

    #region Private Helper Methods

    private void LoadExistingCheckpoints()
    {
        if (!Directory.Exists(CheckpointDirectory))
            return;

        var checkpointFiles = Directory.GetFiles(CheckpointDirectory, "checkpoint_*.json");

        foreach (var file in checkpointFiles)
        {
            try
            {
                // Validate the path is within the checkpoint directory
                ValidatePathWithinDirectory(file, CheckpointDirectory);

                var checkpoint = ReadJsonFile<Checkpoint<T, TInput, TOutput>>(file);

                if (checkpoint != null)
                {
                    var metadata = new CheckpointMetadata<T>
                    {
                        CheckpointId = checkpoint.CheckpointId,
                        Epoch = checkpoint.Epoch,
                        Step = checkpoint.Step,
                        Metrics = checkpoint.Metrics,
                        CreatedAt = checkpoint.CreatedAt,
                        FilePath = file,
                        FileSizeBytes = new FileInfo(file).Length
                    };

                    _checkpoints[checkpoint.CheckpointId] = metadata;
                }
            }
            catch (IOException ex)
            {
                System.Diagnostics.Trace.TraceWarning($"[CheckpointManager] Failed to read checkpoint file '{file}': {ex}");
            }
            catch (JsonException ex)
            {
                System.Diagnostics.Trace.TraceWarning($"[CheckpointManager] Failed to deserialize checkpoint file '{file}': {ex}");
            }
        }
    }

    #endregion
}
