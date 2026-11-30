using AiDotNet.Interfaces;

namespace AiDotNet.Models;

/// <summary>
/// Represents a saved checkpoint of model training state.
/// </summary>
/// <remarks>
/// <b>For Beginners:</b> A checkpoint is like a save point in a video game - it captures
/// everything needed to resume training from that exact point.
/// </remarks>
/// <typeparam name="T">The numeric data type used for calculations.</typeparam>
public class Checkpoint<T, TInput, TOutput>
{
    /// <summary>
    /// Gets the unique identifier for this checkpoint.
    /// </summary>
    // JsonProperty: Newtonsoft skips private setters, so without it a reloaded checkpoint got a NEW
    // random id / creation time and no longer matched the index it was loaded from.
    [Newtonsoft.Json.JsonProperty]
    public string CheckpointId { get; private set; }

    /// <summary>
    /// Gets or sets the model at this checkpoint.
    /// Note: The model is stored as object for serialization compatibility.
    /// </summary>
    public object? Model { get; set; }

    /// <summary>
    /// Whether the checkpoint's JSON carries <see cref="Model"/> (Newtonsoft's <c>ShouldSerialize</c> convention).
    /// </summary>
    /// <remarks>
    /// A model that persists itself (<see cref="ICheckpointableModel"/>, every neural network) is written to the
    /// checkpoint's state sidecar, which is what a resume restores from. Reflecting over the live model as well put
    /// every public property of every layer into the JSON -- weights, caches, nested objects -- which reloads only as
    /// an un-rehydrated <c>JObject</c> and, for a 16.7M-parameter gated-DeltaNet language model, exceeded the
    /// string builder's capacity and threw <see cref="OutOfMemoryException"/> at the first save. Other models keep
    /// their JSON entry.
    /// </remarks>
    public bool ShouldSerializeModel() => Model is not ICheckpointableModel;

    /// <summary>
    /// Gets or sets the optimizer state as a serializable dictionary.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> Instead of storing the optimizer object directly (which can
    /// cause serialization issues with interfaces), we store its state as a dictionary.
    /// The optimizer can be reconstructed from this state when loading the checkpoint.
    ///
    /// Key values typically include:
    /// - "LearningRate": The current learning rate
    /// - "OptimizerType": The type name of the optimizer
    /// - "Parameters": Any additional optimizer-specific parameters
    /// </remarks>
    public Dictionary<string, object> OptimizerState { get; set; } = new();

    /// <summary>
    /// Gets or sets the serialized optimizer payload.
    /// </summary>
    /// <remarks>
    /// This stores the optimizer's full <see cref="IModelSerializer.Serialize"/>
    /// payload, including transient state such as moment vectors, accumulators,
    /// velocities, and scheduler counters. <see cref="OptimizerState"/> remains
    /// as lightweight metadata for inspection and backwards compatibility.
    /// </remarks>
    public byte[] OptimizerData { get; set; } = Array.Empty<byte>();

    /// <summary>
    /// Whether <see cref="OptimizerData"/> was written to the checkpoint's binary optimizer sidecar instead of the
    /// JSON.
    /// </summary>
    /// <remarks>
    /// The optimizer payload holds every moment tensor. As base64 inside the JSON it took 4/3 of its size again and
    /// was built as one string, so a 16.7M-parameter AdamW model wrote a 331 MB JSON, and a model a few times larger
    /// exceeded the largest string .NET can build. The checkpoint manager writes the bytes beside the JSON as they are
    /// (as <c>torch.save</c> keeps the optimizer's tensors out of any text format) and reads them back on load.
    /// </remarks>
    public bool OptimizerDataInSidecar { get; set; }

    /// <summary>
    /// Whether the checkpoint's JSON carries <see cref="OptimizerData"/> (Newtonsoft's <c>ShouldSerialize</c>
    /// convention): only when it is not in the optimizer sidecar.
    /// </summary>
    public bool ShouldSerializeOptimizerData() => !OptimizerDataInSidecar;

    /// <summary>
    /// The key in <see cref="OptimizerState"/> recording the total length of the optimizer state blocks carried beside
    /// <see cref="OptimizerData"/> instead of inside it (the length of the sidecar file that holds them).
    /// </summary>
    internal const string OutOfBandFusedStateLengthKey = "OutOfBandFusedStateLengthBytes";

    /// <summary>
    /// The key in <see cref="OptimizerState"/> listing each out-of-band block's length, comma-separated in block order.
    /// Written only when there is more than one block; without it the sidecar is one block (as earlier versions wrote).
    /// </summary>
    internal const string OutOfBandBlockLengthsKey = "OutOfBandStateBlockLengthsBytes";

    /// <summary>
    /// Optimizer state blocks too large to sit inside <see cref="OptimizerData"/> (one array holds at most 2 GB, which
    /// the moments of a few hundred million parameters exceed) — a compiled plan's fused state, the eager moment tensors,
    /// or both — each held in chunks, in block order; <c>null</c> when everything is inside <see cref="OptimizerData"/>.
    /// The checkpoint manager stores them, concatenated, in their own file.
    /// </summary>
    [Newtonsoft.Json.JsonIgnore]
    internal IReadOnlyList<AiDotNet.Optimizers.FusedPlanStateBuffer>? OutOfBandOptimizerBlocks { get; set; }

    /// <summary>The total length of <see cref="OutOfBandOptimizerBlocks"/>, or 0 when there are none.</summary>
    internal long OutOfBandOptimizerBytes
    {
        get
        {
            long total = 0;
            if (OutOfBandOptimizerBlocks is { } blocks)
                foreach (var block in blocks) total += block.Length;
            return total;
        }
    }

    /// <summary>
    /// Gets or sets the optimizer type name for reconstruction.
    /// </summary>
    public string? OptimizerTypeName { get; set; }

    /// <summary>
    /// Gets or sets the training epoch number.
    /// </summary>
    public int Epoch { get; set; }

    /// <summary>
    /// Gets or sets the training step number.
    /// </summary>
    public int Step { get; set; }

    /// <summary>
    /// Gets or sets the performance metrics at this checkpoint.
    /// </summary>
    public Dictionary<string, T> Metrics { get; set; }

    /// <summary>
    /// Gets or sets additional metadata.
    /// </summary>
    public Dictionary<string, object> Metadata { get; set; }

    /// <summary>
    /// Gets the timestamp when this checkpoint was created.
    /// </summary>
    // JsonProperty: Newtonsoft skips private setters, so without it a reloaded checkpoint got a NEW
    // random id / creation time and no longer matched the index it was loaded from.
    [Newtonsoft.Json.JsonProperty]
    public DateTime CreatedAt { get; private set; }

    /// <summary>
    /// Gets or sets the file path where the checkpoint is stored.
    /// </summary>
    public string? FilePath { get; set; }

    /// <summary>
    /// Initializes a new instance of the Checkpoint class.
    /// </summary>
    public Checkpoint()
    {
        CheckpointId = Guid.NewGuid().ToString();
        Metrics = new Dictionary<string, T>();
        Metadata = new Dictionary<string, object>();
        CreatedAt = DateTime.UtcNow;
    }

    /// <summary>
    /// Initializes a new instance of the Checkpoint class with specified values.
    /// </summary>
    /// <param name="model">The model to save.</param>
    /// <param name="optimizerState">The optimizer state dictionary.</param>
    /// <param name="optimizerTypeName">The optimizer type name for reconstruction.</param>
    /// <param name="epoch">The current epoch.</param>
    /// <param name="step">The current step.</param>
    /// <param name="metrics">Performance metrics at this checkpoint.</param>
    /// <param name="metadata">Additional metadata.</param>
    public Checkpoint(
        object model,
        Dictionary<string, object> optimizerState,
        string? optimizerTypeName,
        int epoch,
        int step,
        Dictionary<string, T> metrics,
        Dictionary<string, object>? metadata = null,
        byte[]? optimizerData = null)
        : this()
    {
        Model = model;
        OptimizerState = optimizerState ?? new Dictionary<string, object>();
        OptimizerData = optimizerData ?? Array.Empty<byte>();
        OptimizerTypeName = optimizerTypeName;
        Epoch = epoch;
        Step = step;
        Metrics = metrics ?? new Dictionary<string, T>();
        Metadata = metadata ?? new Dictionary<string, object>();
    }

    /// <summary>
    /// Initializes a new instance of the Checkpoint class with an optimizer object.
    /// </summary>
    /// <param name="model">The model to save.</param>
    /// <param name="optimizer">The optimizer to extract state from.</param>
    /// <param name="epoch">The current epoch.</param>
    /// <param name="step">The current step.</param>
    /// <param name="metrics">Performance metrics at this checkpoint.</param>
    /// <param name="metadata">Additional metadata.</param>
    public Checkpoint(
        object model,
        IOptimizer<T, TInput, TOutput> optimizer,
        int epoch,
        int step,
        Dictionary<string, T> metrics,
        Dictionary<string, object>? metadata = null)
        : this()
    {
        Model = model;
        OptimizerState = ExtractOptimizerState(optimizer);
        using (var capture = AiDotNet.Optimizers.OutOfBandFusedPlanState.BeginCapture())
        {
            OptimizerData = optimizer?.Serialize() ?? Array.Empty<byte>();
            OutOfBandOptimizerBlocks = capture.CapturedBlocks.Count > 0 ? capture.CapturedBlocks.ToArray() : null;
        }
        OptimizerState["SerializedStateLengthBytes"] = OptimizerData.Length;
        if (OutOfBandOptimizerBlocks is { Count: > 0 } outOfBand)
        {
            OptimizerState[OutOfBandFusedStateLengthKey] = OutOfBandOptimizerBytes;
            if (outOfBand.Count > 1)
                OptimizerState[OutOfBandBlockLengthsKey] = string.Join(",",
                    outOfBand.Select(block => block.Length.ToString(System.Globalization.CultureInfo.InvariantCulture)));
        }
        OptimizerTypeName = optimizer?.GetType().AssemblyQualifiedName;
        Epoch = epoch;
        Step = step;
        Metrics = metrics ?? new Dictionary<string, T>();
        Metadata = metadata ?? new Dictionary<string, object>();
    }

    /// <summary>
    /// Restores the saved optimizer state into an existing optimizer instance.
    /// </summary>
    /// <param name="optimizer">The optimizer instance to restore.</param>
    public void RestoreOptimizer(IOptimizer<T, TInput, TOutput> optimizer)
    {
        if (!TryRestoreOptimizer(optimizer))
        {
            throw new InvalidOperationException(
                $"Checkpoint '{CheckpointId}' does not contain serialized optimizer state.");
        }
    }

    /// <summary>
    /// Attempts to restore the saved optimizer state into an existing optimizer instance.
    /// </summary>
    /// <param name="optimizer">The optimizer instance to restore.</param>
    /// <returns><c>true</c> when optimizer state was restored; otherwise <c>false</c>.</returns>
    public bool TryRestoreOptimizer(IOptimizer<T, TInput, TOutput> optimizer)
    {
        if (optimizer == null)
            throw new ArgumentNullException(nameof(optimizer));

        if (OptimizerData == null || OptimizerData.Length == 0)
            return false;

        // Guard against feeding a checkpoint's bytes to a different optimizer type, which would
        // silently restore incompatible state. OptimizerTypeName was captured (AssemblyQualifiedName)
        // at save time; reject a mismatch before Deserialize. Resolve the stored type when possible and
        // allow the supplied optimizer to be that type or a subclass; fall back to a string compare if
        // the stored type can't be resolved (e.g. its assembly moved).
        // Capture into a local and narrow with a property pattern rather than
        // gating on string.IsNullOrEmpty(OptimizerTypeName): net471's nullable
        // flow analysis does NOT honour the IsNullOrEmpty guard (its BCL
        // reference lacks the [NotNullWhen] annotation) and would treat
        // OptimizerTypeName as possibly-null at the ExtractTypeFullName(string)
        // call. A local narrowed by `is { Length: > 0 }` stays non-null across the
        // block on every target framework, so no null-forgiving operator is needed.
        string? optimizerTypeName = OptimizerTypeName;
        if (optimizerTypeName is { Length: > 0 })
        {
            var expectedType = Type.GetType(optimizerTypeName);
            var actualType = optimizer.GetType();
            // The saved name is assembly-qualified ("Ns.Type, Assembly, Version=..."); the FullName is the
            // part before the first TOP-LEVEL comma. When Type.GetType can't resolve the saved type (the
            // assembly was renamed or its version changed), fall back to comparing the assembly-qualified
            // string AND the bare FullName, so a checkpoint from a since-renamed/versioned assembly whose
            // concrete optimizer type is otherwise identical still restores instead of being rejected.
            // NOTE: a naive Split(',')[0] is WRONG for generic types — a closed generic's assembly-
            // qualified name embeds its type arguments' own AQNs inside "[[...]]", which contain commas;
            // ExtractTypeFullName below skips commas nested in brackets so the FullName isn't truncated.
            string expectedFullName = ExtractTypeFullName(optimizerTypeName);
            bool compatible = expectedType != null
                ? expectedType.IsInstanceOfType(optimizer)
                : string.Equals(optimizerTypeName, actualType.AssemblyQualifiedName, StringComparison.Ordinal)
                  || string.Equals(expectedFullName, actualType.FullName, StringComparison.Ordinal);

            if (!compatible)
            {
                throw new InvalidOperationException(
                    $"Checkpoint '{CheckpointId}' was saved from optimizer type '{optimizerTypeName}', but the " +
                    $"supplied optimizer is '{optimizer.GetType().AssemblyQualifiedName}'. Restoring mismatched " +
                    "optimizer state is unsafe.");
            }
        }

        using (AiDotNet.Optimizers.OutOfBandFusedPlanState.BeginSupplyBlocks(OutOfBandOptimizerBlocks))
            optimizer.Deserialize(OptimizerData);
        return true;
    }

    /// <summary>
    /// Extracts the type <c>FullName</c> from an assembly-qualified type name by returning the substring
    /// before the first comma that is NOT nested inside brackets. Correct for closed generic types, whose
    /// assembly-qualified name embeds each type argument's own assembly-qualified name inside <c>[[...]]</c>
    /// (which contain commas) — a naive <c>Split(',')</c> would truncate at the first inner comma.
    /// </summary>
    internal static string ExtractTypeFullName(string assemblyQualifiedName)
    {
        int depth = 0;
        for (int i = 0; i < assemblyQualifiedName.Length; i++)
        {
            char c = assemblyQualifiedName[i];
            if (c == '[') depth++;
            else if (c == ']') depth--;
            else if (c == ',' && depth == 0) return assemblyQualifiedName.Substring(0, i).Trim();
        }
        return assemblyQualifiedName.Trim();
    }

    /// <summary>
    /// Extracts serializable state from an optimizer.
    /// </summary>
    private static Dictionary<string, object> ExtractOptimizerState(IOptimizer<T, TInput, TOutput>? optimizer)
    {
        if (optimizer == null)
            return new Dictionary<string, object>();

        var state = new Dictionary<string, object>
        {
            ["TypeName"] = optimizer.GetType().FullName ?? "Unknown"
        };

        // Extract common optimizer properties using reflection
        var type = optimizer.GetType();

        // Try to get learning rate
        var lrProp = type.GetProperty("LearningRate") ?? type.GetProperty("CurrentLearningRate");
        if (lrProp != null)
        {
            var value = lrProp.GetValue(optimizer);
            if (value != null)
                state["LearningRate"] = value;
        }

        // Try to get momentum
        var momentumProp = type.GetProperty("Momentum");
        if (momentumProp != null)
        {
            var value = momentumProp.GetValue(optimizer);
            if (value != null)
                state["Momentum"] = value;
        }

        // Try to get weight decay
        var wdProp = type.GetProperty("WeightDecay") ?? type.GetProperty("L2Regularization");
        if (wdProp != null)
        {
            var value = wdProp.GetValue(optimizer);
            if (value != null)
                state["WeightDecay"] = value;
        }

        return state;
    }
}

/// <summary>
/// Contains metadata about a checkpoint without loading the full checkpoint data.
/// </summary>
/// <typeparam name="T">The numeric data type.</typeparam>
public class CheckpointMetadata<T>
{
    /// <summary>
    /// Gets or sets the checkpoint ID.
    /// </summary>
    public string CheckpointId { get; set; } = string.Empty;

    /// <summary>
    /// Gets or sets the epoch number.
    /// </summary>
    public int Epoch { get; set; }

    /// <summary>
    /// Gets or sets the step number.
    /// </summary>
    public int Step { get; set; }

    /// <summary>
    /// Gets or sets the metrics.
    /// </summary>
    public Dictionary<string, T> Metrics { get; set; } = new();

    /// <summary>
    /// Gets or sets the creation timestamp.
    /// </summary>
    public DateTime CreatedAt { get; set; }

    /// <summary>
    /// Gets or sets the file path.
    /// </summary>
    public string? FilePath { get; set; }

    /// <summary>
    /// Gets or sets the file size in bytes.
    /// </summary>
    public long FileSizeBytes { get; set; }
}
