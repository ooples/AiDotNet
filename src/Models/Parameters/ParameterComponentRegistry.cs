using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;
using System.Security.Cryptography;
using System.Text;

namespace AiDotNet.Models.Parameters;

/// <summary>Lets a parent apply a nested model's own training-data policy to its parameter vector.</summary>
internal interface ITrainingRowSlotOwner
{
    void CollectTrainingRowSlots(string prefix, HashSet<string> omitted);
}

/// <summary>
/// Owns a model's deterministic parameter manifest and derives count, flat values and restore from
/// the same ordered component snapshot.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
public sealed class ParameterComponentRegistry<T> : IParameterManifestProvider
{
    private sealed class Entry
    {
        public Entry(string stableId, IParameterSource<T>? source, ParameterSlotRole role,
            ParameterAvailability availability)
        {
            StableId = stableId;
            Source = source;
            Role = role;
            Availability = availability;
        }

        public string StableId { get; }
        public IParameterSource<T>? Source { get; }
        public ParameterSlotRole Role { get; }
        public ParameterAvailability Availability { get; }
    }

    /// <summary>
    /// Which components the incoming vector was expected to fill, and how many values each wanted.
    /// </summary>
    /// <remarks>
    /// A bare "Expected 28804275 parameters, got 28800532" says a total disagrees without saying
    /// which component the difference belongs to, and the two sides of that comparison are built by
    /// different enumerations - the registry sums what is registered, while the caller's chunk
    /// stream is assembled by hand and can conditionally omit a component. Every occurrence of this
    /// mismatch has therefore cost a manual hunt for the missing piece. Naming the components turns
    /// the arithmetic into a diagnosis: the entry whose count matches the shortfall is the one whose
    /// chunk was not produced.
    /// </remarks>
    private static string DescribeExpectedLayout(CapturedLayout captured, int variableIndex)
    {
        var parts = new List<string>(captured.Entries.Count);
        for (int i = 0; i < captured.Entries.Count; i++)
        {
            CapturedEntry entry = captured.Entries[i];
            string count = entry.ParameterCount.HasValue
                ? entry.ParameterCount.Value.ToString(System.Globalization.CultureInfo.InvariantCulture)
                : "not yet known";
            parts.Add(i == variableIndex
                ? $"{entry.Entry.StableId}={count} (variable)"
                : $"{entry.Entry.StableId}={count}");
        }

        return parts.Count == 0
            ? "No components are registered."
            : "Expected by component: " + string.Join(", ", parts) + ".";
    }

    private sealed class CapturedEntry
    {
        public CapturedEntry(Entry entry, IReadOnlyList<ParameterSlotDescriptor> localSlots,
                             long? parameterCount)
        {
            Entry = entry;
            LocalSlots = localSlots;
            ParameterCount = parameterCount;
        }

        public Entry Entry { get; }
        public IReadOnlyList<ParameterSlotDescriptor> LocalSlots { get; }
        public long? ParameterCount { get; }
    }

    private sealed class CapturedLayout
    {
        public CapturedLayout(ParameterLayoutSnapshot snapshot, IReadOnlyList<CapturedEntry> entries)
        {
            Snapshot = snapshot;
            Entries = entries;
        }

        public ParameterLayoutSnapshot Snapshot { get; }
        public IReadOnlyList<CapturedEntry> Entries { get; }
    }

    private readonly List<Entry> _entries = new();
    private readonly Dictionary<string, int> _legacyOccurrences = new(StringComparer.Ordinal);
    private readonly object _surfaceGate = new();

    /// <summary>The registered, currently present sources in stable-ID order.</summary>
    public IReadOnlyList<IParameterSource<T>> Components
    {
        get
        {
            var ordered = OrderedEntries();
            var result = new List<IParameterSource<T>>(ordered.Count);
            for (int i = 0; i < ordered.Count; i++)
            {
                if (ordered[i].Source is not null) result.Add((ordered[i].Source ?? throw new InvalidOperationException("ordered[i].Source is null where it is required.")));
            }
            return result;
        }
    }

    /// <summary>
    /// The live component objects behind generated accessors, in manifest order.
    /// </summary>
    /// <remarks>
    /// Registry operations intentionally retain their accessor wrappers so an absent construction
    /// slot can still contribute readiness metadata. Streaming callers need the opposite view: the
    /// concrete component supplies its per-tensor chunk API, while flattening the wrapper would
    /// collapse a foundation-scale model into one aggregate allocation. Absent conditional
    /// accessors are omitted, and generated collections are expanded in their declared order.
    /// </remarks>
    internal IReadOnlyList<IParameterSource<T>> CurrentComponents
    {
        get
        {
            var ordered = OrderedEntries();
            var result = new List<IParameterSource<T>>(ordered.Count);
            for (int i = 0; i < ordered.Count; i++)
            {
                switch (ordered[i].Source)
                {
                    case ComponentAccessorParameterSource<T> accessor:
                        if (accessor.Current is { } current) result.Add(current);
                        break;
                    case ComponentCollectionParameterSource<T> collection:
                        result.AddRange(collection.Current);
                        break;
                    case { } source:
                        result.Add(source);
                        break;
                }
            }
            return result;
        }
    }

    /// <summary>True once at least one component identity has been registered.</summary>
    public bool HasComponents => _entries.Count > 0;

    /// <summary>
    /// True when the manifest contains state that defines the model itself rather than auxiliary
    /// buffers. Used by compatibility bases while their remaining packed state is migrated.
    /// </summary>
    public bool HasPrimaryParameterComponents => _entries.Any(entry => entry.Role is
        ParameterSlotRole.Trainable or ParameterSlotRole.LearnedState or ParameterSlotRole.Frozen);

    /// <summary>
    /// True only when the manifest explicitly contains optimizer-updatable state.
    /// </summary>
    /// <remarks>
    /// Count is deliberately not used as a proxy. Learned thresholds, frozen weights and replay
    /// buffers are persistent numbers, but randomizing them as trainable parameters is a semantic
    /// error even when their count is non-zero.
    /// </remarks>
    public bool HasOptimizerUpdatableComponents =>
        _entries.Any(entry => entry.Role == ParameterSlotRole.Trainable);

    /// <summary>
    /// True when optimizer-owned state exists and the complete flat layout is resolved now.
    /// </summary>
    /// <remarks>
    /// This is the capability gate consumed by model bases. It deliberately combines semantic
    /// ownership with lifecycle readiness: a fitted coefficient is not optimizer-owned, and an
    /// optimizer-owned slot whose shape is still deferred cannot safely accept an initialization
    /// vector yet. Neither fact can be inferred from a raw numeric count.
    /// </remarks>
    public bool CanInitializeOptimizerParameters
    {
        get
        {
            var layout = CaptureLayout().Snapshot;
            if (!layout.ParameterCount.HasValue) return false;
            return layout.Slots.Any(slot =>
                slot.Role == ParameterSlotRole.Trainable
                && slot.ParameterCount.GetValueOrDefault() > 0);
        }
    }

    /// <summary>
    /// Registers a legacy component using its source type as a deterministic identity seed.
    /// Generated and model-owned code should use an explicit stable ID or
    /// <see cref="RegisterLegacy(string, string?, string?, IParameterSource{T}?)"/> so unrelated
    /// registrations cannot renumber it.
    /// </summary>
    public void Register(IParameterSource<T>? component)
    {
        string sourceType = component?.GetType().FullName ?? "null";
        RegisterLegacy(sourceType, nameof(Register), sourceType, component);
    }

    /// <summary>
    /// Registers an un-migrated caller under a deterministic compatibility identity.
    /// </summary>
    /// <remarks>
    /// The old compatibility path assigned one global sequence number, so inserting an unrelated
    /// component changed every following checkpoint offset. This seed isolates identity by owning
    /// model, registration member and caller expression. Repeated entries from the same expression
    /// (for example a collection loop) receive a fixed-width local occurrence index; those callers
    /// should still migrate to explicit semantic collection IDs when such IDs exist.
    /// </remarks>
    internal void RegisterLegacy(
        string ownerIdentity,
        string? memberName,
        string? argumentExpression,
        IParameterSource<T>? component)
    {
        for (int i = 0; i < _entries.Count; i++)
        {
            if (component is not null && ReferencesSameSource(_entries[i].Source, component)) return;
        }

        string seed = "legacy-v1\n" + ownerIdentity + "\n" +
            (memberName ?? "unknown-member") + "\n" +
            (argumentExpression ?? "unknown-expression");
        string digest;
        using (var sha256 = SHA256.Create())
        {
            byte[] bytes = sha256.ComputeHash(Encoding.UTF8.GetBytes(seed));
            digest = BitConverter.ToString(bytes).Replace("-", string.Empty).ToLowerInvariant();
        }

        int occurrence = _legacyOccurrences.TryGetValue(digest, out int current) ? current : 0;
        _legacyOccurrences[digest] = checked(occurrence + 1);
        Register($"legacy-v1/{digest}/{ParameterStableId.IndexSegment(occurrence)}", component,
            ParameterSlotRole.Trainable);
    }

    /// <summary>Registers a component by durable identity and semantic role.</summary>
    public void Register(string stableId, IParameterSource<T>? component,
                         ParameterSlotRole role = ParameterSlotRole.Trainable,
                         ParameterAvailability availability = ParameterAvailability.Construction)
    {
        ParameterStableId.Validate(stableId, nameof(stableId));

        for (int i = 0; i < _entries.Count; i++)
        {
            var existing = _entries[i];
            if (component is not null && ReferencesSameSource(existing.Source, component))
            {
                if (existing.Role == role && existing.Availability == availability) return;
                throw new InvalidOperationException(
                    $"Parameter component '{stableId}' refers to storage already registered as " +
                    $"'{existing.StableId}' with role {existing.Role} and availability " +
                    $"{existing.Availability}; the same storage cannot also be registered with " +
                    $"role {role} and availability {availability}.");
            }

            if (!string.Equals(existing.StableId, stableId, StringComparison.Ordinal)) continue;
            if (ReferenceEquals(existing.Source, component) && existing.Role == role
                && existing.Availability == availability) return;
            throw new InvalidOperationException(
                $"Parameter component ID '{stableId}' was registered more than once. Stable IDs " +
                "must identify exactly one owner; use an Alias role rather than duplicate storage.");
        }

        _entries.Add(new Entry(stableId, component, role, availability));
    }

    /// <inheritdoc />
    public ParameterLayoutSnapshot ParameterLayout
    {
        get
        {
            lock (_surfaceGate)
            {
                PrepareSources(ParameterSurfaceIntent.Describe);
                return CaptureLayout().Snapshot;
            }
        }
    }

    internal void CollectTrainingRowSlots(ModelStateRegistry<T> state, string prefix, HashSet<string> omitted)
    {
        foreach (var entry in _entries)
        {
            string id = prefix + entry.StableId;
            if (state.LeavesOutParameterSlot(entry.StableId))
            {
                omitted.Add(id);
                continue;
            }

            // Match the prefixes used by CaptureLayout and ComponentCollectionParameterSource.
            var source = entry.Source is ComponentAccessorParameterSource<T> accessor ? accessor.Current : entry.Source;
            if (source is ITrainingRowSlotOwner child)
            {
                child.CollectTrainingRowSlots(id + "/", omitted);
            }
            else if (source is ComponentCollectionParameterSource<T> collection)
            {
                int index = 0;
                foreach (var member in collection.Current)
                {
                    if (member is ITrainingRowSlotOwner owner)
                        owner.CollectTrainingRowSlots($"{id}/index={index:D8}/", omitted);
                    index++;
                }
            }
        }
    }

    /// <summary>
    /// The exact resolved count. An unresolved layout throws rather than masquerading as a partial
    /// or zero-sized model; shape-aware callers can inspect <see cref="ParameterLayout"/> first.
    /// </summary>
    public long ParameterCount
    {
        get
        {
            lock (_surfaceGate)
            {
                PrepareSources(ParameterSurfaceIntent.Describe);
                var layout = CaptureLayout().Snapshot;
                if (layout.ParameterCount.HasValue) return layout.ParameterCount.Value;
                throw new ParameterLayoutNotReadyException("count", layout);
            }
        }
    }

    /// <summary>Concatenates the same stable-ID ordered entries described by the manifest.</summary>
    public Vector<T> GetParameters()
    {
        lock (_surfaceGate)
        {
            PrepareSources(ParameterSurfaceIntent.Read);
            var captured = CaptureLayout();
            var layout = captured.Snapshot;
            if (!layout.ParameterCount.HasValue)
                throw new ParameterLayoutNotReadyException("read", layout);

            int total = checked((int)layout.ParameterCount.Value);
            var result = new Vector<T>(total);
            int offset = 0;
            for (int i = 0; i < captured.Entries.Count; i++)
            {
                var item = captured.Entries[i];
                var source = item.Entry.Source;
                if (source is null) continue;
                int expected = checked((int)(item.ParameterCount ?? throw new InvalidOperationException("item.ParameterCount is null where it is required.")));
                if (expected == 0) continue;
                var part = source.GetParameters();
                if (part.Length != expected)
                    throw new ParameterContractViolationException(
                        "read", item.Entry.StableId, expected, part.Length);

                part.AsSpan().CopyTo(result.AsWritableSpan().Slice(offset, expected));
                offset += expected;
            }
            return result;
        }
    }

    /// <summary>
    /// Yields the registered state in stable-ID order. Tensor-backed child sources keep their
    /// zero-copy chunks; classical sources receive one exact flat payload chunk.
    /// </summary>
    public IEnumerable<ParameterChunk<T>> GetParameterStateChunks()
    {
        CapturedLayout captured;
        lock (_surfaceGate)
        {
            PrepareSources(ParameterSurfaceIntent.EnumerateChunks);
            captured = CaptureLayout();
            if (!captured.Snapshot.ParameterCount.HasValue)
                throw new ParameterLayoutNotReadyException("enumerate chunks", captured.Snapshot);
        }

        for (int i = 0; i < captured.Entries.Count; i++)
        {
            var item = captured.Entries[i];
            var entry = item.Entry;
            var source = entry.Source;
            if (source is null) continue;
            int expected = checked((int)(item.ParameterCount ?? throw new InvalidOperationException("item.ParameterCount is null where it is required.")));
            if (expected == 0) continue;

            var liveChunks = LiveChunksOf(source);
            if (liveChunks is not null)
            {
                int actual = 0;
                foreach (var chunk in liveChunks)
                {
                    if (chunk is null || chunk.Tensor.Length == 0) continue;
                    actual = checked(actual + chunk.Tensor.Length);
                    var role = entry.Role == ParameterSlotRole.Trainable
                        ? chunk.Role
                        : entry.Role;
                    string localId = chunk.StableId == "$"
                        ? entry.StableId
                        : entry.StableId + "/" + chunk.StableId;
                    yield return new ParameterChunk<T>(localId, role, chunk.Tensor, chunk.SourceTensor, chunk.IsWritableInPlace);
                }
                if (actual != expected)
                    throw new ParameterContractViolationException(
                        "enumerate chunks", entry.StableId, expected, actual);
                continue;
            }

            var flat = source.GetParameters();
            if (flat.Length != expected)
                throw new ParameterContractViolationException(
                    "enumerate chunks", entry.StableId, expected, flat.Length);
            if (expected == 0) continue;

            if (source is IParameterLayoutSource)
            {
                int offset = 0;
                for (int j = 0; j < item.LocalSlots.Count; j++)
                {
                    var slot = item.LocalSlots[j];
                    if (!slot.ParameterCount.HasValue)
                        throw new ParameterLayoutNotReadyException(
                            "enumerate chunks", captured.Snapshot);
                    int count = checked((int)slot.ParameterCount.Value);
                    if (count == 0) continue;
                    if (offset + count > flat.Length)
                        throw new InvalidOperationException(
                            $"Parameter layout for '{entry.StableId}' describes more values than " +
                            "its flat parameter source contains.");

                    var values = new Vector<T>(count);
                    flat.AsSpan().Slice(offset, count).CopyTo(values.AsWritableSpan());
                    string localId = slot.StableId == "$"
                        ? entry.StableId
                        : entry.StableId + "/" + slot.StableId;
                    var role = entry.Role == ParameterSlotRole.Trainable ? slot.Role : entry.Role;
                    yield return new ParameterChunk<T>(
                        localId, role, new Tensor<T>(new[] { count }, values),
                        sourceTensor: null, writableInPlace: false);
                    offset += count;
                }
                if (offset != flat.Length)
                    throw new InvalidOperationException(
                        $"Parameter layout for '{entry.StableId}' describes {offset} values but " +
                        $"its flat parameter source contains {flat.Length}.");
                continue;
            }

            // Tensor(Vector) shares the Vector's storage. For native tensor sources the branch
            // above supplies the model's real backing tensor; this fallback is the explicit,
            // immutable-payload style used by scalar/tree/classical sources.
            yield return new ParameterChunk<T>(entry.StableId, entry.Role,
                new Tensor<T>(new[] { flat.Length }, flat),
                sourceTensor: null, writableInPlace: false);
        }
    }

    /// <summary>
    /// Restores a canonical stream directly when every destination is a live dense tensor.
    /// Returns false without writing when a component needs its custom flat setter or the caller
    /// supplied a different chunk framing. The caller retains its ordinary SetParameters fallback.
    /// </summary>
    internal bool TrySetParameterChunks(IReadOnlyList<Tensor<T>> chunks, Action? onRestoring = null)
    {
        lock (_surfaceGate)
        {
            // Writable storage alone does not authorize bypassing a nested model's setter.
            // Field adapters and canonical layers support value copies with cache invalidation.
            if (!HasComponents || CurrentComponents.Any(source =>
                !CanCopyChunkValues(source) && ParameterTransfer.ChunkRestoreAction(source) is null)) return false;
            PrepareSources(ParameterSurfaceIntent.Restore);
            if (!CaptureLayout().Snapshot.ParameterCount.HasValue) return false;
            var targets = GetParameterStateChunks().ToArray();
            if (targets.Length != chunks.Count) return false;
            for (int i = 0; i < targets.Length; i++)
            {
                if (!targets[i].IsWritableInPlace || !targets[i].Tensor.IsContiguous || targets[i].Tensor is SparseTensor<T>
                    || chunks[i] is SparseTensor<T> || targets[i].Tensor.Length != chunks[i].Length)
                    return false;
            }
            // Snapshot before any write: callers may supply reordered or aliased live views.
            var snapshot = AiDotNet.Training.TensorCheckpoint<T>.Capture(chunks);
            if (onRestoring is not null)
            {
                onRestoring();
                // A restore hook may detach copy-on-write fields. Resolve destinations again.
                if (!CaptureLayout().Snapshot.ParameterCount.HasValue)
                    throw new ArgumentException("Restore hook left the parameter layout unresolved.", nameof(chunks));
                targets = GetParameterStateChunks().ToArray();
                if (targets.Length != snapshot.Length || targets.Where((target, i) =>
                    !target.IsWritableInPlace || !target.Tensor.IsContiguous || target.Tensor is SparseTensor<T>
                    || target.Tensor.Length != snapshot[i].Length).Any())
                    throw new ArgumentException("Restore hook changed the parameter layout.", nameof(chunks));
            }
            // Build every child restore before writing. Nested models own their restore hooks;
            // bypassing those hooks would leave derived state or copy-on-write storage stale.
            var actions = new List<Action>();
            int offset = 0;
            foreach (var source in CurrentComponents)
            {
                if (source is not IParameterChunkSource<T> chunked)
                    throw new ArgumentException("Restore hook changed the parameter contract.", nameof(chunks));
                var live = chunked.GetParameterStateChunks().Where(c => c.Tensor.Length > 0).ToArray();
                if (offset + live.Length > targets.Length || live.Where((c, i) =>
                    !ReferenceEquals(c.Tensor, targets[offset + i].Tensor)).Any())
                    throw new ArgumentException("Restore hook changed the parameter layout.", nameof(chunks));
                var values = snapshot.Skip(offset).Take(live.Length).ToArray();
                if (CanCopyChunkValues(source))
                    actions.Add(() =>
                    {
                        for (int i = 0; i < live.Length; i++)
                            AiDotNet.Training.TensorCheckpoint<T>.CopyValues(values[i], live[i].Tensor);
                    });
                else
                {
                    var restore = ParameterTransfer.ChunkRestoreAction(source)
                        ?? throw new ArgumentException("Restore hook changed the parameter contract.", nameof(chunks));
                    actions.Add(() => restore(values));
                }
                offset += live.Length;
            }
            if (offset != targets.Length)
                throw new ArgumentException("Restore hook changed the parameter layout.", nameof(chunks));
            foreach (var action in actions) action();
            AiDotNet.NeuralNetworks.Layers.LayerBase<T>.NotifyParameterChunksRestored();
            return true;
        }
    }

    private static bool CanCopyChunkValues(IParameterSource<T> source)
        => source is TensorFieldParameterSource<T> or ResizableTensorFieldParameterSource<T>
            || source is AiDotNet.NeuralNetworks.Layers.LayerBase<T> layer && layer.CanRestoreParameterChunksInPlace()
            || source.GetType() == typeof(AiDotNet.SelfSupervisedLearning.LinearProjector<T>)
            || source.GetType() == typeof(AiDotNet.SelfSupervisedLearning.MLPProjector<T>)
            || source.GetType() == typeof(AiDotNet.SelfSupervisedLearning.SymmetricProjector<T>)
            || source.GetType() == typeof(AiDotNet.SelfSupervisedLearning.UnnormalizedProjector<T>);

    /// <summary>Restores slices using the exact manifest snapshot used to validate the vector.</summary>
    public void SetParameters(Vector<T> parameters)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));

        lock (_surfaceGate)
        {
            PrepareSources(ParameterSurfaceIntent.Restore);
            SetParametersCore(parameters);
        }
    }

    /// <summary>
    /// Restores every checkpoint slot whose stable identity and shape still match the live model.
    /// </summary>
    /// <remarks>
    /// This is the safe checkpoint path for fitted models whose constructor-time state layout can
    /// differ from their post-fit layout. A positional flat restore cannot recover after one field
    /// grows, disappears, or changes shape: every later value shifts into the wrong field even when
    /// the total count happens to agree. Stable-ID matching makes each field independent and leaves
    /// model-specific deserialization in control of slots whose topology it reconstructed itself.
    /// </remarks>
    public void SetMatchingParameters(
        Vector<T> parameters,
        ParameterLayoutSnapshot checkpointLayout)
        => SetMatchingParameters(parameters, checkpointLayout, requireEverySlot: false);

    /// <summary>
    /// Restores every checkpoint slot whose stable identity and shape still match the live model and, when
    /// <paramref name="requireEverySlot"/> is set, refuses a checkpoint that leaves any live slot unmatched.
    /// </summary>
    /// <param name="parameters">The checkpoint's flat parameter vector.</param>
    /// <param name="checkpointLayout">The checkpoint's slot manifest.</param>
    /// <param name="requireEverySlot">
    /// When true, a live slot with no checkpoint slot of the same stable ID, count and shape is an error: an
    /// <see cref="System.IO.InvalidDataException"/> naming every such slot is thrown before any source is written, so
    /// a checkpoint from an incompatible layout cannot load with part of the model left at its initialization.
    /// </param>
    internal void SetMatchingParameters(
        Vector<T> parameters,
        ParameterLayoutSnapshot checkpointLayout,
        bool requireEverySlot)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        if (checkpointLayout is null) throw new ArgumentNullException(nameof(checkpointLayout));
        if (checkpointLayout.ParameterCount != parameters.Length)
        {
            throw new ArgumentException(
                $"Checkpoint layout describes {checkpointLayout.ParameterCount?.ToString() ?? "an unresolved number of"} " +
                $"values, but the payload contains {parameters.Length}.",
                nameof(parameters));
        }

        lock (_surfaceGate)
        {
            PrepareSources(ParameterSurfaceIntent.Restore);
            var target = CaptureLayout();
            var checkpointSlots = new Dictionary<string, ParameterSlotDescriptor>(StringComparer.Ordinal);
            for (int i = 0; i < checkpointLayout.Slots.Count; i++)
            {
                var slot = checkpointLayout.Slots[i];
                ValidateCheckpointSlotGeometry(slot, parameters.Length, nameof(checkpointLayout));
                checkpointSlots.Add(slot.StableId, slot);
            }

            // Build the complete restore plan before mutating any source. Besides making malformed
            // checkpoint geometry fail atomically, this validates every narrowing conversion and
            // every slice used by a later source write.
            var pending = new List<(IParameterSource<T> Source, Vector<T> Payload)>();
            var unmatched = new List<string>();

            for (int entryIndex = 0; entryIndex < target.Entries.Count; entryIndex++)
            {
                var item = target.Entries[entryIndex];
                var source = item.Entry.Source;
                if (source is null || !item.ParameterCount.HasValue) continue;

                // A replaceable fitted vector/tensor can learn its width directly from its named
                // checkpoint slot. Unlike the ordinary flat restore, this remains unambiguous even
                // when several independent fitted fields are resizable.
                if (source is IVariableLengthParameterSource<T> variable && variable.CanResizeOnRestore
                    && checkpointSlots.TryGetValue(item.Entry.StableId, out var variableSlot)
                    && variableSlot.ParameterCount is long variableCount
                    && variableSlot.Offset is long variableOffset
                    && variableCount > 0)
                {
                    var variableValues = new Vector<T>(checked((int)variableCount));
                    parameters.AsSpan()
                        .Slice(checked((int)variableOffset), checked((int)variableCount))
                        .CopyTo(variableValues.AsWritableSpan());
                    pending.Add((source, variableValues));
                    continue;
                }

                int targetCount = checked((int)item.ParameterCount.Value);
                if (targetCount == 0) continue;
                var payload = new Vector<T>(targetCount);
                int payloadOffset = 0;
                bool completeMatch = true;

                for (int slotIndex = 0; slotIndex < item.LocalSlots.Count; slotIndex++)
                {
                    var localSlot = item.LocalSlots[slotIndex];
                    if (!localSlot.ParameterCount.HasValue)
                    {
                        completeMatch = false;
                        unmatched.Add(localSlot.StableId == "$" ? item.Entry.StableId : item.Entry.StableId + "/" + localSlot.StableId);
                        break;
                    }

                    int count = checked((int)localSlot.ParameterCount.Value);
                    if (count == 0) continue;
                    string stableId = localSlot.StableId == "$"
                        ? item.Entry.StableId
                        : item.Entry.StableId + "/" + localSlot.StableId;
                    if (!checkpointSlots.TryGetValue(stableId, out var checkpointSlot)
                        || checkpointSlot.ParameterCount != count
                        || !ParameterShapeComparer.AreEqual(localSlot.Shape, checkpointSlot.Shape)
                        || !checkpointSlot.Offset.HasValue)
                    {
                        completeMatch = false;
                        unmatched.Add(stableId);
                        break;
                    }

                    parameters.AsSpan()
                        .Slice(checked((int)checkpointSlot.Offset.Value), count)
                        .CopyTo(payload.AsWritableSpan().Slice(payloadOffset, count));
                    payloadOffset += count;
                }

                if (completeMatch && payloadOffset == targetCount)
                    pending.Add((source, payload));
                else if (completeMatch)
                    unmatched.Add(item.Entry.StableId);
            }

            if (requireEverySlot && unmatched.Count > 0)
            {
                throw new System.IO.InvalidDataException(
                    $"The checkpoint does not match this model's parameter layout: no saved slot with the same identity and " +
                    $"shape for {string.Join(", ", unmatched)}. It was probably saved by a version with a different " +
                    "architecture; retrain the model and save it again.");
            }

            if (requireEverySlot)
            {
                // The other direction: a saved slot this model has no place for (a checkpoint with more layers than
                // the live model) would be dropped silently, and the model would predict without those weights.
                var live = new HashSet<string>(StringComparer.Ordinal);
                for (int entryIndex = 0; entryIndex < target.Entries.Count; entryIndex++)
                {
                    var item = target.Entries[entryIndex];
                    live.Add(item.Entry.StableId);
                    for (int slotIndex = 0; slotIndex < item.LocalSlots.Count; slotIndex++)
                    {
                        var localSlot = item.LocalSlots[slotIndex];
                        live.Add(localSlot.StableId == "$" ? item.Entry.StableId : item.Entry.StableId + "/" + localSlot.StableId);
                    }
                }

                var discarded = new List<string>();
                foreach (var saved in checkpointLayout.Slots)
                {
                    // A buffer is persisted by name in the declared state as well, so one that has since left the
                    // parameter vector is not lost.
                    if (saved.Role != ParameterSlotRole.Buffer
                        && saved.ParameterCount is long savedCount && savedCount > 0 && !live.Contains(saved.StableId))
                        discarded.Add(saved.StableId);
                }

                if (discarded.Count > 0)
                {
                    throw new System.IO.InvalidDataException(
                        $"The checkpoint holds parameters this model has no place for: {string.Join(", ", discarded)}. " +
                        "It was probably saved with a different architecture (for example more layers); build the model " +
                        "with the checkpoint's configuration, or retrain it and save it again.");
                }
            }

            for (int i = 0; i < pending.Count; i++)
                pending[i].Source.SetParameters(pending[i].Payload);
        }
    }

    private static void ValidateCheckpointSlotGeometry(
        ParameterSlotDescriptor slot,
        int payloadLength,
        string parameterName)
    {
        if (!slot.ParameterCount.HasValue || !slot.Offset.HasValue)
        {
            throw new ArgumentException(
                $"Checkpoint slot '{slot.StableId}' has unresolved range geometry.",
                parameterName);
        }

        long count = slot.ParameterCount.Value;
        long offset = slot.Offset.Value;
        if (count < 0 || offset < 0 || offset > payloadLength || count > payloadLength - offset)
        {
            throw new ArgumentException(
                $"Checkpoint slot '{slot.StableId}' describes offset {offset} and count {count}, " +
                $"which do not fit a {payloadLength}-value payload.",
                parameterName);
        }
    }

    private void SetParametersCore(Vector<T> parameters)
    {

        var captured = CaptureLayout();
        // A vector exactly as long as the current layout resizes nothing, so no variable-length component has
        // to be singled out. Several empty fitted vectors (a Prophet model with neither holidays nor regressors)
        // are each resizable, and asking which one takes the remainder made every such restore throw even
        // though there was no remainder.
        bool exactLength = captured.Snapshot.ParameterCount.HasValue
            && parameters.Length == captured.Snapshot.ParameterCount.Value;
        int variableIndex = exactLength ? -1 : FindVariableEntryIndex(captured.Entries);
        if (variableIndex >= 0 &&
            (!captured.Snapshot.ParameterCount.HasValue ||
             parameters.Length != captured.Snapshot.ParameterCount.Value))
        {
            // A variable tail gets whatever remains after every fixed component. Materialize fixed
            // neural networks first so their checkpoint spans are known before the remainder is
            // calculated; the variable source itself deliberately learns its width from the slice.
            for (int i = 0; i < variableIndex; i++)
            {
                if (TryGetNetwork(captured.Entries[i].Entry.Source, out var network))
                    network.MaterializeParameters();
            }
            captured = CaptureLayout();
            variableIndex = FindVariableEntryIndex(captured.Entries);
        }
        else if (captured.Snapshot.ParameterCount.HasValue &&
            parameters.Length != captured.Snapshot.ParameterCount.Value)
        {
            // Materialize in stable flat-vector order and stop as soon as the incoming length is
            // explained. A checkpoint may honestly contain only the prefix of networks that have
            // executed (A3C can run its policy before its value network); materializing every fresh
            // component would invent a longer target layout than the source actually emitted.
            for (int i = 0; i < captured.Entries.Count; i++)
            {
                if (TryGetNetwork(captured.Entries[i].Entry.Source, out var network))
                    network.MaterializeParameters();

                captured = CaptureLayout();
                long? recapturedCount = captured.Snapshot.ParameterCount;
                if (!recapturedCount.HasValue || recapturedCount.Value >= parameters.Length) break;
            }
        }
        var layout = captured.Snapshot;
        long fixedParameterCount;
        if (variableIndex < 0)
        {
            if (!layout.ParameterCount.HasValue)
                throw new ParameterLayoutNotReadyException("restore", layout);
            fixedParameterCount = layout.ParameterCount.Value;
        }
        else
        {
            fixedParameterCount = 0;
            for (int i = 0; i < captured.Entries.Count; i++)
            {
                if (i == variableIndex) continue;
                if (!captured.Entries[i].ParameterCount.HasValue)
                    throw new ParameterLayoutNotReadyException("restore", layout);
                fixedParameterCount = checked(
                    fixedParameterCount + (captured.Entries[i].ParameterCount ?? throw new InvalidOperationException("captured.Entries[i].ParameterCount is null where it is required.")));
            }
        }
        if (variableIndex < 0 && parameters.Length != fixedParameterCount)
            throw new ArgumentException(
                $"Expected {fixedParameterCount} parameters, got {parameters.Length}"
                + (parameters.Length < fixedParameterCount
                    ? $" (short by {fixedParameterCount - parameters.Length}). "
                    : $" (long by {parameters.Length - fixedParameterCount}). ")
                + DescribeExpectedLayout(captured, variableIndex),
                nameof(parameters));
        if (variableIndex >= 0 && parameters.Length < fixedParameterCount)
            throw new ArgumentException(
                $"Expected at least {fixedParameterCount} parameters for the fixed components, " +
                $"got {parameters.Length}.", nameof(parameters));

        // Slice by the captured layout, never by re-querying live source counts. The same immutable
        // snapshot validated the total above and records each source's declared span, so lazy
        // materialization cannot shift every component that follows it during restore.
        int offset = 0;
        for (int i = 0; i < captured.Entries.Count; i++)
        {
            var item = captured.Entries[i];
            var source = item.Entry.Source;
            if (source is null) continue;
            int count = i == variableIndex
                ? checked(parameters.Length - offset)
                : checked((int)(item.ParameterCount ?? throw new InvalidOperationException("item.ParameterCount is null where it is required.")));
            if (count == 0) continue;
            var slice = new Vector<T>(count);
            parameters.AsSpan().Slice(offset, count).CopyTo(slice.AsWritableSpan());
            offset += count;
            source.SetParameters(slice);
        }
    }

    /// <summary>
    /// Materializes nested neural-network sources before a checkpoint manifest is captured.
    /// </summary>
    /// <remarks>
    /// Neural-network serialization materializes lazy weights. A containing model must do the
    /// same before capturing its own flat vector; otherwise the nested serializer can grow the
    /// layout after the outer snapshot has already been written.
    /// </remarks>
    public void MaterializeCheckpointSources()
    {
        PrepareParameterSurface(ParameterSurfaceIntent.Checkpoint);
    }

    /// <summary>
    /// Writes the structural state required by variable-topology parameter sources.
    /// </summary>
    internal void WriteParameterTopologies(BinaryWriter writer)
    {
        if (writer is null) throw new ArgumentNullException(nameof(writer));

        lock (_surfaceGate)
        {
            var ordered = OrderedEntries();
            writer.Write(ordered.Count);
            for (int i = 0; i < ordered.Count; i++)
            {
                writer.Write(ordered[i].StableId);
                if (ordered[i].Source is not IParameterTopologySource topology)
                {
                    writer.Write(false);
                    continue;
                }

                writer.Write(true);
                using var payload = new MemoryStream();
                using (var payloadWriter = new BinaryWriter(
                           payload, Encoding.UTF8, leaveOpen: true))
                {
                    topology.WriteParameterTopology(payloadWriter);
                    payloadWriter.Flush();
                }
                writer.Write(checked((int)payload.Length));
                writer.Write(payload.GetBuffer(), 0, checked((int)payload.Length));
            }
        }
    }

    /// <summary>
    /// Restores variable parameter topology before a flat parameter vector is distributed.
    /// </summary>
    internal void ReadParameterTopologies(BinaryReader reader)
    {
        if (reader is null) throw new ArgumentNullException(nameof(reader));

        lock (_surfaceGate)
        {
            var ordered = OrderedEntries();
            int count = reader.ReadInt32();
            if (count != ordered.Count)
                throw new InvalidDataException(
                    $"Parameter topology contains {count} components, but the live model declares {ordered.Count}.");

            for (int i = 0; i < count; i++)
            {
                string stableId = reader.ReadString();
                if (!string.Equals(stableId, ordered[i].StableId, StringComparison.Ordinal))
                    throw new InvalidDataException(
                        $"Parameter topology component {i} is '{stableId}', but the live model declares " +
                        $"'{ordered[i].StableId}'.");

                bool hasTopology = reader.ReadBoolean();
                if (!hasTopology) continue;

                int length = reader.ReadInt32();
                if (length < 0)
                    throw new InvalidDataException(
                        $"Parameter topology component '{stableId}' has negative length {length}.");
                byte[] payload = reader.ReadBytes(length);
                if (payload.Length != length)
                    throw new EndOfStreamException(
                        $"Parameter topology component '{stableId}' ended before its declared length.");
                if (ordered[i].Source is not IParameterTopologySource topology)
                    throw new InvalidDataException(
                        $"Parameter topology component '{stableId}' has saved structure, but the live " +
                        "parameter source cannot restore structure.");

                using var stream = new MemoryStream(payload, writable: false);
                using var payloadReader = new BinaryReader(stream, Encoding.UTF8, leaveOpen: false);
                topology.ReadParameterTopology(payloadReader);
                if (stream.Position != stream.Length)
                    throw new InvalidDataException(
                        $"Parameter topology component '{stableId}' did not consume its complete payload.");
            }
        }
    }

    /// <summary>
    /// Advances every generated or manually registered component to one common lifecycle boundary.
    /// </summary>
    public void PrepareParameterSurface(ParameterSurfaceIntent intent)
    {
        lock (_surfaceGate)
        {
            PrepareSources(intent);
        }
    }

    private CapturedLayout CaptureLayout()
    {
        var ordered = OrderedEntries();
        var slots = new List<ParameterSlotDescriptor>();
        var captured = new List<CapturedEntry>(ordered.Count);
        var identities = new HashSet<string>(StringComparer.Ordinal);
        long offset = 0;
        bool offsetKnown = true;

        for (int i = 0; i < ordered.Count; i++)
        {
            var entry = ordered[i];
            IReadOnlyList<ParameterSlotDescriptor> local;
            if (entry.Source is null)
            {
                local = new[]
                {
                    new ParameterSlotDescriptor(
                        "$", entry.Role, ParameterReadiness.ShapeDeferred, null)
                };
            }
            else if (entry.Source is IParameterManifestProvider manifestProvider)
            {
                local = manifestProvider.ParameterLayout.Slots;
            }
            else if (entry.Source is IParameterLayoutSource layoutSource)
            {
                local = layoutSource.GetParameterLayout()
                    ?? throw new InvalidOperationException(
                        $"Parameter component '{entry.StableId}' returned a null layout.");
            }
            else
            {
                long count = entry.Source.ParameterCount;
                if (count < 0)
                    throw new ParameterContractViolationException(
                        "capture layout", entry.StableId, 0, count);
                local = new[]
                {
                    new ParameterSlotDescriptor(
                        "$", entry.Role,
                        count == 0 ? ParameterReadiness.ParameterFree : ParameterReadiness.Materialized,
                        count)
                };
            }

            long entryCount = 0;
            bool entryCountKnown = true;
            for (int j = 0; j < local.Count; j++)
            {
                var localSlot = local[j] ?? throw new InvalidOperationException(
                    $"Parameter component '{entry.StableId}' returned a null layout slot.");
                var normalizedReadiness = localSlot.Readiness;
                long? normalizedCount = localSlot.ParameterCount;
                if (!normalizedCount.HasValue)
                {
                    if (entry.Availability == ParameterAvailability.Fit)
                    {
                        // A fit-produced buffer is not an optional architecture branch. Treating
                        // all absent buffers as ConditionalAbsent made fresh fitted models look
                        // like concrete zero-parameter models and let gates pass vacuously.
                        normalizedReadiness = ParameterReadiness.FitDeferred;
                    }
                    else if (entry.Availability == ParameterAvailability.Conditional
                        || entry.Role == ParameterSlotRole.Buffer)
                    {
                        // An absent optional/buffer slot contributes no values to this concrete
                        // snapshot. It may appear in a later snapshot, but must not block unrelated
                        // parameter reads as though a trainable shape were missing.
                        normalizedReadiness = ParameterReadiness.ConditionalAbsent;
                        normalizedCount = 0;
                    }
                    else if (entry.Availability == ParameterAvailability.External)
                    {
                        normalizedReadiness = ParameterReadiness.External;
                        normalizedCount = 0;
                    }
                }
                string id = localSlot.StableId == "$"
                    ? entry.StableId
                    : entry.StableId + "/" + localSlot.StableId;
                ParameterStableId.Validate(id, nameof(localSlot.StableId));
                if (!identities.Add(id))
                    throw new InvalidOperationException(
                        $"Parameter manifest contains duplicate stable slot ID '{id}'.");

                var role = localSlot.Role == ParameterSlotRole.Trainable
                    ? entry.Role
                    : localSlot.Role;
                slots.Add(new ParameterSlotDescriptor(
                    id, role, normalizedReadiness, normalizedCount,
                    offsetKnown ? offset : (long?)null,
                    localSlot.Shape,
                    localSlot.ElementType,
                    role == localSlot.Role ? localSlot.UpdatePolicy : null,
                    role == localSlot.Role ? localSlot.Persistence : null,
                    role == localSlot.Role ? localSlot.Ownership : null,
                    entry.Availability,
                    materializedParameterCount: localSlot.MaterializedParameterCount));

                if (normalizedCount.HasValue)
                {
                    entryCount = checked(entryCount + normalizedCount.Value);
                    if (offsetKnown) offset = checked(offset + normalizedCount.Value);
                }
                else
                {
                    entryCountKnown = false;
                    offsetKnown = false;
                }
            }
            captured.Add(new CapturedEntry(entry, local,
                entryCountKnown ? entryCount : (long?)null));
        }

        var capturedEntries = captured.AsReadOnly();
        return new CapturedLayout(new ParameterLayoutSnapshot(slots), capturedEntries);
    }

    // An accessor whose component is currently absent (Current is null) holds no storage, so it can
    // never be the same storage as anything else. Comparing it by reference made two absent
    // components "the same storage": a detector with neither a backbone nor a neck either dropped the
    // second registration silently or, when their availabilities differed, refused to register at all.
    private static bool ReferencesSameSource(IParameterSource<T>? registered, IParameterSource<T> candidate)
    {
        if (ReferenceEquals(registered, candidate)) return true;

        IParameterSource<T>? candidateCurrent = candidate is ComponentAccessorParameterSource<T> candidateAccessor
            ? candidateAccessor.Current
            : candidate;
        if (candidateCurrent is null) return false;

        return registered is ComponentCollectionParameterSource<T> collection && collection.ContainsCurrent(candidateCurrent)
            || registered is ComponentAccessorParameterSource<T> accessor
               && accessor.Current is not null && SameReference(accessor.Current, candidateCurrent)
            || candidate is ComponentAccessorParameterSource<T> && SameReference(candidateCurrent, registered);
    }

    // Identity through object-typed parameters, so the comparison is by reference for any source type.
    private static bool SameReference(object? left, object? right) => ReferenceEquals(left, right);

    private static bool TryGetNetwork(
        IParameterSource<T>? source,
        [System.Diagnostics.CodeAnalysis.NotNullWhen(true)] out NeuralNetworks.NeuralNetworkBase<T>? network)
    {
        var current = source is ComponentAccessorParameterSource<T> accessor
            ? accessor.Current
            : source;
        if (current is NeuralNetworks.NeuralNetworkBase<T> found)
        {
            network = found;
            return true;
        }

        network = null;
        return false;
    }

    private static int FindVariableEntryIndex(IReadOnlyList<CapturedEntry> entries)
    {
        int found = -1;
        for (int i = 0; i < entries.Count; i++)
        {
            if (entries[i].Entry.Source is not IVariableLengthParameterSource<T> variable) continue;
            // A replaceable vector stops being a variable restore target once materialized. It
            // remains in the marker family so its canonical order never changes across lifecycle
            // states, but it is now an ordinary exact-width component. More than one such fixed
            // vector is therefore harmless; more than one ACTIVE variable target is ambiguous.
            if (!variable.CanResizeOnRestore) continue;
            if (found >= 0)
                throw new InvalidOperationException(
                    "A parameter manifest may contain at most one resizable variable-length component.");
            found = i;
        }

        if (found >= 0 && found != entries.Count - 1)
            throw new InvalidOperationException(
                $"Variable-length parameter component '{entries[found].Entry.StableId}' must be " +
                "last in stable-ID order so its restore slice is unambiguous.");
        return found;
    }

    /// <summary>
    /// Materializes shape-resolved child sources before an operation that reads or writes concrete
    /// values. The manifest property itself remains allocation-free, so callers can still inspect
    /// readiness without paying for storage.
    /// </summary>
    private void PrepareSources(ParameterSurfaceIntent intent)
    {
        // Every surface operation holds _surfaceGate (re-entrant, so only the owning thread can get
        // back in here), so a component that is still being prepared when this registry is entered
        // again means the component graph leads back to its own owner. Recursing would never end: a
        // model that registered itself as its own child overflowed the stack and killed the process,
        // which no caller can catch. Report the cycle while it is still an ordinary exception.
        if (_preparingStableId is { } inProgress)
            throw new InvalidOperationException(
                $"The parameter component graph contains a cycle: component '{inProgress}' leads back to " +
                "a model whose parameter surface is already being prepared. A model must not be registered, " +
                "directly or through one of its children, as a parameter component of itself.");

        var ordered = OrderedEntries();
        try
        {
            for (int i = 0; i < ordered.Count; i++)
            {
                var source = ordered[i].Source;
                _preparingStableId = ordered[i].StableId;
                if (source is IParameterSurfaceLifecycle lifecycle)
                    lifecycle.PrepareParameterSurface(intent);
                else if (intent != ParameterSurfaceIntent.Describe
                    && source is IParameterMaterializationSource materializer)
                    materializer.MaterializeParameters();
            }
        }
        finally
        {
            _preparingStableId = null;
        }
    }

    /// <summary>Stable ID of the component <see cref="PrepareSources"/> is preparing, or null when idle.</summary>
    private string? _preparingStableId;

    private List<Entry> OrderedEntries()
    {
        var ordered = new List<Entry>(_entries);
        ordered.Sort((left, right) =>
        {
            // A restore cannot know where a variable-width component ends unless it owns the
            // tail. Enforce that centrally instead of requiring every author and generator to
            // encode this mechanical rule into an otherwise semantic stable ID.
            bool leftVariable = left.Source is IVariableLengthParameterSource<T>;
            bool rightVariable = right.Source is IVariableLengthParameterSource<T>;
            if (leftVariable != rightVariable) return leftVariable ? 1 : -1;
            return CompareStableIds(left.StableId, right.StableId);
        });
        return ordered;
    }

    /// <summary>
    /// Orders stable IDs segment by segment, comparing all-digit segments NUMERICALLY.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Flat parameter order is this comparison, so it decides the layout of every checkpoint. A plain
    /// ordinal sort is lexicographic, which puts <c>layer/10</c> before <c>layer/2</c> -- so a model
    /// gaining its TENTH component silently reorders its whole parameter vector and every checkpoint
    /// written before that point restores into the wrong slots. Nothing would report an error; the
    /// lengths still match.
    /// </para>
    /// <para>
    /// Fixing it here rather than by zero-padding at the emitter is deliberate. Padding works only
    /// while every generator, every hand-written registration and every future emitter remembers to
    /// do it, and the failure mode for forgetting is silent checkpoint corruption. Ordering is the
    /// single choke point that all of them pass through.
    /// </para>
    /// <para>
    /// Existing data is unaffected: the legacy IDs are already <c>:D8</c> zero-padded, and numeric
    /// comparison of equal-width zero-padded digits gives the same order ordinal comparison did.
    /// </para>
    /// </remarks>
    internal static int CompareStableIds(string left, string right)
    {
        int li = 0, ri = 0;
        while (li < left.Length && ri < right.Length)
        {
            int lEnd = left.IndexOf('/', li);
            if (lEnd < 0) lEnd = left.Length;
            int rEnd = right.IndexOf('/', ri);
            if (rEnd < 0) rEnd = right.Length;

            int cmp = CompareSegment(left, li, lEnd, right, ri, rEnd);
            if (cmp != 0) return cmp;

            li = lEnd + 1;
            ri = rEnd + 1;
        }

        // A prefix sorts before the id that extends it: "layer" before "layer/0".
        return (left.Length - li).CompareTo(right.Length - ri);
    }

    private static int CompareSegment(string a, int aStart, int aEnd, string b, int bStart, int bEnd)
    {
        bool aNumeric = IsAllDigits(a, aStart, aEnd);
        bool bNumeric = IsAllDigits(b, bStart, bEnd);

        if (aNumeric && bNumeric)
        {
            // Compare by value, using length after skipping leading zeros so arbitrarily long
            // numbers work without parsing (and without overflowing).
            int aDigits = SkipLeadingZeros(a, aStart, aEnd);
            int bDigits = SkipLeadingZeros(b, bStart, bEnd);
            int aLen = aEnd - aDigits, bLen = bEnd - bDigits;
            if (aLen != bLen) return aLen.CompareTo(bLen);

            for (int i = 0; i < aLen; i++)
            {
                int d = a[aDigits + i].CompareTo(b[bDigits + i]);
                if (d != 0) return d;
            }

            // Equal in value: fall back to the raw text so the order stays total and deterministic
            // when two ids differ only by zero padding.
            return string.CompareOrdinal(a, aStart, b, bStart, Math.Max(aEnd - aStart, bEnd - bStart));
        }

        // A numeric segment sorts before an alphabetic one, so mixed sets stay deterministic.
        if (aNumeric != bNumeric) return aNumeric ? -1 : 1;

        int len = Math.Min(aEnd - aStart, bEnd - bStart);
        int ordinal = string.CompareOrdinal(a, aStart, b, bStart, len);
        return ordinal != 0 ? ordinal : (aEnd - aStart).CompareTo(bEnd - bStart);
    }

    private static bool IsAllDigits(string value, int start, int end)
    {
        if (start >= end) return false;
        for (int i = start; i < end; i++)
        {
            if (value[i] < '0' || value[i] > '9') return false;
        }

        return true;
    }

    private static int SkipLeadingZeros(string value, int start, int end)
    {
        int i = start;
        while (i < end - 1 && value[i] == '0') i++;
        return i;
    }

    /// <summary>
    /// The live chunks of a registered source, seeing through the generated component adapters; or
    /// null when the source can only be read as a flat copy.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The parameter generator registers a component member through
    /// <see cref="ComponentAccessorParameterSource{T}"/> (one component) or
    /// <see cref="ComponentCollectionParameterSource{T}"/> (a collection). Neither adapter is a chunk
    /// source, so every component registered that way used to be enumerated as a detached COPY,
    /// even when the component itself exposed live, zero-copy chunks - a layer, a network, a
    /// computer-vision building block. A tape-based training step keys gradients by tensor
    /// reference and can only update live tensors, so everything behind those adapters was
    /// silently untrainable through the registry.
    /// </para>
    /// <para>
    /// The adapters are only seen through when the component (or every collection member) is itself
    /// a chunk source; anything else keeps the per-slot copy path unchanged. Stable ids follow the
    /// adapters' own layout scheme - an accessor passes its component's ids through, a collection
    /// prefixes each member's with <c>index=NNNNNNNN</c> - so the chunk ids match the layout either way.
    /// </para>
    /// </remarks>
    private static IEnumerable<ParameterChunk<T>>? LiveChunksOf(IParameterSource<T> source)
    {
        switch (source)
        {
            case IParameterChunkSource<T> chunked:
                return chunked.GetParameterStateChunks();

            case ComponentAccessorParameterSource<T> accessor:
                return accessor.Current is IParameterChunkSource<T> component
                    && component is IParameterLayoutSource or IParameterManifestProvider
                    ? component.GetParameterStateChunks()
                    : null;

            case ComponentCollectionParameterSource<T> collection:
                var members = collection.Current.ToList();
                foreach (var member in members)
                {
                    if (member is not IParameterChunkSource<T>
                        || member is not (IParameterLayoutSource or IParameterManifestProvider))
                    {
                        return null;
                    }
                }

                return CollectionChunks(members);

            default:
                return null;
        }
    }

    /// <summary>
    /// The persistent tensors the components leave out of their parameter vectors, in the order of the vector.
    /// </summary>
    internal IEnumerable<Tensor<T>> NonParameterBuffers()
        => OrderedEntries().SelectMany(entry => ComponentsBehind(entry.Source)).OfType<INonParameterBufferSource<T>>()
            .SelectMany(source => source.NonParameterBuffers());

    // The components behind a generated adapter, or the source itself.
    private static IEnumerable<object?> ComponentsBehind(IParameterSource<T>? source) => source switch
    {
        ComponentAccessorParameterSource<T> accessor => new object?[] { accessor.Current },
        ComponentCollectionParameterSource<T> collection => collection.Current,
        _ => new object?[] { source },
    };

    private static IEnumerable<ParameterChunk<T>> CollectionChunks(List<IParameterSource<T>> members)
    {
        for (int index = 0; index < members.Count; index++)
        {
            string prefix = $"index={index:D8}";
            foreach (var chunk in ((IParameterChunkSource<T>)members[index]).GetParameterStateChunks())
            {
                string id = chunk.StableId == "$" ? prefix : prefix + "/" + chunk.StableId;
                yield return new ParameterChunk<T>(id, chunk.Role, chunk.Tensor, chunk.SourceTensor, chunk.IsWritableInPlace);
            }
        }
    }
}
