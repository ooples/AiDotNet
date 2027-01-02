using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using AiDotNet.Attributes;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using Newtonsoft.Json.Serialization;

namespace AiDotNet.Models;

/// <summary>A diagnostic about the origin of saved weights that must survive another save.
/// Named options readers already consume and ignore unknown keys.</summary>
internal interface IPendingOptionsMigration
{
    string? PendingMigrationKey { get; }
}

internal interface IValidatableModelState
{
    void ValidateModelState();
}

/// <summary>
/// Attaches declared state to a payload whose format this code does not know.
/// </summary>
/// <remarks>
/// <para>
/// There are twenty-six parallel model base hierarchies, each with its own <c>byte[] Serialize()</c>
/// and its own format -- some JSON, some binary, some nested metadata. They are siblings over the
/// same interfaces rather than a hierarchy, so there is no one place to put a state block and no
/// single format to put it in.
/// </para>
/// <para>
/// So the state is appended as a SUFFIX and located from the END: the trailer is the magic and the
/// block length, which means the existing payload in front of it is untouched and does not need to
/// be understood. A payload written before this existed simply has no trailer, so it reads back
/// exactly as it always did -- old checkpoints keep working instead of failing on a format they
/// could not have known about.
/// </para>
/// </remarks>
public static class ModelStateEnvelope
{
    private const int Magic = unchecked((int)0xA1D057A7);
    private const int TrailerLength = sizeof(int) * 2;

    /// <summary>The entry that says how the saved model was constructed.</summary>
    internal const string ConstructionEntry = "$construction";

    /// <summary>
    /// Reads one entry of a payload's state block without a model to restore it into, or null when there is none.
    /// </summary>
    internal static byte[]? FindEntry(Stream payload, string name)
    {
        long length = payload.Length;
        if (length < TrailerLength) return null;
        long resumeAt = payload.Position;
        try
        {
            var trailer = new byte[TrailerLength];
            payload.Position = length - TrailerLength;
            ReadExactly(payload, trailer);
            int blockLength = BitConverter.ToInt32(trailer, 0);
            long start = length - TrailerLength - blockLength;
            if (BitConverter.ToInt32(trailer, sizeof(int)) != Magic || blockLength < 0 || start < 0) return null;

            using var block = new AiDotNet.Helpers.PayloadWindowStream(payload, start, blockLength);
            using var reader = new BinaryReader(block, System.Text.Encoding.UTF8, leaveOpen: true);
            int count = reader.ReadInt32();
            for (int i = 0; i < count; i++)
            {
                string entry = reader.ReadString();
                int size = reader.ReadInt32();
                if (size < 0 || size > block.Length - block.Position)
                    throw new InvalidDataException($"State '{entry}' declares an invalid length {size}.");
                if (string.Equals(entry, name, StringComparison.Ordinal))
                {
                    var bytes = reader.ReadBytes(size);
                    if (bytes.Length != size) throw new InvalidDataException($"State '{entry}' is truncated.");
                    return bytes;
                }
                block.Seek(size, SeekOrigin.Current);
            }

            return null;
        }
        finally
        {
            payload.Position = resumeAt;
        }
    }

    /// <summary>Where the declared-state block of a payload begins, or null when it has none. The stream keeps its position.</summary>
    internal static long? BlockStart(Stream payload)
    {
        long length = payload.Length;
        if (length < TrailerLength) return null;
        long resumeAt = payload.Position;
        try
        {
            var trailer = new byte[TrailerLength];
            payload.Position = length - TrailerLength;
            ReadExactly(payload, trailer);
            int blockLength = BitConverter.ToInt32(trailer, 0);
            long start = length - TrailerLength - blockLength;
            return BitConverter.ToInt32(trailer, sizeof(int)) == Magic && blockLength >= 0 && start >= 0 ? start : null;
        }
        finally
        {
            payload.Position = resumeAt;
        }
    }

    /// <summary>Whether a payload ends with a declared-state block.</summary>
    /// <param name="payload">The whole payload.</param>
    internal static bool HasState(byte[] payload)
    {
        if (payload.Length < TrailerLength || BitConverter.ToInt32(payload, payload.Length - sizeof(int)) != Magic) return false;
        int blockLength = BitConverter.ToInt32(payload, payload.Length - TrailerLength);
        return blockLength >= 0 && blockLength <= payload.Length - TrailerLength;
    }

    /// <summary>Appends the declared state to a payload, or returns it unchanged when none exists.</summary>
    /// <typeparam name="T">The model's numeric type.</typeparam>
    /// <param name="state">The model's declared state.</param>
    /// <param name="payload">Whatever the base already produced.</param>
    /// <returns>The payload, with a state trailer when there is state to carry.</returns>
    /// <remarks>
    /// This is a save: it passes the same licence check as a model's <c>Serialize</c> and counts as one operation,
    /// however many member models the state holds.
    /// </remarks>
    public static byte[] Append<T>(ModelStateRegistry<T> state, byte[] payload)
    {
        if (state is null || state.Count == 0) return payload;
        AiDotNet.Helpers.ModelPersistenceGuard.EnforceBeforeSerialize();
        return AppendOwned(state, payload);
    }

    /// <summary>
    /// <see cref="Append{T}"/> for a model's own <c>Serialize</c>, which has already passed the licence check and
    /// been counted: the member models written here are part of that one save.
    /// </summary>
    internal static byte[] AppendOwned<T>(ModelStateRegistry<T> state, byte[] payload)
    {
        if (state is null || state.Count == 0) return payload;

        using var buffer = new MemoryStream();
        // Member models written here are part of one save, already checked and counted by the caller. Without the
        // scope each member counted again: saving a 100-tree ensemble spent 101 of a trial's 10 save operations
        // and failed.
        using (AiDotNet.Helpers.ModelPersistenceGuard.InternalOperation())
        using (var writer = new BinaryWriter(buffer, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            state.WriteAll(writer);
            writer.Flush();
        }

        var block = buffer.ToArray();
        var result = new byte[payload.Length + block.Length + TrailerLength];

        Buffer.BlockCopy(payload, 0, result, 0, payload.Length);
        Buffer.BlockCopy(block, 0, result, payload.Length, block.Length);
        Buffer.BlockCopy(BitConverter.GetBytes(block.Length), 0, result, payload.Length + block.Length, sizeof(int));
        Buffer.BlockCopy(BitConverter.GetBytes(Magic), 0, result, payload.Length + block.Length + sizeof(int), sizeof(int));

        return result;
    }

    /// <summary>Applies and strips a state trailer, returning the payload the base should read.</summary>
    /// <typeparam name="T">The model's numeric type.</typeparam>
    /// <param name="state">The model's declared state.</param>
    /// <param name="payload">The stored bytes.</param>
    /// <returns>The payload without its trailer, or the original when there is none.</returns>
    /// <summary>
    /// Splits off the declared-state block and STAGES it without installing anything: the returned action installs
    /// it. <paramref name="hasFallibleCommit"/> reports whether that action can still throw (see
    /// <see cref="ModelStateRegistry{T}.StageAll"/>).
    /// </summary>
    /// <summary>
    /// Streaming form of <see cref="AppendOwned{T}(ModelStateRegistry{T}, byte[])"/>: writes the declared-state
    /// block and trailer at the destination's current position, directly after a payload that was streamed there.
    /// </summary>
    /// <remarks>
    /// The byte layout is identical to the array form, so a payload written either way reads back either way.
    /// </remarks>
    internal static void AppendOwned<T>(ModelStateRegistry<T> state, Stream destination)
    {
        if (destination is null) throw new ArgumentNullException(nameof(destination));
        if (state is null || state.Count == 0) return;

        int pending = CloneEngine.PendingSegments;
        using var block = new AiDotNet.Helpers.ChunkedMemoryStream(int.MaxValue, length => new NotSupportedException(
            $"The declared-state block would be {length:N0} bytes; its trailer records the length as a 32-bit value."));
        using (AiDotNet.Helpers.ModelPersistenceGuard.InternalOperation())
        using (var writer = new BinaryWriter(block, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            state.WriteAll(writer);
            writer.Flush();
        }

        // Networks the block names by number: they may be larger than the block can be.
        NestedNetworkSegments.Write(destination, CloneEngine.TakeSegments(pending));
        block.Position = 0;
        block.CopyTo(destination);
        using var trailer = new BinaryWriter(destination, System.Text.Encoding.UTF8, leaveOpen: true);
        trailer.Write((int)block.Length);
        trailer.Write(Magic);
        trailer.Flush();
    }

    /// <summary>
    /// Streaming form of the extract methods: applies the declared-state block found at the end of
    /// <paramref name="payload"/> and returns the length of the model payload in front of it.
    /// </summary>
    /// <param name="state">The declared state to restore, or an empty registry to only locate the payload end.</param>
    /// <param name="payload">A seekable stream holding exactly one serialized payload, positioned anywhere.</param>
    /// <param name="restoreAfterParameters">
    /// Null restores every entry; true or false restores only the entries that apply after or before parameters.
    /// </param>
    /// <returns>The inner payload length. The stream is left at position 0.</returns>
    internal static long ReadOwned<T>(ModelStateRegistry<T> state, Stream payload, bool? restoreAfterParameters)
    {
        if (payload is null) throw new ArgumentNullException(nameof(payload));
        if (!payload.CanSeek)
            throw new ArgumentException("Reading a declared-state trailer needs a seekable stream.", nameof(payload));

        long length = payload.Length;
        long innerLength = length;
        if (length >= TrailerLength)
        {
            payload.Position = length - TrailerLength;
            var trailer = new byte[TrailerLength];
            ReadExactly(payload, trailer);
            int blockLength = BitConverter.ToInt32(trailer, 0);
            int magic = BitConverter.ToInt32(trailer, sizeof(int));
            long candidateInner = length - TrailerLength - blockLength;
            if (magic == Magic && blockLength >= 0 && candidateInner >= 0)
            {
                innerLength = NestedNetworkSegments.Read(payload, candidateInner)?.Start ?? candidateInner;
                if (state is not null && state.Count > 0)
                {
                    using var block = new AiDotNet.Helpers.PayloadWindowStream(payload, candidateInner, blockLength);
                    using var reader = new BinaryReader(block, System.Text.Encoding.UTF8, leaveOpen: true);
                    using var memberScope = AiDotNet.Helpers.ModelPersistenceGuard.InternalOperation();
                    if (!restoreAfterParameters.HasValue) state.ReadAll(reader);
                    else if (restoreAfterParameters.Value) state.ReadAfterParameters(reader);
                    else state.ReadBeforeParameters(reader);
                }
            }
            else
            {
                // A payload older than every declared entry still owes its absent resets and layout migrations.
                state?.RestoreAbsent(restoreAfterParameters);
            }
        }
        else
        {
            state?.RestoreAbsent(restoreAfterParameters);
        }

        payload.Position = 0;
        return innerLength;
    }

    private static void ReadExactly(Stream source, byte[] buffer)
    {
        int read = 0;
        while (read < buffer.Length)
        {
            int n = source.Read(buffer, read, buffer.Length - read);
            if (n == 0) throw new EndOfStreamException("The serialized payload ended inside its declared-state trailer.");
            read += n;
        }
    }

    /// <remarks>
    /// <paramref name="isComplete"/> is false when the payload lacks an entry the state declares, because it was
    /// written before that entry existed. Those members keep their current value unless the caller resets them.
    /// </remarks>
    internal static Action Stage<T>(
        ModelStateRegistry<T> state, byte[] payload, out byte[] inner, out bool hasFallibleCommit, out bool isComplete)
    {
        if (payload is null) throw new ArgumentNullException(nameof(payload));
        hasFallibleCommit = false;
        isComplete = state is null || state.Count == 0;
        inner = payload;
        // Staging validates compatibility without running the resets or migrations of a load.
        Action WithoutState()
        {
            state?.ValidateAbsentLayout();
            return () => { };
        }

        if (payload.Length < TrailerLength) return WithoutState();

        int magic = BitConverter.ToInt32(payload, payload.Length - sizeof(int));
        if (magic != Magic) return WithoutState();

        int blockLength = BitConverter.ToInt32(payload, payload.Length - TrailerLength);
        int innerLength = payload.Length - TrailerLength - blockLength;
        if (blockLength < 0 || innerLength < 0) return WithoutState();

        Action commit = () => { };
        if (state is not null && state.Count > 0)
        {
            using var buffer = new MemoryStream(payload, innerLength, blockLength);
            using var reader = new BinaryReader(buffer, System.Text.Encoding.UTF8, leaveOpen: true);
            commit = state.StageAll(reader, restoreAfterParameters: null, out hasFallibleCommit, out isComplete);
        }

        inner = new byte[innerLength];
        Buffer.BlockCopy(payload, 0, inner, 0, innerLength);
        return commit;
    }

    public static byte[] Extract<T>(ModelStateRegistry<T> state, byte[] payload)
    {
        // A load: the licence check runs before any member state is replaced.
        AiDotNet.Helpers.ModelPersistenceGuard.EnforceBeforeDeserialize();
        return Extract(state, payload, restoreAfterParameters: null);
    }

    /// <summary>
    /// <see cref="Extract{T}"/> for a model's own <c>Deserialize</c>, which has already passed the licence check
    /// and been counted.
    /// </summary>
    internal static byte[] ExtractOwned<T>(ModelStateRegistry<T> state, byte[] payload)
        => Extract(state, payload, restoreAfterParameters: null);

    /// <summary>
    /// Splits off a trailing envelope when it contains at least one entry declared by <paramref name="state"/>,
    /// returning an action that applies the wrapper's declared state after the wrapped model has deserialized.
    /// </summary>
    internal static Action DeferOwnedIfRecognized<T>(ModelStateRegistry<T> state, byte[] payload, out byte[] inner)
    {
        if (payload is null) throw new ArgumentNullException(nameof(payload));
        inner = payload;
        if (state is null)
            return () => { };
        if (state.Count == 0 || payload.Length < TrailerLength)
            return () => WithoutBlock(state, payload, restoreAfterParameters: null);

        int magic = BitConverter.ToInt32(payload, payload.Length - sizeof(int));
        if (magic != Magic) return () => WithoutBlock(state, payload, restoreAfterParameters: null);

        int blockLength = BitConverter.ToInt32(payload, payload.Length - TrailerLength);
        int innerLength = payload.Length - TrailerLength - blockLength;
        if (blockLength < 0 || innerLength < 0) return () => WithoutBlock(state, payload, restoreAfterParameters: null);

        using var buffer = new MemoryStream(payload, innerLength, blockLength);
        using var reader = new BinaryReader(buffer, System.Text.Encoding.UTF8, leaveOpen: true);
        if (!state.ContainsAnyDeclaredKey(reader))
            return () => WithoutBlock(state, payload, restoreAfterParameters: null);

        inner = new byte[innerLength];
        Buffer.BlockCopy(payload, 0, inner, 0, innerLength);
        return () => Extract(state, payload, restoreAfterParameters: null);
    }

    /// <summary>
    /// Extracts a trailing envelope only when it contains at least one entry declared by <paramref name="state"/>,
    /// preserving any child model's trailer when loading checkpoints written before the wrapper declared state.
    /// </summary>
    internal static byte[] ExtractOwnedIfRecognized<T>(ModelStateRegistry<T> state, byte[] payload)
    {
        if (payload is null) throw new ArgumentNullException(nameof(payload));
        if (state is null)
            return payload;
        if (state.Count == 0 || payload.Length < TrailerLength)
            return WithoutBlock(state, payload, restoreAfterParameters: null);

        int magic = BitConverter.ToInt32(payload, payload.Length - sizeof(int));
        if (magic != Magic) return WithoutBlock(state, payload, restoreAfterParameters: null);

        int blockLength = BitConverter.ToInt32(payload, payload.Length - TrailerLength);
        int innerLength = payload.Length - TrailerLength - blockLength;
        if (blockLength < 0 || innerLength < 0) return WithoutBlock(state, payload, restoreAfterParameters: null);

        using var buffer = new MemoryStream(payload, innerLength, blockLength);
        using var reader = new BinaryReader(buffer, System.Text.Encoding.UTF8, leaveOpen: true);
        if (!state.ContainsAnyDeclaredKey(reader))
            return WithoutBlock(state, payload, restoreAfterParameters: null);

        return Extract(state, payload, restoreAfterParameters: null);
    }

    /// <summary>
    /// Applies structural state and strips the envelope, deferring exact native-precision
    /// parameter shadows until the ordinary flat parameter vector has been restored.
    /// </summary>
    public static byte[] ExtractBeforeParameters<T>(ModelStateRegistry<T> state, byte[] payload)
    {
        // A load: the licence check runs before any member state is replaced.
        AiDotNet.Helpers.ModelPersistenceGuard.EnforceBeforeDeserialize();
        return Extract(state, payload, restoreAfterParameters: false);
    }

    /// <summary>
    /// <see cref="ExtractBeforeParameters{T}"/> for a model's own <c>Deserialize</c>, which has already passed the licence check
    /// and been counted.
    /// </summary>
    internal static byte[] ExtractOwnedBeforeParameters<T>(ModelStateRegistry<T> state, byte[] payload)
        => Extract(state, payload, restoreAfterParameters: false);

    /// <summary>
    /// Applies only exact native-precision parameter shadows from an envelope. The returned inner
    /// payload is provided for symmetry and can be ignored by callers that already parsed it.
    /// </summary>
    public static byte[] ExtractAfterParameters<T>(ModelStateRegistry<T> state, byte[] payload)
    {
        // A load: the licence check runs before any member state is replaced.
        AiDotNet.Helpers.ModelPersistenceGuard.EnforceBeforeDeserialize();
        return Extract(state, payload, restoreAfterParameters: true);
    }

    /// <summary>
    /// <see cref="ExtractAfterParameters{T}"/> for a model's own <c>Deserialize</c>, which has already passed the licence check
    /// and been counted.
    /// </summary>
    internal static byte[] ExtractOwnedAfterParameters<T>(ModelStateRegistry<T> state, byte[] payload)
        => Extract(state, payload, restoreAfterParameters: true);

    private static byte[] WithoutBlock<T>(ModelStateRegistry<T> state, byte[] payload, bool? restoreAfterParameters)
    {
        state?.RestoreAbsent(restoreAfterParameters);
        return payload;
    }

    private static byte[] Extract<T>(
        ModelStateRegistry<T> state,
        byte[] payload,
        bool? restoreAfterParameters)
    {
        if (payload is null) throw new ArgumentNullException(nameof(payload));
        // A payload older than every declared entry carries no block, and still owes its layout migrations.
        if (payload.Length < TrailerLength) return WithoutBlock(state, payload, restoreAfterParameters);

        int magic = BitConverter.ToInt32(payload, payload.Length - sizeof(int));
        if (magic != Magic) return WithoutBlock(state, payload, restoreAfterParameters);

        int blockLength = BitConverter.ToInt32(payload, payload.Length - TrailerLength);
        int innerLength = payload.Length - TrailerLength - blockLength;
        if (blockLength < 0 || innerLength < 0) return WithoutBlock(state, payload, restoreAfterParameters);

        if (state is not null && state.Count > 0)
        {
            using var buffer = new MemoryStream(payload, innerLength, blockLength);
            using var reader = new BinaryReader(buffer, System.Text.Encoding.UTF8, leaveOpen: true);
            // One load for the owner, counted by its Deserialize; the member models restored here are not further loads.
            using var memberScope = AiDotNet.Helpers.ModelPersistenceGuard.InternalOperation();
            if (!restoreAfterParameters.HasValue) state.ReadAll(reader);
            else if (restoreAfterParameters.Value) state.ReadAfterParameters(reader);
            else state.ReadBeforeParameters(reader);
        }

        var inner = new byte[innerLength];
        Buffer.BlockCopy(payload, 0, inner, 0, innerLength);
        return inner;
    }
}

/// <summary>
/// The declared home for model state that is not a flat parameter vector.
/// </summary>
/// <typeparam name="T">The model's numeric type.</typeparam>
/// <remarks>
/// <para>
/// <see cref="ModelBase{T, TInput, TOutput}"/> persists whatever the model declared through its
/// parameter components, which covers every model whose learned state IS its parameter vector. It is
/// not everything. A k-nearest-neighbours model's state is the training set; a random forest's is a
/// list of trees; a GAM's is its fitted knot vectors; a kernel ridge model's is its centres and dual
/// coefficients. None of that fits a flat vector, none of it had anywhere to be declared, and so
/// every one of those models hand-wrote a Serialize/Deserialize pair -- which is two places to forget
/// the same field.
/// </para>
/// <para>
/// This is the model-side analogue of <c>LayerBase.RegisterBuffer</c>. A model DECLARES a piece of
/// state once, by name, with a getter and a setter; the base writes and reads it. The author never
/// touches a <see cref="BinaryWriter"/>, and because both halves are driven by the one registration
/// they cannot drift apart -- the failure mode a hand-written pair cannot detect.
/// </para>
/// <para>
/// Keyed by NAME, and a name in the payload with no matching registration is skipped rather than
/// fatal, so adding state does not invalidate existing checkpoints. Values are written in
/// registration order, but read by name, so re-ordering registrations is also safe.
/// </para>
/// </remarks>
public sealed class ModelStateRegistry<T>
{
    // A child-list payload used to begin directly with its count. A negative marker keeps old
    // payloads readable while allowing new payloads to record each child's concrete runtime type.
    private const int TypedChildListMarker = unchecked((int)0xA1D0C11D);
    private const int OwnedChildListMarker = unchecked((int)0xA1D0C11E);
    private Dictionary<string, object>? _childCodecs;

    // Some children require the owner's fitted-model factory. Bind their codec after
    // generated registration so the same list is still saved and restored exactly once.
    internal void BindChildListCodec<TChild>(string name, Func<TChild, byte[]> write,
        Func<byte[], bool, TChild> read) where TChild : class, IModelSerializer
    {
        if (!_names.Contains(name)) throw new InvalidOperationException($"Unknown child list '{name}'.");
        (_childCodecs ??= new(StringComparer.Ordinal)).Add(name, (write, read));
    }

    private (Func<TChild, byte[]> Write, Func<byte[], bool, TChild> Read)? ChildCodec<TChild>(string name)
        => _childCodecs is not null && _childCodecs.TryGetValue(name, out var codec)
            ? ((Func<TChild, byte[]>, Func<byte[], bool, TChild>))codec : null;
    private const int TypedChildMarker = unchecked((int)0xA1D0C11C);


    private static readonly JsonSerializerSettings ObjectStateSettings = new()
    {
        ConstructorHandling = ConstructorHandling.AllowNonPublicDefaultConstructor,
        Formatting = Formatting.None,
        TypeNameHandling = TypeNameHandling.None,
        Converters =
        {
            new NumericStateJsonConverter(),
            new DriftDetectorStateJsonConverter(),
            new ModelSerializerJsonConverter()
        }
    };

    private static readonly JsonSerializerSettings DriftDetectorStateSettings = new()
    {
        ConstructorHandling = ConstructorHandling.AllowNonPublicDefaultConstructor,
        Formatting = Formatting.None,
        TypeNameHandling = TypeNameHandling.None,
        ContractResolver = new DriftDetectorStateContractResolver()
    };

    /// <summary>
    /// Carries the complete private scalar state of drift detectors embedded in generated object
    /// state. Detector implementations intentionally expose observations read-only, so ordinary JSON
    /// properties cannot reproduce a streaming checkpoint.
    /// </summary>
    private sealed class DriftDetectorStateContractResolver : DefaultContractResolver
    {
        protected override IList<JsonProperty> CreateProperties(Type type, MemberSerialization memberSerialization)
        {
            var properties = new List<JsonProperty>();
            for (Type? current = type; current is not null && current != typeof(object); current = current.BaseType)
            {
                var fields = current.GetFields(
                    System.Reflection.BindingFlags.Instance
                    | System.Reflection.BindingFlags.Public
                    | System.Reflection.BindingFlags.NonPublic
                    | System.Reflection.BindingFlags.DeclaredOnly);
                Array.Sort(fields, static (left, right) => left.MetadataToken.CompareTo(right.MetadataToken));

                foreach (var field in fields)
                {
                    if (field.IsStatic || field.Name == "NumOps"
                        || typeof(INumericOperations<T>).IsAssignableFrom(field.FieldType))
                    {
                        continue;
                    }

                    JsonProperty property = base.CreateProperty(field, MemberSerialization.Fields);
                    property.PropertyName = $"{current.FullName}:{field.Name}";
                    property.Readable = true;
                    property.Writable = true;
                    properties.Add(property);
                }
            }

            return properties;
        }
    }

    private readonly List<Entry> _entries = new();
    private readonly HashSet<string> _names = new(StringComparer.Ordinal);

    internal sealed class Entry
    {
        public string Name = string.Empty;
        public Action<BinaryWriter> Write = _ => { };
        // Reads and validates this entry's bytes WITHOUT touching live state, and returns the action that installs
        // them. ReadAll stages every entry before committing any, so a bad entry late in the payload cannot leave
        // the earlier ones applied.
        public Func<BinaryReader, Action> Stage = _ => NoOp;

        /// <summary>Written for whoever builds the instance; restoring into one that exists neither needs nor reads it.</summary>
        public bool Informational;
        public bool RestoreAfterParameters;
        // Read from older payloads, never written: the value now travels elsewhere in the payload.
        public bool ReadOnly;
        // Every payload of the current format carries it; one without it is rejected on load.
        public bool Required;
        // Installs the entry's meaning when a payload lacks it (a checkpoint written before it was declared). Runs in
        // the after-parameters phase only; null for entries that simply keep their current value.
        public Action? OnAbsent;
        // An after-parameters entry whose bytes are also staged (validated, then discarded) in the before-parameters
        // phase, so a malformed entry rejects the load before the flat parameter vector is installed. Only the commit
        // (for example a layout migration) waits for the parameters.
        public bool ValidateBeforeParameters;
        // Resets the member to its absent value when a payload lacks the entry, so a restore never keeps this
        // instance's previous value for state the checkpoint does not carry. Runs before every other commit of the
        // phase that restores the entry, so migrations see the payload's state rather than the instance's.
        public Func<IReadOnlyCollection<string>?, Action>? StageWhenAbsent;
        // The state itself, for entries a copy restores inside the live object instead of through bytes: a tensor, a
        // list of tensors, or the nested models and layers.
        public Func<object?>? Live;
        // Installs tensors in place of the current ones, for a tensor entry whose number or shapes changed.
        public Action<IReadOnlyList<Tensor<T>>>? InstallTensors;
        // Settings, which training does not learn.
        public bool IsConfiguration;
        // Rebuilds what the model derives from ordinary state or parameters; the entry itself carries nothing.
        public Action? RefreshDerived;
        // Refuses a payload that lacks this layout entry before anything is installed (null: such a payload migrates
        // from version 0). Set only by RefuseLayoutsBelow, for a layout whose older versions cannot be migrated.
        public string? AbsentRefusal;
        // Training rows can be read from it: written only when the caller asks for the training data.
        public bool HoldsTrainingRows;

        // Whether the current write leaves the entry out.
        public bool IsLeftOut => ReadOnly || (HoldsTrainingRows && !AiDotNet.Helpers.SavedTrainingRows.Included);
    }

    /// <summary>
    /// Whether the current write leaves out the training rows of a slot in the parameter vector.
    /// </summary>
    /// <param name="stableId">The slot's identity: the declaring type's full name, "::" and the member.</param>
    internal bool LeavesOutParameterSlot(string stableId)
    {
        int separator = stableId.IndexOf("::", StringComparison.Ordinal);
        if (separator < 0) return false;

        // Entries are named "Type.member", without the namespace and type arguments and without a slot's inner path.
        string type = stableId.Substring(0, separator);
        int arguments = type.IndexOf('<');
        if (arguments >= 0) type = type.Substring(0, arguments);
        string member = stableId.Substring(separator + 2);
        int inner = member.IndexOf('/');
        if (inner >= 0) member = member.Substring(0, inner);
        string name = type.Substring(type.LastIndexOf('.') + 1) + "." + member;

        return _entries.Exists(entry => entry.HoldsTrainingRows && entry.IsLeftOut
            && string.Equals(entry.Name, name, StringComparison.Ordinal));
    }

    /// <summary>
    /// Writes an already-declared entry only when the training data is asked for, because training rows can be read
    /// from it. Payloads that carry it keep restoring it. Emitted by the state generator for members marked
    /// <see cref="AiDotNet.Attributes.TrainingRowsAttribute"/>.
    /// </summary>
    /// <param name="name">The name the entry was declared under.</param>
    internal void LeaveOutOfFiles(string name)
    {
        foreach (var entry in _entries)
        {
            if (!string.Equals(entry.Name, name, StringComparison.Ordinal)) continue;
            entry.HoldsTrainingRows = true;
            return;
        }

        throw new ArgumentException($"State '{name}' is not declared on this model.", nameof(name));
    }

    /// <summary>One declared entry of a live model, for a copy of its state that never leaves the process.</summary>
    internal sealed class LiveState
    {
        private readonly Entry _entry;

        internal LiveState(Entry entry) => _entry = entry;

        internal string Name => _entry.Name;

        /// <summary>The same object in every listing of the model's state.</summary>
        internal object Identity => _entry;

        /// <summary>The tensor, the list of tensors, or the nested models and layers; null for any other state.</summary>
        internal object? Object => _entry.Live?.Invoke();

        /// <summary>Replaces the tensors of a tensor entry.</summary>
        internal void Install(IReadOnlyList<Tensor<T>> tensors)
            => (_entry.InstallTensors ?? throw new InvalidOperationException($"State '{Name}' does not hold tensors."))(tensors);

        internal byte[] Write()
        {
            using var buffer = new MemoryStream();
            using (var writer = new BinaryWriter(buffer, System.Text.Encoding.UTF8, leaveOpen: true))
            {
                _entry.Write(writer);
            }

            return buffer.ToArray();
        }

        /// <summary>Reads <paramref name="bytes"/> without installing them.</summary>
        internal void Check(byte[] bytes) => (Stage(bytes).Target as IDisposable)?.Dispose();

        internal void Restore(byte[] bytes) => Stage(bytes)();

        private Action Stage(byte[] bytes)
        {
            using var reader = new BinaryReader(new MemoryStream(bytes), System.Text.Encoding.UTF8);
            return _entry.Stage(reader);
        }
    }

    /// <summary>The declared state that training can change, in registration order.</summary>
    internal IEnumerable<LiveState> LiveStates()
    {
        foreach (var entry in _entries)
        {
            if (!entry.ReadOnly && !entry.IsConfiguration && entry.RefreshDerived is null) yield return new LiveState(entry);
        }
    }

    /// <summary>Repairs a live copy after all values have been restored, in the same two phases as a load.</summary>
    internal void RefreshAfterLiveRestore()
    {
        // A parameter-aware repair can depend on an ordinary repair even if it was registered first.
        foreach (var entry in _entries)
            if (!entry.RestoreAfterParameters) entry.RefreshDerived?.Invoke();
        foreach (var entry in _entries)
            if (entry.RestoreAfterParameters) entry.RefreshDerived?.Invoke();
    }

    /// <summary>
    /// Requires every payload to carry an already-declared entry: <see cref="StageAll"/> throws
    /// <see cref="InvalidDataException"/> when the state block lacks it, before anything is installed. Entries not
    /// marked keep restoring from payloads without them. Emitted by the state generator for members marked
    /// <see cref="AiDotNet.Attributes.RequiredStateAttribute"/>.
    /// </summary>
    /// <param name="name">The name the entry was declared under.</param>
    internal void RequiredInPayload(string name)
    {
        foreach (var entry in _entries)
        {
            if (!string.Equals(entry.Name, name, StringComparison.Ordinal)) continue;
            entry.Required = true;
            return;
        }

        throw new ArgumentException($"State '{name}' is not declared on this model.", nameof(name));
    }

    /// <summary>
    /// Keeps restoring an already-declared entry from payloads that carry it, and stops writing it. Used when
    /// a value's persistence has moved to another owner (the parameter registry) but files written while
    /// the entry was its only copy must still restore it.
    /// </summary>
    /// <param name="name">The name the entry was declared under.</param>
    public void ReadOnlyFromLegacyPayloads(string name)
    {
        foreach (var entry in _entries)
        {
            if (!string.Equals(entry.Name, name, StringComparison.Ordinal)) continue;
            entry.ReadOnly = true;
            return;
        }

        throw new ArgumentException($"State '{name}' is not declared on this model.", nameof(name));
    }

    /// <summary>Gets the number of declared state entries.</summary>
    public int Count => _entries.Count;

    private static readonly Action NoOp = () => { };

    private static readonly System.Reflection.MethodInfo MemberwiseCloneMethod =
        typeof(object).GetMethod("MemberwiseClone", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)
        ?? throw new InvalidOperationException("object.MemberwiseClone is unavailable.");

    private static object ShallowCopy(object source)
        => MemberwiseCloneMethod.Invoke(source, null) ?? throw new InvalidOperationException("MemberwiseClone returned null.");

    /// <summary>Stages an already-read value: the value is read now, and installed only when the entry commits.</summary>
    private static Action Assign<TValue>(Action<TValue> set, TValue value)
        => set.Target is StagedSetter<TValue> staged ? staged.Prepare(value) : () => set(value);

    /// <summary>
    /// A setter whose validation runs at STAGE time. The in-place declarations copy into construction-owned storage and
    /// must reject a size or shape mismatch; as a plain setter that check would only run at commit, after earlier
    /// entries were installed. <see cref="Assign{TValue}"/> recognises this target and calls <see cref="Prepare"/>.
    /// </summary>
    private sealed class StagedSetter<TValue>
    {
        private readonly Func<TValue, Action> _prepare;
        public StagedSetter(Func<TValue, Action> prepare) => _prepare = prepare;
        public Action Prepare(TValue value) => _prepare(value);
        public void Set(TValue value) => _prepare(value)();
    }

    /// <summary>
    /// Stages an entry whose install runs another object's own restore (a child model, a layer, a random generator,
    /// a repair callback). Its bytes are captured now and replayed at commit. Such a commit can still fail, so callers
    /// that need atomicity across it (OptimizerBase.Deserialize) wrap the restore in a snapshot and roll back.
    /// </summary>
    private static Func<BinaryReader, Action> Deferred(Action<BinaryReader> read) => r =>
    {
        var bytes = r.ReadBytes(checked((int)(r.BaseStream.Length - r.BaseStream.Position)));
        return new FallibleCommit(() =>
        {
            using var buffer = new MemoryStream(bytes);
            using var replay = new BinaryReader(buffer, System.Text.Encoding.UTF8, leaveOpen: true);
            read(replay);
        }).Run;
    };

    /// <summary>
    /// Marks a commit that can still throw because it runs another object's restore or a repair callback. Staging
    /// reports whether any such commit is pending, so a caller pays for a rollback snapshot only when one is.
    /// </summary>
    /// <summary>
    /// A commit that owns a resource it would release after running. StageAll disposes it when a later entry fails to
    /// stage, so the resource is released whether or not the commit ever runs.
    /// </summary>
    private sealed class OwningCommit : IDisposable
    {
        private readonly Action _run;
        private readonly IDisposable _owned;
        public OwningCommit(Action run, IDisposable owned) { _run = run; _owned = owned; }
        public void Run() => _run();
        public void Dispose() => _owned.Dispose();
    }

    private sealed class FallibleCommit
    {
        private readonly Action _run;
        public FallibleCommit(Action run) => _run = run;
        public void Run() => _run();
    }

    /// <summary>Writes how <paramref name="model"/> was constructed, so a loader can build one from the file alone.</summary>
    internal void DeclareConstruction(object model)
    {
        Add(ModelStateEnvelope.ConstructionEntry,
            writer => CloneEngine.WriteConstruction(writer, model),
            reader => CloneEngine.StageMaskedOptimizers(model, reader),
            restoreAfterParameters: true)
            .Informational = true;
    }

    private Entry Add(
        string name,
        Action<BinaryWriter> write,
        Func<BinaryReader, Action> stage,
        bool restoreAfterParameters = false)
    {
        if (string.IsNullOrWhiteSpace(name))
            throw new ArgumentException("State name must not be empty.", nameof(name));

        // A duplicate name would make the payload ambiguous on the way back in, and the value that
        // won would depend on registration order -- exactly the kind of order dependence that makes
        // a restore differ from a save for reasons nobody can see.
        if (!_names.Add(name))
            throw new ArgumentException($"State '{name}' is already declared on this model.", nameof(name));

        var entry = new Entry
        {
            Name = name,
            Write = write,
            Stage = stage,
            RestoreAfterParameters = restoreAfterParameters
        };
        _entries.Add(entry);
        return entry;
    }

    /// <summary>Declares a vector, such as a fitted knot vector or a set of dual coefficients.</summary>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="get">Reads the current value.</param>
    /// <param name="set">Installs a restored value.</param>
    public void Declare(string name, Func<Vector<T>?> get, Action<Vector<T>?> set)
        => Add(name,
            w => WriteVector(w, get()),
            r => Assign(set, ReadVector(r)));

    /// <summary>Restores a constructor-owned vector without replacing its reference.</summary>
    /// <param name="name">The stable state name.</param>
    /// <param name="get">The destination vector, whose length must match the checkpoint.</param>
    public void DeclareInPlace(string name, Func<Vector<T>?> get)
        => Declare(name, get, new StagedSetter<Vector<T>?>(restored =>
        {
            var current = get();
            if (current is null && restored is null) return NoOp;
            if (current is null || restored is null || current.Length != restored.Length)
                throw new InvalidDataException($"State '{name}' requires matching non-null construction-owned vector storage.");
            // Re-fetched at commit: an earlier entry may have replaced the object that owns this storage.
            return () => restored.AsSpan().CopyTo(RequireSameLength(name, get(), restored.Length).AsWritableSpan());
        }).Set);

    /// <summary>Declares a byte vector, such as quantized optimizer moments.</summary>
    public void DeclareByteVector(string name, Func<Vector<byte>?> get, Action<Vector<byte>?> set)
        => Add(name,
            w =>
            {
                var vector = get();
                if (vector is null) { w.Write(-1); return; }
                w.Write(vector.Length);
                w.Write(vector.AsSpan().ToArray());
            },
            r =>
            {
                int length = r.ReadInt32();
                if (length < 0) return Assign(set, null);
                var bytes = r.ReadBytes(length);
                if (bytes.Length != length) throw new EndOfStreamException($"State '{name}' ended inside a byte vector.");
                return Assign(set, new Vector<byte>(bytes));
            });

    /// <summary>Declares a double vector held by a model whose primary numeric type may differ.</summary>
    public void DeclareDoubleVector(string name, Func<Vector<double>?> get, Action<Vector<double>?> set)
        => Add(name,
            w =>
            {
                var vector = get();
                if (vector is null) { w.Write(-1); return; }
                w.Write(vector.Length);
                WriteDoubleValues(w, vector.AsSpan().ToArray());
            },
            r =>
            {
                int length = r.ReadInt32();
                if (length < 0) return Assign(set, null);
                return Assign(set, new Vector<double>(ReadDoubleValues(r, length)));
            });

    /// <summary>Declares a matrix, such as the retained training set of an instance-based model.</summary>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="get">Reads the current value.</param>
    /// <param name="set">Installs a restored value.</param>
    public void Declare(string name, Func<Matrix<T>?> get, Action<Matrix<T>?> set)
        => Add(name,
            w => WriteMatrix(w, get()),
            r => Assign(set, ReadMatrix(r)));

    /// <summary>Restores a constructor-owned matrix without replacing its reference.</summary>
    /// <param name="name">The stable state name.</param>
    /// <param name="get">The destination matrix, whose rows and columns must match the checkpoint.</param>
    public void DeclareInPlace(string name, Func<Matrix<T>?> get)
        => Declare(name, get, new StagedSetter<Matrix<T>?>(restored =>
        {
            var current = get();
            if (current is null && restored is null) return NoOp;
            if (current is null || restored is null
                || current.Rows != restored.Rows || current.Columns != restored.Columns)
                throw new InvalidDataException($"State '{name}' requires matching non-null construction-owned matrix storage.");
            // Re-fetched at commit: an earlier entry may have replaced the object that owns this storage.
            return () =>
            {
                var target = get();
                if (target is null || target.Rows != restored.Rows || target.Columns != restored.Columns)
                    throw new InvalidDataException($"State '{name}' changed shape between staging and commit.");
                restored.AsSpan().CopyTo(target.AsWritableSpan());
            };
        }).Set);

    /// <summary>Declares an assignable fitted object, array, list, or dictionary.</summary>
    /// <typeparam name="TState">The compile-time state type.</typeparam>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="get">Reads the current value.</param>
    /// <param name="set">Installs the restored value.</param>
    /// <remarks>
    /// This is the general object-state path used by generated declarations for learned structures
    /// that are not numeric tensors: nested tree nodes, ensemble records, jagged arrays and similar
    /// model-owned data. Nested models still travel through their own serializer, so a POCO record
    /// that contains a model does not reduce that child to its public properties.
    /// </remarks>
    public void DeclareObject<TState>(string name, Func<TState?> get, Action<TState?> set)
        where TState : class
        => Add(name,
            w => WriteObjectState(w, get()),
            r => Assign(set, ReadObjectState<TState>(r, name)));

    /// <summary>Declares a readonly list or dictionary and restores its contents in place.</summary>
    /// <typeparam name="TState">The concrete collection type.</typeparam>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="get">Reads the collection instance created by the model constructor.</param>
    /// <remarks>
    /// A readonly collection field means the reference is configuration, not that its fitted
    /// contents are immutable. The generator cannot assign that field, so the registry clears and
    /// refills the existing collection. Failing loudly when the constructor left it null prevents a
    /// successful-looking restore that silently drops the payload.
    /// </remarks>
    public void DeclareObjectInPlace<TState>(string name, Func<TState?> get)
        where TState : class
        => Add(name,
            w => WriteObjectState(w, get()),
            r =>
            {
                var restored = ReadObjectState<TState>(r, name);
                var current = get();
                if (current is null)
                {
                    throw new InvalidOperationException(
                        $"State '{name}' is held in a readonly collection, but its constructor left "
                        + "the collection null, so the restored contents have nowhere to go.");
                }

                ValidateCollectionState<TState>(name, current);

                // Re-fetched at commit, as PrepareCollectionInPlace does: an earlier entry may have replaced the object
                // that owns this collection. The staged instance was validated; the live one must be too.
                return () =>
                {
                    var live = get() ?? current;
                    if (!ReferenceEquals(live, current)) ValidateCollectionState<TState>(name, live);
                    CopyCollectionState(name, live, restored);
                };
            });

    /// <summary>Declares the exact continuation state of a constructor-owned random generator.</summary>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="get">Reads the random generator created by the model constructor.</param>
    /// <remarks>
    /// <see cref="Random"/> exposes no public state API. Replaying its original seed is insufficient
    /// after training has consumed draws, so this declaration records the private primitive state of
    /// the runtime implementation and restores it into the already-constructed generator. Field and
    /// runtime-type validation is deliberately strict: a different runtime layout fails loudly rather
    /// than pretending a checkpoint can continue the same stochastic sequence.
    /// </remarks>
    public void DeclareRandom(string name, Func<Random?> get)
        => Add(name,
            w => WriteRandomState(w, get()),
            Deferred(r => ReadRandomState(r, get(), set: null, name)));

    /// <summary>Declares continuation state for an assignable, lazily-created random generator.</summary>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="get">Reads the model's current random generator.</param>
    /// <param name="set">Stores a generator materialized from the payload when the constructor left it null.</param>
    /// <remarks>
    /// Models commonly create their generator when training first starts. A freshly constructed clone
    /// therefore has a null destination even though the trained source has continuation state. The
    /// registry materializes only the standard implementations returned by <see cref="RandomHelper"/>
    /// and still requires their complete private layout to match the payload.
    /// </remarks>
    public void DeclareRandom(string name, Func<Random?> get, Action<Random?> set)
    {
        if (set is null) throw new ArgumentNullException(nameof(set));
        Add(name,
            w => WriteRandomState(w, get()),
            Deferred(r => ReadRandomState(r, get(), set, name)));
    }

    /// <summary>
    /// Declares a deterministic repair that runs after the ordinary state entries in the payload.
    /// </summary>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="restore">Rebuilds state derived from the entries restored before it.</param>
    /// <remarks>
    /// The entry intentionally writes no payload. Its presence in the name-framed state block makes
    /// the callback version-safe, while registration order ensures options and fitted dimensions are
    /// available before generated code reconstructs helpers that are derived from them.
    /// </remarks>
    public void DeclareAfterRestore(string name, Action restore)
    {
        if (restore is null) throw new ArgumentNullException(nameof(restore));
        Add(name, _ => { }, _ => new FallibleCommit(restore).Run).RefreshDerived = restore;
    }

    /// <summary>
    /// Declares the version of a model's persisted layout, and the migration that maps a checkpoint of an older layout
    /// onto the current one.
    /// </summary>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="currentVersion">The layout this version writes; at least 1.</param>
    /// <param name="migrate">
    /// Receives the layout the checkpoint was saved with and maps it onto the current one; a no-op when it equals
    /// <paramref name="currentVersion"/>. Checkpoints written before the version was declared carry no entry and
    /// report version 0.
    /// </param>
    /// <remarks>
    /// The migration runs after the flat parameter vector has been restored, so it can reorder restored values. A
    /// checkpoint from a newer, unknown layout is refused with an <see cref="InvalidDataException"/> naming both
    /// versions, rather than being read under the wrong layout.
    /// </remarks>
    internal void DeclareLayoutVersion(string name, int currentVersion, Action<int> migrate)
    {
        if (migrate is null) throw new ArgumentNullException(nameof(migrate));
        if (currentVersion < 1)
            throw new ArgumentOutOfRangeException(nameof(currentVersion), "The current layout version must be at least 1.");

        Add(name,
            w => w.Write(currentVersion),
            r =>
            {
                int saved = r.ReadInt32();
                if (saved < 0 || saved > currentVersion)
                {
                    throw new InvalidDataException(
                        $"State '{name}': this checkpoint uses layout version {saved}, and this version reads layout " +
                        $"versions 0 to {currentVersion}. Load it with the library version that saved it.");
                }

                return new FallibleCommit(() => migrate(saved)).Run;
            },
            restoreAfterParameters: true);
        _entries[_entries.Count - 1].OnAbsent = new FallibleCommit(() => migrate(0)).Run;
        // The version bytes are checked before the parameters are replaced, so a malformed or unknown-version entry
        // leaves the model untouched; only the migration itself runs after the parameters.
        _entries[_entries.Count - 1].ValidateBeforeParameters = true;
    }

    /// <summary>
    /// Refuses checkpoints saved with a layout older than <paramref name="oldestReadable"/> of an already-declared layout
    /// entry, in the check that runs before the parameters are replaced, so a refused load leaves the model unchanged.
    /// A checkpoint without the entry (with or without a declared-state block) reports version 0 and is refused too.
    /// Other entries, and models that do not call this, keep restoring payloads without them.
    /// </summary>
    /// <param name="name">The name the layout version was declared under.</param>
    /// <param name="oldestReadable">The oldest layout version this release reads, at least 1.</param>
    /// <param name="refusal">The message of the refusal, given the checkpoint's layout version.</param>
    internal void RefuseLayoutsBelow(string name, int oldestReadable, Func<int, string> refusal)
    {
        if (refusal is null) throw new ArgumentNullException(nameof(refusal));
        if (oldestReadable < 1)
            throw new ArgumentOutOfRangeException(nameof(oldestReadable), "The oldest readable layout version must be at least 1.");
        foreach (var entry in _entries)
        {
            if (!string.Equals(entry.Name, name, StringComparison.Ordinal)) continue;
            if (!entry.ValidateBeforeParameters)
                throw new ArgumentException($"State '{name}' is not a layout version.", nameof(name));
            var stage = entry.Stage;
            entry.Stage = r =>
            {
                long start = r.BaseStream.Position;
                int saved = r.ReadInt32();
                if (saved >= 0 && saved < oldestReadable) throw new InvalidDataException(refusal(saved));
                r.BaseStream.Position = start;
                return stage(r);
            };
            entry.AbsentRefusal = refusal(0);
            return;
        }

        throw new ArgumentException($"State '{name}' is not declared on this model.", nameof(name));
    }

    /// <summary>
    /// Runs the absent-entry migrations of a payload that has no declared-state block at all, so a checkpoint written
    /// before any state was declared is migrated like one whose block lacks the entry.
    /// </summary>
    internal void RestoreAbsentAfterParameters() => RestoreAbsent(restoreAfterParameters: null);

    internal void ValidateAbsentLayout()
    {
        foreach (var entry in _entries)
        {
            if (entry.AbsentRefusal is not null) throw new InvalidDataException(entry.AbsentRefusal);
        }
    }

    /// <summary>
    /// Applies a payload without any declared-state block to one restore phase: every entry of that phase is absent,
    /// so its reset runs, and (outside the before-parameters phase) the absent-entry migrations run after the resets.
    /// </summary>
    /// <param name="restoreAfterParameters">The phase: null for a single-phase restore.</param>
    internal void RestoreAbsent(bool? restoreAfterParameters)
    {
        ValidateAbsentLayout();
        foreach (var entry in _entries)
        {
            if (entry.StageWhenAbsent is { } stage && InPhase(entry, restoreAfterParameters)) stage(null)();
        }

        if (restoreAfterParameters == false) return;
        foreach (var entry in _entries)
        {
            if (entry.RestoreAfterParameters && entry.OnAbsent is not null) entry.OnAbsent();
        }
    }

    /// <summary>Refuses a payload without any state block when some entry must be in it.</summary>
    /// <exception cref="InvalidDataException">An entry is required.</exception>
    internal void RequireNothingMissing()
    {
        foreach (var entry in _entries)
        {
            if (entry.Required) throw MissingState(entry);
        }
    }

    private static InvalidDataException MissingState(Entry entry) => new(
        $"State '{entry.Name}' is required but missing from the payload: it was not written by this " +
        "version of the model. Refit the model and save it again.");

    private static bool InPhase(Entry entry, bool? restoreAfterParameters)
        => !restoreAfterParameters.HasValue || entry.RestoreAfterParameters == restoreAfterParameters.Value;

    /// <summary>
    /// Resets an already-declared member to its absent value whenever a payload lacks its entry, before anything
    /// else of that restore is applied. Without it a checkpoint written before the entry existed keeps the restoring
    /// instance's previous value (for example subsets from an earlier fit), and a migration cannot tell that the
    /// payload never provided it.
    /// </summary>
    /// <param name="name">The name the entry was declared under.</param>
    /// <param name="reset">Installs the member's absent value.</param>
    internal void ResetWhenAbsent(string name, Action reset)
    {
        if (reset is null) throw new ArgumentNullException(nameof(reset));
        StageWhenAbsent(name, _ => reset);
    }

    /// <summary>
    /// Stages an absent member's migration using the names stored in its block, or null if the entire
    /// block is missing. Resolve ambiguous formats here so rejection precedes every state mutation.
    /// </summary>
    internal void StageWhenAbsent(string name, Func<IReadOnlyCollection<string>?, Action> stage)
    {
        if (stage is null) throw new ArgumentNullException(nameof(stage));
        foreach (var entry in _entries)
        {
            if (!string.Equals(entry.Name, name, StringComparison.Ordinal)) continue;
            entry.StageWhenAbsent = stage;
            return;
        }

        throw new ArgumentException($"State '{name}' is not declared on this model.", nameof(name));
    }

    /// <summary>
    /// Declares a deterministic repair that runs after the flat parameter vector has been restored.
    /// </summary>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="restore">Rebuilds scratch state derived from restored parameters.</param>
    /// <remarks>
    /// This is the parameter-aware counterpart to <see cref="DeclareAfterRestore"/>. It is used for
    /// derived caches such as matrix transposes: rebuilding them before the parameter phase would
    /// cache the fresh constructor values and make a clone execute with stale data.
    /// </remarks>
    public void DeclareAfterParameterRestore(string name, Action restore)
    {
        if (restore is null) throw new ArgumentNullException(nameof(restore));
        Add(name, _ => { }, _ => new FallibleCommit(restore).Run, restoreAfterParameters: true).RefreshDerived = restore;
    }

    /// <summary>Declares a readonly list of vectors and restores its contents in place.</summary>
    public void DeclareInPlace(string name, Func<List<Vector<T>>?> get)
        => Declare(name, get, new StagedSetter<List<Vector<T>>?>(restored => PrepareCollectionInPlace(name, get, restored)).Set);

    /// <summary>Declares a readonly list of matrices and restores its contents in place.</summary>
    public void DeclareInPlace(string name, Func<List<Matrix<T>>?> get)
        => Declare(name, get, new StagedSetter<List<Matrix<T>>?>(restored => PrepareCollectionInPlace(name, get, restored)).Set);

    /// <summary>Declares a readonly list of tensors and restores its contents in place.</summary>
    public void DeclareInPlace(string name, Func<List<Tensor<T>>?> get)
        => Declare(name, get, new StagedSetter<List<Tensor<T>>?>(restored => PrepareCollectionInPlace(name, get, restored)).Set);

    /// <summary>Declares a readonly string-keyed vector table and restores it in place.</summary>
    public void DeclareInPlace(string name, Func<Dictionary<string, Vector<T>>?> get)
        => Declare(name, get, new StagedSetter<Dictionary<string, Vector<T>>?>(restored => PrepareCollectionInPlace(name, get, restored)).Set);

    /// <summary>Declares a readonly integer-keyed vector table and restores it in place.</summary>
    public void DeclareInPlace(string name, Func<Dictionary<int, Vector<T>>?> get)
        => Declare(name, get, new StagedSetter<Dictionary<int, Vector<T>>?>(restored => PrepareCollectionInPlace(name, get, restored)).Set);

    private static Action PrepareCollectionInPlace<TState>(
        string name,
        Func<TState?> get,
        TState? restored)
        where TState : class
    {
        var current = get();
        if (current is null)
        {
            throw new InvalidOperationException(
                $"State '{name}' is held in a readonly collection, but its constructor left " +
                "the collection null, so the restored contents have nowhere to go.");
        }

        ValidateCollectionState<TState>(name, current);
        // Re-fetched at commit: an earlier entry may have replaced the object that owns this collection.
        return () => CopyCollectionState(name, get() ?? current, restored);
    }

    private static TStorage RequireSameLength<TStorage>(string name, TStorage? target, int length)
        where TStorage : class
    {
        int actual = target switch
        {
            Vector<T> v => v.Length,
            _ => -1,
        };
        if (target is null || actual != length)
            throw new InvalidDataException($"State '{name}' changed size between staging and commit.");
        return target;
    }

    /// <summary>The type check <see cref="CopyCollectionState{TState}"/> makes, run at stage time.</summary>
    private static void ValidateCollectionState<TState>(string name, object current)
    {
        if (current is IDictionary || current is IList) return;
        throw new InvalidOperationException(
            $"State '{name}' requested in-place restoration for '{typeof(TState).FullName}', " +
            "which is neither a list nor a dictionary.");
    }

    /// <summary>Validates a construction-owned array restore now; the copy runs at commit.</summary>
    private static Action StageDoublesInPlace(string name, Func<double[]?> get, double[]? source)
    {
        ValidateDoublesInPlace(name, get(), source);
        return () => CopyDoublesInPlace(name, get(), source);   // re-fetched at commit
    }

    private static Action StageJaggedDoublesInPlace(string name, Func<double[][]?> get, double[][]? source)
    {
        var destination = get();
        if (source is not null)
        {
            if (destination is null || destination.Length != source.Length)
            {
                throw new InvalidDataException(
                    $"State '{name}' requires {source.Length} construction-owned rows, but the destination " +
                    $"has {destination?.Length.ToString() ?? "no"} rows.");
            }
            for (int i = 0; i < source.Length; i++)
                ValidateDoublesInPlace($"{name}[{i}]", destination[i], source[i]);
        }
        else if (destination is not null)
        {
            throw new InvalidDataException(
                $"State '{name}' was null in the checkpoint but is construction-owned in this model.");
        }
        return () => CopyJaggedDoublesInPlace(name, get(), source);   // re-fetched at commit
    }

    private static void ValidateDoublesInPlace(string name, double[]? destination, double[]? source)
    {
        if (source is null)
        {
            if (destination is null) return;
            throw new InvalidDataException(
                $"State '{name}' was null in the checkpoint but is construction-owned in this model.");
        }
        if (destination is null || destination.Length != source.Length)
        {
            throw new InvalidDataException(
                $"State '{name}' requires a {source.Length}-value construction-owned array, but the " +
                $"destination has {destination?.Length.ToString() ?? "no"} values.");
        }
    }
    private static void WriteRandomState(BinaryWriter writer, Random? random)
    {
        if (random is null) { writer.Write(false); return; }
        writer.Write(true);
        WriteRandomObject(
            writer,
            random,
            depth: 0,
            new HashSet<object>(RandomStateReferenceComparer.Instance));
    }

    private static void ReadRandomState(
        BinaryReader reader,
        Random? random,
        Action<Random?>? set,
        string name)
    {
        if (!reader.ReadBoolean())
        {
            if (set is not null)
            {
                set(null);
                return;
            }

            if (random is not null)
            {
                throw new InvalidDataException(
                    $"State '{name}' saved a null random generator, but the constructor created one.");
            }
            return;
        }

        if (random is null)
        {
            if (set is not null)
            {
                set(ReadRandomIntoNewInstance(reader, name));
                return;
            }

            throw new InvalidDataException(
                $"State '{name}' contains random-generator continuation state, but the constructor "
                + "left the destination generator null.");
        }

        ReadRandomObject(reader, random, name, depth: 0);
    }

    /// <summary>
    /// A new random generator at exactly <paramref name="source"/>'s stream position, sharing nothing with it.
    /// </summary>
    /// <remarks>
    /// The copy is the state this registry writes, read back into a fresh generator, so a copy serializes exactly as
    /// its source does and the two then draw the same numbers independently. Copying the object graph field by
    /// field is not enough: a <see cref="RandomHelper"/> generator wraps an implementation whose seed table is two
    /// references deep, and a shallow copy keeps sharing it. Independent of <typeparamref name="T"/>.
    /// </remarks>
    /// <exception cref="InvalidDataException">The generator's runtime layout is not one this registry can restore.</exception>
    internal static Random? CopyRandom(Random? source)
    {
        if (source is null) return null;
        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            WriteRandomState(writer, source);
        }

        stream.Position = 0;
        Random? copy = null;
        using (var reader = new BinaryReader(stream, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            ReadRandomState(reader, null, restored => copy = restored, "copy");
        }

        return copy;
    }

    /// <summary>
    /// Captures the continuation state of <paramref name="random"/> and returns an action that puts it back into the
    /// same instance, for restore steps that must allocate through code which draws from the model's generator.
    /// </summary>
    internal static Action PreserveRandomContinuation(Random random)
    {
        if (random is null) throw new ArgumentNullException(nameof(random));
        var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            WriteRandomState(writer, random);
        }

        return () =>
        {
            stream.Position = 0;
            using var reader = new BinaryReader(stream, System.Text.Encoding.UTF8, leaveOpen: false);
            ReadRandomState(reader, random, set: null, "continuation");
        };
    }

    private static Random ReadRandomIntoNewInstance(BinaryReader reader, string name)
    {
        if (!reader.BaseStream.CanSeek)
        {
            throw new InvalidDataException(
                $"State '{name}' cannot materialize a random generator from a non-seekable stream.");
        }

        long payloadStart = reader.BaseStream.Position;
        var candidates = new Func<Random>[]
        {
            static () => RandomHelper.CreateSeededRandom(0),
            static () => RandomHelper.CreateSecureRandom()
        };
        var failures = new List<string>(candidates.Length);

        foreach (Func<Random> create in candidates)
        {
            reader.BaseStream.Position = payloadStart;
            Random candidate = create();
            try
            {
                ReadRandomObject(reader, candidate, name, depth: 0);
                return candidate;
            }
            catch (InvalidDataException ex)
            {
                failures.Add($"{candidate.GetType().FullName}: {ex.Message}");
            }
        }

        reader.BaseStream.Position = payloadStart;
        throw new InvalidDataException(
            $"State '{name}' does not match a random implementation produced by RandomHelper: "
            + string.Join(" | ", failures));
    }

    private static void WriteRandomObject(
        BinaryWriter writer,
        object value,
        int depth,
        HashSet<object> ancestors)
    {
        if (depth > 32)
            throw new InvalidOperationException("Random-generator state exceeded the maximum object depth.");
        if (!ancestors.Add(value))
            throw new InvalidOperationException("Random-generator state contains an unmarked reference cycle.");

        try
        {
            Type runtimeType = value.GetType();
            writer.Write(runtimeType.FullName ?? runtimeType.Name);
            FieldInfo[] fields = GetRandomStateFields(runtimeType);
            writer.Write(fields.Length);
            foreach (FieldInfo field in fields)
            {
                writer.Write(field.DeclaringType?.FullName ?? string.Empty);
                writer.Write(field.Name);
                WriteRandomValue(
                    writer, field.FieldType, field.GetValue(value), depth + 1, ancestors);
            }
        }
        finally
        {
            ancestors.Remove(value);
        }
    }

    private static object? ReadRandomObject(
        BinaryReader reader,
        object destination,
        string stateName,
        int depth)
    {
        if (depth > 32)
            throw new InvalidDataException($"State '{stateName}' exceeded the maximum random-state depth.");

        Type runtimeType = destination.GetType();
        string savedType = reader.ReadString();
        if (!string.Equals(savedType, runtimeType.FullName, StringComparison.Ordinal))
        {
            throw new InvalidDataException(
                $"State '{stateName}' saved random runtime type '{savedType}', but this runtime "
                + $"constructed '{runtimeType.FullName}'.");
        }

        FieldInfo[] fields = GetRandomStateFields(runtimeType);
        int fieldCount = reader.ReadInt32();
        if (fieldCount != fields.Length)
        {
            throw new InvalidDataException(
                $"State '{stateName}' saved {fieldCount} fields for '{savedType}', but this runtime "
                + $"exposes {fields.Length}.");
        }

        foreach (FieldInfo expected in fields)
        {
            string declaringType = reader.ReadString();
            string fieldName = reader.ReadString();
            if (!string.Equals(declaringType, expected.DeclaringType?.FullName, StringComparison.Ordinal)
                || !string.Equals(fieldName, expected.Name, StringComparison.Ordinal))
            {
                throw new InvalidDataException(
                    $"State '{stateName}' expected random field "
                    + $"'{expected.DeclaringType?.FullName}.{expected.Name}', but the payload contains "
                    + $"'{declaringType}.{fieldName}'.");
            }

            object? current = expected.GetValue(destination);
            object? restored = ReadRandomValue(
                reader, expected.FieldType, current, stateName, depth + 1);
            if (expected.FieldType.IsValueType || !ReferenceEquals(current, restored))
                expected.SetValue(destination, restored);
        }

        return destination;
    }

    private static void WriteRandomValue(
        BinaryWriter writer,
        Type declaredType,
        object? value,
        int depth,
        HashSet<object> ancestors)
    {
        if (!declaredType.IsValueType)
        {
            writer.Write(value is not null);
            if (value is null) return;

            if (declaredType != typeof(string))
            {
                bool referencesAncestor = ancestors.Contains(value);
                writer.Write(referencesAncestor);
                if (referencesAncestor) return;
            }
        }

        // A reference-typed null returned above; a value-typed field cannot hold null.
        if (value is null)
            throw new InvalidDataException($"Random-generator state holds null for the value type {declaredType}.");

        if (declaredType.IsEnum)
        {
            Type underlyingType = Enum.GetUnderlyingType(declaredType);
            object underlyingValue = Convert.ChangeType(
                value, underlyingType, System.Globalization.CultureInfo.InvariantCulture);
            WriteRandomValue(writer, underlyingType, underlyingValue, depth, ancestors);
            return;
        }

        if (declaredType == typeof(bool)) { writer.Write((bool)value); return; }
        if (declaredType == typeof(byte)) { writer.Write((byte)value); return; }
        if (declaredType == typeof(sbyte)) { writer.Write((sbyte)value); return; }
        if (declaredType == typeof(short)) { writer.Write((short)value); return; }
        if (declaredType == typeof(ushort)) { writer.Write((ushort)value); return; }
        if (declaredType == typeof(int)) { writer.Write((int)value); return; }
        if (declaredType == typeof(uint)) { writer.Write((uint)value); return; }
        if (declaredType == typeof(long)) { writer.Write((long)value); return; }
        if (declaredType == typeof(ulong)) { writer.Write((ulong)value); return; }
        if (declaredType == typeof(float)) { writer.Write((float)value); return; }
        if (declaredType == typeof(double)) { writer.Write((double)value); return; }
        if (declaredType == typeof(decimal)) { writer.Write((decimal)value); return; }
        if (declaredType == typeof(char)) { writer.Write((char)value); return; }
        if (declaredType == typeof(string)) { writer.Write((string)value); return; }
        if (declaredType == typeof(IntPtr)) { writer.Write(((IntPtr)value).ToInt64()); return; }
        if (declaredType == typeof(UIntPtr)) { writer.Write(((UIntPtr)value).ToUInt64()); return; }

        if (declaredType.IsArray)
        {
            var array = (Array)value;
            if (array.Rank != 1)
                throw new NotSupportedException("Random-generator state supports only rank-one arrays.");
            writer.Write(array.Length);
            Type elementType = (declaredType.GetElementType() ?? throw new InvalidOperationException("declaredType.GetElementType() is null where it is required."));
            for (int index = 0; index < array.Length; index++)
                WriteRandomValue(
                    writer, (elementType ?? throw new InvalidOperationException("elementType is null where it is required.")), array.GetValue(index), depth + 1, ancestors);
            return;
        }

        if (value is null)
            throw new InvalidOperationException($"Random state value '{declaredType.FullName}' was null.");
        WriteRandomObject(writer, value, depth + 1, ancestors);
    }

    private static object? ReadRandomValue(
        BinaryReader reader,
        Type declaredType,
        object? current,
        string stateName,
        int depth)
    {
        if (!declaredType.IsValueType)
        {
            if (!reader.ReadBoolean()) return null;
            if (declaredType != typeof(string) && reader.ReadBoolean())
            {
                if (current is null)
                {
                    throw new InvalidDataException(
                        $"State '{stateName}' contains a random-state back-reference for "
                        + $"'{declaredType.FullName}', but the constructor left it null.");
                }
                return current;
            }
        }

        if (declaredType.IsEnum)
        {
            Type underlyingType = Enum.GetUnderlyingType(declaredType);
            object? underlyingValue = ReadRandomValue(
                reader, underlyingType, null, stateName, depth);
            return Enum.ToObject(declaredType, (underlyingValue ?? throw new InvalidOperationException("underlyingValue is null where it is required.")));
        }
        if (declaredType == typeof(bool)) return reader.ReadBoolean();
        if (declaredType == typeof(byte)) return reader.ReadByte();
        if (declaredType == typeof(sbyte)) return reader.ReadSByte();
        if (declaredType == typeof(short)) return reader.ReadInt16();
        if (declaredType == typeof(ushort)) return reader.ReadUInt16();
        if (declaredType == typeof(int)) return reader.ReadInt32();
        if (declaredType == typeof(uint)) return reader.ReadUInt32();
        if (declaredType == typeof(long)) return reader.ReadInt64();
        if (declaredType == typeof(ulong)) return reader.ReadUInt64();
        if (declaredType == typeof(float)) return reader.ReadSingle();
        if (declaredType == typeof(double)) return reader.ReadDouble();
        if (declaredType == typeof(decimal)) return reader.ReadDecimal();
        if (declaredType == typeof(char)) return reader.ReadChar();
        if (declaredType == typeof(string)) return reader.ReadString();
        if (declaredType == typeof(IntPtr)) return new IntPtr(reader.ReadInt64());
        if (declaredType == typeof(UIntPtr)) return new UIntPtr(reader.ReadUInt64());

        if (declaredType.IsArray)
        {
            int length = reader.ReadInt32();
            if (length < 0 || length > 1_000_000)
                throw new InvalidDataException(
                    $"State '{stateName}' contains invalid random-state array length {length}.");
            Type elementType = (declaredType.GetElementType() ?? throw new InvalidOperationException("declaredType.GetElementType() is null where it is required."));
            Array array = (current as Array) is { Rank: 1 } existing && existing.Length == length
                ? existing
                : Array.CreateInstance((elementType ?? throw new InvalidOperationException("elementType is null where it is required.")), length);
            for (int index = 0; index < length; index++)
                array.SetValue(ReadRandomValue(
                    reader, (elementType ?? throw new InvalidOperationException("elementType is null where it is required.")), array.GetValue(index), stateName, depth + 1), index);
            return array;
        }

        if (current is null)
        {
            throw new InvalidDataException(
                $"State '{stateName}' cannot restore random field '{declaredType.FullName}' because "
                + "the constructor left its destination null.");
        }
        return ReadRandomObject(reader, current, stateName, depth + 1);
    }

    private static FieldInfo[] GetRandomStateFields(Type type)
    {
        var fields = new List<FieldInfo>();
        for (Type? current = type; current is not null && current != typeof(object); current = current.BaseType)
        {
            fields.AddRange(current.GetFields(
                BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic
                | BindingFlags.DeclaredOnly).Where(field => !field.IsStatic));
        }

        return fields
            .OrderBy(field => field.DeclaringType?.FullName, StringComparer.Ordinal)
            .ThenBy(field => field.MetadataToken)
            .ToArray();
    }

    private sealed class RandomStateReferenceComparer : IEqualityComparer<object>
    {
        internal static readonly RandomStateReferenceComparer Instance = new();

        public new bool Equals(object? left, object? right) => ReferenceEquals(left, right);

        public int GetHashCode(object value)
            => System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(value);
    }

    private const byte ObjectStateNullMarker = 0;
    private const byte ObjectStateJsonMarker = 1;
    private const byte ObjectStateBinaryTensorMapMarker = 2;

    private static void WriteObjectState<TState>(BinaryWriter writer, TState? value)
        where TState : class
    {
        if (value is null) { writer.Write(ObjectStateNullMarker); return; }
        if (value is Dictionary<string, Tensor<T>> stringTensorMap)
        {
            writer.Write(ObjectStateBinaryTensorMapMarker);
            writer.Write(stringTensorMap.Count);
            foreach (var pair in stringTensorMap.OrderBy(p => p.Key, StringComparer.Ordinal))
            {
                writer.Write(pair.Key);
                WriteTensor(writer, pair.Value);
            }
            return;
        }
        if (value is Dictionary<int, Tensor<T>> intTensorMap)
        {
            writer.Write(ObjectStateBinaryTensorMapMarker);
            writer.Write(intTensorMap.Count);
            foreach (var pair in intTensorMap.OrderBy(p => p.Key))
            {
                writer.Write(pair.Key);
                WriteTensor(writer, pair.Value);
            }
            return;
        }
        writer.Write(ObjectStateJsonMarker);
        writer.Write(DeepJson.Write(value, ObjectStateSettings));
    }

    private static TState? ReadObjectState<TState>(BinaryReader reader, string name)
        where TState : class
    {
        byte marker = reader.ReadByte();
        if (marker == ObjectStateNullMarker) return null;
        if (marker == ObjectStateBinaryTensorMapMarker)
        {
            if (typeof(TState) == typeof(Dictionary<string, Tensor<T>>))
            {
                int count = reader.ReadInt32();
                if (count < 0) return null;
                var map = new Dictionary<string, Tensor<T>>(StringComparer.Ordinal);
                for (int i = 0; i < count; i++)
                {
                    string key = reader.ReadString();
                    map[key] = ReadTensor(reader) ?? new Tensor<T>([0]);
                }
                return (TState)(object)map;
            }
            if (typeof(TState) == typeof(Dictionary<int, Tensor<T>>))
            {
                int count = reader.ReadInt32();
                if (count < 0) return null;
                var map = new Dictionary<int, Tensor<T>>();
                for (int i = 0; i < count; i++)
                {
                    int key = reader.ReadInt32();
                    map[key] = ReadTensor(reader) ?? new Tensor<T>([0]);
                }
                return (TState)(object)map;
            }
            throw new InvalidDataException(
                $"State '{name}' uses binary tensor-map encoding, which is not supported for '{typeof(TState).FullName}'.");
        }
        if (marker != ObjectStateJsonMarker)
        {
            throw new InvalidDataException(
                $"State '{name}' has unsupported object-state format marker {marker} for '{typeof(TState).FullName}'.");
        }
        string json = reader.ReadString();
        try
        {
            var restored = (TState?)DeepJson.Read(json, typeof(TState), ObjectStateSettings)
                ?? throw new InvalidOperationException(
                    $"State '{name}' deserialized to null for '{typeof(TState).FullName}'.");
            (restored as IValidatableModelState)?.ValidateModelState();
            return restored;
        }
        catch (JsonException exception)
        {
            throw new InvalidOperationException(
                $"State '{name}' is not valid serialized object state for "
                + $"'{typeof(TState).FullName}'.",
                exception);
        }
    }

    private static void CopyCollectionState<TState>(string name, TState current, TState? restored)
        where TState : class
    {
        if (current is IDictionary currentDictionary)
        {
            currentDictionary.Clear();
            if (restored is IDictionary restoredDictionary)
            {
                foreach (DictionaryEntry pair in restoredDictionary)
                    currentDictionary.Add(pair.Key, pair.Value);
            }
            return;
        }

        if (current is IList currentList)
        {
            currentList.Clear();
            if (restored is IList restoredList)
            {
                foreach (var item in restoredList) currentList.Add(item);
            }
            return;
        }

        throw new InvalidOperationException(
            $"State '{name}' requested in-place restoration for '{typeof(TState).FullName}', "
            + "which is neither a list nor a dictionary.");
    }

    /// <summary>
    /// Preserves drift-detector configuration and accumulated streaming statistics when a detector is
    /// nested inside generated object state (for example, an adaptive-forest member record).
    /// </summary>
    private sealed class DriftDetectorStateJsonConverter : JsonConverter
    {
        public override bool CanConvert(Type objectType)
            => typeof(AiDotNet.DriftDetection.DriftDetectorBase<T>).IsAssignableFrom(objectType);

        public override void WriteJson(JsonWriter writer, object? value, JsonSerializer serializer)
        {
            if (value is null) { writer.WriteNull(); return; }

            writer.WriteStartObject();
            writer.WritePropertyName("detectorType");
            writer.WriteValue(value.GetType().AssemblyQualifiedName);
            writer.WritePropertyName("payload");
            writer.WriteValue(JsonConvert.SerializeObject(
                value,
                value.GetType(),
                DriftDetectorStateSettings));
            writer.WriteEndObject();
        }

        public override object? ReadJson(
            JsonReader reader,
            Type objectType,
            object? existingValue,
            JsonSerializer serializer)
        {
            if (reader.TokenType == JsonToken.Null) return null;

            var data = JObject.Load(reader);
            string? typeName = data["detectorType"]?.Value<string>();
            string? payload = data["payload"]?.Value<string>();
            Type? concrete = string.IsNullOrWhiteSpace(typeName)
                ? objectType
                : Type.GetType(typeName, throwOnError: false);
            if (concrete is null || !objectType.IsAssignableFrom(concrete) || !CanConvert(concrete))
            {
                throw new JsonSerializationException(
                    $"Drift detector type '{typeName}' cannot be restored as '{objectType.FullName}'.");
            }

            object detector = CreateDetector(concrete);
            JsonConvert.PopulateObject(payload ?? "{}", detector, DriftDetectorStateSettings);
            return detector;
        }

        private static object CreateDetector(Type type)
        {
            try
            {
                object? built = Activator.CreateInstance(type, nonPublic: true);
                if (built is not null) return built;
            }
            catch (MissingMethodException)
            {
            }

            var constructor = type
                .GetConstructors(System.Reflection.BindingFlags.Public
                    | System.Reflection.BindingFlags.NonPublic
                    | System.Reflection.BindingFlags.Instance)
                .FirstOrDefault(candidate => candidate.GetParameters().Length > 0
                    && candidate.GetParameters().All(parameter => parameter.IsOptional));
            if (constructor is not null)
            {
                var arguments = new object?[constructor.GetParameters().Length];
                for (int i = 0; i < arguments.Length; i++) arguments[i] = Type.Missing;
                object? built = constructor.Invoke(
                    System.Reflection.BindingFlags.OptionalParamBinding,
                    binder: null,
                    arguments,
                    culture: null);
                if (built is not null) return built;
            }

            throw new JsonSerializationException(
                $"Drift detector type '{type.FullName}' has no constructor callable without arguments.");
        }
    }

    /// <summary>
    /// Preserves nested models inside generated object state through their canonical serializer.
    /// </summary>
    private sealed class ModelSerializerJsonConverter : JsonConverter
    {
        public override bool CanConvert(Type objectType)
            => typeof(IModelSerializer).IsAssignableFrom(objectType);

        public override void WriteJson(JsonWriter writer, object? value, JsonSerializer serializer)
        {
            if (value is null) { writer.WriteNull(); return; }
            if (value is not IModelSerializer model)
                throw new JsonSerializationException(
                    $"'{value.GetType().FullName}' does not implement IModelSerializer.");

            writer.WriteStartObject();
            writer.WritePropertyName("modelType");
            writer.WriteValue(value.GetType().AssemblyQualifiedName);
            writer.WritePropertyName("payload");
            writer.WriteValue(Convert.ToBase64String(model.Serialize()));
            writer.WriteEndObject();
        }

        public override object? ReadJson(
            JsonReader reader,
            Type objectType,
            object? existingValue,
            JsonSerializer serializer)
        {
            if (reader.TokenType == JsonToken.Null) return null;

            var data = JObject.Load(reader);
            string? typeName = data["modelType"]?.Value<string>();
            string? payloadText = data["payload"]?.Value<string>();
            Type? concrete = string.IsNullOrWhiteSpace(typeName)
                ? objectType
                : Type.GetType(typeName, throwOnError: false);

            if (concrete is null || !objectType.IsAssignableFrom(concrete)
                || !typeof(IModelSerializer).IsAssignableFrom(concrete))
            {
                throw new JsonSerializationException(
                    $"Nested model type '{typeName}' cannot be restored as '{objectType.FullName}'.");
            }

            var model = CreateSerializable(concrete, "generated object state");
            try
            {
                model.Deserialize(Convert.FromBase64String(payloadText ?? string.Empty));
            }
            catch (FormatException exception)
            {
                throw new JsonSerializationException("Nested model payload is not valid base64.", exception);
            }
            return model;
        }
    }

    /// <summary>Declares a list of vectors, such as per-feature knots or per-output coefficients.</summary>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="get">Reads the current value.</param>
    /// <param name="set">Installs a restored value.</param>
    /// <summary>
    /// Preserves numeric tensors nested inside generated object state through the registry's
    /// native binary representation. Json.NET can enumerate these values but cannot reconstruct
    /// their storage and shape from public properties alone.
    /// </summary>
    private sealed class NumericStateJsonConverter : JsonConverter
    {
        public override bool CanConvert(Type objectType)
            => objectType == typeof(Vector<T>)
                || objectType == typeof(Matrix<T>)
                || objectType == typeof(Tensor<T>);

        public override void WriteJson(JsonWriter writer, object? value, JsonSerializer serializer)
        {
            if (value is null) { writer.WriteNull(); return; }

            using var stream = new MemoryStream();
            using (var binaryWriter = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true))
            {
                switch (value)
                {
                    case Vector<T> vector: WriteVector(binaryWriter, vector); break;
                    case Matrix<T> matrix: WriteMatrix(binaryWriter, matrix); break;
                    case Tensor<T> tensor: WriteTensor(binaryWriter, tensor); break;
                    default:
                        throw new JsonSerializationException(
                            $"'{value.GetType().FullName}' is not supported numeric object state.");
                }
            }

            writer.WriteValue(Convert.ToBase64String(stream.ToArray()));
        }

        public override object? ReadJson(
            JsonReader reader,
            Type objectType,
            object? existingValue,
            JsonSerializer serializer)
        {
            if (reader.TokenType == JsonToken.Null) return null;
            if (reader.TokenType != JsonToken.String || reader.Value is not string payloadText)
                throw new JsonSerializationException(
                    $"Numeric state for '{objectType.FullName}' must be a base64 string.");

            byte[] payload;
            try
            {
                payload = Convert.FromBase64String(payloadText);
            }
            catch (FormatException exception)
            {
                throw new JsonSerializationException("Numeric object-state payload is not valid base64.", exception);
            }

            using var stream = new MemoryStream(payload, writable: false);
            using var binaryReader = new BinaryReader(stream, System.Text.Encoding.UTF8, leaveOpen: true);
            object? result = objectType == typeof(Vector<T>)
                ? ReadVector(binaryReader)
                : objectType == typeof(Matrix<T>)
                    ? ReadMatrix(binaryReader)
                    : ReadTensor(binaryReader);

            if (stream.Position != stream.Length)
                throw new JsonSerializationException(
                    $"Numeric state for '{objectType.FullName}' contains trailing bytes.");

            return result;
        }
    }

    /// <remarks>
    /// A per-feature collection is one piece of state, not N of them: restoring some entries and not
    /// others gives a model that is fitted for part of its input and defaulted for the rest, which
    /// predicts without complaining.
    /// </remarks>
    public void Declare(string name, Func<List<Vector<T>>?> get, Action<List<Vector<T>>?> set)
        => Add(name,
            w =>
            {
                var list = get();
                if (list is null) { w.Write(-1); return; }
                w.Write(list.Count);
                foreach (var v in list) WriteVector(w, v);
            },
            r =>
            {
                int count = r.ReadInt32();
                if (count < 0) return Assign(set, null);
                var list = new List<Vector<T>>(count);
                for (int i = 0; i < count; i++) list.Add(ReadVector(r) ?? new Vector<T>(0));
                return Assign(set, list);
            });

    /// <summary>Declares a tensor.</summary>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="get">Reads the current value.</param>
    /// <param name="set">Installs a restored value.</param>
    public void Declare(string name, Func<Tensor<T>?> get, Action<Tensor<T>?> set)
    {
        var entry = Add(name,
            w => WriteTensor(w, get()),
            r => Assign(set, ReadTensor(r)));
        entry.Live = get;
        entry.InstallTensors = tensors => set(tensors[0]);
    }

    /// <summary>Restores a constructor-owned tensor without replacing its identity or device.</summary>
    /// <param name="name">The stable state name.</param>
    /// <param name="get">The destination tensor, whose complete shape must match the checkpoint.</param>
    /// <remarks>
    /// Reads and validates the complete stored tensor before changing the destination. The public
    /// bulk-write boundary honors views and copy-on-write ownership, and advances the mutation
    /// version so a subsequent GPU operation cannot reuse a stale cached upload.
    /// </remarks>
    public void DeclareInPlace(string name, Func<Tensor<T>?> get)
        => Declare(name, get, new StagedSetter<Tensor<T>?>(restored =>
        {
            var current = get();
            if (current is null && restored is null) return NoOp;
            if (current is null || restored is null || current.Shape != restored.Shape)
            {
                restored?.Dispose();
                throw new InvalidDataException($"State '{name}' requires matching non-null construction-owned tensor storage.");
            }
            // The staged tensor is owned by the commit. If a later entry fails to stage, StageAll disposes it instead,
            // so an abandoned restore does not leak it.
            return new OwningCommit(() =>
            {
                using (restored)
                {
                    var target = get();
                    if (target is null || target.Shape != restored.Shape)
                        throw new InvalidDataException($"State '{name}' changed shape between staging and commit.");
                    target.CopyFromArray(restored.ToArray());
                }
            }, restored).Run;
        }).Set);

    /// <summary>Declares a list of tensors, such as a temporal memory bank.</summary>
    public void Declare(string name, Func<List<Tensor<T>>?> get, Action<List<Tensor<T>>?> set)
    {
        var entry = Add(name,
            w =>
            {
                var list = get();
                if (list is null) { w.Write(-1); return; }
                w.Write(list.Count);
                foreach (var tensor in list) WriteTensor(w, tensor);
            },
            r =>
            {
                int count = r.ReadInt32();
                if (count < 0) return Assign(set, null);
                var list = new List<Tensor<T>>(count);
                for (int i = 0; i < count; i++)
                    list.Add(ReadTensor(r) ?? new Tensor<T>([0]));
                return Assign(set, list);
            });
        entry.Live = get;
        entry.InstallTensors = tensors => set(tensors.ToList());
    }

    /// <summary>Declares an integer array, such as node indices or a feature mapping.</summary>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="get">Reads the current value.</param>
    /// <param name="set">Installs a restored value.</param>
    public void Declare(string name, Func<int[]?> get, Action<int[]?> set)
        => Add(name,
            w => WriteInts(w, get()),
            r => Assign(set, ReadInts(r)));

    /// <summary>
    /// As <see cref="Declare(string, Func{int[]}, Action{int[]})"/>, but <paramref name="check"/> sees the array first. It throws
    /// when the array is not valid, which refuses the file before anything of it is installed.
    /// </summary>
    internal void Declare(string name, Func<int[]?> get, Action<int[]?> set, Action<int[]?> check)
        => Add(name,
            w => WriteInts(w, get()),
            r =>
            {
                var values = ReadInts(r);
                check(values);
                return Assign(set, values);
            });

    /// <summary>
    /// Describes ONE node of a recursive structure, so the registry can walk the whole of it.
    /// </summary>
    /// <typeparam name="TNode">The node type.</typeparam>
    /// <remarks>
    /// <para>
    /// A decision tree, a Hoeffding tree, an M5 model tree -- their learned model is a node graph,
    /// not a vector, and it was the one shape nothing here could express. Every tree model therefore
    /// kept a hand-written Serialize that walked the graph itself, and every ENSEMBLE of trees
    /// inherited that: a forest cannot round-trip until its members can.
    /// </para>
    /// <para>
    /// The model describes a single node -- its own fields, and which of its members are children --
    /// and the registry does the recursion, the null markers and the ordering. Nothing in the model
    /// touches a reader or a writer, and the description is small enough to read at a glance.
    /// </para>
    /// </remarks>
    public sealed class NodeShape<TNode> where TNode : class
    {
        internal Func<TNode>? Factory;
        internal readonly List<(Action<TNode, BinaryWriter> Write, Action<TNode, BinaryReader> Read)> Fields = new();
        internal readonly List<(Func<TNode, TNode?> Get, Action<TNode, TNode?> Set)> Children = new();

        /// <summary>Declares how to make an empty node.</summary>
        /// <param name="factory">Creates a node with no fields set.</param>
        /// <returns>This shape, for chaining.</returns>
        public NodeShape<TNode> Create(Func<TNode> factory)
        {
            Factory = factory;
            return this;
        }

        /// <summary>Declares an integer field on the node.</summary>
        /// <param name="get">Reads it.</param>
        /// <param name="set">Writes it.</param>
        /// <returns>This shape, for chaining.</returns>
        public NodeShape<TNode> Int32(Func<TNode, int> get, Action<TNode, int> set)
        {
            Fields.Add(((n, w) => w.Write(get(n)), (n, r) => set(n, r.ReadInt32())));
            return this;
        }

        /// <summary>Declares a 64-bit integer field on the node.</summary>
        public NodeShape<TNode> Int64(Func<TNode, long> get, Action<TNode, long> set)
        {
            Fields.Add(((n, w) => w.Write(get(n)), (n, r) => set(n, r.ReadInt64())));
            return this;
        }

        /// <summary>Declares a <see cref="double"/> field on the node.</summary>
        /// <param name="get">Reads it.</param>
        /// <param name="set">Installs a restored value.</param>
        /// <remarks>
        /// Distinct from <see cref="Scalar"/>, which carries the model's own <typeparamref name="T"/>.
        /// A tree's split threshold is frequently declared as a plain <c>double</c> regardless of the
        /// model's numeric type, and routing that through Scalar would convert it to T and back,
        /// changing the value on any T narrower than double.
        /// </remarks>
        public NodeShape<TNode> Double(Func<TNode, double> get, Action<TNode, double> set)
        {
            Fields.Add(((n, w) => w.Write(get(n)), (n, r) => set(n, r.ReadDouble())));
            return this;
        }

        /// <summary>Declares a <see cref="double"/> array field on the node, such as a leaf's curve.</summary>
        /// <param name="get">Reads it.</param>
        /// <param name="set">Installs a restored value.</param>
        /// <remarks>
        /// Null and empty are distinguished by a -1 length, matching the registry's own array
        /// declarations: a leaf that never accumulated a curve is not the same as one whose curve
        /// is empty.
        /// </remarks>
        public NodeShape<TNode> DoubleArray(Func<TNode, double[]?> get, Action<TNode, double[]?> set)
        {
            Fields.Add((
                (n, w) =>
                {
                    var a = get(n);
                    if (a is null) { w.Write(-1); return; }
                    w.Write(a.Length);
                    foreach (var value in a) w.Write(value);
                },
                (n, r) =>
                {
                    int length = r.ReadInt32();
                    if (length < 0) { set(n, null); return; }
                    var a = new double[length];
                    for (int i = 0; i < length; i++) a[i] = r.ReadDouble();
                    set(n, a);
                }));
            return this;
        }

        /// <summary>Declares a boolean field on the node.</summary>
        /// <param name="get">Reads it.</param>
        /// <param name="set">Writes it.</param>
        /// <returns>This shape, for chaining.</returns>
        public NodeShape<TNode> Boolean(Func<TNode, bool> get, Action<TNode, bool> set)
        {
            Fields.Add(((n, w) => w.Write(get(n)), (n, r) => set(n, r.ReadBoolean())));
            return this;
        }

        /// <summary>Declares a field held as the model's numeric type.</summary>
        /// <param name="get">Reads it.</param>
        /// <param name="set">Writes it.</param>
        /// <returns>This shape, for chaining.</returns>
        public NodeShape<TNode> Scalar(Func<TNode, T> get, Action<TNode, T> set)
        {
            Fields.Add((
                (n, w) => w.Write(Ops.ToDouble(get(n))),
                (n, r) => set(n, Ops.FromDouble(r.ReadDouble()))));
            return this;
        }

        /// <summary>Declares a vector field on the node, such as class probabilities.</summary>
        /// <param name="get">Reads it.</param>
        /// <param name="set">Writes it.</param>
        /// <returns>This shape, for chaining.</returns>
        public NodeShape<TNode> Vector(Func<TNode, Vector<T>?> get, Action<TNode, Vector<T>?> set)
        {
            Fields.Add((
                (n, w) => WriteVector(w, get(n)),
                (n, r) => set(n, ReadVector(r))));
            return this;
        }

        /// <summary>Declares one of the node's children.</summary>
        /// <param name="get">Reads it.</param>
        /// <param name="set">Attaches it.</param>
        /// <returns>This shape, for chaining.</returns>
        public NodeShape<TNode> Child(Func<TNode, TNode?> get, Action<TNode, TNode?> set)
        {
            Children.Add((get, set));
            return this;
        }
    }

    /// <summary>Declares a recursive node graph, such as a decision tree.</summary>
    /// <typeparam name="TNode">The node type.</typeparam>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="getRoot">Reads the root.</param>
    /// <param name="setRoot">Installs a restored root.</param>
    /// <param name="describe">Describes one node.</param>
    public void DeclareGraph<TNode>(
        string name,
        Func<TNode?> getRoot,
        Action<TNode?> setRoot,
        Action<NodeShape<TNode>> describe)
        where TNode : class
    {
        var shape = new NodeShape<TNode>();
        describe(shape);

        if (shape.Factory is null)
            throw new ArgumentException($"State '{name}' must declare Create so its nodes can be rebuilt.", nameof(describe));

        Add(name,
            w => WriteNode(w, getRoot(), shape),
            r => Assign(setRoot, ReadNode(r, shape)));
    }

    private static void WriteNode<TNode>(BinaryWriter w, TNode? node, NodeShape<TNode> shape)
        where TNode : class
    {
        // A presence flag per node, so an absent child costs one byte and a null root is representable. The nodes that
        // still have to be written wait on a list: a tree without a depth limit can be deeper than the call stack.
        var waiting = new Stack<TNode?>();
        waiting.Push(node);
        while (waiting.Count > 0)
        {
            if (waiting.Pop() is not { } next) { w.Write(false); continue; }

            w.Write(true);
            foreach (var field in shape.Fields) field.Write(next, w);
            for (int i = shape.Children.Count - 1; i >= 0; i--) waiting.Push(shape.Children[i].Get(next));
        }
    }

    private static TNode? ReadNode<TNode>(BinaryReader r, NodeShape<TNode> shape)
        where TNode : class
    {
        var create = shape.Factory ?? throw new InvalidOperationException("shape.Factory is null where it is required.");
        TNode? root = null;
        var waiting = new Stack<Action<TNode?>>();
        waiting.Push(node => root = node);
        while (waiting.Count > 0)
        {
            var attach = waiting.Pop();
            if (!r.ReadBoolean()) { attach(null); continue; }

            var node = create();
            foreach (var field in shape.Fields) field.Read(node, r);
            attach(node);
            for (int i = shape.Children.Count - 1; i >= 0; i--)
            {
                var child = shape.Children[i];
                waiting.Push(value => child.Set(node, value));
            }
        }

        return root;
    }

    /// <summary>Declares a LIST of node graphs — a forest, where each entry is its own root.</summary>
    /// <typeparam name="TNode">The node type.</typeparam>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="get">Reads the current roots.</param>
    /// <param name="set">Installs the restored roots.</param>
    /// <param name="describe">Describes one node, exactly as <see cref="DeclareGraph"/> does.</param>
    /// <remarks>
    /// <para>
    /// The gap this fills: <see cref="DeclareGraph"/> carries ONE root, and
    /// <see cref="DeclareChildList{TChild}"/> carries many children but demands they implement
    /// <c>IModelSerializer</c>. An ensemble's trees are neither — many roots, and the node is a
    /// plain private type with no serialization surface of its own. Without this overload every
    /// forest model had to hand-write the walk, which is what ADN0060 reports and what ADN0062
    /// reports from the other direction ("no ModelStateRegistry declaration, so nothing would
    /// persist it").
    /// </para>
    /// <para>
    /// Unlike <see cref="DeclareChildList{TChild}"/> the roots are REPLACED rather than restored in
    /// place: how many trees a forest has is fitted, not configuration, so the count comes from the
    /// payload rather than from whatever the constructor happened to build.
    /// </para>
    /// <para>
    /// A null root is dropped rather than preserved positionally. <see cref="WriteNode"/> writes a
    /// presence flag per node, so the stream stays aligned either way; a forest with a null tree in
    /// it has no meaning, and keeping the slot would require a nullable element type that every
    /// caller would then have to defend against.
    /// </para>
    /// </remarks>
    public void DeclareGraphList<TNode>(
        string name,
        Func<List<TNode>?> get,
        Action<List<TNode>?> set,
        Action<NodeShape<TNode>> describe)
        where TNode : class
    {
        var shape = new NodeShape<TNode>();
        describe(shape);

        if (shape.Factory is null)
            throw new ArgumentException($"State '{name}' must declare Create so its nodes can be rebuilt.", nameof(describe));

        Add(name,
            w =>
            {
                var roots = get();
                // -1 distinguishes "no list" from "an empty list", matching DeclareChildList.
                if (roots is null) { w.Write(-1); return; }
                w.Write(roots.Count);
                foreach (var root in roots) WriteNode(w, root, shape);
            },
            r =>
            {
                int count = r.ReadInt32();
                if (count < 0) return Assign(set, null);

                var roots = new List<TNode>(count);
                for (int i = 0; i < count; i++)
                {
                    var node = ReadNode(r, shape);
                    if (node is not null) roots.Add(node);
                }
                return Assign(set, roots);
            });
    }

    /// <summary>Declares an array held as the model's own numeric type.</summary>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="get">Reads the current value.</param>
    /// <param name="set">Installs a restored value.</param>
    public void DeclareArray(string name, Func<T[]?> get, Action<T[]?> set)
        => Add(name,
            w =>
            {
                var a = get();
                if (a is null) { w.Write(-1); return; }
                w.Write(a.Length);
                WriteDoubleValues(w, ToDoubles(a));
            },
            r =>
            {
                int length = r.ReadInt32();
                if (length < 0) return Assign(set, null);
                return Assign(set, FromDoubles(ReadDoubleValues(r, length)));
            });

    /// <summary>Declares a JAGGED array held as the model's own numeric type.</summary>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="get">Reads the current value.</param>
    /// <param name="set">Installs a restored value.</param>
    /// <remarks>
    /// Jagged rather than rectangular deliberately: the shape this exists for is per-feature bin
    /// thresholds, where each feature has its own bin count. A Matrix would have to pad to the
    /// widest row and then carry the real widths separately, which is two facts that can disagree.
    /// Each row keeps its own length, and a null row is representable so the outer and inner
    /// nullability both round-trip.
    /// </remarks>
    public void DeclareJaggedArray(string name, Func<T[][]?> get, Action<T[][]?> set)
        => Add(name,
            w =>
            {
                var rows = get();
                if (rows is null) { w.Write(-1); return; }
                w.Write(rows.Length);
                foreach (var row in rows)
                {
                    if (row is null) { w.Write(-1); continue; }
                    w.Write(row.Length);
                    WriteDoubleValues(w, ToDoubles(row));
                }
            },
            r =>
            {
                int outer = r.ReadInt32();
                if (outer < 0) return Assign(set, null);
                var rows = new T[outer][];
                for (int i = 0; i < outer; i++)
                {
                    int inner = r.ReadInt32();
                    if (inner < 0) continue;
                    rows[i] = FromDoubles(ReadDoubleValues(r, inner));
                }
                return Assign(set, rows);
            });

    /// <summary>Declares a list of matrices, such as per-class or per-category probability tables.</summary>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="get">Reads the current value.</param>
    /// <param name="set">Installs a restored value.</param>
    public void Declare(string name, Func<List<Matrix<T>>?> get, Action<List<Matrix<T>>?> set)
        => Add(name,
            w =>
            {
                var list = get();
                if (list is null) { w.Write(-1); return; }
                w.Write(list.Count);
                foreach (var m in list) WriteMatrix(w, m);
            },
            r =>
            {
                int count = r.ReadInt32();
                if (count < 0) return Assign(set, null);
                var list = new List<Matrix<T>>(count);
                for (int i = 0; i < count; i++) list.Add(ReadMatrix(r) ?? new Matrix<T>(0, 0));
                return Assign(set, list);
            });

    /// <summary>Declares a single nested model, such as a DQN agent's target network.</summary>
    /// <typeparam name="TChild">The child's type.</typeparam>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="get">Reads the child.</param>
    /// <remarks>
    /// The child is restored IN PLACE, not replaced: the parent builds it in its constructor, so what
    /// travels is its state and not its identity. A target network that came back as a fresh instance
    /// would leave the agent bootstrapping from an untrained copy of itself.
    /// </remarks>
    public void DeclareChild<TChild>(string name, Func<TChild?> get)
        where TChild : class, IModelSerializer
        => Add(name,
            w =>
            {
                var child = get();
                if (child is null) { w.Write(-1); return; }
                var bytes = child.Serialize();
                w.Write(bytes.Length);
                w.Write(bytes);
            },
            Deferred(r =>
            {
                int length = r.ReadInt32();
                if (length < 0) return;
                var bytes = r.ReadBytes(length);
                if (length > 0) get()?.Deserialize(bytes);
            })).Live = get;

    /// <summary>Declares an assignable child that may not exist until its fitted state is restored.</summary>
    /// <typeparam name="TChild">The child's concrete or abstract serializer type.</typeparam>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="get">Reads the current child, if materialized.</param>
    /// <param name="set">Installs a child constructed from the serialized state.</param>
    /// <remarks>
    /// Some nested state is created by <c>Fit</c>, not by the parent's constructor. Restoring only
    /// in place silently discarded that child's bytes on a fresh destination. This overload retains
    /// the ordinary in-place path when an instance exists and otherwise constructs the declared
    /// child through the same parameterless-or-all-optional convention used for child lists.
    /// </remarks>
    public void DeclareChild<TChild>(string name, Func<TChild?> get, Action<TChild?> set)
        where TChild : class, IModelSerializer
        => DeclareTypedChild(name, get, set, createForType: null);

    /// <summary>
    /// Declares an assignable child, recorded with its concrete type, that the parent knows how to build for a
    /// recorded type the default construction convention cannot create.
    /// </summary>
    /// <typeparam name="TChild">The child's concrete or abstract serializer type.</typeparam>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="get">Reads the current child, if materialized.</param>
    /// <param name="set">Installs a child constructed from the serialized state.</param>
    /// <param name="createForType">
    /// Builds an empty child of the recorded type, or returns null to fall back to the default convention.
    /// </param>
    /// <remarks>
    /// A neural-architecture-search model's best model is a supernet built around the parent's search space, so it
    /// has no parameterless constructor and the default convention could not create one. Only the parent holds the
    /// search space, so restoring into a freshly constructed parent failed. The payload is identical to the
    /// overload without a factory.
    /// </remarks>
    public void DeclareChild<TChild>(string name, Func<TChild?> get, Action<TChild?> set, Func<Type, TChild?> createForType)
        where TChild : class, IModelSerializer
    {
        if (createForType is null) throw new ArgumentNullException(nameof(createForType));
        DeclareTypedChild(name, get, set, createForType);
    }

    private void DeclareTypedChild<TChild>(string name, Func<TChild?> get, Action<TChild?> set, Func<Type, TChild?>? createForType)
        where TChild : class, IModelSerializer
        => Add(name,
            w =>
            {
                var child = get();
                if (child is null) { w.Write(-1); return; }
                var bytes = child.Serialize();
                w.Write(TypedChildMarker);
                w.Write(TypeKey(child.GetType()));
                w.Write(bytes.Length);
                w.Write(bytes);
            },
            Deferred(r =>
            {
                int marker = r.ReadInt32();
                if (marker == -1) { set(null); return; }

                string typeName = string.Empty;
                int length;
                if (marker == TypedChildMarker)
                {
                    typeName = r.ReadString();
                    length = r.ReadInt32();
                }
                else
                {
                    if (marker < 0)
                        throw new InvalidDataException(
                            $"State '{name}' carries an unknown child format marker {marker}.");
                    length = marker;
                }

                var bytes = r.ReadBytes(length);
                var child = get();
                if (child is not null
                    && (typeName.Length == 0 || string.Equals(TypeKey(child.GetType()), typeName, StringComparison.Ordinal)))
                {
                    if (length > 0) child.Deserialize(bytes);
                    return;
                }

                // No child yet, or one of a different type than the payload recorded: the bytes belong to the
                // recorded type, so build that, load it, and only then publish it in place of the old one.
                var replacement = CreateFromFactory(createForType, typeName) ?? CreateChild<TChild>(name, typeName);
                if (length > 0) replacement.Deserialize(bytes);
                set(replacement);
                if (child is IDisposable previous && !ReferenceEquals(previous, replacement)) previous.Dispose();
            })).Live = get;

    private static TChild? CreateFromFactory<TChild>(Func<Type, TChild?>? createForType, string typeName)
        where TChild : class, IModelSerializer
    {
        if (createForType is null || string.IsNullOrEmpty(typeName)) return null;
        Type? recordedType = Type.GetType(typeName, throwOnError: false);
        if (recordedType is null) return null;
        var created = createForType(recordedType);
        return created is not null && created.GetType() == recordedType ? created : null;
    }

    private static string TypeKey(Type type) => type.AssemblyQualifiedName ?? type.FullName ?? type.Name;

    /// <summary>
    /// Declares an assignable fitted child whose parent already owns the canonical construction
    /// factory for its abstract or interface-typed slot.
    /// </summary>
    /// <typeparam name="TChild">The child's serializer contract.</typeparam>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="get">Reads the current fitted child.</param>
    /// <param name="set">Installs a child created during restore.</param>
    /// <param name="create">Builds the configured concrete child when the slot is empty.</param>
    /// <remarks>
    /// A parent factory is stronger construction evidence than reflection: it preserves the exact
    /// configured implementation even when <typeparamref name="TChild"/> is an interface and the
    /// concrete child requires constructor arguments. Stacking classifiers are the canonical shape.
    /// </remarks>
    public void DeclareChild<TChild>(
        string name,
        Func<TChild?> get,
        Action<TChild?> set,
        Func<TChild> create)
        where TChild : class, IModelSerializer
    {
        if (create is null) throw new ArgumentNullException(nameof(create));
        Add(name,
            w =>
            {
                var child = get();
                if (child is null) { w.Write(-1); return; }
                var bytes = child.Serialize();
                w.Write(bytes.Length);
                w.Write(bytes);
            },
            Deferred(r =>
            {
                int length = r.ReadInt32();
                if (length < 0) { set(null); return; }

                var bytes = r.ReadBytes(length);
                var child = get();
                if (child is null)
                {
                    child = create() ?? throw new InvalidOperationException(
                        $"State '{name}' used its configured child factory, but the factory returned null.");
                    set(child);
                }

                if (length > 0) child.Deserialize(bytes);
            })).Live = get;
    }

    /// <summary>Declares a nested parameter source, such as a duelling agent's target network.</summary>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="get">Reads the source.</param>
    /// <remarks>
    /// A parameter source carries its state as a vector rather than as a serialized payload, so that
    /// is what travels. Restored in place: the parent constructed it, and a target network that came
    /// back as a fresh instance would leave the agent bootstrapping from an untrained copy of itself.
    /// </remarks>
    public void DeclareParameterSource(string name, Func<IParameterSource<T>?> get)
        => Add(name,
            w => WriteVector(w, get()?.GetParameters()),
            Deferred(r =>
            {
                var values = ReadVector(r);
                if (values is not null) get()?.SetParameters(values);
            })).Live = get;

    /// <summary>Declares a list of layers the model owns directly, such as a conv stack.</summary>
    /// <typeparam name="TLayer">The layer type.</typeparam>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="get">Reads the layers, in a stable order.</param>
    /// <remarks>
    /// <para>
    /// A model that keeps layers in a plain <c>List</c> had no way to declare them: every existing
    /// overload takes a vector, a matrix, a tensor or an <c>IModelSerializer</c>, and a layer is none
    /// of those. So the generator skipped the member silently and the layers' weights travelled
    /// nowhere. DeepANT lost both convolution layers this way -- they came back as the
    /// placeholder-shaped shells its deserialization constructor builds, 96 kernel values collapsed
    /// to 1, and the model's prediction changed sign across a round-trip.
    /// </para>
    /// <para>
    /// Networks do not hit this, because their layers belong to the network base; it is models on
    /// other bases, holding layers directly, that had no declaration to make.
    /// </para>
    /// <para>
    /// RESTORED IN PLACE, like <see cref="DeclareChildList{TChild}"/> and for the same reason: the
    /// parent's constructor builds these layers at their configured widths, so how many there are and
    /// how wide they are is configuration that the constructor already replays. Only the learned
    /// values need to travel, and each layer's own <c>Serialize</c>/<c>Deserialize</c> pair already
    /// carries its parameter layout, resolved shape and buffers.
    /// </para>
    /// <para>
    /// A count mismatch is therefore a real disagreement about configuration rather than something to
    /// paper over: the extra payloads are consumed so the reader stays aligned for whatever follows,
    /// and the surplus layers keep their constructed values.
    /// </para>
    /// </remarks>
    public void DeclareLayerList<TLayer>(string name, Func<List<TLayer>?> get)
        where TLayer : AiDotNet.NeuralNetworks.Layers.LayerBase<T>
        => Add(name,
            w =>
            {
                var layers = get();
                if (layers is null) { w.Write(-1); return; }
                w.Write(layers.Count);
                foreach (var layer in layers)
                {
                    using var ms = new MemoryStream();
                    using (var lw = new BinaryWriter(ms, System.Text.Encoding.UTF8, leaveOpen: true))
                    {
                        layer?.Serialize(lw);
                    }

                    var bytes = ms.ToArray();
                    w.Write(bytes.Length);
                    w.Write(bytes);
                }
            },
            Deferred(r =>
            {
                int count = r.ReadInt32();
                if (count < 0) return;
                var layers = get();
                for (int i = 0; i < count; i++)
                {
                    int length = r.ReadInt32();
                    var bytes = r.ReadBytes(length);

                    // Length-framed per layer so an unreadable or surplus payload costs only that
                    // layer, never the alignment of the entries that follow it.
                    if (layers is null || i >= layers.Count || length == 0) { continue; }

                    using var ms = new MemoryStream(bytes);
                    using var lr = new BinaryReader(ms, System.Text.Encoding.UTF8, leaveOpen: true);
                    layers[i]?.Deserialize(lr);
                }
            })).Live = get;

    /// <summary>Declares a list of nested models, such as an agent's per-actor target networks.</summary>
    /// <typeparam name="TChild">The child type.</typeparam>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="get">Reads the children, in a stable order.</param>
    /// <remarks>
    /// Restored in place and by position, because the parent builds these in its constructor: how
    /// many there are is configuration, and configuration is replayed by the recorded constructor.
    /// </remarks>
    public void DeclareChildList<TChild>(string name, Func<List<TChild>?> get)
        where TChild : class, IModelSerializer
        => DeclareChildListCore(name, get, null);

    /// <summary>Declares an assignable list of nested models that a fresh instance may not have built yet.</summary>
    /// <typeparam name="TChild">The child type.</typeparam>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="get">Reads the children, in a stable order.</param>
    /// <param name="set">Installs a new list when the field is still null at restore time.</param>
    /// <remarks>
    /// An ensemble that builds its members in <c>Fit</c> holds a null list until it is fitted, so restoring in place
    /// into a freshly constructed instance had no list to grow and dropped every member; the parameter vector that
    /// follows then disagreed with the empty component collection. The payload is identical to the in-place overload.
    /// </remarks>
    public void DeclareChildList<TChild>(string name, Func<List<TChild>?> get, Action<List<TChild>?> set)
        where TChild : class, IModelSerializer
    {
        if (set is null) throw new ArgumentNullException(nameof(set));
        DeclareChildListCore(name, get, set);
    }

    private void DeclareChildListCore<TChild>(string name, Func<List<TChild>?> get, Action<List<TChild>?>? set)
        where TChild : class, IModelSerializer
        => Add(name,
            w =>
            {
                var children = get();
                var codec = ChildCodec<TChild>(name);
                w.Write(codec.HasValue ? OwnedChildListMarker : TypedChildListMarker);
                if (children is null) { w.Write(-1); return; }
                w.Write(children.Count);
                foreach (var child in children)
                {
                    // The declared element may be an interface or abstract base. A fresh clone has
                    // no fitted children to inspect, so the concrete type must travel with its bytes.
                    w.Write(child?.GetType().AssemblyQualifiedName ?? string.Empty);
                    var bytes = child is null ? Array.Empty<byte>() :
                        codec.HasValue ? codec.Value.Write(child) : child.Serialize();
                    w.Write(bytes.Length);
                    w.Write(bytes);
                }
            },
            Deferred(r =>
            {
                int header = r.ReadInt32();
                var codec = ChildCodec<TChild>(name);
                bool owned = header == OwnedChildListMarker;
                if (owned && !codec.HasValue)
                    throw new InvalidDataException($"State '{name}' requires its owning model's child codec.");
                bool carriesTypes = header == TypedChildListMarker || owned;
                int count = carriesTypes ? r.ReadInt32() : header;
                if (count < 0) return;
                var children = get();
                if (children is null && set is not null)
                {
                    children = new List<TChild>(count);
                    set(children);
                }
                // A clone or an ensemble with other default members holds too few members, or members of another
                // type: the recorded type is built for those. Members of the same type are loaded in place.
                var payloads = new List<byte[]>();
                var fresh = new List<TChild?>();
                for (int i = 0; i < count; i++)
                {
                    string typeName = carriesTypes ? r.ReadString() : string.Empty;
                    int length = r.ReadInt32();
                    var bytes = r.ReadBytes(length);
                    if (bytes.Length != length)
                        throw new InvalidDataException($"Member {i + 1} of {count} in the saved state '{name}' is truncated.");

                    // Members to add or replace are complete before the list changes.
                    TChild? member = null;
                    if (children is not null && (typeName.Length > 0 || length > 0))
                    {
                        var present = i < children.Count ? children[i] : null;
                        if (codec.HasValue)
                        {
                            member = codec.Value.Read(bytes, owned);
                            if (typeName.Length > 0 && !IsOfRecordedType(member.GetType(), typeName))
                                throw new InvalidDataException($"State '{name}' has a different child type than its owner expects.");
                        }
                        else if (present is null || (typeName.Length > 0 && !IsOfRecordedType(present.GetType(), typeName)))
                        {
                            member = CreateChild<TChild>(name, typeName);
                            if (length > 0) member.Deserialize(bytes);
                        }
                    }

                    payloads.Add(bytes);
                    fresh.Add(member);
                }

                if (children is null) return;
                for (int i = 0; i < count && i < children.Count; i++)
                    if (fresh[i] is null && payloads[i].Length > 0) children[i]?.Deserialize(payloads[i]);

                for (int i = 0; i < count; i++)
                {
                    if (fresh[i] is { } member)
                    {
                        if (i < children.Count) children[i] = member;
                        else children.Add(member);
                    }
                    else if (i >= children.Count)
                    {
                        ((System.Collections.IList)children).Add(null); // An empty place was saved.
                    }
                }

                // Members beyond the saved ones are not part of the saved model.
                if (carriesTypes && children.Count > count) children.RemoveRange(count, children.Count - count);
            })).Live = get;

    private static bool IsOfRecordedType(Type type, string typeName)
        => string.Equals(PlainName(TypeKey(type)), PlainName(typeName), StringComparison.Ordinal);

    // A type name without versions, and with one name for the core library of every runtime.
    private static string PlainName(string typeName)
        => System.Text.RegularExpressions.Regex.Replace(
                typeName, @", Version=[^,\]]+, Culture=[^,\]]+, PublicKeyToken=[^,\]]+", string.Empty,
                System.Text.RegularExpressions.RegexOptions.None, TimeSpan.FromSeconds(1))
            .Replace("System.Private.CoreLib", "mscorlib");

    /// <summary>Builds an empty child for a restored list to fill.</summary>
    /// <param name="name">The state name, for the error message when it cannot be built.</param>
    /// <param name="typeName">The concrete runtime type saved beside the child payload.</param>
    /// <returns>A new child.</returns>
    /// <remarks>
    /// LOUD when it cannot. Returning null here, or skipping the child, would put back the silent drop
    /// this exists to fix -- and it would look like a model that restored fine and predicts wrongly,
    /// which is the hardest kind of defect to find. A child that cannot be built without arguments
    /// needs its parent to build the list before restoring, and the message says so.
    /// </remarks>
    private static TChild CreateChild<TChild>(string name, string typeName)
        where TChild : class, IModelSerializer
    {
        Type childType = typeof(TChild);
        if (!string.IsNullOrEmpty(typeName))
        {
            Type? recordedType = Type.GetType(typeName, throwOnError: false);
            if (recordedType is null || !childType.IsAssignableFrom(recordedType))
            {
                throw new InvalidOperationException(
                    $"State '{name}' recorded child type '{typeName}', which cannot be restored as "
                    + $"{childType.Name}.");
            }

            childType = recordedType;
        }

        try
        {
            if (Activator.CreateInstance(childType, nonPublic: true) is TChild child) return child;
        }
        catch (MissingMethodException)
        {
            // Falls through to the optional-argument attempt below.
        }

        // A CONSTRUCTOR WHOSE PARAMETERS ARE ALL OPTIONAL IS CALLABLE WITH NO ARGUMENTS, but
        // Activator's parameterless lookup cannot see it. DecisionTreeRegression declares exactly
        // one constructor, `(DecisionTreeOptions? options = null, IRegularization? regularization =
        // null)`, so `new DecisionTreeRegression<T>()` compiles while reflection reported the type as
        // having no constructor at all -- and RandomForestRegression, whose payload holds trees a
        // freshly constructed clone has none of, failed its round-trip on that alone.
        //
        // CloneEngine already binds this shape with OptionalParamBinding, which turns a Type.Missing
        // slot into the declared default. Doing the same here fixes every child type of this shape,
        // rather than asking each one to declare a second, empty constructor.
        var withOptionalArguments = childType
            .GetConstructors(System.Reflection.BindingFlags.Public
                | System.Reflection.BindingFlags.NonPublic
                | System.Reflection.BindingFlags.Instance)
            .FirstOrDefault(c => c.GetParameters().Length > 0
                && c.GetParameters().All(p => p.IsOptional));

        if (withOptionalArguments is not null)
        {
            var arguments = new object?[withOptionalArguments.GetParameters().Length];
            for (int i = 0; i < arguments.Length; i++) arguments[i] = Type.Missing;

            if (withOptionalArguments.Invoke(
                    System.Reflection.BindingFlags.OptionalParamBinding,
                    binder: null,
                    arguments,
                    culture: null) is TChild built)
            {
                return built;
            }
        }

        // A serialized VectorModel has one required construction argument: its coefficient vector.
        // The payload, rather than this seed, is authoritative, so an empty vector is sufficient to
        // create the object before Deserialize restores the exact fitted width and values. Restrict
        // this convention to the VectorModel family and exactly one required Vector<T> plus optional
        // arguments; applying it to an arbitrary vector-accepting type would guess that its vector is
        // fitted state rather than architecture and could create a structurally different child.
        Type vectorType = typeof(AiDotNet.Tensors.LinearAlgebra.Vector<T>);
        var withRequiredVector = typeof(VectorModel<T>).IsAssignableFrom(childType)
            ? childType
                .GetConstructors(System.Reflection.BindingFlags.Public
                    | System.Reflection.BindingFlags.NonPublic
                    | System.Reflection.BindingFlags.Instance)
                .FirstOrDefault(c =>
                {
                    var parameters = c.GetParameters();
                    return parameters.Count(p => !p.IsOptional) == 1
                        && parameters.All(p => p.IsOptional || p.ParameterType == vectorType);
                })
            : null;

        if (withRequiredVector is not null)
        {
            var parameters = withRequiredVector.GetParameters();
            var arguments = new object?[parameters.Length];
            for (int i = 0; i < arguments.Length; i++)
            {
                arguments[i] = parameters[i].IsOptional
                    ? Type.Missing
                    : AiDotNet.Tensors.LinearAlgebra.Vector<T>.Empty();
            }

            if (withRequiredVector.Invoke(
                    System.Reflection.BindingFlags.OptionalParamBinding,
                    binder: null,
                    arguments,
                    culture: null) is TChild built)
            {
                return built;
            }
        }

        throw new InvalidOperationException(
            $"State '{name}' carries a {typeof(TChild).Name} child that is absent from the model being "
            + "restored. Restoring cannot create it because "
            + $"{childType.Name} has no safe persistence constructor (parameterless, all optional, "
            + "or the fitted-state VectorModel coefficient form). Either give it one, "
            + "or have the model build the child before Deserialize runs.");
    }

    /// <summary>Declares a decision tree, carried whole.</summary>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="get">Reads the root.</param>
    /// <param name="set">Installs a restored root.</param>
    /// <remarks>
    /// Every decision-tree model kept its structure in a <c>Root</c> field no overload could carry, so
    /// each walked the tree by hand -- and a by-hand walk carries what its author remembered. The
    /// shared one wrote FeatureIndex, SplitValue, Prediction and IsLeaf, and dropped <c>Threshold</c>
    /// and <c>LinearModel</c>. M5ModelTree fits a LINEAR MODEL at every leaf, so its restored tree had
    /// the right shape, the right splits and constant leaves: it predicted 3 where the original said 2.
    /// A leaf model travels as its concrete type name plus its own payload, because the field is
    /// declared as a base type and the restore has to rebuild whatever was actually fitted.
    /// </remarks>
    public void DeclareTree(
        string name,
        Func<DecisionTreeNode<T>?> get,
        Action<DecisionTreeNode<T>?> set)
        => Add(name,
            w => { w.Write(TreeWithMissingRoute); WriteTree(w, get()); },
            r => Assign(set, ReadTree(r, name)));

    // A parent before its children, left before right, and one byte for a side without a node. The stack is the walk's own:
    // a tree without a depth limit can be deeper than the thread's stack.
    private static void WriteTree(BinaryWriter w, DecisionTreeNode<T>? root)
    {
        var pending = new Stack<DecisionTreeNode<T>?>();
        pending.Push(root);
        while (pending.Count > 0)
        {
            var node = pending.Pop();
            WriteNode(w, node);
            if (node is null) continue;
            pending.Push(node.Right);
            pending.Push(node.Left);
        }
    }

    private static void WriteNode(BinaryWriter w, DecisionTreeNode<T>? node)
    {
        if (!DeepRecursion.HasRoom())
        {
            DeepRecursion.OnNewStack(() => WriteNode(w, node));
            return;
        }

        if (node is null) { w.Write(false); return; }
        w.Write(true);

        w.Write(node.FeatureIndex);
        w.Write(Ops.ToDouble(node.SplitValue));
        w.Write(Ops.ToDouble(node.Threshold));
        w.Write(Ops.ToDouble(node.Prediction));
        w.Write(node.IsLeaf);
        w.Write(node.MissingGoesLeft);

        if (node.LinearModel is null)
        {
            w.Write(false);
        }
        else
        {
            w.Write(true);
            var concrete = node.LinearModel.GetType();
            w.Write(concrete.AssemblyQualifiedName is { } qualifiedName ? qualifiedName : concrete.FullName is { } fullName ? fullName : concrete.Name);
            var payload = node.LinearModel.Serialize();
            w.Write(payload.Length);
            w.Write(payload);
        }
    }

    // An older tree starts directly with the root's presence flag (0 or 1). Its nodes hold no side for missing values,
    // which always went right.
    private const byte TreeWithMissingRoute = 2;

    private static DecisionTreeNode<T>? ReadTree(BinaryReader r, string name)
    {
        byte first = r.ReadByte();
        if (first == TreeWithMissingRoute) return r.ReadBoolean() ? ReadNodes(r, name, hasMissingRoute: true) : null;
        if (first > 1)
        {
            throw new InvalidDataException(
                $"State '{name}' holds a tree in an unknown format ({first}). Load it with the AiDotNet version that saved it.");
        }

        return first == 0 ? null : ReadNodes(r, name, hasMissingRoute: false);
    }

    // The root whose presence flag was just read, and every node below it, in the order WriteTree wrote them.
    private static DecisionTreeNode<T> ReadNodes(BinaryReader r, string name, bool hasMissingRoute)
    {
        var root = ReadNodeBody(r, name, hasMissingRoute);
        var pending = new Stack<(DecisionTreeNode<T> Parent, bool Left)>();
        pending.Push((root, false));
        pending.Push((root, true));
        while (pending.Count > 0)
        {
            var (parent, left) = pending.Pop();
            if (!r.ReadBoolean()) continue;
            var child = ReadNodeBody(r, name, hasMissingRoute);
            if (left) parent.Left = child;
            else parent.Right = child;
            pending.Push((child, false));
            pending.Push((child, true));
        }

        return root;
    }

    private static DecisionTreeNode<T> ReadNodeBody(BinaryReader r, string name, bool hasMissingRoute)
    {
        if (!DeepRecursion.HasRoom()) return DeepRecursion.OnNewStack(() => ReadNodeBody(r, name, hasMissingRoute));

        var node = new DecisionTreeNode<T>
        {
            FeatureIndex = r.ReadInt32(),
            SplitValue = Ops.FromDouble(r.ReadDouble()),
            Threshold = Ops.FromDouble(r.ReadDouble()),
            Prediction = Ops.FromDouble(r.ReadDouble()),
            IsLeaf = r.ReadBoolean(),
            MissingGoesLeft = hasMissingRoute && r.ReadBoolean(),
        };

        if (r.ReadBoolean())
        {
            string typeName = r.ReadString();
            int length = r.ReadInt32();
            var payload = r.ReadBytes(length);

            var concrete = Type.GetType(typeName, throwOnError: false);
            if (concrete is null)
            {
                throw new InvalidOperationException(
                    $"State '{name}' holds a leaf model of type '{typeName}', which this runtime cannot "
                    + "load, so the tree cannot be restored as it was fitted.");
            }

            var leaf = CreateSerializable(concrete, name);
            leaf.Deserialize(payload);
            node.LinearModel = leaf as RegressionBase<T>;
        }

        return node;
    }

    /// <summary>Builds an empty instance of a type named in a payload.</summary>
    /// <param name="type">The concrete type to build.</param>
    /// <param name="name">The state name, for the error message.</param>
    /// <returns>The new instance.</returns>
    /// <remarks>
    /// Accepts an all-optional constructor for the same reason <see cref="CreateChild{TChild}"/> does:
    /// reflection's parameterless lookup cannot see one, and most models declare exactly that shape.
    /// </remarks>
    private static IModelSerializer CreateSerializable(Type type, string name)
    {
        try
        {
            if (Activator.CreateInstance(type, nonPublic: true) is IModelSerializer built) return built;
        }
        catch (MissingMethodException)
        {
        }

        var withOptionalArguments = type
            .GetConstructors(System.Reflection.BindingFlags.Public
                | System.Reflection.BindingFlags.NonPublic
                | System.Reflection.BindingFlags.Instance)
            .FirstOrDefault(c => c.GetParameters().Length > 0
                && c.GetParameters().All(p => p.IsOptional));

        if (withOptionalArguments is not null)
        {
            var arguments = new object?[withOptionalArguments.GetParameters().Length];
            for (int i = 0; i < arguments.Length; i++) arguments[i] = Type.Missing;

            if (withOptionalArguments.Invoke(
                    System.Reflection.BindingFlags.OptionalParamBinding,
                    binder: null,
                    arguments,
                    culture: null) is IModelSerializer built)
            {
                return built;
            }
        }

        throw new InvalidOperationException(
            $"State '{name}' holds a leaf model of type '{type.Name}', which has no constructor callable "
            + "without arguments, so restoring cannot build one to read it back into.");
    }

    /// <summary>Declares the options object a model predicts with.</summary>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="get">Reads the options instance.</param>
    /// <remarks>
    /// <para>
    /// Restored IN PLACE, like a child model, so a readonly <c>_options</c> field works: what travels
    /// is the settings, not the identity of the object holding them.
    /// </para>
    /// <para>
    /// Needed because configuration is not merely descriptive -- it decides what the model predicts.
    /// KNearestNeighborsRegression answers with <c>_options.K</c> neighbours, so a payload that
    /// carried its training data but not its K restored a model that ran, and answered differently.
    /// Cloning already carries configuration through the clone plan; this is the serialize half of
    /// the same contract.
    /// </para>
    /// <para>
    /// SCALARS AND ARRAYS OF SCALARS ONLY, DELIBERATELY. Arrays of numbers, switches, enums and strings travel, with null
    /// kept apart from empty. A setting marked <see cref="NotSavedWithModelAttribute"/> and an array of another element type
    /// stay out; the file then carries the name, and loading reports it. Settings that are objects -- a regularization strategy, a kernel,
    /// a delegate -- are reproduced by the constructor that built them, and writing them here would
    /// mean a second, weaker copy of what the clone plan already does properly. Restricting the scope
    /// is not the same as dropping state silently: the boundary is a property's type, it is the same
    /// on both sides of the round-trip, and it is stated here rather than discovered from a wrong
    /// prediction.
    /// The integer arrays marked with <see cref="SavedIntArrayAttribute"/> are written as text, so an older release can skip them.
    /// </para>
    /// </remarks>
    public void DeclareOptions<TOptions>(string name, Func<TOptions?> get)
        where TOptions : class
        => Add(name,
            w =>
            {
                var options = get();
                if (options is null) { w.Write(-1); return; }

                var properties = SavedOptionProperties(options.GetType());
                string? marker = (options as IPendingOptionsMigration)?.PendingMigrationKey;
                w.Write(NamedOptionsFormat);
                w.Write(properties.Count + (marker is null ? 0 : 1));
                foreach (var property in properties)
                {
                    w.Write(property.Name);
                    if (!MaySave(property)) w.Write(OptionLeftOut);
                    else if (property.IsDefined(typeof(SavedIntArrayAttribute), inherit: true) && property.GetValue(options) is int[] list)
                        WriteOption(w, string.Join(",", list.Select(v => v.ToString(System.Globalization.CultureInfo.InvariantCulture))));
                    else WriteOption(w, property.PropertyType, property.GetValue(options));
                }
                if (marker is not null)
                {
                    w.Write(marker);
                    WriteOption(w, true);
                }
                WriteNestedOptions(w, options, 0);
            },
            r =>
            {
                int marker = r.ReadInt32();
                if (marker == -1) return NoOp;

                var options = get();
                // The reader must consume its bytes whether or not there is anywhere to put them,
                // or every later declaration reads from the wrong offset.
                var properties = options is null
                    ? new List<System.Reflection.PropertyInfo>()
                    : SavedOptionProperties(options.GetType());
                var assignments = new List<(System.Reflection.PropertyInfo Property, object? Value)>();
                var notRestored = new List<string>();
                var savedNames = new HashSet<string>(StringComparer.Ordinal);

                if (marker == NamedOptionsFormat)
                {
                    int count = r.ReadInt32();
                    var byName = properties.ToDictionary(property => property.Name, StringComparer.Ordinal);
                    for (int i = 0; i < count; i++)
                    {
                        string propertyName = r.ReadString();
                        savedNames.Add(propertyName);
                        byName.TryGetValue(propertyName, out var target);
                        // Earlier files could encode an excluded null as an ordinary null.
                        bool excluded = target is not null && !MaySave(target);
                        var value = ReadOption(r, excluded ? null : target?.PropertyType);
                        if (excluded || ReferenceEquals(value, LeftOut)) notRestored.Add(propertyName);
                        else if (options is not null && target is not null) assignments.Add((target, value));
                    }

                    // Files written before arrays, lists and dictionaries were saved do not name them.
                    notRestored.AddRange(properties.Where(p => !IsCarriedScalar(p.PropertyType) && !savedNames.Contains(p.Name)).Select(p => p.Name));
                }
                else
                {
                    // Legacy payloads wrote scalar values positionally. Keep reading them so existing
                    // checkpoints remain valid; new payloads are name-tagged because a clone can
                    // legitimately reconstruct the same field with a more-derived options runtime type.
                    if (marker < 0)
                    {
                        throw new InvalidOperationException(
                            $"An options payload carries an unknown format marker {marker}.");
                    }

                    var scalars = properties.Where(p => IsCarriedScalar(p.PropertyType)).ToList();
                    for (int i = 0; i < marker; i++)
                    {
                        var target = i < scalars.Count ? scalars[i] : null;
                        bool excluded = target is not null && !MaySave(target);
                        var value = ReadOption(r, excluded ? null : target?.PropertyType);
                        if (target is not null && (excluded || ReferenceEquals(value, LeftOut))) notRestored.Add(target.Name);
                        else if (options is not null && target is not null) assignments.Add((target, value));
                    }

                    notRestored.AddRange(properties.Where(p => !IsCarriedScalar(p.PropertyType)).Select(p => p.Name));
                }

                var nested = ReadNestedOptions(r, options?.GetType(), 0);
                if (options is null) return NoOp;
                var nestedCommit = StageNestedOptions(options, nested);
                if (notRestored.Count > 0)
                {
                    string type = options.GetType().Name, names = string.Join(", ", notRestored);
                    assignments.RemoveAll(assignment => notRestored.Contains(assignment.Property.Name));
                    if (assignments.Count == 0) return () =>
                    {
                        nestedCommit?.Invoke(get() ?? options);
                        ReportNotRestored(type, names);
                    };
                }
                else if (assignments.Count == 0)
                {
                    if (nestedCommit is null) return NoOp;
                    return () => nestedCommit(get() ?? options);
                }

                // Dry-run every setter on a shallow copy, so a setter that validates rejects the checkpoint NOW, while
                // nothing is installed. The commit replays the same values through the same deterministic setters.
                // A shallow copy still shares its referenced objects, so a setter that forwards into one (such as
                // ProgramEvolutionOptions.EvaluatorScript => Script.EvaluatorScript) would write through to the live
                // options. That is detected rather than assumed away: if any carried setting of the live options reads
                // differently after the dry run, it is put back and the commit is marked fallible, so a caller that
                // needs atomicity snapshots and rolls back across it.
                var liveBefore = properties.Select(property => property.GetValue(options)).ToArray();
                var probe = ShallowCopy(options);
                foreach (var (property, value) in assignments) property.SetValue(probe, value);
                Action commit = () =>
                {
                    var live = get() ?? options;   // re-fetched: an earlier entry may have replaced the options object
                    CloneEngine.AssignSettings(live, () =>
                    {
                        foreach (var (property, value) in assignments) property.SetValue(live, value);
                    });
                    nestedCommit?.Invoke(live);
                    if (live is ISavedOptionsUpgrade older) older.UpgradeSaved(savedNames);
                    if (notRestored.Count > 0) ReportNotRestored(live.GetType().Name, string.Join(", ", notRestored));
                };

                bool aliased = false;
                for (int i = 0; i < properties.Count; i++)
                {
                    if (!SameOption(properties[i].GetValue(options), liveBefore[i])) { aliased = true; break; }
                }

                if (!aliased) return commit;
                CloneEngine.AssignSettings(options, () =>
                {
                    for (int i = 0; i < properties.Count; i++) properties[i].SetValue(options, liveBefore[i]);
                });
                return new FallibleCommit(commit).Run;
            }).IsConfiguration = true;

    /// <summary>Captures exactly the option fields that a checkpoint reader may replace, preserving
    /// the identity of the model's options object if a graph replacement subsequently fails.</summary>
    internal static Action CaptureOptionsRollback(object options)
    {
        var entries = SavedOptionProperties(options.GetType()).Select(p => (Property: p, Value: p.GetValue(options))).ToArray();
        return () =>
        {
            foreach (var (property, old) in entries)
                if (!Equals(property.GetValue(options), old)) property.SetValue(options, old);
        };
    }

    // Tags the section that follows the settings of an options payload with the settings of the options objects it holds
    // (OpenVoice's training options, whose step count drives its learning-rate decay and sampling seed). A reader that
    // predates the section stops before it: each state entry is read from its own bounded buffer.
    private const int NestedOptionsSection = 0x4E4F5054;
    private const int NestedOptionsDepth = 4;

    /// <summary>The options objects an options object holds, in stable name order.</summary>
    /// <remarks>
    /// An options object is a class deriving <see cref="ModelOptions"/> or named like one. Other objects a setting may hold
    /// (a kernel, a strategy, a delegate) stay with the constructor that builds them.
    /// </remarks>
    private static List<System.Reflection.PropertyInfo> NestedOptionProperties(Type type)
        => type.GetProperties(System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.Instance)
            .Where(p => p.CanRead && p.GetIndexParameters().Length == 0 && IsNestedOptionsType(p.PropertyType)
                && !Attribute.IsDefined(p, typeof(NotSavedWithModelAttribute)))
            .GroupBy(p => p.Name, StringComparer.Ordinal)
            .Select(same => same.Aggregate((a, b) => a.DeclaringType is { } declaring && b.DeclaringType?.IsAssignableFrom(declaring) == true ? a : b))
            .OrderBy(p => p.Name, StringComparer.Ordinal)
            .ToList();

    private static bool IsNestedOptionsType(Type type)
        => type.IsClass && type != typeof(string) && !type.IsArray && !typeof(Delegate).IsAssignableFrom(type)
            && !typeof(System.Collections.IEnumerable).IsAssignableFrom(type)
            && (typeof(ModelOptions).IsAssignableFrom(type) || type.Name.EndsWith("Options", StringComparison.Ordinal));

    private static void WriteNestedOptions(BinaryWriter w, object options, int depth)
    {
        if (depth >= NestedOptionsDepth) return;
        var held = new List<(string Name, object Value)>();
        foreach (var property in NestedOptionProperties(options.GetType()))
        {
            if (property.GetValue(options) is { } value && !ReferenceEquals(value, options)) held.Add((property.Name, value));
        }

        if (held.Count == 0) return;
        w.Write(NestedOptionsSection);
        w.Write(held.Count);
        foreach (var (name, value) in held)
        {
            using var buffer = new MemoryStream();
            using (var inner = new BinaryWriter(buffer, System.Text.Encoding.UTF8, leaveOpen: true))
            {
                var properties = SavedOptionProperties(value.GetType());
                inner.Write(properties.Count);
                foreach (var property in properties)
                {
                    inner.Write(property.Name);
                    if (!MaySave(property)) inner.Write(OptionLeftOut);
                    else WriteOption(inner, property.PropertyType, property.GetValue(value));
                }

                WriteNestedOptions(inner, value, depth + 1);
            }

            w.Write(name);
            var bytes = buffer.ToArray();
            w.Write(bytes.Length);
            w.Write(bytes);
        }
    }

    /// <summary>A setting of an options object held by the model's options, by the path of properties that reach it.</summary>
    private sealed class NestedOption
    {
        public NestedOption(string[] path, System.Reflection.PropertyInfo property, object? value)
        {
            Path = path;
            Property = property;
            Value = value;
        }

        public string[] Path { get; }

        public System.Reflection.PropertyInfo Property { get; }

        public object? Value { get; }
    }

    /// <summary>Reads the section <see cref="WriteNestedOptions"/> wrote, if the payload has one.</summary>
    private static List<NestedOption> ReadNestedOptions(BinaryReader r, Type? optionsType, int depth)
    {
        var read = new List<NestedOption>();
        var stream = r.BaseStream;
        if (!stream.CanSeek || stream.Length - stream.Position < sizeof(int)) return read;
        long start = stream.Position;
        if (r.ReadInt32() != NestedOptionsSection)
        {
            stream.Position = start;
            return read;
        }

        int count = r.ReadInt32();
        if (count < 0) throw new InvalidDataException($"An options payload declares {count} nested options.");
        var held = optionsType is null ? new List<System.Reflection.PropertyInfo>() : NestedOptionProperties(optionsType);
        for (int i = 0; i < count; i++)
        {
            string name = r.ReadString();
            int length = r.ReadInt32();
            var bytes = r.ReadBytes(length);
            if (length < 0 || bytes.Length != length)
                throw new InvalidDataException($"The nested options '{name}' are truncated.");
            // A setting the model no longer has is passed over.
            var holder = held.FirstOrDefault(property => property.Name == name);
            if (holder is null || depth + 1 > NestedOptionsDepth) continue;

            using var buffer = new MemoryStream(bytes);
            using var inner = new BinaryReader(buffer, System.Text.Encoding.UTF8, leaveOpen: true);
            var byName = SavedOptionProperties(holder.PropertyType).ToDictionary(property => property.Name, StringComparer.Ordinal);
            int settings = inner.ReadInt32();
            for (int j = 0; j < settings; j++)
            {
                string setting = inner.ReadString();
                byName.TryGetValue(setting, out var target);
                bool excluded = target is null || !MaySave(target);
                var value = ReadOption(inner, excluded ? null : target?.PropertyType);
                if (!excluded && target is not null && !ReferenceEquals(value, LeftOut))
                    read.Add(new NestedOption(new[] { name }, target, value));
            }

            foreach (var deeper in ReadNestedOptions(inner, holder.PropertyType, depth + 1))
                read.Add(new NestedOption(new[] { name }.Concat(deeper.Path).ToArray(), deeper.Property, deeper.Value));
        }

        return read;
    }

    /// <summary>
    /// Dry-runs the nested settings on copies of the objects that hold them, so a setter that validates rejects the file
    /// while nothing is installed, and returns what installs them on the options the commit finds; null when none apply.
    /// </summary>
    private static Action<object>? StageNestedOptions(object options, List<NestedOption> nested)
    {
        if (nested.Count == 0) return null;
        var probes = new Dictionary<string, object>(StringComparer.Ordinal);
        foreach (var option in nested)
        {
            string key = string.Join(".", option.Path);
            if (!probes.TryGetValue(key, out var probe))
            {
                if (Resolve(options, option.Path) is not { } holder) continue;
                probes[key] = probe = ShallowCopy(holder);
            }

            if (option.Property.DeclaringType?.IsInstanceOfType(probe) == true) option.Property.SetValue(probe, option.Value);
        }

        return live =>
        {
            foreach (var option in nested)
            {
                if (Resolve(live, option.Path) is { } holder && option.Property.DeclaringType?.IsInstanceOfType(holder) == true)
                    option.Property.SetValue(holder, option.Value);
            }
        };

        static object? Resolve(object root, string[] path)
        {
            object? current = root;
            foreach (var name in path)
            {
                if (current is null) return null;
                var holder = NestedOptionProperties(current.GetType()).FirstOrDefault(property => property.Name == name);
                current = holder?.GetValue(current);
            }

            return current;
        }
    }

    /// <summary>The settings carried by an options payload in stable name order.</summary>
    /// <param name="type">The options type.</param>
    /// <returns>The properties carried by <see cref="DeclareOptions"/>.</returns>
    /// <remarks>
    /// Ordered by name so the reader walks what the writer wrote. Reflection order is not specified
    /// and can differ between runtimes, which would silently pair one setting's bytes with another's.
    /// </remarks>
    private static List<System.Reflection.PropertyInfo> SavedOptionProperties(Type type)
        => type.GetProperties(System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.Instance)
            .Where(p => p.CanRead && p.CanWrite && p.GetIndexParameters().Length == 0)
            .Where(p => IsCarriedScalar(p.PropertyType) || p.PropertyType.IsArray || IsCarriedCollection(p.PropertyType))
            // A property that hides one of another type is listed twice; the most derived one is the setting.
            .GroupBy(p => p.Name, StringComparer.Ordinal)
            .Select(same => same.Aggregate((a, b) => a.DeclaringType is { } declaring && b.DeclaringType?.IsAssignableFrom(declaring) == true ? a : b))
            .OrderBy(p => p.Name, StringComparer.Ordinal)
            .ToList();

    private static bool IsCarriedScalar(Type type)
    {
        var bare = Nullable.GetUnderlyingType(type) ?? type;
        return bare.IsEnum
            || bare == typeof(int) || bare == typeof(long) || bare == typeof(double)
            || bare == typeof(float) || bare == typeof(bool) || bare == typeof(string);
    }

    private static bool IsCarriedArray(Type type)
        => type.IsArray && type.GetArrayRank() == 1 && type.GetElementType() is { } element
            && (IsCarriedScalar(element) || IsCarriedArray(element));

    private static bool MaySave(System.Reflection.PropertyInfo property)
        => !Attribute.IsDefined(property, typeof(NotSavedWithModelAttribute))
            && (IsCarriedScalar(property.PropertyType) || IsCarriedArray(property.PropertyType)
                || IsCarriedCollection(property.PropertyType));

    private static bool IsCarriedCollection(Type type) => ListElement(type) is not null || DictionaryEntry(type) is not null;

    // The element type of a list setting the file can hold (hidden layer sizes, for one); null for any other type.
    private static Type? ListElement(Type type)
    {
        if (!type.IsGenericType) return null;
        var definition = type.GetGenericTypeDefinition();
        if (definition != typeof(List<>) && definition != typeof(IList<>) && definition != typeof(IReadOnlyList<>)
            && definition != typeof(ICollection<>) && definition != typeof(IReadOnlyCollection<>)) return null;
        var element = type.GetGenericArguments()[0];
        return IsCarriedScalar(element) || IsCarriedArray(element) ? element : null;
    }

    // The key and value types of a dictionary setting the file can hold (class weights, for one).
    private static (Type Key, Type Value)? DictionaryEntry(Type type)
    {
        if (!type.IsGenericType) return null;
        var definition = type.GetGenericTypeDefinition();
        if (definition != typeof(Dictionary<,>) && definition != typeof(IDictionary<,>)
            && definition != typeof(IReadOnlyDictionary<,>)) return null;
        var arguments = type.GetGenericArguments();
        return IsCarriedScalar(arguments[0]) && (IsCarriedScalar(arguments[1]) || IsCarriedArray(arguments[1]))
            ? (arguments[0], arguments[1]) : null;
    }

    // The keys and values in turn, or null if the dictionary is of a kind the file could not give back as it was.
    private static object?[]? DictionaryItems(object value)
    {
        var type = value.GetType();
        if (!type.IsGenericType || type.GetGenericTypeDefinition() != typeof(Dictionary<,>)) return null;
        object? comparer = type.GetProperty("Comparer")?.GetValue(value);
        object? usual = type.GetProperty("Comparer")?.GetValue(Activator.CreateInstance(type));
        if (!Equals(comparer, usual) && !Equals(comparer, StringComparer.Ordinal)) return null;
        var entries = (System.Collections.IDictionary)value;
        return entries.Keys.Cast<object?>().Zip(entries.Values.Cast<object?>(), (key, item) => new[] { key, item })
            .SelectMany(pair => pair).ToArray();
    }

    private static bool SameOption(object? a, object? b)
        => a is System.Collections.IEnumerable first and not string && b is System.Collections.IEnumerable second and not string
            ? ReferenceEquals(a, b) || SameItems(first.Cast<object?>().ToArray(), second.Cast<object?>().ToArray())
            : Equals(a, b);

    private static bool SameItems(object?[] a, object?[] b)
        => a.Length == b.Length && a.Zip(b, SameOption).All(same => same);

    private static void ReportNotRestored(string type, string names)
        => System.Diagnostics.Trace.TraceWarning(
            $"The file does not contain these settings of {type}: {names}. They keep the values the loading model has; set them "
            + "again if the saved model used others.");

    // Stands for a setting the writer named but did not save.
    private static readonly object LeftOut = new();

    // Each value is TAGGED with its own type. The reader must be able to consume a value it has
    // nowhere to put -- an options object that is null, or a setting that no longer exists -- and
    // without a tag it would have to guess a width and desynchronise every later declaration.
    // Negative so it cannot be confused with the non-negative property count used by legacy
    // positional option payloads. -1 remains the established null-options marker.
    private const int NamedOptionsFormat = -2;

    private const byte OptionNull = 0;
    private const byte OptionBool = 1;
    private const byte OptionInt = 2;
    private const byte OptionLong = 3;
    private const byte OptionDouble = 4;
    private const byte OptionFloat = 5;
    private const byte OptionString = 6;
    private const byte OptionEnum = 7;
    private const byte OptionArray = 8;
    private const byte OptionLeftOut = 9;

    // Lists and dictionaries travel as arrays, which readers that do not know the setting can already pass over.
    private static void WriteOption(BinaryWriter w, Type declared, object? value)
    {
        if (value is not null && ListElement(declared) is not null)
        {
            value = ((System.Collections.IEnumerable)value).Cast<object?>().ToArray();
        }
        else if (value is not null && DictionaryEntry(declared) is not null)
        {
            value = DictionaryItems(value);
            if (value is null) { w.Write(OptionLeftOut); return; }
        }

        WriteOption(w, value);
    }

    private static void WriteOption(BinaryWriter w, object? value)
    {
        switch (value)
        {
            case Array items:
                w.Write(OptionArray);
                w.Write(items.Length);
                foreach (object? item in items) WriteOption(w, item);
                break;
            case null: w.Write(OptionNull); break;
            case bool v: w.Write(OptionBool); w.Write(v); break;
            case int v: w.Write(OptionInt); w.Write(v); break;
            case long v: w.Write(OptionLong); w.Write(v); break;
            case double v: w.Write(OptionDouble); w.Write(v); break;
            case float v: w.Write(OptionFloat); w.Write(v); break;
            case string v: w.Write(OptionString); w.Write(v); break;
            // An enum travels as its underlying integer, so renaming a member does not move values.
            default:
                w.Write(OptionEnum);
                w.Write(Convert.ToInt64(value, System.Globalization.CultureInfo.InvariantCulture));
                break;
        }
    }

    private static object NewCollection(Type type)
        => Activator.CreateInstance(type) ?? throw new InvalidOperationException($"{type} could not be created.");

    private static object ToDictionary(Type key, Type value, List<object?> items)
    {
        if (items.Count % 2 != 0) throw new InvalidDataException("An options payload carries a dictionary key without a value.");
        var entries = (System.Collections.IDictionary)NewCollection(typeof(Dictionary<,>).MakeGenericType(key, value));
        for (int i = 0; i < items.Count; i += 2)
        {
            entries[items[i] ?? throw new InvalidDataException("An options payload carries an empty dictionary key.")] = items[i + 1];
        }

        return entries;
    }

    private static object? ReadOption(BinaryReader r, Type? target)
    {
        byte tag = r.ReadByte();
        if (tag == OptionLeftOut) return LeftOut;
        if (tag == OptionArray)
        {
            int length = r.ReadInt32();
            if (length < 0) throw new InvalidOperationException($"An options payload carries an array of length {length}.");
            var entry = target is null ? null : DictionaryEntry(target);
            var listed = target is null ? null : ListElement(target);
            var element = target is not null && IsCarriedArray(target) ? target.GetElementType() : listed;

            // Grown item by item, so a damaged length runs into the end of the payload instead of a huge allocation.
            var items = new List<object?>();
            for (int i = 0; i < length; i++) items.Add(ReadOption(r, entry is { } types ? (i % 2 == 0 ? types.Key : types.Value) : element));
            if (entry is { } kinds) return ToDictionary(kinds.Key, kinds.Value, items);
            if (element is null) return target is null ? null : LeftOut;
            if (listed is not null)
            {
                var list = (System.Collections.IList)NewCollection(typeof(List<>).MakeGenericType(listed));
                foreach (object? item in items) list.Add(item);
                return list;
            }

            var array = Array.CreateInstance(element, length);
            for (int i = 0; i < length; i++) array.SetValue(items[i], i);
            return array;
        }

        object? value = tag switch
        {
            OptionNull => null,
            OptionBool => r.ReadBoolean(),
            OptionInt => r.ReadInt32(),
            OptionLong => r.ReadInt64(),
            OptionDouble => r.ReadDouble(),
            OptionFloat => r.ReadSingle(),
            OptionString => r.ReadString(),
            OptionEnum => r.ReadInt64(),
            _ => throw new InvalidOperationException(
                $"An options payload carries an unknown value tag {tag}."),
        };

        if (value is null || target is null) return null;
        if (target == typeof(int[]))
        {
            if (value is not string text)
                throw new InvalidDataException("Expected an integer list in the saved options.");
            if (text.Length == 0) return Array.Empty<int>();
            return text.Split(',').Select(item => int.Parse(item, System.Globalization.NumberStyles.Integer,
                System.Globalization.CultureInfo.InvariantCulture)).ToArray();
        }

        var bare = Nullable.GetUnderlyingType(target) ?? target;
        if (bare.IsEnum)
        {
            // Enum.ToObject requires the value to have the enum's actual underlying CLR type on
            // newer runtimes. The payload deliberately normalizes every enum to Int64, so convert
            // it back before constructing the enum (byte-backed options exposed this regression).
            var underlying = Enum.GetUnderlyingType(bare);
            var converted = Convert.ChangeType(
                value, underlying, System.Globalization.CultureInfo.InvariantCulture);
            return Enum.ToObject(bare, converted);
        }

        return Convert.ChangeType(value, bare, System.Globalization.CultureInfo.InvariantCulture);
    }

    /// <summary>Declares an integer vector, such as a set of selected feature indices.</summary>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="get">Reads the current value.</param>
    /// <param name="set">Installs a restored value.</param>
    public void Declare(string name, Func<Vector<int>?> get, Action<Vector<int>?> set)
        => Add(name,
            w =>
            {
                var v = get();
                if (v is null) { w.Write(-1); return; }
                w.Write(v.Length);
                foreach (int value in v.AsSpan()) w.Write(value);
            },
            r =>
            {
                int length = r.ReadInt32();
                if (length < 0) return Assign(set, null);
                var values = new int[length];
                for (int i = 0; i < length; i++) values[i] = r.ReadInt32();
                return Assign(set, new Vector<int>(values));
            });

    /// <summary>Declares a keyed set of vectors, such as per-layer optimiser moments.</summary>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="get">Reads the current value.</param>
    /// <param name="set">Installs a restored value.</param>
    /// <remarks>
    /// Written key-first so the restore rebuilds the same mapping. Dictionary order is not stable,
    /// so the pairs are sorted by key -- otherwise the same model could produce two different
    /// payloads and neither would be wrong.
    /// </remarks>
    /// <summary>Declares a STRING-keyed table of vectors, such as per-edge or per-operation weights.</summary>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="get">Reads the current value.</param>
    /// <param name="set">Installs a restored value.</param>
    /// <remarks>
    /// The int-keyed overload below cannot serve this: a supernet keys its weights by an edge name
    /// like "node2_op3", and mapping those onto ints would need a side table that is itself state.
    /// Keys are written in sorted order for the same reason as the int-keyed one - a Dictionary has
    /// no inherent order, and an unstable order makes two payloads for identical state differ.
    /// </remarks>
    public void Declare(string name, Func<Dictionary<string, Vector<T>>?> get, Action<Dictionary<string, Vector<T>>?> set)
        => Add(name,
            w =>
            {
                var map = get();
                if (map is null) { w.Write(-1); return; }
                w.Write(map.Count);
                foreach (var pair in map.OrderBy(p => p.Key, StringComparer.Ordinal))
                {
                    w.Write(pair.Key);
                    WriteVector(w, pair.Value);
                }
            },
            r =>
            {
                int count = r.ReadInt32();
                if (count < 0) return Assign(set, null);
                var map = new Dictionary<string, Vector<T>>(count, StringComparer.Ordinal);
                for (int i = 0; i < count; i++)
                {
                    string key = r.ReadString();
                    map[key] = ReadVector(r) ?? new Vector<T>(0);
                }
                return Assign(set, map);
            });

    public void Declare(string name, Func<Dictionary<int, Vector<T>>?> get, Action<Dictionary<int, Vector<T>>?> set)
        => Add(name,
            w =>
            {
                var map = get();
                if (map is null) { w.Write(-1); return; }
                w.Write(map.Count);
                foreach (var pair in map.OrderBy(p => p.Key))
                {
                    w.Write(pair.Key);
                    WriteVector(w, pair.Value);
                }
            },
            r =>
            {
                int count = r.ReadInt32();
                if (count < 0) return Assign(set, null);
                var map = new Dictionary<int, Vector<T>>(count);
                for (int i = 0; i < count; i++)
                {
                    int key = r.ReadInt32();
                    map[key] = ReadVector(r) ?? new Vector<T>(0);
                }
                return Assign(set, map);
            });

    /// <summary>Declares an array of vectors, such as per-feature sorted values or per-point distances.</summary>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="get">Reads the current value.</param>
    /// <param name="set">Installs a restored value.</param>
    public void Declare(string name, Func<Vector<T>[]?> get, Action<Vector<T>[]?> set)
        => Add(name,
            w =>
            {
                var a = get();
                if (a is null) { w.Write(-1); return; }
                w.Write(a.Length);
                foreach (var v in a) WriteVector(w, v);
            },
            r =>
            {
                int count = r.ReadInt32();
                if (count < 0) return Assign(set, null);
                var a = new Vector<T>[count];
                for (int i = 0; i < count; i++) a[i] = ReadVector(r) ?? new Vector<T>(0);
                return Assign(set, a);
            });

    /// <summary>Declares an array of matrices, such as one probability table per category.</summary>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="get">Reads the current value.</param>
    /// <param name="set">Installs a restored value.</param>
    public void Declare(string name, Func<Matrix<T>[]?> get, Action<Matrix<T>[]?> set)
        => Add(name,
            w =>
            {
                var a = get();
                if (a is null) { w.Write(-1); return; }
                w.Write(a.Length);
                foreach (var m in a) WriteMatrix(w, m);
            },
            r =>
            {
                int count = r.ReadInt32();
                if (count < 0) return Assign(set, null);
                var a = new Matrix<T>[count];
                for (int i = 0; i < count; i++) a[i] = ReadMatrix(r) ?? new Matrix<T>(0, 0);
                return Assign(set, a);
            });

    /// <summary>Declares a double array.</summary>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="get">Reads the current value.</param>
    /// <param name="set">Installs a restored value.</param>
    public void Declare(string name, Func<double[]?> get, Action<double[]?> set)
        => Add(name,
            w => WriteDoubles(w, get()),
            r => Assign(set, ReadDoubles(r)));

    /// <summary>
    /// Declares a double array that shadows a flat <typeparamref name="T"/> parameter slot.
    /// Its native double payload is restored after the ordinary parameter vector so a float model
    /// does not lose the working storage's extra precision during a checkpoint round trip.
    /// </summary>
    public void DeclareExact(string name, Func<double[]?> get, Action<double[]?> set)
        => Add(name,
            w => WriteDoubles(w, get()),
            r => Assign(set, ReadDoubles(r)),
            restoreAfterParameters: true);

    /// <summary>Declares a readonly double array and restores its contents without replacing it.</summary>
    public void DeclareInPlace(string name, Func<double[]?> get)
        => Add(name,
            w => WriteDoubles(w, get()),
            r => StageDoublesInPlace(name, get, ReadDoubles(r)));

    /// <summary>
    /// Declares a readonly double parameter array whose exact payload wins after vector restore.
    /// </summary>
    public void DeclareExactInPlace(string name, Func<double[]?> get)
        => Add(name,
            w => WriteDoubles(w, get()),
            r => StageDoublesInPlace(name, get, ReadDoubles(r)),
            restoreAfterParameters: true);

    /// <summary>Declares a readonly jagged double array and restores its contents in place.</summary>
    public void DeclareInPlace(string name, Func<double[][]?> get)
        => Add(name,
            w => WriteJaggedDoubles(w, get()),
            r => StageJaggedDoublesInPlace(name, get, ReadJaggedDoubles(r)));

    /// <summary>
    /// Declares a readonly jagged double parameter array whose exact payload wins after vector restore.
    /// </summary>
    public void DeclareExactInPlace(string name, Func<double[][]?> get)
        => Add(name,
            w => WriteJaggedDoubles(w, get()),
            r => StageJaggedDoublesInPlace(name, get, ReadJaggedDoubles(r)),
            restoreAfterParameters: true);

    /// <summary>
    /// Declares a replaceable jagged double parameter array whose exact payload wins after vector restore.
    /// </summary>
    public void DeclareExact(string name, Func<double[][]?> get, Action<double[][]?> set)
        => Add(name,
            w => WriteJaggedDoubles(w, get()),
            r => Assign(set, ReadJaggedDoubles(r)),
            restoreAfterParameters: true);

    // Scalars. A hyperparameter that PREDICTION reads is state, however small: k-nearest-neighbours
    // restored its training set correctly and still predicted differently, because K came back as the
    // constructor default and the model was voting over the wrong number of neighbours. A field does
    // not have to be big to change the answer.

    /// <summary>Declares an integer, such as a neighbour count or a tree depth.</summary>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="get">Reads the current value.</param>
    /// <param name="set">Installs a restored value.</param>
    public void DeclareInt32(string name, Func<int> get, Action<int> set)
        => Add(name, w => w.Write(get()), r => Assign(set, r.ReadInt32()));

    /// <summary>Declares a 64-bit integer, such as an online model's sample count.</summary>
    public void DeclareInt64(string name, Func<long> get, Action<long> set)
        => Add(name, w => w.Write(get()), r => Assign(set, r.ReadInt64()));

    /// <summary>Declares a double, such as a temperature or a learned threshold.</summary>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="get">Reads the current value.</param>
    /// <param name="set">Installs a restored value.</param>
    public void DeclareDouble(string name, Func<double> get, Action<double> set)
        => Add(name, w => w.Write(get()), r => Assign(set, r.ReadDouble()));

    /// <summary>
    /// Declares a double scalar that shadows a flat <typeparamref name="T"/> parameter slot.
    /// </summary>
    public void DeclareExactDouble(string name, Func<double> get, Action<double> set)
        => Add(name, w => w.Write(get()), r => Assign(set, r.ReadDouble()), restoreAfterParameters: true);

    /// <summary>Declares a boolean, such as a fitted flag or a mode switch.</summary>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="get">Reads the current value.</param>
    /// <param name="set">Installs a restored value.</param>
    public void DeclareBoolean(string name, Func<bool> get, Action<bool> set)
        => Add(name, w => w.Write(get()), r => Assign(set, r.ReadBoolean()));

    /// <summary>Declares a numeric value held as the model's own numeric type.</summary>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="get">Reads the current value.</param>
    /// <param name="set">Installs a restored value.</param>
    public void DeclareScalar(string name, Func<T> get, Action<T> set)
        => Add(name,
            w => w.Write(Ops.ToDouble(get())),
            r => Assign(set, Ops.FromDouble(r.ReadDouble())));

    // Keep the original nullable-string wire format. Parse during staging, before any setters run.
    internal void DeclareSeed(string name, Func<int?> get, Action<int?> set)
        => Add(name,
            w =>
            {
                var value = get();
                w.Write(value.HasValue);
                if (value.HasValue) w.Write(value.Value.ToString(System.Globalization.CultureInfo.InvariantCulture));
            },
            r => Assign<int?>(set, r.ReadBoolean()
                ? int.Parse(r.ReadString(), System.Globalization.CultureInfo.InvariantCulture) : null));

    /// <summary>Declares a string, such as a fitted category name or a chosen kernel.</summary>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="get">Reads the current value.</param>
    /// <param name="set">Installs a restored value.</param>
    public void DeclareString(string name, Func<string?> get, Action<string?> set)
        => Add(name,
            w => { var v = get(); w.Write(v is not null); if (v is not null) w.Write(v); },
            r => Assign(set, r.ReadBoolean() ? r.ReadString() : null));

    /// <summary>
    /// Declares a string that is restored after the parameters, once the model's graph is final: a value that belongs to
    /// the layers a load may build again while it reads them. The payload is the one <see cref="DeclareString"/> writes,
    /// so a file saved while the entry restored first reads the same.
    /// </summary>
    internal void DeclareStringAfterParameters(string name, Func<string?> get, Action<string?> set)
        => Add(name,
            w => { var v = get(); w.Write(v is not null); if (v is not null) w.Write(v); },
            r => Assign(set, r.ReadBoolean() ? r.ReadString() : null),
            restoreAfterParameters: true);

    // Validate constructor-owned layout at staging time, before any setters or layer writes.
    internal void DeclareLayoutString(string name, string expected, string mismatch, string missing)
    {
        Add(name, w => w.Write(expected), r =>
        {
            if (!string.Equals(r.ReadString(), expected, StringComparison.Ordinal))
                throw new InvalidDataException(mismatch);
            return static () => { };
        });
        _entries[_entries.Count - 1].AbsentRefusal = missing;
    }

    /// <summary>
    /// Declares a child model whose own state travels with this one -- an ensemble member, a base
    /// learner, a per-output head.
    /// </summary>
    /// <typeparam name="TInput">The child's input type.</typeparam>
    /// <typeparam name="TOutput">The child's output type.</typeparam>
    /// <param name="name">A stable name, unique within the model.</param>
    /// <param name="get">Reads the current children, in a stable order.</param>
    /// <remarks>
    /// The children are NOT reconstructed here. A restore writes each child's saved bytes into the
    /// child the parent already built, so the parent's own construction decides how many children
    /// there are and of what type -- which is configuration, and configuration is replayed by the
    /// recorded constructor rather than carried in a state payload.
    /// </remarks>
    public void DeclareChildren<TChild, TInput, TOutput>(
        string name,
        Func<IList<TChild>?> get)
        where TChild : class, IFullModel<T, TInput, TOutput>
        => Add(name,
            w =>
            {
                var children = get();
                if (children is null) { w.Write(-1); return; }

                w.Write(children.Count);
                foreach (var child in children)
                {
                    // The concrete TYPE travels with the bytes. An ensemble does not build its
                    // members in its constructor -- they are created during training -- so a freshly
                    // constructed clone has an EMPTY list and there is nothing to restore into. The
                    // type is what lets the members be rebuilt rather than silently dropped, which
                    // would leave an ensemble that predicts from no members at all.
                    w.Write(child?.GetType().AssemblyQualifiedName ?? string.Empty);
                    var bytes = child?.Serialize() ?? Array.Empty<byte>();
                    w.Write(bytes.Length);
                    w.Write(bytes);
                }
            },
            Deferred(r =>
            {
                int count = r.ReadInt32();
                if (count < 0) return;

                var children = get();
                if (children is null) return;

                for (int i = 0; i < count; i++)
                {
                    string typeName = r.ReadString();
                    int length = r.ReadInt32();
                    var bytes = r.ReadBytes(length);
                    if (length == 0) continue;

                    if (i < children.Count)
                    {
                        children[i]?.Deserialize(bytes);
                        continue;
                    }

                    if (children.IsReadOnly) continue;

                    if (CreateChild<TInput, TOutput>(typeName) is not TChild child) continue;

                    child.Deserialize(bytes);
                    children.Add(child);
                }
            })).Live = get;

    /// <summary>Rebuilds a child from the type name saved beside its bytes.</summary>
    /// <typeparam name="TInput">The child's input type.</typeparam>
    /// <typeparam name="TOutput">The child's output type.</typeparam>
    /// <param name="typeName">The assembly-qualified name recorded at save time.</param>
    /// <returns>A new child, or <see langword="null"/> when it cannot be constructed.</returns>
    /// <remarks>
    /// Invokes a constructor whose parameters are ALL optional, binding each to its declared default,
    /// which is what most models in this library offer. <c>Activator.CreateInstance(Type)</c> is not
    /// enough on its own: it requires a genuinely parameterless constructor and declines the
    /// all-optional ones that are the common shape here.
    /// </remarks>
    private static IFullModel<T, TInput, TOutput>? CreateChild<TInput, TOutput>(string typeName)
    {
        if (string.IsNullOrEmpty(typeName)) return null;

        var type = Type.GetType(typeName, throwOnError: false);
        if (type is null) return null;

        foreach (var constructor in type.GetConstructors())
        {
            var parameters = constructor.GetParameters();
            if (Array.Exists(parameters, p => !p.IsOptional)) continue;

            var arguments = new object?[parameters.Length];
            for (int i = 0; i < arguments.Length; i++) arguments[i] = Type.Missing;

            return constructor.Invoke(
                System.Reflection.BindingFlags.OptionalParamBinding,
                binder: null,
                arguments,
                culture: null) as IFullModel<T, TInput, TOutput>;
        }

        return null;
    }

    /// <summary>Writes every declared entry, name-tagged and length-prefixed.</summary>
    /// <param name="writer">The writer receiving the state block.</param>
    /// <remarks>
    /// Each entry's payload is length-prefixed so an unknown name can be SKIPPED on the way in.
    /// Without that, a checkpoint containing state this build no longer declares would desynchronise
    /// the stream and corrupt everything after it.
    /// </remarks>
    public void WriteAll(BinaryWriter writer)
    {
        int written = 0;
        foreach (var entry in _entries)
        {
            if (!entry.IsLeftOut) written++;
        }
        writer.Write(written);

        foreach (var entry in _entries)
        {
            if (entry.IsLeftOut) continue;
            writer.Write(entry.Name);

            using var buffer = new MemoryStream();
            using (var inner = new BinaryWriter(buffer, System.Text.Encoding.UTF8, leaveOpen: true))
            {
                entry.Write(inner);
                inner.Flush();
            }

            var bytes = buffer.ToArray();
            writer.Write(bytes.Length);
            writer.Write(bytes);
        }
    }

    /// <summary>Restores every entry the payload and this model have in common.</summary>
    /// <param name="reader">The reader positioned at the state block.</param>
    public void ReadAll(BinaryReader reader) => ReadAll(reader, restoreAfterParameters: null);

    /// <summary>
    /// Restores structural/non-parameter state while leaving exact native-precision parameter
    /// shadows for the post-parameter phase.
    /// </summary>
    public void ReadBeforeParameters(BinaryReader reader)
        => ReadAll(reader, restoreAfterParameters: false);

    /// <summary>
    /// Restores only native-precision parameter shadows. This must run after the flat
    /// <typeparamref name="T"/> vector has been distributed to its parameter sources.
    /// </summary>
    public void ReadAfterParameters(BinaryReader reader)
        => ReadAll(reader, restoreAfterParameters: true);

    private void ReadAll(BinaryReader reader, bool? restoreAfterParameters)
        => StageAll(reader, restoreAfterParameters, out _)();

    internal bool ContainsAnyDeclaredKey(BinaryReader reader)
    {
        if (_entries.Count == 0)
            return false;

        var names = new HashSet<string>(StringComparer.Ordinal);
        foreach (var entry in _entries) names.Add(entry.Name);

        int count = reader.ReadInt32();
        if (count < 0)
            return false;

        for (int i = 0; i < count; i++)
        {
            string name = reader.ReadString();
            int length = reader.ReadInt32();
            if (length < 0 || reader.BaseStream.Position + length > reader.BaseStream.Length)
                return false;
            if (names.Contains(name))
                return true;
            reader.BaseStream.Position += length;
        }

        return false;
    }

    /// <summary>
    /// Reads and validates every declared entry without installing any, and returns the action that installs them.
    /// <paramref name="hasFallibleCommit"/> reports whether that action can still throw, because an entry restores
    /// through another object (a child model, a layer, a random generator) or runs a repair callback.
    /// </summary>
    internal Action StageAll(BinaryReader reader, bool? restoreAfterParameters, out bool hasFallibleCommit)
        => StageAll(reader, restoreAfterParameters, out hasFallibleCommit, out _);

    /// <summary>
    /// The staging above, also reporting in <paramref name="isComplete"/> whether the payload carries every entry
    /// this model writes.
    /// </summary>
    internal Action StageAll(
        BinaryReader reader, bool? restoreAfterParameters, out bool hasFallibleCommit, out bool isComplete)
    {
        int count = reader.ReadInt32();

        var byName = new Dictionary<string, Entry>(StringComparer.Ordinal);
        foreach (var entry in _entries) byName[entry.Name] = entry;

        // Stage every entry first, then commit: nothing is installed until the whole block has been read and
        // validated, so a corrupt or truncated entry leaves the target exactly as it was.
        var commits = new List<Action>(count);
        var present = new HashSet<string>(StringComparer.Ordinal);
        try
        {
            for (int i = 0; i < count; i++)
            {
                string name = reader.ReadString();
                int length = reader.ReadInt32();
                if (length < 0)
                    throw new InvalidDataException($"State '{name}' declares a negative length {length}.");
                var bytes = reader.ReadBytes(length);
                if (bytes.Length != length)
                    throw new InvalidDataException($"State '{name}' is truncated: expected {length} bytes, got {bytes.Length}.");
                present.Add(name);

                if (!byName.TryGetValue(name, out var entry)) continue;
                if (restoreAfterParameters.HasValue && entry.RestoreAfterParameters != restoreAfterParameters.Value)
                {
                    if (restoreAfterParameters.Value == false && entry.ValidateBeforeParameters)
                    {
                        // Validate now, install later: the staged commit is discarded, and the after-parameters
                        // phase stages the same bytes again.
                        using var validationBuffer = new MemoryStream(bytes);
                        using var validationReader = new BinaryReader(validationBuffer, System.Text.Encoding.UTF8, leaveOpen: true);
                        Action validated;
                        try
                        {
                            validated = entry.Stage(validationReader);
                        }
                        catch (EndOfStreamException ex)
                        {
                            throw new InvalidDataException($"State '{name}' is truncated: {length} bytes cannot hold its value.", ex);
                        }

                        (validated.Target as IDisposable)?.Dispose();
                    }

                    continue;
                }

                using var buffer = new MemoryStream(bytes);
                using var inner = new BinaryReader(buffer, System.Text.Encoding.UTF8, leaveOpen: true);
                commits.Add(entry.Stage(inner));
            }

            foreach (var entry in _entries)
            {
                if (!entry.Required || present.Contains(entry.Name)) continue;
                if (restoreAfterParameters.HasValue && entry.RestoreAfterParameters != restoreAfterParameters.Value) continue;
                throw MissingState(entry);
            }

            // A layout older than the oldest readable one is refused in every phase, the before-parameters one included.
            foreach (var entry in _entries)
            {
                if (entry.AbsentRefusal is not null && !present.Contains(entry.Name))
                    throw new InvalidDataException(entry.AbsentRefusal);
            }

            // Entries the payload predates install their absent meaning (a layout-version migration), after every
            // staged entry. Never in the before-parameters phase: the migration may rewrite restored parameters,
            // which exist only after it (a single-phase read restores everything, so it runs there too).
            if (restoreAfterParameters != false)
            {
                foreach (var entry in _entries)
                {
                    if (entry.OnAbsent is null || !entry.RestoreAfterParameters || present.Contains(entry.Name)) continue;
                    commits.Add(entry.OnAbsent);
                }
            }

            // Members the payload does not carry go back to their absent value first, ahead of every commit of the
            // phase, so nothing restored after them (a migration above all) reads the instance's previous value.
            var resets = new List<Action>();
            foreach (var entry in _entries)
            {
                if (entry.StageWhenAbsent is not { } stage || present.Contains(entry.Name) || !InPhase(entry, restoreAfterParameters))
                    continue;
                resets.Add(stage(present));
            }

            commits.InsertRange(0, resets);
        }
        catch
        {
            // Nothing was installed; release what the entries staged so far instead of leaking it.
            foreach (var staged in commits)
                (staged.Target as IDisposable)?.Dispose();
            throw;
        }

        hasFallibleCommit = commits.Exists(commit => commit.Target is FallibleCommit);
        isComplete = _entries.TrueForAll(entry => entry.ReadOnly || entry.Informational || entry.HoldsTrainingRows || present.Contains(entry.Name));
        return () =>
        {
            foreach (var commit in commits) commit();
        };
    }

    /// <summary>Declares matrices keyed by a pair of numbers, such as the joint effect of two features.</summary>
    internal void DeclarePairs(
        string name, Func<Dictionary<(int, int), Matrix<T>>?> get, Action<Dictionary<(int, int), Matrix<T>>?> set)
        => Add(name,
            w =>
            {
                var pairs = get();
                if (pairs is null) { w.Write(-1); return; }
                w.Write(pairs.Count);
                foreach (var pair in pairs)
                {
                    w.Write(pair.Key.Item1);
                    w.Write(pair.Key.Item2);
                    WriteMatrix(w, pair.Value);
                }
            },
            r =>
            {
                int count = r.ReadInt32();
                if (count < 0) return Assign(set, null);
                var pairs = new Dictionary<(int, int), Matrix<T>>();
                for (int i = 0; i < count; i++)
                {
                    var key = (r.ReadInt32(), r.ReadInt32());
                    pairs.Add(key, ReadMatrix(r) ?? throw new InvalidDataException($"State '{name}' has no matrix for pair {key}."));
                }

                return Assign(set, pairs);
            });

    private static readonly INumericOperations<T> Ops = MathHelper.GetNumericOperations<T>();

    /// <summary>The payload format stores every numeric element as a double.</summary>
    private static double[] ToDoubles(T[] values) =>
        new Tensor<T>(values, new[] { values.Length }).Cast<double>().ToArray();

    private static T[] FromDoubles(double[] values) =>
        new Tensor<double>(values, new[] { values.Length }).Cast<T>().ToArray();

    private static void WriteDoubleValues(BinaryWriter w, double[] values)
    {
        foreach (double value in values) w.Write(value);
    }

    private static double[] ReadDoubleValues(BinaryReader r, int length)
    {
        var values = new double[length];
        for (int i = 0; i < length; i++) values[i] = r.ReadDouble();
        return values;
    }

    private static void WriteVector(BinaryWriter w, Vector<T>? v)
    {
        if (v is null) { w.Write(-1); return; }
        w.Write(v.Length);
        WriteNumericValues(w, v.AsSpan());
    }

    private static Vector<T>? ReadVector(BinaryReader r)
    {
        int length = r.ReadInt32();
        if (length < 0) return null;
        return new Vector<T>(FromDoubles(ReadDoubleValues(r, length)));
    }

    private static void WriteMatrix(BinaryWriter w, Matrix<T>? m)
    {
        if (m is null) { w.Write(-1); return; }
        w.Write(m.Rows);
        w.Write(m.Columns);
        WriteDoubleValues(w, ToDoubles(m.AsSpan().ToArray()));
    }

    private static Matrix<T>? ReadMatrix(BinaryReader r)
    {
        int rows = r.ReadInt32();
        if (rows < 0) return null;
        int columns = r.ReadInt32();
        var m = new Matrix<T>(rows, columns);
        FromDoubles(ReadDoubleValues(r, rows * columns)).AsSpan().CopyTo(m.AsWritableSpan());
        return m;
    }

    private static void WriteTensor(BinaryWriter w, Tensor<T>? t)
    {
        if (t is null) { w.Write(-1); return; }
        var shape = t.Shape;
        w.Write(shape.Length);
        for (int i = 0; i < shape.Length; i++) w.Write(shape[i]);
        w.Write(t.Length);
        WriteNumericValues(w, t.Contiguous().AsSpan());
    }

    private static void WriteNumericValues(BinaryWriter writer, ReadOnlySpan<T> values)
    {
        if (values.Length == 0) return;
        const int blockSize = 4096;
        if (typeof(T) == typeof(double))
        {
            ref double src = ref System.Runtime.CompilerServices.Unsafe.As<T, double>(
                ref System.Runtime.InteropServices.MemoryMarshal.GetReference(values));
            var dblBuf = System.Buffers.ArrayPool<double>.Shared.Rent(blockSize);
            var byteBuf = System.Buffers.ArrayPool<byte>.Shared.Rent(blockSize * sizeof(double));
            try
            {
                for (int offset = 0; offset < values.Length; offset += blockSize)
                {
                    int count = Math.Min(blockSize, values.Length - offset);
                    for (int i = 0; i < count; i++)
                        dblBuf[i] = System.Runtime.CompilerServices.Unsafe.Add(ref src, offset + i);
                    if (BitConverter.IsLittleEndian)
                    {
                        int byteCount = count * sizeof(double);
                        Buffer.BlockCopy(dblBuf, 0, byteBuf, 0, byteCount);
                        writer.Write(byteBuf, 0, byteCount);
                    }
                    else
                    {
                        for (int i = 0; i < count; i++) writer.Write(dblBuf[i]);
                    }
                }
                return;
            }
            finally
            {
                System.Buffers.ArrayPool<byte>.Shared.Return(byteBuf);
                System.Buffers.ArrayPool<double>.Shared.Return(dblBuf);
            }
        }
        if (typeof(T) == typeof(float))
        {
            ref float src = ref System.Runtime.CompilerServices.Unsafe.As<T, float>(
                ref System.Runtime.InteropServices.MemoryMarshal.GetReference(values));
            var dblBuf = System.Buffers.ArrayPool<double>.Shared.Rent(blockSize);
            var byteBuf = System.Buffers.ArrayPool<byte>.Shared.Rent(blockSize * sizeof(double));
            try
            {
                for (int offset = 0; offset < values.Length; offset += blockSize)
                {
                    int count = Math.Min(blockSize, values.Length - offset);
                    for (int i = 0; i < count; i++)
                        dblBuf[i] = System.Runtime.CompilerServices.Unsafe.Add(ref src, offset + i);
                    if (BitConverter.IsLittleEndian)
                    {
                        int byteCount = count * sizeof(double);
                        Buffer.BlockCopy(dblBuf, 0, byteBuf, 0, byteCount);
                        writer.Write(byteBuf, 0, byteCount);
                    }
                    else
                    {
                        for (int i = 0; i < count; i++) writer.Write(dblBuf[i]);
                    }
                }
                return;
            }
            finally
            {
                System.Buffers.ArrayPool<byte>.Shared.Return(byteBuf);
                System.Buffers.ArrayPool<double>.Shared.Return(dblBuf);
            }
        }

        using var noGradSource = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        using var noGradDouble = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<double>();
        for (int offset = 0; offset < values.Length; offset += blockSize)
        {
            int count = Math.Min(blockSize, values.Length - offset);
            var converted = Tensor<T>.FromVector(Vector<T>.FromSpan(values.Slice(offset, count)))
                .Cast<double>().ToArray();
            for (int i = 0; i < converted.Length; i++) writer.Write(converted[i]);
        }
    }

    private static Tensor<T>? ReadTensor(BinaryReader r)
    {
        int rank = r.ReadInt32();
        if (rank < 0) return null;
        var shape = new int[rank];
        for (int i = 0; i < rank; i++) shape[i] = r.ReadInt32();
        int length = r.ReadInt32();
        var t = new Tensor<T>(shape);
        try
        {
            if (length != t.Length)
                throw new InvalidDataException("Stored tensor length does not match its declared shape.");
            ReadNumericValuesInto(r, t.AsWritableSpan());
            return t;
        }
        catch
        {
            t.Dispose();
            throw;
        }
    }

    private static void ReadNumericValuesInto(BinaryReader r, Span<T> destination)
    {
        if (destination.Length == 0) return;
        const int blockSize = 4096;
        if (typeof(T) == typeof(double))
        {
            ref double dst = ref System.Runtime.CompilerServices.Unsafe.As<T, double>(
                ref System.Runtime.InteropServices.MemoryMarshal.GetReference(destination));
            if (BitConverter.IsLittleEndian)
            {
                var byteBuf = System.Buffers.ArrayPool<byte>.Shared.Rent(blockSize * sizeof(double));
                var dblBuf = System.Buffers.ArrayPool<double>.Shared.Rent(blockSize);
                try
                {
                    for (int offset = 0; offset < destination.Length; offset += blockSize)
                    {
                        int count = Math.Min(blockSize, destination.Length - offset);
                        int byteCount = count * sizeof(double);
                        ReadExactBytes(r, byteBuf, byteCount);
                        Buffer.BlockCopy(byteBuf, 0, dblBuf, 0, byteCount);
                        for (int i = 0; i < count; i++)
                            System.Runtime.CompilerServices.Unsafe.Add(ref dst, offset + i) = dblBuf[i];
                    }
                    return;
                }
                finally
                {
                    System.Buffers.ArrayPool<double>.Shared.Return(dblBuf);
                    System.Buffers.ArrayPool<byte>.Shared.Return(byteBuf);
                }
            }
            for (int i = 0; i < destination.Length; i++)
                System.Runtime.CompilerServices.Unsafe.Add(ref dst, i) = r.ReadDouble();
            return;
        }
        if (typeof(T) == typeof(float))
        {
            ref float dst = ref System.Runtime.CompilerServices.Unsafe.As<T, float>(
                ref System.Runtime.InteropServices.MemoryMarshal.GetReference(destination));
            if (BitConverter.IsLittleEndian)
            {
                var byteBuf = System.Buffers.ArrayPool<byte>.Shared.Rent(blockSize * sizeof(double));
                var dblBuf = System.Buffers.ArrayPool<double>.Shared.Rent(blockSize);
                try
                {
                    for (int offset = 0; offset < destination.Length; offset += blockSize)
                    {
                        int count = Math.Min(blockSize, destination.Length - offset);
                        int byteCount = count * sizeof(double);
                        ReadExactBytes(r, byteBuf, byteCount);
                        Buffer.BlockCopy(byteBuf, 0, dblBuf, 0, byteCount);
                        for (int i = 0; i < count; i++)
                            System.Runtime.CompilerServices.Unsafe.Add(ref dst, offset + i) = (float)dblBuf[i];
                    }
                    return;
                }
                finally
                {
                    System.Buffers.ArrayPool<double>.Shared.Return(dblBuf);
                    System.Buffers.ArrayPool<byte>.Shared.Return(byteBuf);
                }
            }
            for (int i = 0; i < destination.Length; i++)
                System.Runtime.CompilerServices.Unsafe.Add(ref dst, i) = (float)r.ReadDouble();
            return;
        }

        FromDoubles(ReadDoubleValues(r, destination.Length)).AsSpan().CopyTo(destination);
    }

    private static void ReadExactBytes(BinaryReader r, byte[] buffer, int count)
    {
        int total = 0;
        while (total < count)
        {
            int read = r.Read(buffer, total, count - total);
            if (read == 0)
                throw new EndOfStreamException("Unexpected end of stream while reading serialized numeric state.");
            total += read;
        }
    }

    private static void WriteInts(BinaryWriter w, int[]? a)
    {
        if (a is null) { w.Write(-1); return; }
        w.Write(a.Length);
        foreach (var value in a) w.Write(value);
    }

    private static int[]? ReadInts(BinaryReader r)
    {
        int length = r.ReadInt32();
        if (length < 0) return null;
        var a = new int[length];
        for (int i = 0; i < length; i++) a[i] = r.ReadInt32();
        return a;
    }

    private static void WriteDoubles(BinaryWriter w, double[]? a)
    {
        if (a is null) { w.Write(-1); return; }
        w.Write(a.Length);
        foreach (var value in a) w.Write(value);
    }

    private static double[]? ReadDoubles(BinaryReader r)
    {
        int length = r.ReadInt32();
        if (length < 0) return null;
        var a = new double[length];
        for (int i = 0; i < length; i++) a[i] = r.ReadDouble();
        return a;
    }

    private static void CopyDoublesInPlace(string name, double[]? destination, double[]? source)
    {
        if (source is null)
        {
            if (destination is null) return;
            throw new InvalidDataException(
                $"State '{name}' was null in the checkpoint but is construction-owned in this model.");
        }
        if (destination is null || destination.Length != source.Length)
        {
            throw new InvalidDataException(
                $"State '{name}' requires a {source.Length}-value construction-owned array, but the "
                + $"destination has {destination?.Length.ToString() ?? "no"} values.");
        }
        Array.Copy(source, destination, source.Length);
    }

    private static void WriteJaggedDoubles(BinaryWriter w, double[][]? values)
    {
        if (values is null) { w.Write(-1); return; }
        w.Write(values.Length);
        foreach (var row in values) WriteDoubles(w, row);
    }

    private static double[][]? ReadJaggedDoubles(BinaryReader r)
    {
        int count = r.ReadInt32();
        if (count < 0) return null;
        var values = new double[count][];
        for (int i = 0; i < count; i++) values[i] = ReadDoubles(r) ?? Array.Empty<double>();
        return values;
    }

    private static void CopyJaggedDoublesInPlace(
        string name,
        double[][]? destination,
        double[][]? source)
    {
        if (source is null)
        {
            if (destination is null) return;
            throw new InvalidDataException(
                $"State '{name}' was null in the checkpoint but is construction-owned in this model.");
        }
        if (destination is null || destination.Length != source.Length)
        {
            throw new InvalidDataException(
                $"State '{name}' requires {source.Length} construction-owned rows, but the destination "
                + $"has {destination?.Length.ToString() ?? "no"} rows.");
        }
        for (int i = 0; i < source.Length; i++)
            CopyDoublesInPlace($"{name}[{i}]", destination[i], source[i]);
    }
}

/// <summary>Options that recognise a file saved by an older release and take over the settings that release used but did not
/// store, because it had no option for them.</summary>
internal interface ISavedOptionsUpgrade
{
    /// <summary>Called after the saved settings have been applied.</summary>
    /// <param name="savedNames">The names of every setting in the file, including those that no longer exist.</param>
    void UpgradeSaved(ICollection<string> savedNames);
}

/// <summary>Writes an integer array as text in name-tagged option payloads, so older releases can skip it.</summary>
[AttributeUsage(AttributeTargets.Property)]
internal sealed class SavedIntArrayAttribute : Attribute
{
}

/// <summary>
/// Json for state that nests as deep as a tree has levels.
/// </summary>
/// <remarks>
/// Json.NET reads 64 levels by default but writes any number, so a deeper tree was saved and could not be loaded. Both
/// directions now take <see cref="MaxDepth"/> levels. Json.NET calls itself once per level: state deeper than its default
/// gets a stack of its own, and deeper state than the limit is refused, so that no file can end the process.
/// </remarks>
internal static class DeepJson
{
    /// <summary>The number of nested levels that can be saved and loaded.</summary>
    internal const int MaxDepth = 3_000;

    // Json.NET's default for reading.
    private const int UsualDepth = 64;

    /// <summary>Writes the same text as <see cref="JsonConvert.SerializeObject(object, JsonSerializerSettings)"/>.</summary>
    /// <exception cref="InvalidOperationException">The value has more than <see cref="MaxDepth"/> levels.</exception>
    internal static string Write(object value, JsonSerializerSettings settings)
    {
        try
        {
            return Write(value, settings, UsualDepth);
        }
        catch (TooDeepException)
        {
            // Written again below, on a stack with room for all levels.
        }

        try
        {
            return DeepRecursion.OnNewStack(() => Write(value, settings, MaxDepth));
        }
        catch (TooDeepException exception)
        {
            throw new InvalidOperationException(
                $"The model has a tree of more than about {MaxDepth} levels, which cannot be saved. Limit the depth of its trees.",
                exception);
        }
    }

    /// <summary>Reads what <see cref="Write(object, JsonSerializerSettings)"/> wrote.</summary>
    /// <exception cref="JsonException">The text is damaged or has more than <see cref="MaxDepth"/> levels.</exception>
    internal static object? Read(string json, Type type, JsonSerializerSettings settings)
    {
        int depth = DepthOf(json);
        if (depth <= UsualDepth) return JsonConvert.DeserializeObject(json, type, settings);
        if (depth > MaxDepth)
            throw new JsonSerializationException($"The saved state has {depth} nested levels; at most {MaxDepth} can be read.");

        return DeepRecursion.OnNewStack(() =>
        {
            var serializer = JsonSerializer.CreateDefault(settings);
            serializer.MaxDepth = MaxDepth;
            using var reader = new JsonTextReader(new StringReader(json));
            return serializer.Deserialize(reader, type);
        });
    }

    private static string Write(object value, JsonSerializerSettings settings, int maxDepth)
    {
        var serializer = JsonSerializer.CreateDefault(settings);
        var text = new StringWriter(System.Globalization.CultureInfo.InvariantCulture);
        using (var writer = new DepthLimitedWriter(text, maxDepth) { Formatting = serializer.Formatting, AutoCompleteOnClose = false })
        {
            serializer.Serialize(writer, value, null);
        }

        return text.ToString();
    }

    // Counted before reading, because Json.NET would only notice in the middle of its recursion.
    private static int DepthOf(string json)
    {
        int depth = 0, deepest = 0;
        bool inText = false;
        for (int i = 0; i < json.Length; i++)
        {
            char c = json[i];
            if (inText)
            {
                if (c == '\\') i++;
                else if (c == '"') inText = false;
            }
            else if (c == '"') inText = true;
            else if (c is '{' or '[') deepest = Math.Max(deepest, ++depth);
            else if (c is '}' or ']') depth--;
        }

        return deepest;
    }

    private sealed class DepthLimitedWriter : JsonTextWriter
    {
        private readonly int _maxDepth;
        private int _depth;

        internal DepthLimitedWriter(TextWriter text, int maxDepth) : base(text) => _maxDepth = maxDepth;

        public override void WriteStartObject()
        {
            GoDeeper();
            base.WriteStartObject();
        }

        public override void WriteStartArray()
        {
            GoDeeper();
            base.WriteStartArray();
        }

        protected override void WriteEnd(JsonToken token)
        {
            _depth--;
            base.WriteEnd(token);
        }

        private void GoDeeper()
        {
            if (++_depth > _maxDepth) throw new TooDeepException();
        }
    }

    private sealed class TooDeepException : JsonException
    {
    }
}
