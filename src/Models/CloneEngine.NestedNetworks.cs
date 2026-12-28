using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.CompilerServices;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;

namespace AiDotNet.Models;

/// <summary>
/// The networks a network was given: a text encoder, a codec, a frozen teacher. Their construction alone would rebuild them
/// with new weights, so a file also has their weights, unless the network that holds them saves those itself.
/// </summary>
public static partial class CloneEngine
{
    /// <summary>The record being written: whose it is, and the networks whose weights it has so far.</summary>
    private sealed class RecordScope
    {
        public RecordScope(object owner) => Owner = owner;

        public object Owner { get; }

        public List<object> Written { get; } = new();
    }

    /// <summary>One save to a file. Copies in memory share the networks and so need no weights.</summary>
    private sealed class FileSave : IDisposable
    {
        private readonly FileSave? _outer = t_fileSave;

        /// <summary>What the file has between the model's own payload and its state block: one entry per nested network.</summary>
        public List<Action<Stream>> Segments { get; } = new();

        public void Dispose() => t_fileSave = _outer;
    }

    [ThreadStatic]
    private static FileSave? t_fileSave;

    [ThreadStatic]
    private static RecordScope? t_record;

    // A diffusion model's file has its scheduler and all registered weights outside the construction record.
    [ThreadStatic]
    private static bool t_diffusionFile;

    // The networks with weights read so far from the current record, which a later argument can name again.
    [ThreadStatic]
    private static List<SavedReference>? t_readNetworks;

    // The nested networks of the file being read.
    [ThreadStatic]
    private static NestedNetworkSegments? t_segments;

    // Models built from a file, whose networks have their weights before the model's own state is read.
    private static readonly ConditionalWeakTable<object, object> s_builtWithWeights = new();

    /// <summary>Until disposed, construction records written on this thread include the weights of nested networks.</summary>
    internal static IDisposable SavingToFile()
    {
        var save = new FileSave();
        t_fileSave = save;
        return save;
    }

    /// <summary>How many nested networks the current save still has to write.</summary>
    internal static int PendingSegments => t_fileSave?.Segments.Count ?? 0;

    /// <summary>Takes the networks a state block named since <paramref name="first"/>, which the file has in front of that block.</summary>
    internal static IReadOnlyList<Action<Stream>> TakeSegments(int first)
    {
        if (t_fileSave is not { } save || save.Segments.Count <= first) return Array.Empty<Action<Stream>>();
        var segments = save.Segments.GetRange(first, save.Segments.Count - first);
        save.Segments.RemoveRange(first, segments.Count);
        return segments;
    }

    /// <summary>
    /// Writes a network that was given to the model being saved. Returns false when no recorded constructor describes it.
    /// </summary>
    private static bool TryWriteNestedModel(BinaryWriter writer, object model)
    {
        var type = model.GetType();
        var record = t_record;
        // A copy in memory, an owner that saves the weights itself, or a network without any: how it was built is enough.
        if (t_fileSave is not { } save || record?.Owner is not INestedWeightOwner owner || owner.SavesWeightsOf(model) || !HasWeights(model))
        {
            if (NestedConstruction(model) is not { } construction) return false;
            writer.Write((byte)SavedValueKind.Model);
            writer.Write(SavedTypeName(type));
            writer.Write(construction.Length);
            writer.Write(construction);
            return true;
        }

        if (!CanBeBuilt(model)) return false;

        // One CLIP can be both the text and the image encoder.
        int earlier = record.Written.FindIndex(written => ReferenceEquals(written, model));
        if (earlier >= 0)
        {
            writer.Write((byte)SavedValueKind.SameModel);
            writer.Write(earlier);
            return true;
        }

        record.Written.Add(model);
        // The payload of a network says how the network was built, with the weights of the networks inside it.
        byte[] description = model is INestedWeightOwner ? Array.Empty<byte>() : NestedConstruction(model) ?? Array.Empty<byte>();
        writer.Write((byte)SavedValueKind.ModelWithWeights);
        writer.Write(SavedTypeName(type));
        writer.Write(description.Length);
        writer.Write(description);
        writer.Write(save.Segments.Count);
        save.Segments.Add(destination => WriteNested((IModelSerializer)model, destination));
        return true;
    }

    // Without the weights, which are written only once.
    private static bool CanBeBuilt(object model)
    {
        var save = t_fileSave;
        t_fileSave = null;
        try
        {
            return NestedConstruction(model) is not null;
        }
        finally
        {
            t_fileSave = save;
        }
    }

    /// <summary>Whether a file can say how <paramref name="model"/> was built.</summary>
    internal static bool DescribesConstruction(object model)
    {
        try
        {
            return CanBeBuilt(model);
        }
        catch (Exception ex) when (ex is System.Reflection.TargetInvocationException or InvalidOperationException or NotSupportedException)
        {
            System.Diagnostics.Trace.TraceWarning(
                $"A file cannot say how {model.GetType().FullName} was built: {(ex.InnerException ?? ex).GetType().Name}.");
            return false;
        }
    }

    private static void WriteNested(IModelSerializer model, Stream destination)
    {
        if (t_nestedModels >= MaxNestedModels) throw new NotSupportedException($"A {model.GetType().Name} nests more than {MaxNestedModels} networks.");
        t_nestedModels++;
        try
        {
            using var scope = ModelPersistenceGuard.InternalOperation();
            if (model is IStreamingModelSerializer streaming)
            {
                streaming.Serialize(destination);
                return;
            }

            var bytes = model.Serialize();
            destination.Write(bytes, 0, bytes.Length);
        }
        finally
        {
            t_nestedModels--;
        }
    }

    /// <summary>Writes a part with weights that is no model of its own, such as a BERT encoder.</summary>
    private static bool TryWritePart(BinaryWriter writer, ISavedWithOwner part)
    {
        if (t_fileSave is not { } save || t_record is not { } record) return false;
        int earlier = record.Written.FindIndex(written => ReferenceEquals(written, part));
        if (earlier >= 0)
        {
            writer.Write((byte)SavedValueKind.SameModel);
            writer.Write(earlier);
            return true;
        }

        record.Written.Add(part);
        writer.Write((byte)SavedValueKind.PartWithWeights);
        writer.Write(SavedTypeName(part.GetType()));
        writer.Write(save.Segments.Count);
        save.Segments.Add(destination =>
        {
            using var state = new BinaryWriter(destination, System.Text.Encoding.UTF8, leaveOpen: true);
            part.Save(state);
        });
        return true;
    }

    private static SavedReference ReadPartWithWeights(BinaryReader reader)
    {
        var part = new SavedReference(SavedValueKind.PartWithWeights, reader.ReadString());
        part.Segment = ReadSegment(reader);
        (t_readNetworks ??= new()).Add(part);
        return part;
    }

    private static object RestorePart(SavedReference saved, Type target, string path)
    {
        if (saved.Restored is { } restored) return Shared(restored, target, path);
        var type = ResolveSavedType(saved, target, path);
        var constructor = typeof(ISavedWithOwner).IsAssignableFrom(type)
            ? type.GetConstructor(System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic, null, new[] { typeof(BinaryReader) }, null)
            : null;
        if (constructor is null) throw NotHeld(path, type.FullName ?? type.Name);
        using var segment = OpenSegment(saved);
        using var reader = new BinaryReader(segment);
        try
        {
            return saved.Restored = constructor.Invoke(new object[] { reader });
        }
        catch (System.Reflection.TargetInvocationException ex) when (ex.InnerException is { } inner)
        {
            throw new InvalidOperationException($"{path} could not be built again from the file: {inner.Message}", inner);
        }
    }

    // Two arguments that were one network are one network again.
    private static object Shared(object restored, Type target, string path) => target.IsInstanceOfType(restored)
        ? restored
        : throw new InvalidOperationException($"{path} was saved as a {restored.GetType().Name}, which is not a {target.Name}.");

    private static int ReadSegment(BinaryReader reader)
    {
        int index = reader.ReadInt32();
        return index >= 0 ? index : throw new InvalidDataException($"A construction record names nested network {index}.");
    }

    private static Stream OpenSegment(SavedReference saved)
        => t_segments is { } segments && saved.Segment < segments.Count
            ? segments.Open(saved.Segment)
            : throw new InvalidDataException($"The file does not hold nested network {saved.Segment}, a {saved.TypeName.Split(',')[0]}.");

    private static byte[] ReadBlock(BinaryReader reader)
    {
        int length = ReadCount(reader);
        var bytes = reader.ReadBytes(length);
        return bytes.Length == length ? bytes : throw new InvalidDataException("A construction record ends inside a network.");
    }

    /// <summary>Whether a model has weights that its construction does not give back.</summary>
    private static bool HasWeights(object model) => model is INestedWeightOwner owner
        ? owner.HasWeights
        : model.GetType().GetProperty("ParameterCount") is not { CanRead: true } count
            || Convert.ToInt64(count.GetValue(model), System.Globalization.CultureInfo.InvariantCulture) > 0;

    private static SavedReference ReadModelWithWeights(BinaryReader reader)
    {
        var model = new SavedReference(SavedValueKind.ModelWithWeights, reader.ReadString());
        model.Descriptor = ReadBlock(reader);
        model.Segment = ReadSegment(reader);
        (t_readNetworks ??= new()).Add(model);
        return model;
    }

    private static SavedReference ReadSameModel(BinaryReader reader)
    {
        int index = reader.ReadInt32();
        return t_readNetworks is { } read && index >= 0 && index < read.Count
            ? read[index]
            : throw new InvalidDataException($"A construction record names network {index}, which it does not hold.");
    }

    private static object RestoreModelWithWeights(SavedReference saved, Type target, string path)
    {
        if (saved.Restored is { } restored) return Shared(restored, target, path);

        var type = ResolveSavedType(saved, target, path);
        if (t_restoredModels >= MaxNestedModels) throw new InvalidDataException($"{path} nests more than {MaxNestedModels} networks.");
        t_restoredModels++;
        object? model = null;
        try
        {
            using var segment = OpenSegment(saved);
            var record = saved.Descriptor.Length > 0
                ? saved.Descriptor
                : ModelStateEnvelope.FindEntry(segment, ModelStateEnvelope.ConstructionEntry)
                    ?? throw new InvalidDataException($"The saved {path} does not say how it was built.");
            model = BuildFromFile(record, type, segment) ?? throw NotHeld(path, type.FullName ?? type.Name);
            using var adoption = SerializedArchitectureAdoption.Begin();
            LoadNested(model, segment);
        }
        catch
        {
            (model as IDisposable)?.Dispose();
            throw;
        }
        finally
        {
            t_restoredModels--;
        }

        saved.Restored = model;
        return model;
    }

    private static InvalidOperationException WeightsNotHeld(string path, string typeName) => new(
        $"{path} was a {typeName}, and this file does not have its weights, so the loaded network would answer differently. " +
        "Build the network in code with the encoder or other network it was trained with, and pass that network to " +
        "AiModelBuilder.ConfigureModel before LoadModel, or return it from the factory given to AiModelResult.LoadModel.");

    /// <summary>
    /// Builds a <paramref name="type"/> from its construction record, or returns null when the record names no constructor.
    /// </summary>
    /// <exception cref="InvalidOperationException">
    /// The network was built with something the file does not hold, such as a network whose weights it lacks.
    /// </exception>
    /// <param name="record">The construction record.</param>
    /// <param name="type">The type to build.</param>
    /// <param name="payload">The payload the record is from, which has the weights of the networks it names.</param>
    internal static object? BuildFromFile(byte[] record, Type type, Stream payload)
    {
        object? built;
        bool outer = t_diffusionFile;
        var outerSegments = t_segments;
        try
        {
            t_diffusionFile = Implements(type, typeof(IDiffusionModel<>));
            t_segments = NestedNetworkSegments.Of(payload);
            using var buffer = new MemoryStream(record, writable: false);
            using var reader = new BinaryReader(buffer);
            built = ReadConstruction(reader, type);
        }
        finally
        {
            t_diffusionFile = outer;
            t_segments = outerSegments;
        }

        if (built is null) return null;
        try
        {
            RequireWeights(record, built);
        }
        catch
        {
            (built as IDisposable)?.Dispose();
            throw;
        }

        MarkBuiltWithWeights(built);
        return built;
    }

    private static bool Implements(Type type, Type openInterface)
        => (type.IsGenericType && type.GetGenericTypeDefinition() == openInterface)
            || type.GetInterfaces().Any(face => face.IsGenericType && face.GetGenericTypeDefinition() == openInterface);

    private static bool IsWeightSource(Type type) => Implements(type, typeof(IParameterSource<>));

    /// <summary>
    /// Restores a part its owner did not build itself. False leaves the owner's default: a diffusion model reads its scheduler
    /// from the rest of the file, and a loss or an optimizer a file cannot hold changes training only, not what it generates.
    /// </summary>
    private static bool TryRestorePart(SavedReference part, Type target, string path, out object? value)
    {
        value = Type.Missing;
        if (t_diffusionFile && Implements(target, typeof(INoiseScheduler<>))) return false;
        try
        {
            value = Restore(part, target, path);
            return true;
        }
        catch (InvalidOperationException ex) when (t_diffusionFile && (Implements(target, typeof(ILossFunction<>)) || IsOptimizer(target)))
        {
            System.Diagnostics.Trace.TraceWarning($"{path} could not be restored from the file ({ex.GetType().Name}); the default is used.");
            return false;
        }
    }

    private static void MarkBuiltWithWeights(object model)
    {
        s_builtWithWeights.Remove(model);
        s_builtWithWeights.Add(model, model);
    }

    // A file written before weights were added has only the construction of a network its owner does not save.
    private static void RequireWeights(byte[] record, object built)
    {
        if (built is not INestedWeightOwner owner) return;
        foreach (var (saved, live, path) in NestedNetworks(record, built))
        {
            if (saved.Kind != SavedValueKind.Model || live is null) continue;
            if (!owner.SavesWeightsOf(live) && HasWeights(live)) throw WeightsNotHeld(path, saved.TypeName.Split(',')[0]);
            RequireWeights(saved.Descriptor, live);
        }
    }

    /// <summary>
    /// Loads the weights of the networks <paramref name="model"/> was given from the file it is being loaded from. A model the
    /// file itself built has them already. A network of another type than the saved one was supplied on purpose and stays.
    /// </summary>
    /// <param name="model">The model being loaded.</param>
    /// <param name="source">The payload of the model.</param>
    /// <param name="onUndo">Takes the action that puts a network's earlier weights back.</param>
    /// <returns>Whether the weights of a network changed, so that values computed with it are stale.</returns>
    internal static bool LoadNestedWeights(object model, Stream source, Action<Action> onUndo)
    {
        if (s_builtWithWeights.Remove(model)) return false;
        if (ModelStateEnvelope.FindEntry(source, ModelStateEnvelope.ConstructionEntry) is not { } record) return false;

        var loaded = new List<(object Live, SavedReference Saved)>();
        var outer = t_segments;
        t_segments = NestedNetworkSegments.Of(source);
        try
        {
            LoadNestedWeights(record, model, onUndo, loaded);
        }
        finally
        {
            t_segments = outer;
        }

        return loaded.Count > 0;
    }

    private static void LoadNestedWeights(byte[] record, object model, Action<Action> onUndo,
        List<(object Live, SavedReference Saved)> loaded)
    {
        foreach (var (saved, live, path) in NestedNetworks(record, model))
        {
            // A conditioner made of several encoders has no weights of its own.
            if (saved.Kind == SavedValueKind.Model && live is INestedWeightOwner { HasWeights: false }
                && string.Equals(SavedTypeName(live.GetType()), saved.TypeName, StringComparison.Ordinal))
            {
                LoadNestedWeights(saved.Descriptor, live, onUndo, loaded);
                continue;
            }

            if (saved.Segment < 0 || live is null
                || !string.Equals(SavedTypeName(live.GetType()), saved.TypeName, StringComparison.Ordinal)) continue;
            int known = loaded.FindIndex(earlier => ReferenceEquals(earlier.Live, live));
            if (known >= 0)
            {
                if (HoldsBoth(live, loaded[known].Saved, saved)) continue;
                string kind = live.GetType().Name.Split('`')[0];
                throw new InvalidOperationException(
                    $"The file holds two different {kind} networks, and the model being loaded uses one {kind} for both; {path} is the second. "
                    + $"Build the model with two separate {kind} networks, one for each place, and load the file into that model.");
            }

            var before = SaveNested(live);
            onUndo(() => LoadNested(live, before));
            using (var segment = OpenSegment(saved)) LoadNested(live, segment);
            loaded.Add((live, saved));
        }
    }

    /// <summary>
    /// Whether the second saved network is the one <paramref name="live"/> was just loaded from. It is loaded to find out: the
    /// files of two equal networks differ in the seeds each one drew.
    /// </summary>
    private static bool HoldsBoth(object live, SavedReference first, SavedReference second)
    {
        if (first.Segment == second.Segment) return true;
        using var left = OpenSegment(first);
        using var right = OpenSegment(second);
        var network = live.GetType();
        while (network is not null && !(network.IsGenericType && network.GetGenericTypeDefinition() == typeof(NeuralNetworkBase<>)))
            network = network.BaseType;
        // Networks inside this one have weights that are not among its own.
        if (network is null || NestedNetworkSegments.Of(left) is not null || NestedNetworkSegments.Of(right) is not null)
            return SameBytes(left, right);
        if (!(ModelStateEnvelope.FindEntry(left, ModelStateEnvelope.ConstructionEntry) ?? Array.Empty<byte>())
            .SequenceEqual(ModelStateEnvelope.FindEntry(right, ModelStateEnvelope.ConstructionEntry) ?? Array.Empty<byte>())) return false;

        var compare = (Func<object, Stream, Stream, bool>)Delegate.CreateDelegate(typeof(Func<object, Stream, Stream, bool>), typeof(CloneEngine)
            .GetMethod(nameof(SameValuesAfter), System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic)!
            .MakeGenericMethod(network.GetGenericArguments()));
        return compare(live, left, right);
    }

    private static bool SameValuesAfter<T>(object live, Stream first, Stream second)
    {
        var network = (NeuralNetworkBase<T>)live;
        // Compare saved learned state before loading the second child into the shared instance.
        if (!network.HasSameNestedState(first, second)) return false;
        var before = Values(network);
        LoadNested(live, second);
        var after = Values(network);
        return before.Count == after.Count && before.Zip(after, (left, right) => left.SequenceEqual(right)).All(same => same);

        static List<T[]> Values(NeuralNetworkBase<T> network)
        {
            var values = new List<T[]> { network.GetParameters().ToArray() };
            values.AddRange(network.CollectRegisteredBuffers().Select(buffer => buffer.ToArray()));
            return values;
        }
    }

    private static bool SameBytes(Stream first, Stream second)
    {
        if (first.Length != second.Length) return false;
        first.Position = second.Position = 0;
        using var left = new BufferedStream(first, 1 << 16);
        using var right = new BufferedStream(second, 1 << 16);
        int value;
        while ((value = left.ReadByte()) >= 0)
            if (value != right.ReadByte()) return false;
        return true;
    }

    private static Stream SaveNested(object nested)
    {
        using var scope = ModelPersistenceGuard.InternalOperation();
        var buffer = new ChunkedMemoryStream();
        if (nested is IModelSerializer network) WriteNested(network, buffer);
        else using (var writer = new BinaryWriter(buffer, System.Text.Encoding.UTF8, leaveOpen: true)) ((ISavedWithOwner)nested).Save(writer);
        return buffer;
    }

    private static void LoadNested(object nested, Stream saved)
    {
        using var scope = ModelPersistenceGuard.InternalOperation();
        saved.Position = 0;
        if (nested is IStreamingModelSerializer streaming)
        {
            streaming.Deserialize(saved);
            return;
        }

        using var reader = new BinaryReader(saved, System.Text.Encoding.UTF8, leaveOpen: true);
        if (nested is IModelSerializer network) network.Deserialize(reader.ReadBytes(checked((int)saved.Length)));
        else ((ISavedWithOwner)nested).Load(reader);
    }

    /// <summary>Every network a construction record holds, with the one in its place in <paramref name="model"/>.</summary>
    private static List<(SavedReference Saved, object? Live, string Path)> NestedNetworks(byte[] record, object model)
    {
        var found = new List<(SavedReference, object?, string)>();
        using var buffer = new MemoryStream(record, writable: false);
        using var reader = new BinaryReader(buffer);
        var type = model.GetType();
        if (ReadArguments(reader, type) is not var (names, members, saved)) return found;
        for (int i = 0; i < saved.Length; i++)
        {
            TryReadMember(type, members[i], model, out object? live);
            Collect(saved[i], live, $"{type.Name.Split('`')[0]}'s {names[i]}");
        }

        return found;

        void Collect(object? value, object? live, string path)
        {
            switch (value)
            {
                case SavedReference { Kind: SavedValueKind.Model or SavedValueKind.ModelWithWeights or SavedValueKind.PartWithWeights } network:
                    found.Add((network, live, path));
                    break;
                case SavedReference { Kind: SavedValueKind.Options } options when live is not null:
                    foreach (var property in options.Properties)
                    {
                        if (property.Value is not (SavedReference or List<object?>)) continue;
                        if (live.GetType().GetProperty(property.Key) is { CanRead: true } own && own.GetIndexParameters().Length == 0)
                            Collect(property.Value, own.GetValue(live), $"{path}.{property.Key}");
                    }

                    break;
                case List<object?> items when live is IList list && list.Count == items.Count:
                    for (int i = 0; i < items.Count; i++) Collect(items[i], list[i], $"{path}[{i}]");
                    break;
            }
        }
    }
}
