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
    // The state block of a file is limited to 2 GB. The rest of it is small next to a network's weights.
    private const long MaxNestedWeightBytes = int.MaxValue - (256L << 20);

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

        public long BytesLeft { get; set; } = MaxNestedWeightBytes;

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

    // Models built from a file, whose networks have their weights before the model's own state is read.
    private static readonly ConditionalWeakTable<object, object> s_builtWithWeights = new();

    /// <summary>Until disposed, construction records written on this thread include the weights of nested networks.</summary>
    internal static IDisposable SavingToFile()
    {
        var save = new FileSave();
        t_fileSave = save;
        return save;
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

        if (NestedPayload((IModelSerializer)model, save.BytesLeft) is not { } payload)
        {
            System.Diagnostics.Trace.TraceWarning(
                $"The saved {record.Owner.GetType().Name} does not have the weights of its {type.Name}, which are too large. " +
                "Loading the file needs a network built with the same one.");
            writer.Write((byte)SavedValueKind.ModelWithoutWeights);
            writer.Write(SavedTypeName(type));
            return true;
        }

        save.BytesLeft -= payload.LongLength;
        record.Written.Add(model);
        // The payload of a network says how the network was built, with the weights of the networks inside it.
        byte[] description = DescribesItself(payload) ? Array.Empty<byte>() : NestedConstruction(model) ?? Array.Empty<byte>();
        writer.Write((byte)SavedValueKind.ModelWithWeights);
        writer.Write(SavedTypeName(type));
        writer.Write(description.Length);
        writer.Write(description);
        writer.Write(payload.Length);
        writer.Write(payload);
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
            return false;
        }
    }

    private static byte[]? NestedPayload(IModelSerializer model, long limit)
    {
        t_nestedModels++;
        try
        {
            using var scope = ModelPersistenceGuard.InternalOperation();
            var payload = model.Serialize();
            return payload.LongLength <= limit ? payload : null;
        }
        catch (NotSupportedException)
        {
            // More than an array can hold.
            return null;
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

        using var buffer = new ChunkedMemoryStream();
        using (var state = new BinaryWriter(buffer, System.Text.Encoding.UTF8, leaveOpen: true)) part.Save(state);
        if (buffer.Length > save.BytesLeft)
        {
            writer.Write((byte)SavedValueKind.ModelWithoutWeights);
            writer.Write(SavedTypeName(part.GetType()));
            return true;
        }

        save.BytesLeft -= buffer.Length;
        record.Written.Add(part);
        writer.Write((byte)SavedValueKind.PartWithWeights);
        writer.Write(SavedTypeName(part.GetType()));
        writer.Write((int)buffer.Length);
        writer.Flush();
        buffer.Position = 0;
        buffer.CopyTo(writer.BaseStream);
        return true;
    }

    private static SavedReference ReadPartWithWeights(BinaryReader reader)
    {
        var part = new SavedReference(SavedValueKind.PartWithWeights, reader.ReadString());
        part.Payload = ReadBlock(reader);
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
        using var buffer = new MemoryStream(saved.Payload, writable: false);
        using var reader = new BinaryReader(buffer);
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

    private static byte[] ReadBlock(BinaryReader reader)
    {
        int length = ReadCount(reader);
        var bytes = reader.ReadBytes(length);
        return bytes.Length == length ? bytes : throw new InvalidDataException("A construction record ends inside a network.");
    }

    private static bool DescribesItself(byte[] payload)
    {
        using var stream = new MemoryStream(payload, writable: false);
        return ModelStateEnvelope.FindEntry(stream, ModelStateEnvelope.ConstructionEntry) is { Length: > 5 } record
            && BitConverter.ToInt32(record, 1) >= 0;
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
        model.Payload = ReadBlock(reader);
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

        var construction = saved.Descriptor;
        if (construction.Length == 0)
        {
            using var stream = new MemoryStream(saved.Payload, writable: false);
            construction = ModelStateEnvelope.FindEntry(stream, ModelStateEnvelope.ConstructionEntry)
                ?? throw new InvalidDataException($"The saved {path} does not say how it was built.");
        }

        var described = new SavedReference(SavedValueKind.Model, saved.TypeName) { Descriptor = construction };
        object model = RestoreModel(described, target, path);
        try
        {
            MarkBuiltWithWeights(model);
            using var scope = ModelPersistenceGuard.InternalOperation();
            using var adoption = SerializedArchitectureAdoption.Begin();
            ((IModelSerializer)model).Deserialize(saved.Payload);
        }
        catch
        {
            (model as IDisposable)?.Dispose();
            throw;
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
    internal static object? BuildFromFile(byte[] record, Type type)
    {
        object? built;
        bool outer = t_diffusionFile;
        t_diffusionFile = Implements(type, typeof(IDiffusionModel<>));
        try
        {
            using var buffer = new MemoryStream(record, writable: false);
            using var reader = new BinaryReader(buffer);
            built = ReadConstruction(reader, type);
        }
        finally
        {
            t_diffusionFile = outer;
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
        catch (InvalidOperationException) when (t_diffusionFile && (Implements(target, typeof(ILossFunction<>)) || IsOptimizer(target)))
        {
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

        var loaded = new List<object>();
        LoadNestedWeights(record, model, onUndo, loaded);
        return loaded.Count > 0;
    }

    private static void LoadNestedWeights(byte[] record, object model, Action<Action> onUndo, List<object> loaded)
    {
        foreach (var (saved, live, _) in NestedNetworks(record, model))
        {
            // A conditioner made of several encoders has no weights of its own.
            if (saved.Kind == SavedValueKind.Model && live is INestedWeightOwner { HasWeights: false }
                && string.Equals(SavedTypeName(live.GetType()), saved.TypeName, StringComparison.Ordinal))
            {
                LoadNestedWeights(saved.Descriptor, live, onUndo, loaded);
                continue;
            }

            if (saved.Payload.Length == 0 || live is null
                || !string.Equals(SavedTypeName(live.GetType()), saved.TypeName, StringComparison.Ordinal)
                || loaded.Exists(earlier => ReferenceEquals(earlier, live))) continue;
            byte[] before = SaveNested(live);
            onUndo(() => LoadNested(live, before));
            LoadNested(live, saved.Payload);
            loaded.Add(live);
        }
    }

    private static byte[] SaveNested(object nested)
    {
        using var scope = ModelPersistenceGuard.InternalOperation();
        if (nested is IModelSerializer network) return network.Serialize();
        using var buffer = new MemoryStream();
        using (var writer = new BinaryWriter(buffer, System.Text.Encoding.UTF8, leaveOpen: true)) ((ISavedWithOwner)nested).Save(writer);
        return buffer.ToArray();
    }

    private static void LoadNested(object nested, byte[] saved)
    {
        using var scope = ModelPersistenceGuard.InternalOperation();
        if (nested is IModelSerializer network)
        {
            network.Deserialize(saved);
            return;
        }

        using var buffer = new MemoryStream(saved, writable: false);
        using var reader = new BinaryReader(buffer);
        ((ISavedWithOwner)nested).Load(reader);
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
                case SavedReference { Kind: SavedValueKind.Model or SavedValueKind.ModelWithWeights } network:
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
