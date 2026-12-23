using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Reflection;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Serialization;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Interfaces;

namespace AiDotNet.Models;

/// <summary>
/// The saved half of <see cref="CopyConfiguration"/>: writes which constructor a network was built with and what it was
/// given, so a file can rebuild the network where a clone would read the values from the live one.
/// </summary>
/// <remarks>
/// Most networks need an architecture and options, so they have no constructor a loader could call without arguments.
/// What cannot be written (a delegate, a tensor, another model) is recorded as such, and loading reports it by name
/// instead of putting a default in its place.
/// </remarks>
public static partial class CloneEngine
{
    private const byte ConstructionFormat = 1;

    /// <summary>The kinds of value a construction record holds.</summary>
    private enum SavedValueKind : byte
    {
        Null = 0,
        Default = 1,
        Boolean = 2,
        Integer = 3,
        Number = 4,
        Text = 5,
        Sequence = 6,
        Options = 7,
        Architecture = 8,
        Component = 9,
        Unsaved = 10,
        Map = 11,
        Empty = 12,
        Optimizer = 13,
    }

    /// <summary>A value decoded from a record that has no plain .NET counterpart.</summary>
    private sealed class SavedReference
    {
        public SavedReference(SavedValueKind kind, string typeName)
        {
            Kind = kind;
            TypeName = typeName;
        }

        public SavedValueKind Kind { get; }

        public string TypeName { get; }

        public List<KeyValuePair<string, object?>> Properties { get; } = new();

        public List<string> Hidden { get; } = new();

        public byte[] Descriptor { get; set; } = Array.Empty<byte>();
    }

    /// <summary>Writes how <paramref name="source"/> was constructed.</summary>
    /// <remarks>
    /// A setting whose getter throws would stop the network from being cloned; it must not stop it from being saved. Such
    /// a network is loaded into an instance the caller supplies.
    /// </remarks>
    internal static void WriteConstruction(BinaryWriter writer, object source)
    {
        using var buffer = new MemoryStream();
        try
        {
            using var record = new BinaryWriter(buffer, System.Text.Encoding.UTF8, leaveOpen: true);
            WriteConstructionRecord(record, source);
        }
        catch (Exception ex) when (ex is TargetInvocationException or InvalidOperationException or NotSupportedException)
        {
            buffer.SetLength(0);
            using var record = new BinaryWriter(buffer, System.Text.Encoding.UTF8, leaveOpen: true);
            record.Write(ConstructionFormat);
            record.Write(-1);
        }

        writer.Write(buffer.ToArray());
    }

    private static void WriteConstructionRecord(BinaryWriter writer, object source)
    {
        var type = source.GetType();
        var plan = CloneRegistry.GetPlan(type);
        writer.Write(ConstructionFormat);

        // Explicit bindings name a declaring member the record does not carry; such a type keeps its own route.
        var selected = plan.ConstructorBindings.Count > 0 ? null : SelectConstructor(type, plan, source);
        if (selected is null)
        {
            writer.Write(-1);
            return;
        }

        var (constructor, members, arguments) = selected.Value;
        var parameters = constructor.GetParameters();
        writer.Write(parameters.Length);
        for (int i = 0; i < parameters.Length; i++)
        {
            writer.Write(parameters[i].Name ?? string.Empty);
            writer.Write(members[i]);
            WriteSavedValue(writer, arguments[i]);
        }
    }

    /// <summary>Picks the recorded constructor this instance satisfies, by the rules <see cref="Construct"/> applies.</summary>
    private static (ConstructorInfo Constructor, IReadOnlyList<string> Members, object?[] Arguments)? SelectConstructor(
        Type type, ClonePlan plan, object source)
    {
        foreach (var candidate in plan.ConstructorCandidates)
        {
            var arguments = new object?[candidate.Count];
            bool readable = true;
            for (int i = 0; i < arguments.Length && readable; i++)
            {
                if (candidate[i] == UseDefault) arguments[i] = Type.Missing;
                else if (!TryReadMember(type, candidate[i], source, out arguments[i])) readable = false;
                else if (IsConstructorBuiltOptimizer(type, candidate[i], source, arguments[i])) arguments[i] = Type.Missing;
            }

            if (readable && MatchConstructor(type, candidate, arguments) is { } constructor)
                return (constructor, candidate, arguments);
        }

        return null;
    }

    /// <summary>
    /// Finds the constructor a recorded candidate stands for, or null when <paramref name="arguments"/> do not fit it.
    /// </summary>
    private static ConstructorInfo? MatchConstructor(Type type, IReadOnlyList<string> candidate, object?[] arguments)
    {
        // ARITY FIRST, NAMES ONLY TO BREAK A TIE. The plan records members in constructor-parameter
        // ORDER, so position already carries the mapping. Re-deriving it from names here could not
        // work for a member the generator sourced by TYPE rather than by name: BayesianRegression
        // takes bayesianOptions and stores it in _bayesOptions, which FindUniqueByType matched on
        // the type alone and no name rule can reproduce.
        //
        // Arity is safe to rely on because the generator refuses to record two constructors of the
        // same arity: an ambiguous overload set is left unrecorded rather than guessed at. Names
        // still decide when several constructors share an arity in some future shape.
        var byArity = type.GetConstructors(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance)
            .Where(c => c.GetParameters().Length == arguments.Length)
            .ToList();
        var constructor = byArity.FirstOrDefault(c =>
        {
            var parameters = c.GetParameters();
            for (int i = 0; i < parameters.Length; i++)
            {
                if (!NamesTheSameValue(parameters[i].Name, candidate[i])) return false;
            }

            return true;
        }) ?? (byArity.Count == 1 ? byArity[0] : null);
        if (constructor is null) return null;

        var parameterInfos = constructor.GetParameters();
        for (int i = 0; i < parameterInfos.Length; i++)
        {
            // A required parameter handed null is the signature of the wrong constructor for
            // this instance -- the value it wants was never stored because this object was not
            // built that way. An optional one is fine: its default is what it would have got.
            // A constructor-built optimizer left unsupplied needs a parameter that can default.
            bool absent = arguments[i] is null || ReferenceEquals(arguments[i], Type.Missing);
            if (absent && !parameterInfos[i].HasDefaultValue) return null;

            // A member may hold the argument MORE GENERALLY than the constructor takes it: a
            // time series model keeps its ARModelOptions in the base's Options property, and its
            // own hand-written clone downcast on the way back in. The plan may now source such a
            // member, so the runtime value is what decides whether this constructor really fits
            // -- without this the call reaches Invoke and throws instead of moving on to the
            // next candidate, which is the whole point of recording more than one.
            if (!absent && !parameterInfos[i].ParameterType.IsInstanceOfType(arguments[i])) return null;
        }

        return constructor;
    }

    private static void WriteSavedValue(BinaryWriter writer, object? value)
    {
        if (value is null)
        {
            writer.Write((byte)SavedValueKind.Null);
            return;
        }

        if (ReferenceEquals(value, Type.Missing))
        {
            writer.Write((byte)SavedValueKind.Default);
            return;
        }

        switch (value)
        {
            case bool flag:
                writer.Write((byte)SavedValueKind.Boolean);
                writer.Write(flag);
                return;
            case string text:
                writer.Write((byte)SavedValueKind.Text);
                writer.Write(text);
                return;
            case double or float:
                writer.Write((byte)SavedValueKind.Number);
                writer.Write(Convert.ToDouble(value, CultureInfo.InvariantCulture));
                return;
            case Enum or int or long or short or byte or sbyte or ushort or uint:
                writer.Write((byte)SavedValueKind.Integer);
                writer.Write(Convert.ToInt64(value, CultureInfo.InvariantCulture));
                return;
        }

        var type = value.GetType();
        if (value is IList list && SequenceElement(type) is { } element && IsSavedElement(element))
        {
            writer.Write((byte)SavedValueKind.Sequence);
            writer.Write(list.Count);
            foreach (object? item in list) WriteSavedValue(writer, item);
            return;
        }

        if (value is IDictionary map && MapValue(type) is { } mapped && IsSavedElement(mapped))
        {
            writer.Write((byte)SavedValueKind.Map);
            writer.Write(map.Count);
            foreach (DictionaryEntry pair in map)
            {
                writer.Write((string)pair.Key);
                WriteSavedValue(writer, pair.Value);
            }

            return;
        }

        if (value is ICollection { Count: 0 })
        {
            writer.Write((byte)SavedValueKind.Empty);
            return;
        }

        if (value is AiDotNet.NeuralNetworks.IArchitectureDescriptor architecture)
        {
            writer.Write((byte)SavedValueKind.Architecture);
            writer.Write(SavedTypeName(type));
            using var buffer = new MemoryStream();
            using (var inner = new BinaryWriter(buffer, System.Text.Encoding.UTF8, leaveOpen: true))
                architecture.WriteDescriptor(inner);
            writer.Write((int)buffer.Length);
            writer.Write(buffer.ToArray());
            return;
        }

        if (value is ModelOptions || IsConfigurationOptions(type))
        {
            var entries = CloneRegistry.GetPlan(type).Entries;
            writer.Write((byte)SavedValueKind.Options);
            writer.Write(SavedTypeName(type));
            writer.Write(entries.Count);
            foreach (var entry in entries)
            {
                writer.Write(entry.Property.Name);
                WriteSavedValue(writer, entry.Property.GetValue(value));
            }

            // A setting only this library can reach still changes what is built, so a file that lacks it must say so.
            var hidden = HiddenSettings(type).Where(property => property.GetValue(value) is not null).ToList();
            writer.Write(hidden.Count);
            foreach (var property in hidden) writer.Write(property.Name);
            return;
        }

        if (IsOptimizer(type) && OptimizerOptions(value) is { } optimizerOptions)
        {
            writer.Write((byte)SavedValueKind.Optimizer);
            writer.Write(SavedTypeName(type));
            WriteSavedValue(writer, optimizerOptions);
            return;
        }

        // A loss, an activation, an optimizer: its type is enough to tell whether the constructor built the same one.
        // A collection's or a delegate's is not, because what it holds would be missing.
        bool component = value is not (IEnumerable or Delegate) && !type.IsValueType;
        writer.Write((byte)(component ? SavedValueKind.Component : SavedValueKind.Unsaved));
        writer.Write(SavedTypeName(type));
        if (!component) return;
        var fields = ScalarFields(type).ToList();
        writer.Write(fields.Count);
        foreach (var field in fields)
        {
            writer.Write(field.Name);
            WriteSavedValue(writer, field.GetValue(value));
        }
    }

    private static object? OptimizerOptions(object optimizer)
        => optimizer.GetType().GetMethod("GetOptions", BindingFlags.Instance | BindingFlags.Public, null, Type.EmptyTypes, null)
            ?.Invoke(optimizer, null);

    private static IEnumerable<PropertyInfo> HiddenSettings(Type type)
        => type.GetProperties(BindingFlags.Instance | BindingFlags.NonPublic)
            .Where(property => property.CanRead && property.CanWrite && property.GetIndexParameters().Length == 0
                && !property.PropertyType.IsValueType);

    private static IEnumerable<FieldInfo> InstanceFields(Type type)
    {
        for (var current = type; current is not null && current != typeof(object); current = current.BaseType)
        {
            foreach (var field in current.GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly))
                yield return field;
        }
    }

    /// <summary>What a loss or an activation computes with: its numbers, switches and names.</summary>
    private static IEnumerable<FieldInfo> ScalarFields(Type type)
        => InstanceFields(type).Where(field => SequenceElement(field.FieldType) is null && IsSavedElement(field.FieldType));

    private static string SavedTypeName(Type type) => type.AssemblyQualifiedName ?? type.FullName ?? type.Name;

    private static Type? SequenceElement(Type type)
    {
        if (type.IsArray) return type.GetArrayRank() == 1 ? type.GetElementType() : null;
        return type.IsGenericType && type.GetGenericArguments().Length == 1
            && typeof(IList<>).MakeGenericType(type.GetGenericArguments()).IsAssignableFrom(type)
                ? type.GetGenericArguments()[0]
                : null;
    }

    private static Type? MapValue(Type type)
        => type.IsGenericType && type.GetGenericTypeDefinition() == typeof(Dictionary<,>) && type.GetGenericArguments()[0] == typeof(string)
            ? type.GetGenericArguments()[1]
            : null;

    private static bool IsSavedElement(Type type)
    {
        var bare = Nullable.GetUnderlyingType(type) ?? type;
        return bare.IsEnum || bare == typeof(string) || bare == typeof(bool)
            || bare == typeof(int) || bare == typeof(long) || bare == typeof(double) || bare == typeof(float)
            || (SequenceElement(bare) is { } nested && IsSavedElement(nested));
    }

    /// <summary>
    /// Builds a <paramref name="type"/> the way <see cref="WriteConstruction"/> recorded, ready to have its saved state
    /// restored into it. Returns null when the record names no constructor.
    /// </summary>
    /// <exception cref="InvalidOperationException">The network was built with something a file cannot hold.</exception>
    internal static object? ReadConstruction(BinaryReader reader, Type type)
    {
        byte format = reader.ReadByte();
        if (format != ConstructionFormat)
            throw new InvalidDataException($"The construction record of {type.Name} has unknown format {format}.");
        int count = reader.ReadInt32();
        if (count == -1) return null;
        // Every argument has two length-prefixed strings and a saved-value kind, even when both strings are empty.
        if (count < 0 || count > (reader.BaseStream.Length - reader.BaseStream.Position) / 3)
            throw new InvalidDataException($"A construction record declares an invalid argument count {count}.");

        var names = new string[count];
        var members = new string[count];
        var saved = new object?[count];
        for (int i = 0; i < count; i++)
        {
            names[i] = reader.ReadString();
            members[i] = reader.ReadString();
            saved[i] = ReadSavedValue(reader);
        }

        var constructor = type.GetConstructors(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance)
            .FirstOrDefault(c => c.GetParameters().Select(p => p.Name ?? string.Empty).SequenceEqual(names, StringComparer.Ordinal))
            ?? throw new InvalidOperationException(
                $"{type.Name} was saved by a version that built it from ({string.Join(", ", names)}), and it has no such constructor now.");
        var parameters = constructor.GetParameters();
        var arguments = new object?[count];
        for (int i = 0; i < count; i++)
        {
            string path = $"{type.Name.Split('`')[0]}'s {names[i]}";
            // An optional component is left to the constructor first: it usually built the saved one itself.
            arguments[i] = saved[i] is SavedReference { Kind: SavedValueKind.Component or SavedValueKind.Unsaved }
                && parameters[i].HasDefaultValue
                    ? Type.Missing
                    : Restore(saved[i], parameters[i].ParameterType, path);
        }

        // Reflection can replace Type.Missing with the optional parameter's default in the supplied array.
        // Keep the original markers for the comparison with the saved components below.
        object built = Invoke(constructor, (object?[])arguments.Clone());
        bool rebuild = false;
        for (int i = 0; i < count; i++)
        {
            if (!ReferenceEquals(arguments[i], Type.Missing) || saved[i] is not SavedReference component) continue;
            TryReadMember(type, members[i], built, out object? current);
            if (IsSameComponent(component, current)) continue;
            arguments[i] = Restore(component, parameters[i].ParameterType, $"{type.Name.Split('`')[0]}'s {names[i]}");
            rebuild = true;
        }

        if (!rebuild) return built;
        (built as IDisposable)?.Dispose();
        // The first instance owns the objects it was given, so the second is given its own.
        for (int i = 0; i < count; i++)
        {
            if (saved[i] is SavedReference { Kind: SavedValueKind.Options or SavedValueKind.Architecture or SavedValueKind.Optimizer })
                arguments[i] = Restore(saved[i], parameters[i].ParameterType, names[i]);
        }

        return Invoke(constructor, arguments);
    }

    private static object Invoke(ConstructorInfo constructor, object?[] arguments)
    {
        try
        {
            return constructor.Invoke(BindingFlags.OptionalParamBinding, binder: null, arguments, culture: null);
        }
        catch (TargetInvocationException ex) when (ex.InnerException is { } inner)
        {
            throw new InvalidOperationException(
                $"{constructor.DeclaringType?.Name} could not be built again from its saved configuration: {inner.Message}", inner);
        }
    }

    private static object? ReadSavedValue(BinaryReader reader)
    {
        var kind = (SavedValueKind)reader.ReadByte();
        switch (kind)
        {
            case SavedValueKind.Null: return null;
            case SavedValueKind.Default: return Type.Missing;
            case SavedValueKind.Boolean: return reader.ReadBoolean();
            case SavedValueKind.Integer: return reader.ReadInt64();
            case SavedValueKind.Number: return reader.ReadDouble();
            case SavedValueKind.Text: return reader.ReadString();
            case SavedValueKind.Sequence:
            {
                int count = ReadCount(reader);
                var items = new List<object?>();
                for (int i = 0; i < count; i++) items.Add(ReadSavedValue(reader));
                return items;
            }
            case SavedValueKind.Map:
            {
                int count = ReadCount(reader);
                var pairs = new List<KeyValuePair<string, object?>>();
                for (int i = 0; i < count; i++)
                {
                    string key = reader.ReadString();
                    pairs.Add(new KeyValuePair<string, object?>(key, ReadSavedValue(reader)));
                }

                return pairs;
            }
            case SavedValueKind.Empty: return new List<object?>();
            case SavedValueKind.Architecture:
            {
                var architecture = new SavedReference(kind, reader.ReadString());
                int length = ReadCount(reader);
                architecture.Descriptor = reader.ReadBytes(length);
                if (architecture.Descriptor.Length != length)
                    throw new InvalidDataException("A construction record ends inside its architecture.");
                return architecture;
            }
            case SavedValueKind.Options:
            {
                var options = new SavedReference(kind, reader.ReadString());
                int count = ReadCount(reader);
                for (int i = 0; i < count; i++)
                {
                    string name = reader.ReadString();
                    options.Properties.Add(new KeyValuePair<string, object?>(name, ReadSavedValue(reader)));
                }

                int hidden = ReadCount(reader);
                for (int i = 0; i < hidden; i++) options.Hidden.Add(reader.ReadString());
                return options;
            }
            case SavedValueKind.Component:
            {
                var component = new SavedReference(kind, reader.ReadString());
                int count = ReadCount(reader);
                for (int i = 0; i < count; i++)
                {
                    string name = reader.ReadString();
                    component.Properties.Add(new KeyValuePair<string, object?>(name, ReadSavedValue(reader)));
                }

                return component;
            }
            case SavedValueKind.Optimizer:
            {
                var optimizer = new SavedReference(kind, reader.ReadString());
                optimizer.Properties.Add(new KeyValuePair<string, object?>("options", ReadSavedValue(reader)));
                return optimizer;
            }
            case SavedValueKind.Unsaved:
                return new SavedReference(kind, reader.ReadString());
            default:
                throw new InvalidDataException($"A construction record holds an unknown value kind {(byte)kind}.");
        }
    }

    private static int ReadCount(BinaryReader reader)
    {
        int count = reader.ReadInt32();
        if (count < 0 || count > reader.BaseStream.Length - reader.BaseStream.Position)
            throw new InvalidDataException($"A construction record declares an invalid length {count}.");
        return count;
    }

    private static object? Restore(object? saved, Type target, string path)
    {
        if (saved is null || ReferenceEquals(saved, Type.Missing)) return saved;
        var bare = Nullable.GetUnderlyingType(target) ?? target;
        switch (saved)
        {
            case List<object?> { Count: 0 } when !bare.IsArray && CreateWithDefaults(bare) is { } empty:
                return empty;
            case List<object?> items:
                return RestoreSequence(items, bare, path);
            case List<KeyValuePair<string, object?>> pairs:
                return RestoreMap(pairs, bare, path);
            case SavedReference { Kind: SavedValueKind.Architecture } architecture:
                return RestoreArchitecture(architecture, bare, path);
            case SavedReference { Kind: SavedValueKind.Options } options:
                return RestoreOptions(options, bare, path);
            case SavedReference { Kind: SavedValueKind.Optimizer } optimizer:
                return CreateOptimizer(optimizer, bare, path);
            case SavedReference component:
                return CreateComponent(component, bare, path);
            default:
                if (bare.IsInstanceOfType(saved)) return saved;
                return bare.IsEnum
                    ? Enum.ToObject(bare, Convert.ToInt64(saved, CultureInfo.InvariantCulture))
                    : Convert.ChangeType(saved, bare, CultureInfo.InvariantCulture);
        }
    }

    private static object RestoreSequence(List<object?> items, Type target, string path)
    {
        // A property or parameter may be typed as the interface; an array satisfies each of those.
        var element = SequenceElement(target)
            ?? (target.IsGenericType && target.GetGenericArguments().Length == 1 ? target.GetGenericArguments()[0] : null)
            ?? throw new InvalidOperationException($"{path} was saved as a list and is a {target.Name} now.");
        var array = Array.CreateInstance(element, items.Count);
        for (int i = 0; i < items.Count; i++) array.SetValue(Restore(items[i], element, path), i);
        if (target.IsInstanceOfType(array)) return array;

        var list = (IList)(Activator.CreateInstance(target.IsAbstract ? typeof(List<>).MakeGenericType(element) : target)
            ?? throw new InvalidOperationException($"{path} cannot be created as a {target.Name}."));
        foreach (object? item in array) list.Add(item);
        return list;
    }

    private static object RestoreMap(List<KeyValuePair<string, object?>> pairs, Type target, string path)
    {
        // The setting may be typed as IDictionary or IReadOnlyDictionary; both are satisfied by the class.
        var arguments = target.GetGenericArguments();
        if (arguments.Length != 2) throw new InvalidOperationException($"{path} was saved as a dictionary and is a {target.Name} now.");
        var type = typeof(Dictionary<,>).MakeGenericType(arguments);
        var map = (IDictionary)(CreateWithDefaults(type)
            ?? throw new InvalidOperationException($"{path} cannot be created as a {target.Name}."));
        foreach (var pair in pairs) map.Add(pair.Key, Restore(pair.Value, arguments[1], $"{path}[{pair.Key}]"));
        return map;
    }

    private static object RestoreArchitecture(SavedReference saved, Type target, string path)
    {
        var type = ResolveSavedType(saved, target, path);
        var architecture = CreateArchitectureShell(type, path);
        using var buffer = new MemoryStream(saved.Descriptor);
        using var reader = new BinaryReader(buffer);
        architecture.ReadAndRestoreDescriptor(reader);
        return architecture;
    }

    /// <summary>Any valid instance of an architecture type: every value it holds is replaced by the descriptor's.</summary>
    private static AiDotNet.NeuralNetworks.IArchitectureDescriptor CreateArchitectureShell(Type type, string path)
    {
        foreach (var constructor in type.GetConstructors().OrderBy(c => c.GetParameters().Length))
        {
            var arguments = constructor.GetParameters().Select(parameter =>
                parameter.HasDefaultValue ? Type.Missing
                : parameter.ParameterType == typeof(int) ? 1
                : parameter.ParameterType == typeof(double) ? 0.1
                : parameter.ParameterType == typeof(string) ? "saved"
                : parameter.ParameterType.IsValueType ? Activator.CreateInstance(parameter.ParameterType)
                : null).ToArray();
            try
            {
                if (constructor.Invoke(BindingFlags.OptionalParamBinding, null, arguments, null)
                    is AiDotNet.NeuralNetworks.IArchitectureDescriptor shell) return shell;
            }
            catch (TargetInvocationException)
            {
                // These placeholder sizes do not suit this constructor: try the next one.
            }
        }

        throw new InvalidOperationException($"{path} is a {type.Name}, which cannot be built again from a file.");
    }

    private static object RestoreOptions(SavedReference saved, Type target, string path)
    {
        var type = ResolveSavedType(saved, target, path);
        object options = CreateWithDefaults(type)
            ?? throw new InvalidOperationException($"{path} is a {type.Name}, which cannot be created without arguments.");
        foreach (string name in saved.Hidden)
        {
            // A constructor that sets it again leaves nothing missing.
            if (type.GetProperty(name, BindingFlags.Instance | BindingFlags.NonPublic) is { } property && property.GetValue(options) is null)
                throw NotHeld($"{path}.{name}", property.PropertyType.FullName ?? property.PropertyType.Name);
        }

        var entries = CloneRegistry.GetPlan(type).Entries.ToDictionary(entry => entry.Property.Name, StringComparer.Ordinal);
        var pending = new List<(ClonePlanEntry Entry, object? Value)>();
        foreach (var property in saved.Properties)
        {
            // A setting this version no longer has cannot change what this version computes.
            if (!entries.TryGetValue(property.Key, out var entry)) continue;
            string propertyPath = $"{path}.{property.Key}";
            object? value = property.Value;
            if (value is SavedReference { Kind: SavedValueKind.Component or SavedValueKind.Unsaved } component)
            {
                if (IsSameComponent(component, entry.Property.GetValue(options))) continue;
                value = CreateComponent(component, entry.Property.PropertyType, propertyPath);
            }
            else
            {
                value = Restore(value, entry.Property.PropertyType, propertyPath);
            }

            pending.Add((entry, value));
        }

        Assign(type, options, pending);
        return options;
    }

    private static bool IsSameComponent(SavedReference saved, object? current)
    {
        if (saved.Kind != SavedValueKind.Component || current is null
            || !string.Equals(SavedTypeName(current.GetType()), saved.TypeName, StringComparison.Ordinal)) return false;
        return ScalarFields(current.GetType()).Zip(saved.Properties, (field, value) => field.Name == value.Key
            && Equals(field.GetValue(current), Restore(value.Value, field.FieldType, field.Name))).All(same => same);
    }

    private static object CreateComponent(SavedReference saved, Type target, string path)
    {
        if (saved.Kind == SavedValueKind.Component)
        {
            var type = ResolveSavedType(saved, target, path);
            object? created = CreateWithDefaults(type);
            if (created is not null)
            {
                if (IsSameComponent(saved, created)) return created;

                // Its own numbers can be put back. An object it derived from them would still describe the defaults.
                if (InstanceFields(type).All(field => field.FieldType.IsValueType || field.FieldType == typeof(string)
                    || typeof(IEngine).IsAssignableFrom(field.FieldType)
                    || (field.FieldType.IsGenericType && field.FieldType.GetGenericTypeDefinition() == typeof(INumericOperations<>))))
                {
                    foreach (var (field, value) in ScalarFields(type).Zip(saved.Properties, (field, value) => (field, value.Value)))
                        field.SetValue(created, Restore(value, field.FieldType, path));
                    return created;
                }
            }
        }

        throw NotHeld(path, saved.TypeName.Split(',')[0]);
    }

    private static InvalidOperationException NotHeld(string path, string typeName) => new(
        $"{path} was a {typeName}, which a file cannot hold. Build the network in code with it, and pass " +
        "that network to AiModelBuilder.ConfigureModel before LoadModel, or return it from the factory given to AiModelResult.LoadModel.");

    /// <summary>An optimizer with the saved settings and no model: the network binds it when it trains.</summary>
    private static object CreateOptimizer(SavedReference saved, Type target, string path)
    {
        var type = ResolveSavedType(saved, target, path);
        foreach (var constructor in type.GetConstructors().OrderBy(c => c.GetParameters().Length))
        {
            var parameters = constructor.GetParameters();
            int options = Array.FindIndex(parameters, parameter => typeof(ModelOptions).IsAssignableFrom(parameter.ParameterType));
            if (options < 0) continue;
            var arguments = parameters.Select(parameter => parameter.HasDefaultValue ? Type.Missing : null).ToArray<object?>();
            arguments[options] = Restore(saved.Properties[0].Value, parameters[options].ParameterType, $"{path}'s options");
            try
            {
                return constructor.Invoke(BindingFlags.OptionalParamBinding, null, arguments, null);
            }
            catch (TargetInvocationException)
            {
                // This constructor needs its model: try the next one.
            }
        }

        throw NotHeld(path, saved.TypeName.Split(',')[0]);
    }

    private static object? CreateWithDefaults(Type type)
    {
        var constructor = type.IsAbstract ? null : type.GetConstructors(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance)
            .Where(c => c.GetParameters().All(parameter => parameter.HasDefaultValue))
            .OrderBy(c => c.GetParameters().Length)
            .FirstOrDefault();
        return constructor?.Invoke(BindingFlags.OptionalParamBinding, null,
            constructor.GetParameters().Select(_ => (object)Type.Missing).ToArray(), null);
    }

    /// <summary>Resolves a type a file names: only an allowed type that fits where it goes is ever constructed.</summary>
    private static Type ResolveSavedType(SavedReference saved, Type target, string path)
    {
        int comma = AssemblySeparator(saved.TypeName);
        var type = new SafeSerializationBinder().BindToType(
            comma < 0 ? null : saved.TypeName.Substring(comma + 1).Trim(),
            comma < 0 ? saved.TypeName : saved.TypeName.Substring(0, comma));
        return target.IsAssignableFrom(type)
            ? type
            : throw new InvalidOperationException($"{path} was saved as a {type.Name}, which is not a {target.Name}.");
    }

    // The comma after the type name: those inside [[...]] belong to its generic arguments.
    private static int AssemblySeparator(string name)
    {
        int depth = 0;
        for (int i = 0; i < name.Length; i++)
        {
            if (name[i] == '[') depth++;
            else if (name[i] == ']') depth--;
            else if (name[i] == ',' && depth == 0) return i;
        }

        return -1;
    }
}
