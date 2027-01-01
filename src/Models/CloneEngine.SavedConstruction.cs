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
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Models;

/// <summary>
/// The saved half of <see cref="CopyConfiguration"/>: writes which constructor a network was built with and what it was
/// given, so a file can rebuild the network where a clone would read the values from the live one.
/// </summary>
/// <remarks>
/// Most networks need an architecture and options, so they have no constructor a loader could call without arguments.
/// What cannot be written (a delegate, a tokenizer) is recorded as such, and loading reports it by name
/// instead of putting a default in its place.
/// </remarks>
public static partial class CloneEngine
{
    private const byte ConstructionFormat = 1;

    // How deep networks may hold networks; beyond it, one is recorded by what it computes with.
    private const int MaxNestedModels = 8;

    [ThreadStatic]
    private static int t_nestedModels;

    // How deep the values of a record may nest. Settings nest a few levels; a damaged file could exhaust the stack.
    private const int MaxSavedValueDepth = 64;

    [ThreadStatic]
    private static int t_restoredModels;

    // A setting lists a few curves or subdomains. A longer list of objects is data, which a model file must not carry.
    private const int MaxSettingsObjects = 256;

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
        Bytes = 14,
        Tensor = 15,
        Model = 16,
        Digest = 17,
        ModelWithWeights = 18,
        SameModel = 20,
        PartWithWeights = 21,
        Tokenizer = 22,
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

        public List<KeyValuePair<string, object?>> Hidden { get; } = new();

        public byte[] Descriptor { get; set; } = Array.Empty<byte>();

        public int[] Dimensions { get; set; } = Array.Empty<int>();

        public double[] Values { get; set; } = Array.Empty<double>();

        /// <summary>Which of the file's nested networks this is, or -1.</summary>
        public int Segment { get; set; } = -1;

        /// <summary>The network built from <see cref="Segment"/>, for another argument that was the same one.</summary>
        public object? Restored { get; set; }
    }

    /// <summary>Writes how <paramref name="source"/> was constructed.</summary>
    /// <remarks>
    /// A setting whose getter throws would stop the network from being cloned; it must not stop it from being saved. Such
    /// a network is loaded into an instance the caller supplies.
    /// </remarks>
    internal static void WriteConstruction(BinaryWriter writer, object source)
    {
        using var buffer = new MemoryStream();
        int segments = PendingSegments;
        try
        {
            using var record = new BinaryWriter(buffer, System.Text.Encoding.UTF8, leaveOpen: true);
            WriteConstructionRecord(record, source);
        }
        catch (Exception ex) when (ex is TargetInvocationException or InvalidOperationException or NotSupportedException)
        {
            buffer.SetLength(0);
            if (t_fileSave is { } save) save.Segments.RemoveRange(segments, save.Segments.Count - segments);
            using var record = new BinaryWriter(buffer, System.Text.Encoding.UTF8, leaveOpen: true);
            record.Write(ConstructionFormat);
            record.Write(-1);
        }

        writer.Write(buffer.ToArray());
    }

    private static void WriteConstructionRecord(BinaryWriter writer, object source)
    {
        var outer = t_record;
        t_record = new RecordScope(source);
        try
        {
            WriteArguments(writer, source);
        }
        finally
        {
            t_record = outer;
        }
    }

    private static void WriteArguments(BinaryWriter writer, object source)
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
            var part = members[i] == UseDefault ? PartOf(type, parameters[i], source)
                : arguments[i] is null ? ConfiguredOptimizerField(type, parameters[i], source) : null;
            writer.Write(part is null ? members[i] : part.Name);
            object? value = part is null ? arguments[i] : part.GetValue(source);
            if (part is not null && part.IsDefined(typeof(AiDotNet.Attributes.ExternalStateAttribute), inherit: false))
            {
                writer.Write((byte)SavedValueKind.Unsaved);
                writer.Write(SavedTypeName(value!.GetType()));
            }
            else
            {
                WriteSavedValue(writer, value);
            }
        }
    }

    /// <summary>
    /// The field that holds the network or other object given as <paramref name="parameter"/>, when the clone plan leaves
    /// that parameter to its default. The constructor's own default may be another one (a full-size network in place of a
    /// small one), so the file says which it was.
    /// </summary>
    private static FieldInfo? PartOf(Type type, ParameterInfo parameter, object source)
        => parameter.ParameterType.IsValueType || typeof(IEnumerable).IsAssignableFrom(parameter.ParameterType)
            || typeof(Delegate).IsAssignableFrom(parameter.ParameterType)
            ? null
            : InstanceFields(type).FirstOrDefault(field => NamesTheSameValue(parameter.Name, field.Name)
                && parameter.ParameterType.IsAssignableFrom(field.FieldType) && field.GetValue(source) is not null)
                ?? ConfiguredOptimizerField(type, parameter, source);

    // A model that hands its constructor's optimizer to the base training step may keep it in no field of its own, or
    // have one that stays empty then: optical flow's field is for the family's default.
    private static FieldInfo? ConfiguredOptimizerField(Type type, ParameterInfo parameter, object source)
        => source is IConfiguredStepOptimizer { ConfiguredOptimizerField: { } name } && IsOptimizer(parameter.ParameterType)
            ? InstanceFields(type).FirstOrDefault(field => field.Name == name && parameter.ParameterType.IsAssignableFrom(field.FieldType))
            : null;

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
    internal static ConstructorInfo? MatchConstructor(Type type, IReadOnlyList<string> candidate, object?[] arguments)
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
            // A loss or optimizer the caller left out is not such a sign where the constructor takes null for it: passing over
            // that constructor chose one without the text encoder, and the copy or the file lost the encoder.
            if (absent && !parameterInfos[i].HasDefaultValue)
            {
                if (!IsOptionalTrainingPart(parameterInfos[i])) return null;
                arguments[i] = null;
            }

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

    private static bool IsOptionalTrainingPart(ParameterInfo parameter)
        => (IsOptimizer(parameter.ParameterType) || Implements(parameter.ParameterType, typeof(ILossFunction<>))) && AcceptsNull(parameter);

    /// <summary>Whether the parameter is declared with a question mark, read from what the compiler wrote for it.</summary>
    private static bool AcceptsNull(ParameterInfo parameter)
    {
        if (Flag(parameter.GetCustomAttributesData(), "System.Runtime.CompilerServices.NullableAttribute") is { } own) return own == 2;
        for (MemberInfo? scope = parameter.Member; scope is not null; scope = scope.DeclaringType)
            if (Flag(scope.GetCustomAttributesData(), "System.Runtime.CompilerServices.NullableContextAttribute") is { } common) return common == 2;
        return false;

        static byte? Flag(IList<CustomAttributeData> attributes, string name)
            => attributes.FirstOrDefault(attribute => attribute.AttributeType.FullName == name)?.ConstructorArguments[0].Value switch
            {
                byte flag => flag,
                // One flag per type argument; the first is the parameter's own.
                IList<CustomAttributeTypedArgument> { Count: > 0 } flags => (byte?)flags[0].Value,
                _ => null,
            };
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

        if (value is Newtonsoft.Json.Linq.JObject json)
        {
            writer.Write((byte)SavedValueKind.Text);
            writer.Write(json.ToString(Newtonsoft.Json.Formatting.None));
            return;
        }

        if (value is byte[] bytes)
        {
            writer.Write((byte)SavedValueKind.Bytes);
            writer.Write(bytes.Length);
            writer.Write(bytes);
            return;
        }

        // Token ids mean nothing without the vocabulary they came from. A tokenizer of the user's own stays a component.
        if (value is AiDotNet.Tokenization.Interfaces.ITokenizer tokenizer
            && AiDotNet.Tokenization.TokenizerState.Record(tokenizer) is { IsCustom: false } vocabulary)
        {
            byte[] state = vocabulary.ToBytes();
            writer.Write((byte)SavedValueKind.Tokenizer);
            writer.Write(SavedTypeName(tokenizer.GetType()));
            writer.Write(state.Length);
            writer.Write(state);
            return;
        }

        var type = value.GetType();
        if (value is IList list && SequenceElement(type) is { } element
            && (IsSavedElement(element)
                || ((IsSettingsObject(element) || typeof(IModelSerializer).IsAssignableFrom(element)) && list.Count <= MaxSettingsObjects)))
        {
            writer.Write((byte)SavedValueKind.Sequence);
            writer.Write(list.Count);
            foreach (object? item in list) WriteSavedValue(writer, item);
            return;
        }

        if (TupleFields(type) is { } items && IsSavedElement(type))
        {
            writer.Write((byte)SavedValueKind.Sequence);
            writer.Write(items.Length);
            foreach (var item in items) WriteSavedValue(writer, item.GetValue(value));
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

        if (TensorValues(value) is { } tensor)
        {
            writer.Write((byte)SavedValueKind.Tensor);
            writer.Write(SavedTypeName(type));
            writer.Write(tensor.Dimensions.Length);
            foreach (int dimension in tensor.Dimensions) writer.Write(dimension);
            foreach (double item in tensor.Values) writer.Write(item);
            return;
        }

        if (value is IModelSerializer or INestedWeightOwner && !IsOptimizer(type) && TryWriteNestedModel(writer, value)) return;
        if (value is ISavedWithOwner part && TryWritePart(writer, part)) return;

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

            // A setting only this library can reach still changes what is built.
            var hidden = HiddenSettings(type).Where(property => property.GetValue(value) is not null).ToList();
            writer.Write(hidden.Count);
            foreach (var property in hidden)
            {
                writer.Write(property.Name);
                WriteSavedValue(writer, property.GetValue(value));
            }

            return;
        }

        if (IsOptimizer(type) && OptimizerOptions(value) is { } optimizerOptions)
        {
            writer.Write((byte)SavedValueKind.Optimizer);
            writer.Write(SavedTypeName(type));
            WriteSavedValue(writer, optimizerOptions);
            return;
        }

        // A mask over a network's weights is as long as the network, so the file has only enough to recognize it.
        if (Digest(value) is { } digest)
        {
            writer.Write((byte)SavedValueKind.Digest);
            writer.Write(SavedTypeName(type));
            writer.Write(digest.Length);
            writer.Write(digest);
            return;
        }

        // A loss, an activation, an optimizer: its type is enough to tell whether the constructor built the same one.
        // A collection's or a delegate's is not, because what it holds would be missing.
        bool component = value is not (IEnumerable or Delegate) && !type.IsValueType;
        writer.Write((byte)(component ? SavedValueKind.Component : SavedValueKind.Unsaved));
        writer.Write(SavedTypeName(type));
        if (!component) return;
        var values = ComponentValues(value);
        writer.Write(values.Count);
        foreach (var (name, held) in values)
        {
            writer.Write(name);
            WriteSavedValue(writer, held);
        }
    }

    /// <summary>How a network inside another was built, or null when no recorded constructor describes it.</summary>
    private static byte[]? NestedConstruction(object model)
    {
        if (t_nestedModels >= MaxNestedModels) return null;
        t_nestedModels++;
        try
        {
            var type = model.GetType();
            var plan = CloneRegistry.GetPlan(type);
            if (plan.ConstructorBindings.Count > 0 || SelectConstructor(type, plan, model) is null) return null;
            using var buffer = new MemoryStream();
            using (var record = new BinaryWriter(buffer, System.Text.Encoding.UTF8, leaveOpen: true)) WriteConstructionRecord(record, model);
            return buffer.ToArray();
        }
        finally
        {
            t_nestedModels--;
        }
    }

    /// <summary>A tensor's shape and numbers, or null for anything else.</summary>
    private static (int[] Dimensions, double[] Values)? TensorValues(object? value) => value switch
    {
        Tensor<double> tensor => (tensor.Shape.ToArray(), tensor.ToArray()),
        Tensor<float> tensor => (tensor.Shape.ToArray(), tensor.Cast<double>().ToArray()),
        Tensor<int> tensor => (tensor.Shape.ToArray(), tensor.Cast<double>().ToArray()),
        _ => null,
    };

    /// <summary>The SHA-256 of a vector's numbers, or null for anything else.</summary>
    private static byte[]? Digest(object? value)
    {
        Array? items = value switch
        {
            Vector<double> vector => vector.ToArray(),
            Vector<float> vector => vector.ToArray(),
            _ => null,
        };
        if (items is null) return null;
        using var hash = System.Security.Cryptography.SHA256.Create();
        var chunk = new byte[1 << 16];
        long bytes = (long)items.Length * (items is double[] ? sizeof(double) : sizeof(float));
        int perChunk = chunk.Length / (items is double[] ? sizeof(double) : sizeof(float));
        for (int start = 0; start < items.Length; start += perChunk)
        {
            int count = (int)Math.Min(chunk.Length, bytes);
            if (items is double[] doubles)
                for (int i = 0; i < count / sizeof(double); i++) BitConverter.GetBytes(doubles[start + i]).CopyTo(chunk, i * sizeof(double));
            else
                for (int i = 0; i < count / sizeof(float); i++) BitConverter.GetBytes(((float[])items)[start + i]).CopyTo(chunk, i * sizeof(float));
            hash.TransformBlock(chunk, 0, count, chunk, 0);
            bytes -= count;
        }

        hash.TransformFinalBlock(chunk, 0, 0);
        return hash.Hash;
    }

    private static object RestoreTensor(SavedReference saved, Type target, string path)
    {
        var type = ResolveSavedType(saved, target, path);
        var tensor = new Tensor<double>(saved.Dimensions, new Vector<double>(saved.Values));
        return type == typeof(Tensor<double>) ? tensor
            : type == typeof(Tensor<float>) ? tensor.Cast<float>()
            : type == typeof(Tensor<int>) ? tensor.Cast<int>()
            : throw NotHeld(path, type.FullName ?? type.Name);
    }

    private static object RestoreModel(SavedReference saved, Type target, string path)
    {
        var type = ResolveSavedType(saved, target, path);
        if (t_restoredModels >= MaxNestedModels)
            throw new InvalidDataException($"{path} nests more than {MaxNestedModels} networks.");
        t_restoredModels++;
        try
        {
            using var buffer = new MemoryStream(saved.Descriptor);
            using var reader = new BinaryReader(buffer);
            return ReadConstruction(reader, type) ?? throw NotHeld(path, type.FullName ?? type.Name);
        }
        finally
        {
            t_restoredModels--;
        }
    }

    /// <summary>
    /// What tells one component from another of its type: its scalar fields, the settings objects it holds, and for a
    /// model how many weights it has, since its size may be kept only by the networks inside it.
    /// </summary>
    private static List<(string Name, object? Value)> ComponentValues(object component)
    {
        var values = SettingFields(component.GetType()).Where(field => IsSavedElement(field.FieldType) || IsSettingsPart(field, component, 0))
            .Select(field => (field.Name, (object?)field.GetValue(component))).ToList();
        var count = component.GetType().GetProperties(BindingFlags.Instance | BindingFlags.Public)
            .FirstOrDefault(property => property.Name == "ParameterCount" && property.CanRead);
        if (count is not null) values.Add((count.Name, Convert.ToInt64(count.GetValue(component), CultureInfo.InvariantCulture)));
        return values;
    }

    private static object? OptimizerOptions(object optimizer)
        => optimizer.GetType().GetMethod("GetOptions", BindingFlags.Instance | BindingFlags.Public, null, Type.EmptyTypes, null)
            ?.Invoke(optimizer, null);

    private static IEnumerable<PropertyInfo> HiddenSettings(Type type)
        => type.GetProperties(BindingFlags.Instance | BindingFlags.NonPublic)
            .Where(property => property.CanRead && property.CanWrite && property.GetIndexParameters().Length == 0
                && property.Name != CacheOwnership
                && (!property.PropertyType.IsValueType || IsSavedElement(property.PropertyType)));

    private static IEnumerable<FieldInfo> InstanceFields(Type type)
    {
        for (var current = type; current is not null && current != typeof(object); current = current.BaseType)
        {
            foreach (var field in current.GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly))
                yield return field;
        }
    }

    /// <summary>The fields that say how a part was set up. What it noted down while it worked is marked as not saved.</summary>
    private static IEnumerable<FieldInfo> SettingFields(Type type)
        => InstanceFields(type).Where(field => !field.IsDefined(typeof(NonSerializedAttribute), inherit: false));

    /// <summary>The settings a file holds for a component. Older files also hold what the component had noted down.</summary>
    private static List<KeyValuePair<string, object?>> SavedSettings(SavedReference saved, Type type)
    {
        var notes = new HashSet<string>(InstanceFields(type).Select(field => field.Name), StringComparer.Ordinal);
        notes.ExceptWith(SettingFields(type).Select(field => field.Name));
        return saved.Properties.Where(property => !notes.Contains(property.Key)).ToList();
    }

    /// <summary>What a loss, an activation or a schedule computes with: its numbers, switches, names and lists of them.</summary>
    private static List<FieldInfo> ScalarFields(Type type)
        => SettingFields(type).Where(field => IsSavedElement(field.FieldType)).ToList();

    /// <summary>A type of this library that a list of settings can hold, as opposed to a tensor or other data.</summary>
    private static bool IsSettingsObject(Type type)
        => !type.IsValueType && type.Namespace?.StartsWith("AiDotNet.", StringComparison.Ordinal) == true
            && !typeof(IEnumerable).IsAssignableFrom(type) && !typeof(Delegate).IsAssignableFrom(type)
            && !typeof(IModelSerializer).IsAssignableFrom(type)
            && type.Namespace?.StartsWith("AiDotNet.Tensors", StringComparison.Ordinal) != true;

    /// <summary>Whether a field holds a settings object that itself holds nothing but numbers, names and such objects.</summary>
    private static bool IsSettingsPart(FieldInfo field, object owner, int depth)
        => depth < MaxNestedModels && IsSettingsObject(field.FieldType)
            && (field.GetValue(owner) is not { } part
                || (IsSettingsObject(part.GetType())
                    && SettingFields(part.GetType()).All(inner => IsSavedElement(inner.FieldType) || IsSettingsPart(inner, part, depth + 1))));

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
            || (SequenceElement(bare) is { } nested && IsSavedElement(nested))
            || (TupleFields(bare) is { } items && items.All(item => IsSavedElement(item.FieldType)));
    }

    /// <summary>The items of a tuple such as <c>(int Channels, int Kernel)</c>, or null for any other type.</summary>
    private static FieldInfo[]? TupleFields(Type type)
        => type.IsValueType && type.IsGenericType && type.FullName?.StartsWith("System.ValueTuple`", StringComparison.Ordinal) == true
            && type.GetGenericArguments().Length < 8
                ? Enumerable.Range(1, type.GetGenericArguments().Length).Select(i => type.GetField("Item" + i.ToString(CultureInfo.InvariantCulture))!).ToArray()
                : null;

    /// <summary>
    /// Builds a <paramref name="type"/> the way <see cref="WriteConstruction"/> recorded, ready to have its saved state
    /// restored into it. Returns null when the record names no constructor.
    /// </summary>
    /// <exception cref="InvalidOperationException">The network was built with something a file cannot hold.</exception>
    internal static object? ReadConstruction(BinaryReader reader, Type type)
    {
        if (ReadArguments(reader, type) is not var (names, members, saved)) return null;
        int count = names.Length;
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
            bool left = saved[i] is SavedReference { Kind: SavedValueKind.Component or SavedValueKind.Unsaved or SavedValueKind.Digest or SavedValueKind.Optimizer or SavedValueKind.Model }
                || HoldsParts(saved[i]);
            arguments[i] = left && (parameters[i].HasDefaultValue || IsOptionalTrainingPart(parameters[i])) ? Type.Missing : Restore(saved[i], parameters[i].ParameterType, path);
        }

        // Reflection can replace Type.Missing with the optional parameter's default in the supplied array.
        // Keep the original markers for the comparison with the saved components below.
        object built;
        try
        {
            built = Invoke(constructor, (object?[])arguments.Clone());
        }
        catch (InvalidOperationException) when (Array.Exists(arguments, argument => ReferenceEquals(argument, Type.Missing)))
        {
            // The constructor needs one of the parts left to it: put them back, or name the one the file does not hold.
            for (int i = 0; i < count; i++)
            {
                if (ReferenceEquals(arguments[i], Type.Missing) && saved[i] is SavedReference part
                    && TryRestorePart(part, parameters[i].ParameterType, $"{type.Name.Split('`')[0]}'s {names[i]}", out object? restored))
                    arguments[i] = restored;
            }

            built = Invoke(constructor, (object?[])arguments.Clone());
        }

        bool rebuild = false;
        var masked = new List<MaskedOptimizer>();
        try
        {
            for (int i = 0; i < count; i++)
            {
                if (!ReferenceEquals(arguments[i], Type.Missing)) continue;
                string path = $"{type.Name.Split('`')[0]}'s {names[i]}";
                object? current;
                if (HoldsParts(saved[i]))
                {
                    TryReadMember(type, members[i], built, out current);
                    if (Matches(saved[i], current)) continue;
                    arguments[i] = Restore(saved[i], parameters[i].ParameterType, path);
                    rebuild = true;
                    continue;
                }

                if (saved[i] is not SavedReference component) continue;
                // Checked once the weights are loaded. A network inside another one has no load of its own to wait for.
                if (t_restoredModels == 0 && NamesWeights(component) && IsNetwork(type))
                {
                    masked.Add(new MaskedOptimizer(members[i], component, parameters[i].ParameterType, path));
                    continue;
                }

                TryReadMember(type, members[i], built, out current);
                if (Matches(component, current)) continue;
                if (!TryRestorePart(component, parameters[i].ParameterType, path, out object? restored)) continue;
                arguments[i] = restored;
                rebuild = true;
            }
        }
        catch
        {
            (built as IDisposable)?.Dispose();
            throw;
        }

        if (!rebuild) return AwaitWeights(built, masked);
        (built as IDisposable)?.Dispose();
        // The first instance owns the objects it was given, so the second is given its own.
        foreach (var value in saved) ClearRestored(value);

        for (int i = 0; i < count; i++)
        {
            if (!ReferenceEquals(arguments[i], Type.Missing)
                && saved[i] is List<object?> or List<KeyValuePair<string, object?>> or SavedReference { Kind: SavedValueKind.Options or SavedValueKind.Architecture or SavedValueKind.Optimizer
                    or SavedValueKind.Model or SavedValueKind.ModelWithWeights or SavedValueKind.PartWithWeights })
                arguments[i] = Restore(saved[i], parameters[i].ParameterType, names[i]);
        }

        return AwaitWeights(Invoke(constructor, arguments), masked);
    }

    private static void ClearRestored(object? value)
    {
        switch (value)
        {
            case SavedReference reference:
                reference.Restored = null;
                foreach (var pair in reference.Properties) ClearRestored(pair.Value);
                foreach (var pair in reference.Hidden) ClearRestored(pair.Value);
                break;
            case List<object?> values:
                foreach (var item in values) ClearRestored(item);
                break;
            case List<KeyValuePair<string, object?>> pairs:
                foreach (var pair in pairs) ClearRestored(pair.Value);
                break;
        }
    }

    /// <summary>A saved optimizer whose masks have an entry for every weight, so only the network's own can be the same.</summary>
    private sealed class MaskedOptimizer
    {
        public MaskedOptimizer(string member, SavedReference saved, Type target, string path, bool scheduleOnly = false)
        {
            Member = member;
            Saved = saved;
            Target = target;
            Path = path;
            ScheduleOnly = scheduleOnly;
        }

        public string Member { get; }

        public SavedReference Saved { get; }

        public Type Target { get; }

        public string Path { get; }

        public bool ScheduleOnly { get; }
    }

    // Networks built from a file whose optimizers are still to be compared, until their weights are loaded.
    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<object, List<MaskedOptimizer>> s_awaitingWeights = new();

    private static object AwaitWeights(object built, List<MaskedOptimizer> masked)
    {
        if (masked.Count > 0) s_awaitingWeights.Add(built, masked);
        return built;
    }

    /// <summary>
    /// Stages any masked optimizers recorded in <see cref="ModelStateEnvelope.ConstructionEntry"/> so that a network
    /// deserialized directly into a factory-built instance (such as <see cref="AiDotNet.Models.Results.AiModelResult{T,TInput,TOutput}.LoadModel"/>)
    /// restores its saved learning-rate schedule just like <see cref="ReadConstruction"/> does.
    /// </summary>
    internal static Action StageMaskedOptimizers(object model, BinaryReader reader)
    {
        if (t_restoredModels > 0 || !IsNetwork(model.GetType()) || s_awaitingWeights.TryGetValue(model, out _))
            return () => { };

        if (reader.BaseStream.Position >= reader.BaseStream.Length) return () => { };
        byte format = reader.ReadByte();
        if (format != ConstructionFormat || reader.BaseStream.Length - reader.BaseStream.Position < sizeof(int))
            return () => { };

        int count = reader.ReadInt32();
        if (count <= 0 || count > (reader.BaseStream.Length - reader.BaseStream.Position) / 3)
            return () => { };

        var masked = new List<MaskedOptimizer>();
        string typeShort = model.GetType().Name.Split('`')[0];
        var outer = t_readNetworks;
        t_readNetworks = null;
        try
        {
            for (int i = 0; i < count; i++)
            {
                string name = reader.ReadString();
                string member = reader.ReadString();
                object? saved = ReadSavedValue(reader);
                if (saved is SavedReference component && NamesWeights(component))
                    masked.Add(new MaskedOptimizer(member, component, typeof(object), $"{typeShort}'s {name}", scheduleOnly: true));
            }
        }
        finally
        {
            t_readNetworks = outer;
        }

        if (masked.Count == 0) return () => { };
        return () =>
        {
            if (!s_awaitingWeights.TryGetValue(model, out _))
                s_awaitingWeights.Add(model, masked);
        };
    }

    private static bool IsNetwork(Type type)
    {
        for (var current = type; current is not null; current = current.BaseType)
        {
            if (current.IsGenericType && current.GetGenericTypeDefinition() == typeof(AiDotNet.NeuralNetworks.NeuralNetworkBase<>)) return true;
        }

        return false;
    }

    /// <summary>Whether a saved optimizer has a list with an entry per weight, which the file only has the digest of.</summary>
    private static bool NamesWeights(SavedReference saved)
        => saved.Kind == SavedValueKind.Optimizer && saved.Properties[0].Value is SavedReference settings
            && settings.Properties.Any(property => property.Value is SavedReference { Kind: SavedValueKind.Digest });

    /// <summary>
    /// Gives a network that <see cref="ReadConstruction"/> built, and whose weights are loaded now, the optimizer it was
    /// saved with: its own, compared with the saved one, with the saved learning-rate schedule.
    /// </summary>
    /// <param name="model">The loaded network.</param>
    /// <param name="createOptimizer">Returns the optimizer the network trains with, creating its default if there is none.</param>
    /// <param name="onUndo">Takes what puts a replaced schedule back, for a load that is rejected after all.</param>
    /// <remarks>
    /// The masks belong to the network's tensors, which loading can replace, so an optimizer the network creates on first
    /// use is not created before. The comparison stays due until <see cref="AcceptMaskedOptimizers"/>, so a file that was
    /// refused is refused again.
    /// </remarks>
    /// <exception cref="InvalidOperationException">The network was saved with an optimizer other than its own.</exception>
    internal static void RestoreMaskedOptimizers(object model, Func<object?> createOptimizer, Action<Action> onUndo)
    {
        if (!s_awaitingWeights.TryGetValue(model, out var waiting)) return;
        foreach (var part in waiting)
        {
            TryReadMember(model.GetType(), part.Member, model, out object? optimizer);
            optimizer ??= createOptimizer();
            if (part.ScheduleOnly)
            {
                if (optimizer is not null && string.Equals(SavedTypeName(optimizer.GetType()), part.Saved.TypeName, StringComparison.Ordinal))
                    RestoreSchedule(part, optimizer, onUndo);
                continue;
            }

            if (optimizer is null || !MatchesOptimizer(part.Saved, optimizer, exceptSchedule: true))
            {
                // Names the setting that a file cannot hold.
                Restore(part.Saved, part.Target, part.Path);
                throw NotHeld(part.Path, part.Saved.TypeName.Split(',')[0]);
            }

            RestoreSchedule(part, optimizer, onUndo);
        }
    }

    /// <summary>Whether <paramref name="model"/> has staged masked optimizers awaiting weight restoration.</summary>
    internal static bool HasAwaitingMaskedOptimizers(object model) => s_awaitingWeights.TryGetValue(model, out _);

    /// <summary>Ends the wait that <see cref="RestoreMaskedOptimizers"/> served, once the whole load has succeeded.</summary>
    internal static void AcceptMaskedOptimizers(object model) => s_awaitingWeights.Remove(model);

    /// <summary>
    /// Removes a schedule-only wait staged during a load that was subsequently rejected, while preserving
    /// full construction waits recorded by <see cref="ReadConstruction"/> so a refused file stays refused.
    /// </summary>
    internal static void RejectStagedMaskedOptimizers(object model)
    {
        if (s_awaitingWeights.TryGetValue(model, out var waiting) && waiting.All(part => part.ScheduleOnly))
            s_awaitingWeights.Remove(model);
    }

    private const string ScheduleSetting = "LearningRateScheduler";

    private static void RestoreSchedule(MaskedOptimizer part, object optimizer, Action<Action> onUndo)
    {
        var settings = (SavedReference?)part.Saved.Properties[0].Value;
        var saved = settings?.Properties.Where(property => property.Key == ScheduleSetting).ToList();
        if (saved is not { Count: 1 } || OptimizerOptions(optimizer) is not { } options) return;
        if (options.GetType().GetProperty(ScheduleSetting) is not { } own) return;
        if (saved[0].Value is null && own.GetValue(options) is null) return;

        // Also when the settings match: the network's own schedule is at its start, the saved one where training left it.
        object? schedule = Restore(saved[0].Value, own.PropertyType, $"{part.Path}'s options.{ScheduleSetting}");
        if (optimizer is not AiDotNet.Optimizers.ISavedScheduleReceiver receiver)
            throw NotHeld($"{part.Path}'s options.{ScheduleSetting}", own.PropertyType.Name);
        receiver.ReceiveSavedSchedule(schedule as AiDotNet.LearningRateSchedulers.ILearningRateScheduler, onUndo);
    }

    /// <summary>Whether a saved list has parts, such as transformer blocks, that the constructor usually makes itself.</summary>
    private static bool HoldsParts(object? saved)
        => saved is List<object?> items && items.Exists(item => item is SavedReference { Kind: SavedValueKind.Component or SavedValueKind.Unsaved });

    /// <summary>Reads what a construction record says of every argument, or returns null when it names no constructor.</summary>
    private static (string[] Names, string[] Members, object?[] Saved)? ReadArguments(BinaryReader reader, Type type)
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
        var outer = t_readNetworks;
        t_readNetworks = null;
        try
        {
            for (int i = 0; i < count; i++)
            {
                names[i] = reader.ReadString();
                members[i] = reader.ReadString();
                saved[i] = ReadSavedValue(reader);
            }
        }
        finally
        {
            t_readNetworks = outer;
        }

        return (names, members, saved);
    }

    private static object Invoke(ConstructorInfo constructor, object?[] arguments)
    {
        // The saved state supplies the weights, so the constructor must not read published ones.
        bool rebuilding = s_isRebuildingModel;
        s_isRebuildingModel = true;
        try
        {
            // Invoke writes the default values over Type.Missing, and the caller still has to know which were left out. A loss or
            // an optimizer without a default value is left out as null.
            var given = constructor.GetParameters().Select((parameter, i) =>
                ReferenceEquals(arguments[i], Type.Missing) && !parameter.HasDefaultValue ? null : arguments[i]).ToArray();
            return constructor.Invoke(BindingFlags.OptionalParamBinding, binder: null, given, culture: null);
        }
        catch (TargetInvocationException ex) when (ex.InnerException is { } inner)
        {
            throw new InvalidOperationException(
                $"{constructor.DeclaringType?.Name} could not be built again from its saved configuration: {inner.Message}", inner);
        }
        finally
        {
            s_isRebuildingModel = rebuilding;
        }
    }

    private static object? ReadSavedValue(BinaryReader reader, int depth = 0)
    {
        if (depth >= MaxSavedValueDepth)
            throw new InvalidDataException($"A construction record nests values more than {MaxSavedValueDepth} levels deep.");
        var kind = (SavedValueKind)reader.ReadByte();
        switch (kind)
        {
            case SavedValueKind.Null: return null;
            case SavedValueKind.Default: return Type.Missing;
            case SavedValueKind.Boolean: return reader.ReadBoolean();
            case SavedValueKind.Integer: return reader.ReadInt64();
            case SavedValueKind.Number: return reader.ReadDouble();
            case SavedValueKind.Text: return reader.ReadString();
            case SavedValueKind.Bytes:
            {
                int length = ReadCount(reader);
                var bytes = reader.ReadBytes(length);
                return bytes.Length == length ? bytes : throw new InvalidDataException("A construction record ends inside its bytes.");
            }
            case SavedValueKind.Sequence:
            {
                int count = ReadCount(reader);
                var items = new List<object?>();
                for (int i = 0; i < count; i++) items.Add(ReadSavedValue(reader, depth + 1));
                return items;
            }
            case SavedValueKind.Map:
            {
                int count = ReadCount(reader);
                var pairs = new List<KeyValuePair<string, object?>>();
                for (int i = 0; i < count; i++)
                {
                    string key = reader.ReadString();
                    pairs.Add(new KeyValuePair<string, object?>(key, ReadSavedValue(reader, depth + 1)));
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
            case SavedValueKind.Tensor:
            {
                var tensor = new SavedReference(kind, reader.ReadString());
                tensor.Dimensions = new int[ReadCount(reader)];
                long length = 1;
                for (int i = 0; i < tensor.Dimensions.Length; i++) length = checked(length * (tensor.Dimensions[i] = ReadCount(reader)));
                if (length * sizeof(double) > reader.BaseStream.Length - reader.BaseStream.Position)
                    throw new InvalidDataException("A construction record ends inside its tensor.");
                tensor.Values = new double[length];
                for (int i = 0; i < tensor.Values.Length; i++) tensor.Values[i] = reader.ReadDouble();
                return tensor;
            }
            case SavedValueKind.Model:
            {
                var model = new SavedReference(kind, reader.ReadString());
                int length = ReadCount(reader);
                model.Descriptor = reader.ReadBytes(length);
                return model.Descriptor.Length == length ? model : throw new InvalidDataException("A construction record ends inside a network.");
            }
            case SavedValueKind.ModelWithWeights: return ReadModelWithWeights(reader);
            case SavedValueKind.SameModel: return ReadSameModel(reader);
            case SavedValueKind.PartWithWeights: return ReadPartWithWeights(reader);
            case SavedValueKind.Tokenizer: return new SavedReference(kind, reader.ReadString()) { Descriptor = ReadBlock(reader) };
            case SavedValueKind.Options:
            {
                var options = new SavedReference(kind, reader.ReadString());
                int count = ReadCount(reader);
                for (int i = 0; i < count; i++)
                {
                    string name = reader.ReadString();
                    options.Properties.Add(new KeyValuePair<string, object?>(name, ReadSavedValue(reader, depth + 1)));
                }

                int hidden = ReadCount(reader);
                for (int i = 0; i < hidden; i++)
                {
                    string name = reader.ReadString();
                    options.Hidden.Add(new KeyValuePair<string, object?>(name, ReadSavedValue(reader, depth + 1)));
                }

                return options;
            }
            case SavedValueKind.Component:
            {
                var component = new SavedReference(kind, reader.ReadString());
                int count = ReadCount(reader);
                for (int i = 0; i < count; i++)
                {
                    string name = reader.ReadString();
                    component.Properties.Add(new KeyValuePair<string, object?>(name, ReadSavedValue(reader, depth + 1)));
                }

                return component;
            }
            case SavedValueKind.Optimizer:
            {
                var optimizer = new SavedReference(kind, reader.ReadString());
                optimizer.Properties.Add(new KeyValuePair<string, object?>("options", ReadSavedValue(reader, depth + 1)));
                return optimizer;
            }
            case SavedValueKind.Digest:
            {
                var digest = new SavedReference(kind, reader.ReadString());
                digest.Descriptor = reader.ReadBytes(ReadCount(reader));
                return digest;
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
            case List<object?> values when TupleFields(bare) is { } fields:
                return fields.Length == values.Count
                    ? Activator.CreateInstance(bare, values.Select((value, i) => Restore(value, fields[i].FieldType, path)).ToArray())
                    : throw new InvalidOperationException($"{path} was saved as {values.Count} values and is a {bare.Name} now.");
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
            case SavedReference { Kind: SavedValueKind.Tensor } tensor:
                return RestoreTensor(tensor, bare, path);
            case SavedReference { Kind: SavedValueKind.Model } model:
                return RestoreModel(model, bare, path);
            case SavedReference { Kind: SavedValueKind.ModelWithWeights } network:
                return RestoreModelWithWeights(network, bare, path);
            case SavedReference { Kind: SavedValueKind.PartWithWeights } part:
                return RestorePart(part, bare, path);
            case SavedReference { Kind: SavedValueKind.Tokenizer } tokenizer:
                return AiDotNet.Tokenization.TokenizerState.FromBytes(tokenizer.Descriptor).ToTokenizer();
            case SavedReference component:
                return CreateComponent(component, bare, path);
            default:
                if (bare.IsInstanceOfType(saved)) return saved;
                if (saved is string json && bare == typeof(Newtonsoft.Json.Linq.JObject)) return Newtonsoft.Json.Linq.JObject.Parse(json);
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
        object options = CreateWithDefaults(type) ?? CreateWithSavedValues(type, saved, path)
            ?? throw new InvalidOperationException($"{path} is a {type.Name}, which cannot be created without arguments.");
        void RestoreHidden()
        {
            foreach (var hidden in saved.Hidden)
            {
                // Older files hold it.
                if (hidden.Key == CacheOwnership) continue;
                if (type.GetProperty(hidden.Key, BindingFlags.Instance | BindingFlags.NonPublic) is not { CanWrite: true } property) continue;
                object? current = property.GetValue(options);
                // A constructor that sets it again leaves nothing missing.
                if (Matches(hidden.Value, current) || (current is not null && hidden.Value is SavedReference { Kind: SavedValueKind.Unsaved })) continue;
                property.SetValue(options, Restore(hidden.Value, property.PropertyType, $"{path}.{hidden.Key}"));
            }
        }

        RestoreHidden();

        var entries = CloneRegistry.GetPlan(type).Entries.ToDictionary(entry => entry.Property.Name, StringComparer.Ordinal);
        var pending = new List<(ClonePlanEntry Entry, object? Value)>();
        foreach (var property in saved.Properties)
        {
            // A setting this version no longer has cannot change what this version computes.
            if (!entries.TryGetValue(property.Key, out var entry)) continue;
            string propertyPath = $"{path}.{property.Key}";
            object? value = property.Value;
            if (value is SavedReference { Kind: SavedValueKind.Component or SavedValueKind.Unsaved or SavedValueKind.Digest } component)
            {
                if (Matches(component, entry.Property.GetValue(options))) continue;
                if (!TryRestorePart(component, entry.Property.PropertyType, propertyPath, out value)) continue;
            }
            else
            {
                value = Restore(value, entry.Property.PropertyType, propertyPath);
            }

            pending.Add((entry, value));
        }

        Assign(type, options, pending);
        // A public setter can change a hidden setting, such as whether the caller chose the value.
        RestoreHidden();
        // Files from before this setting was saved hold SAC agents that ignored the interval and moved their targets on
        // every update; they go on doing so.
        const string intervalIsSet = nameof(TradingAgentOptions<double>.TargetUpdateFrequencyIsSet);
        if (saved.Hidden.All(hidden => hidden.Key != intervalIsSet))
            type.GetProperty(intervalIsSet, BindingFlags.Instance | BindingFlags.NonPublic)?.SetValue(options, false);
        return options;
    }

    /// <summary>Whether <paramref name="current"/>, which a constructor built, is what was saved.</summary>
    private static bool Matches(object? saved, object? current)
    {
        if (saved is null || ReferenceEquals(saved, Type.Missing)) return current is null;
        if (current is null) return false;
        var type = current.GetType();
        switch (saved)
        {
            case SavedReference { Kind: SavedValueKind.Unsaved or SavedValueKind.ModelWithWeights
                or SavedValueKind.PartWithWeights }:
                return false;
            case SavedReference { Kind: SavedValueKind.Architecture }:
                return true;
            case SavedReference reference:
                if (!string.Equals(SavedTypeName(type), reference.TypeName, StringComparison.Ordinal)) return false;
                if (reference.Kind == SavedValueKind.Tensor)
                    return TensorValues(current) is { } tensor && tensor.Dimensions.SequenceEqual(reference.Dimensions) && tensor.Values.SequenceEqual(reference.Values);
                if (reference.Kind == SavedValueKind.Tokenizer)
                    return AiDotNet.Tokenization.TokenizerState.Record((AiDotNet.Tokenization.Interfaces.ITokenizer)current).ToBytes()
                        .SequenceEqual(reference.Descriptor);
                if (reference.Kind == SavedValueKind.Digest)
                    return Digest(current) is { } digest && digest.SequenceEqual(reference.Descriptor);
                if (reference.Kind == SavedValueKind.Model)
                    return NestedConstruction(current) is { } construction && construction.SequenceEqual(reference.Descriptor);
                if (reference.Kind == SavedValueKind.Optimizer) return MatchesOptimizer(reference, current);

                if (reference.Kind == SavedValueKind.Options)
                {
                    var entries = CloneRegistry.GetPlan(type).Entries.ToDictionary(entry => entry.Property.Name, StringComparer.Ordinal);
                    return reference.Properties.All(property => !entries.TryGetValue(property.Key, out var entry)
                        || Matches(property.Value, entry.Property.GetValue(current)))
                        && reference.Hidden.All(hidden => hidden.Key == CacheOwnership || type.GetProperty(hidden.Key, BindingFlags.Instance | BindingFlags.NonPublic) is not { } own
                            || (hidden.Value is SavedReference { Kind: SavedValueKind.Unsaved } ? own.GetValue(current) is not null
                                : Matches(hidden.Value, own.GetValue(current))));
                }

                // A schedule's changing fields say how far training or sampling got; the copy a constructor builds starts over, as a
                // clone's does.
                bool settingsOnly = typeof(AiDotNet.LearningRateSchedulers.ILearningRateScheduler).IsAssignableFrom(type)
                    || type.GetInterfaces().Any(face => face.IsGenericType && face.GetGenericTypeDefinition() == typeof(INoiseScheduler<>));
                var changing = settingsOnly
                    ? new HashSet<string>(ScalarFields(type).Where(field => !field.IsInitOnly).Select(field => field.Name), StringComparer.Ordinal)
                    : new HashSet<string>(StringComparer.Ordinal);
                if (t_diffusionFile && IsWeightSource(type))
                {
                    // The weights are in the payload, which checks how many there are. A seed, or a field that changes while the
                    // part runs, says nothing about what it computes.
                    changing.UnionWith(InstanceFields(type).Where(field => !field.IsInitOnly
                        || field.Name.IndexOf("seed", StringComparison.OrdinalIgnoreCase) >= 0).Select(field => field.Name));
                    changing.Add("ParameterCount");
                }

                var values = ComponentValues(current);
                var held = SavedSettings(reference, type);
                return values.Count == held.Count && values.Zip(held, (value, saving) =>
                    value.Name == saving.Key && (changing.Contains(value.Name) || Matches(saving.Value, value.Value))).All(same => same);
            case byte[] bytes:
                return current is byte[] own && bytes.SequenceEqual(own);
            case List<object?> parts when TupleFields(type) is { } fields:
                return parts.Count == fields.Length && parts.Zip(fields, (value, field) => Matches(value, field.GetValue(current))).All(same => same);
            case List<object?> items:
                return current is IList list && list.Count == items.Count && items.Zip(list.Cast<object?>(), Matches).All(same => same);
            case List<KeyValuePair<string, object?>> pairs:
                return current is IDictionary map && map.Count == pairs.Count
                    && pairs.All(pair => map.Contains(pair.Key) && Matches(pair.Value, map[pair.Key]));
            case string json when current is Newtonsoft.Json.Linq.JObject settings:
                return Newtonsoft.Json.Linq.JToken.DeepEquals(settings, Newtonsoft.Json.Linq.JObject.Parse(json));
            default:
                return Equals(current, Restore(saved, type, type.Name));
        }
    }

    /// <summary>Whether <paramref name="current"/> is an optimizer of the saved type and settings.</summary>
    private static bool MatchesOptimizer(SavedReference saved, object current, bool exceptSchedule = false)
        // A list of weights in an optimizer's settings names the network's own, which the constructor lists again.
        => string.Equals(SavedTypeName(current.GetType()), saved.TypeName, StringComparison.Ordinal)
            && saved.Properties[0].Value is SavedReference settings && OptimizerOptions(current) is { } options
            && string.Equals(SavedTypeName(options.GetType()), settings.TypeName, StringComparison.Ordinal)
            && settings.Properties.All(property => (exceptSchedule && property.Key == ScheduleSetting)
                || options.GetType().GetProperty(property.Key) is not { } own
                || (property.Value is SavedReference { Kind: SavedValueKind.Unsaved } && IsWeightList(own.PropertyType)
                    ? own.GetValue(options) is not null
                    : Matches(property.Value, own.GetValue(options))));

    private static bool IsWeightList(Type type)
        => type.IsGenericType && type.GetGenericArguments() is { Length: 1 } arguments
            && arguments[0].IsGenericType && arguments[0].GetGenericTypeDefinition() == typeof(Tensor<>);

    private static object CreateComponent(SavedReference saved, Type target, string path)
    {
        if (saved.Kind == SavedValueKind.Component)
        {
            var type = ResolveSavedType(saved, target, path);
            object? created = CreateWithDefaults(type);
            // Matches leaves out how far a schedule got, so a new one can still be at another step.
            if (created is not null and not AiDotNet.LearningRateSchedulers.ILearningRateScheduler && Matches(saved, created)) return created;

            // Fields that hold everything the object computes with can be put back exactly. One that also holds an
            // object derived from them cannot: that object would describe the defaults, or be missing.
            var all = SettingFields(type).ToList();
            var fields = new List<FieldInfo>();
            var settings = SavedSettings(saved, type);
            foreach (var property in settings)
            {
                int next = fields.Count == 0 ? 0 : all.IndexOf(fields[fields.Count - 1]) + 1;
                if (all.Skip(next).FirstOrDefault(field => field.Name == property.Key) is not { } found) break;
                fields.Add(found);
            }

            bool complete = fields.Count == settings.Count && all.All(field => fields.Contains(field)
                || (created is not null && (typeof(IEngine).IsAssignableFrom(field.FieldType)
                    || (field.FieldType.IsGenericType && field.FieldType.GetGenericTypeDefinition() == typeof(INumericOperations<>)))));
            if (complete)
            {
#if AIDN_LEGACY_TFM
                created ??= System.Runtime.Serialization.FormatterServices.GetUninitializedObject(type);
#else
                created ??= System.Runtime.CompilerServices.RuntimeHelpers.GetUninitializedObject(type);
#endif
                for (int i = 0; i < fields.Count; i++)
                    fields[i].SetValue(created, Restore(settings[i].Value, fields[i].FieldType, path));
                return created;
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

    /// <summary>Calls the constructor whose required parameters are all named after plain settings the file holds, or returns null.</summary>
    private static object? CreateWithSavedValues(Type type, SavedReference saved, string path)
    {
        if (type.IsAbstract) return null;
        var values = saved.Properties.Where(property => property.Value is not SavedReference)
            .ToDictionary(property => property.Key, property => property.Value, StringComparer.OrdinalIgnoreCase);
        var constructor = type.GetConstructors(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance)
            .Where(c => c.GetParameters().All(parameter => parameter.HasDefaultValue || (parameter.Name is { } name && values.ContainsKey(name))))
            .OrderBy(c => c.GetParameters().Length)
            .FirstOrDefault();
        return constructor?.Invoke(BindingFlags.OptionalParamBinding, null,
            constructor.GetParameters().Select(parameter => parameter.Name is { } name && values.TryGetValue(name, out object? value)
                ? Restore(value, parameter.ParameterType, $"{path}.{name}")
                : Type.Missing).ToArray(), null);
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
