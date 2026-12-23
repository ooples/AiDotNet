using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Reflection;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Serialization;

/// <summary>
/// Writes the position of a random generator in its number sequence so that every .NET runtime can read it, and puts a
/// generator back at that position.
/// </summary>
/// <remarks>
/// <para>
/// <see cref="Random"/> has no public state, and its private fields differ between .NET Framework, .NET 5, .NET 8 and
/// .NET 10. The generator behind a seeded or derived <see cref="Random"/> is the same on all of them, though: a table of
/// 56 numbers and two positions in it. That is what is written, so such a generator continues with the same numbers on
/// every runtime. Files written before this format hold the private fields of the runtime that wrote them; the known
/// layouts of those runtimes are read too.
/// </para>
/// <para>
/// A state that this runtime cannot continue (an unseeded <see cref="Random"/> of a newer runtime on .NET Framework, or an
/// unknown layout) does not stop a model from loading. The generator is then restarted from a seed computed from the saved
/// state, so that loading one file twice gives the same numbers, and a warning says so.
/// </para>
/// </remarks>
internal static class RandomGeneratorState
{
    // Takes the place of the generator's name that starts an older state.
    private const string Marker = "AiDotNet.RandomGeneratorState:1";
    private const int TableLength = 56;

    private const string LockedRandomName = "AiDotNet.Tensors.Helpers.LockedRandom";
    private const string SecureRandomName = "AiDotNet.Tensors.Helpers.SecureSeededRandom";
    private const string SystemRandomName = "System.Random";

    private const BindingFlags Declared =
        BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly;

    // Written to files: do not renumber.
    private enum Sequence : byte
    {
        None = 0,
        Table = 1,
        Seed = 2,
        FourWords = 3,
        Unknown = 4
    }

    // Written to files: do not renumber.
    private enum OwnState : byte
    {
        None = 0,
        HashCounter = 1,
        Fields = 2
    }

    /// <summary>The state <see cref="Random"/> itself keeps, independent of how a runtime stores it.</summary>
    private sealed class SequenceState
    {
        internal Sequence Kind { get; set; }
        internal int[] Table { get; set; } = [];
        internal int Next { get; set; }
        internal int NextP { get; set; }

        /// <summary>The seed of a generator that has not drawn a number yet; some runtimes fill the table only then.</summary>
        internal int Seed { get; set; }
        internal ulong[] Words { get; set; } = [];
    }

    /// <summary>The state of a <see cref="SecureSeededRandom"/>.</summary>
    private sealed class HashCounterState
    {
        internal byte[] SeedBytes { get; set; } = [];
        internal byte[] Buffer { get; set; } = [];
        internal int BufferPosition { get; set; }
        internal ulong Counter { get; set; }
    }

    internal static void Write(BinaryWriter writer, Random random)
    {
        Type type = random.GetType();
        string typeName = type.FullName ?? type.Name;
        writer.Write(Marker);
        writer.Write(typeName);

        if (random is SecureSeededRandom && GetHashCounter(random) is { } counter)
        {
            // Never draws from the base class, so its state there means nothing.
            writer.Write((byte)Sequence.None);
            writer.Write((byte)OwnState.HashCounter);
            WriteBytes(writer, counter.SeedBytes);
            WriteBytes(writer, counter.Buffer);
            writer.Write(counter.BufferPosition);
            writer.Write(counter.Counter);
            return;
        }

        SequenceState sequence = GetSequence(random);
        writer.Write((byte)sequence.Kind);
        switch (sequence.Kind)
        {
            case Sequence.Table:
                writer.Write(sequence.Next);
                writer.Write(sequence.NextP);
                foreach (int number in sequence.Table) writer.Write(number);
                break;
            case Sequence.Seed:
                writer.Write(sequence.Seed);
                break;
            case Sequence.FourWords:
                foreach (ulong word in sequence.Words) writer.Write(word);
                break;
            case Sequence.Unknown:
                // A runtime this version does not know. Its own fields still continue the sequence on that runtime.
                WriteFields(writer, random, GetStateFields(type), depth: 0, new HashSet<object>(ReferenceComparer.Instance) { random });
                return;
        }

        FieldInfo[] own = OwnFields(type);
        if (own.Length == 0 || typeName == LockedRandomName)
        {
            writer.Write((byte)OwnState.None); // LockedRandom adds only its lock.
            return;
        }

        writer.Write((byte)OwnState.Fields);
        WriteFields(writer, random, own, depth: 0, new HashSet<object>(ReferenceComparer.Instance) { random });
    }

    /// <summary>Puts <paramref name="random"/> at the saved position.</summary>
    internal static void Read(BinaryReader reader, Random random, string name)
    {
        byte[] state = ReadRest(reader);
        using var source = Reader(state);
        string savedType = ReadTypeName(source, name, out bool current);
        string runtimeType = random.GetType().FullName ?? random.GetType().Name;
        if (!string.Equals(savedType, runtimeType, StringComparison.Ordinal))
        {
            throw new InvalidDataException(
                $"State '{name}' saved random runtime type '{savedType}', but this runtime constructed '{runtimeType}'.");
        }

        Restore(source, state, random, savedType, name, current);
    }

    /// <summary>Creates a generator at the saved position. Only the kinds <see cref="RandomHelper"/> and .NET make are created.</summary>
    internal static Random ReadNew(BinaryReader reader, string name)
    {
        byte[] state = ReadRest(reader);
        using var source = Reader(state);
        string savedType = ReadTypeName(source, name, out bool current);
        Random random = savedType switch
        {
            LockedRandomName => RandomHelper.CreateSeededRandom(0),
            SecureRandomName => RandomHelper.CreateSecureSeededRandom(0),
            SystemRandomName => new Random(0),
            _ => throw new InvalidDataException(
                $"State '{name}' does not match a random implementation produced by RandomHelper: '{savedType}'.")
        };
        Restore(source, state, random, savedType, name, current);
        return random;
    }

    private static void Restore(BinaryReader reader, byte[] state, Random random, string savedType, string name, bool current)
    {
        bool continues;
        try
        {
            continues = current
                ? RestoreCurrent(reader, random, name)
                : RestoreOlder(reader, state, random, savedType, name);
        }
        catch (EndOfStreamException ex)
        {
            throw new InvalidDataException($"State '{name}' contains a random-generator state that is cut off.", ex);
        }

        if (continues) return;

        Restart(random, StableSeed(state));
        bool known = savedType is LockedRandomName or SecureRandomName or SystemRandomName;
        Trace.TraceWarning(
            $"The random generator '{name}' ({savedType}) was saved in a form that this .NET runtime cannot continue. "
            + (known
                ? "It was restarted from a seed computed from the saved state"
                : "Its System.Random part was restarted from a seed computed from the saved state, and its own fields may keep "
                    + "the values its model gave it")
            + ", so it draws other numbers than it would have where it was saved. The model's other saved values are not affected.");
    }

    private static bool RestoreCurrent(BinaryReader reader, Random random, string name)
    {
        var kind = (Sequence)reader.ReadByte();
        var sequence = new SequenceState { Kind = kind };
        switch (kind)
        {
            case Sequence.None:
                break;
            case Sequence.Table:
                sequence.Next = reader.ReadInt32();
                sequence.NextP = reader.ReadInt32();
                sequence.Table = ReadArray(TableLength, reader.ReadInt32);
                break;
            case Sequence.Seed:
                sequence.Seed = reader.ReadInt32();
                break;
            case Sequence.FourWords:
                sequence.Words = ReadArray(4, reader.ReadUInt64);
                break;
            case Sequence.Unknown:
                return TryReadFields(reader, random, GetStateFields(random.GetType()), name);
            default:
                throw new InvalidDataException($"State '{name}' contains an unknown random-generator state ({(byte)kind}).");
        }

        var own = (OwnState)reader.ReadByte();
        switch (own)
        {
            case OwnState.None:
                break;
            case OwnState.HashCounter:
                SetHashCounter(random, new HashCounterState
                {
                    SeedBytes = ReadBytes(reader, name),
                    Buffer = ReadBytes(reader, name),
                    BufferPosition = reader.ReadInt32(),
                    Counter = reader.ReadUInt64()
                }, name);
                break;
            case OwnState.Fields:
                if (!TryReadFields(reader, random, OwnFields(random.GetType()), name)) return false;
                break;
            default:
                throw new InvalidDataException($"State '{name}' contains an unknown random-generator state ({(byte)own}).");
        }

        return kind == Sequence.None || SetSequence(random, sequence, name);
    }

    // Before this format a state was the private fields of the generator, as the runtime that saved it had them.
    private static bool RestoreOlder(BinaryReader reader, byte[] state, Random random, string savedType, string name)
    {
        if (savedType is not (LockedRandomName or SecureRandomName or SystemRandomName))
        {
            // Somebody's own generator: only its own code knows what its fields mean.
            using var whole = Reader(state);
            whole.ReadString();
            return TryReadFields(whole, random, GetStateFields(random.GetType()), name);
        }

        var values = new Dictionary<string, object>(StringComparer.Ordinal);
        if (!OlderFields.TryRead(reader, values)) return false;

        if (savedType == SecureRandomName)
        {
            if (!values.TryGetValue("_seedBytes", out var seed) || !values.TryGetValue("_buffer", out var buffer)
                || !values.TryGetValue("_bufferPos", out var position) || !values.TryGetValue("_counter", out var count))
                return false;
            SetHashCounter(random, new HashCounterState
            {
                SeedBytes = (byte[])seed,
                Buffer = (byte[])buffer,
                BufferPosition = (int)position,
                Counter = (ulong)count
            }, name);
            return true;
        }

        var sequence = new SequenceState();
        if (Value("_seedArray", "SeedArray") is int[] table && Value("_inext", "inext") is int next
            && Value("_inextp", "inextp") is int nextP)
        {
            sequence.Kind = Sequence.Table;
            sequence.Table = table;
            sequence.Next = next;
            sequence.NextP = nextP;
        }
        else if (Value("_seed", "_seed") is int seedValue)
        {
            sequence.Kind = Sequence.Seed;
            sequence.Seed = seedValue;
        }
        else if (Value("_s0", "_s0") is ulong s0 && Value("_s1", "_s1") is ulong s1
            && Value("_s2", "_s2") is ulong s2 && Value("_s3", "_s3") is ulong s3)
        {
            sequence.Kind = Sequence.FourWords;
            sequence.Words = [s0, s1, s2, s3];
        }
        else
        {
            return false;
        }

        return SetSequence(random, sequence, name);

        object? Value(string name1, string name2) =>
            values.TryGetValue(name1, out var value) || values.TryGetValue(name2, out value) ? value : null;
    }

    // False when the saved fields are not the ones this runtime has.
    private static bool TryReadFields(BinaryReader reader, Random random, FieldInfo[] fields, string name)
    {
        try
        {
            ReadFields(reader, random, fields, random.GetType().FullName ?? string.Empty, name, depth: 0);
            return true;
        }
        catch (InvalidDataException)
        {
            return false;
        }
    }

    /// <summary>Reads the fields the known runtimes have. The values are not described in the file, only named.</summary>
    private static class OlderFields
    {
        /// <summary>Reads the fields that follow the generator's name. False when there is one that no known runtime has.</summary>
        internal static bool TryRead(BinaryReader reader, Dictionary<string, object> values, int depth = 0)
        {
            if (depth > 8) return false;
            int count = reader.ReadInt32();
            if (count is < 0 or > 64) return false;
            for (int i = 0; i < count; i++)
            {
                string declaringType = reader.ReadString();
                string field = reader.ReadString();
                switch (field)
                {
                    case "inext" or "inextp" or "_inext" or "_inextp" or "_seed" or "_bufferPos":
                        values[field] = reader.ReadInt32();
                        break;
                    case "_s0" or "_s1" or "_s2" or "_s3" or "_counter":
                        values[field] = reader.ReadUInt64();
                        break;
                    case "SeedArray" or "_seedArray":
                        if (!HasValue(reader)) break; // no number drawn yet
                        if (reader.ReadInt32() != TableLength) return false;
                        values[field] = ReadArray(TableLength, reader.ReadInt32);
                        break;
                    case "_seedBytes" or "_buffer" or "_input":
                        if (!HasValue(reader)) return false;
                        int length = reader.ReadInt32();
                        if (length is < 0 or > 64) return false;
                        values[field] = ReadArray(length, reader.ReadByte);
                        break;
                    case "_sha256":
                        // Everything else of this generator came before it, and it holds nothing but scratch memory.
                        return true;
                    case "_prng":
                        reader.ReadString();
                        if (!TryRead(reader, values, depth + 1)) return false;
                        break;
                    case "_impl" or "_parent":
                        if (!TryReadReference(reader, values, depth)) return false;
                        break;
                    default:
                        if (declaringType != LockedRandomName || !TryReadReference(reader, values, depth)) return false; // its lock
                        break;
                }
            }

            return true;
        }

        private static bool TryReadReference(BinaryReader reader, Dictionary<string, object> values, int depth)
        {
            if (!HasValue(reader)) return true;
            reader.ReadString();
            return TryRead(reader, values, depth + 1);
        }

        // A reference is null, or the object that contains it, or a value that follows.
        private static bool HasValue(BinaryReader reader) => reader.ReadBoolean() && !reader.ReadBoolean();
    }

    private static SequenceState GetSequence(Random random)
    {
        if (RuntimeFields.Table is { } table && RuntimeFields.Next is { } next && RuntimeFields.NextP is { } nextP)
            return ReadTable(random, table, next, nextP) ?? new SequenceState { Kind = Sequence.Unknown };

        if (RuntimeFields.Implementation?.GetValue(random) is not { } implementation)
            return new SequenceState { Kind = Sequence.Unknown };

        Type type = implementation.GetType();
        if (type.GetField("_prng", Declared) is { } prng && prng.GetValue(implementation) is { } generator
            && Find(generator.GetType(), out var innerTable, out var innerNext, out var innerNextP))
        {
            if (ReadTable(generator, innerTable, innerNext, innerNextP) is { } sequence) return sequence;
            if (type.GetField("_seed", Declared)?.GetValue(implementation) is int seed)
                return new SequenceState { Kind = Sequence.Seed, Seed = seed };
        }
        else if (WordFields(type) is { } words)
        {
            return new SequenceState
            {
                Kind = Sequence.FourWords,
                Words = words.Select(field => (ulong)(field.GetValue(implementation) ?? 0UL)).ToArray()
            };
        }

        return new SequenceState { Kind = Sequence.Unknown };
    }

    private static SequenceState? ReadTable(object holder, FieldInfo table, FieldInfo next, FieldInfo nextP) =>
        table.GetValue(holder) is int[] { Length: TableLength } numbers && next.GetValue(holder) is int first
        && nextP.GetValue(holder) is int second
            ? new SequenceState { Kind = Sequence.Table, Table = (int[])numbers.Clone(), Next = first, NextP = second }
            : null;

    /// <summary>False when this runtime has no generator of the saved kind.</summary>
    private static bool SetSequence(Random random, SequenceState sequence, string name)
    {
        if (sequence.Kind == Sequence.Table && (sequence.Next is < 0 or >= TableLength || sequence.NextP is < 0 or >= TableLength))
            throw new InvalidDataException($"State '{name}' contains a random-generator position outside its table.");

        if (RuntimeFields.Table is { } table && RuntimeFields.Next is { } next && RuntimeFields.NextP is { } nextP)
        {
            // A generator that has not drawn yet is one with this seed.
            if (sequence.Kind == Sequence.Seed) sequence = GetSequence(new Random(sequence.Seed));
            if (sequence.Kind != Sequence.Table) return false;
            WriteTable(random, table, next, nextP, sequence);
            return true;
        }

        if (RuntimeFields.Implementation is not { } holder || holder.GetValue(random) is not { } implementation) return false;

        // A plain Random holds one of two generators, depending on whether it was given a seed. Put in the saved one's kind.
        bool words = sequence.Kind == Sequence.FourWords;
        if (WordFields(implementation.GetType()) is not null != words)
        {
            if (random.GetType() != typeof(Random)
                || holder.GetValue(words ? new Random() : new Random(sequence.Seed)) is not { } replacement
                || WordFields(replacement.GetType()) is not null != words)
                return false;
            holder.SetValue(random, replacement);
            implementation = replacement;
        }

        Type type = implementation.GetType();
        if (words)
        {
            var fields = WordFields(type) ?? [];
            for (int i = 0; i < fields.Length; i++) fields[i].SetValue(implementation, sequence.Words[i]);
            return true;
        }

        if (type.GetField("_prng", Declared) is not { } prng || prng.GetValue(implementation) is not { } generator
            || !Find(generator.GetType(), out var innerTable, out var innerNext, out var innerNextP))
            return false;

        if (sequence.Kind == Sequence.Seed)
        {
            // Take the generator .NET makes for the seed; one that fills its table later also needs the seed itself.
            var fresh = GetSequence(new Random(sequence.Seed));
            if (fresh.Kind != Sequence.Table) return false;
            sequence = fresh;
        }

        WriteTable(generator, innerTable, innerNext, innerNextP, sequence);
        prng.SetValue(implementation, generator); // the generator is a struct, so this is a changed copy
        return true;
    }

    private static void WriteTable(object holder, FieldInfo table, FieldInfo next, FieldInfo nextP, SequenceState sequence)
    {
        table.SetValue(holder, (int[])sequence.Table.Clone());
        next.SetValue(holder, sequence.Next);
        nextP.SetValue(holder, sequence.NextP);
    }

    private static void Restart(Random random, int seed)
    {
        // A generator that cannot take a new sequence either stays as its model made it.
        if (random is SecureSeededRandom && GetHashCounter(new SecureSeededRandom(seed)) is { } counter)
            SetHashCounter(random, counter, "restart");
        else
            SetSequence(random, new SequenceState { Kind = Sequence.Seed, Seed = seed }, "restart");
    }

    /// <summary>FNV-1a over the saved bytes: the same on every runtime, unlike <see cref="object.GetHashCode"/>.</summary>
    private static int StableSeed(byte[] state)
    {
        uint hash = 2166136261;
        foreach (byte value in state) hash = unchecked((hash ^ value) * 16777619);
        return (int)(hash & 0x7FFFFFFF);
    }

    private static HashCounterState? GetHashCounter(Random random) =>
        SecureFields.All is { } fields
        && fields[0].GetValue(random) is byte[] seed && fields[1].GetValue(random) is byte[] buffer
        && fields[2].GetValue(random) is int position && fields[3].GetValue(random) is ulong counter
            ? new HashCounterState { SeedBytes = (byte[])seed.Clone(), Buffer = (byte[])buffer.Clone(), BufferPosition = position, Counter = counter }
            : null;

    private static void SetHashCounter(Random random, HashCounterState state, string name)
    {
        if (SecureFields.All is not { } fields || fields[0].GetValue(random) is not byte[] seed
            || fields[1].GetValue(random) is not byte[] buffer || seed.Length != state.SeedBytes.Length
            || buffer.Length != state.Buffer.Length || state.BufferPosition < 0 || state.BufferPosition > buffer.Length)
            throw new InvalidDataException($"State '{name}' contains a random-generator state that does not fit '{random.GetType().FullName}'.");
        state.SeedBytes.CopyTo(seed, 0);
        state.Buffer.CopyTo(buffer, 0);
        fields[2].SetValue(random, state.BufferPosition);
        fields[3].SetValue(random, state.Counter);
    }

    /// <summary>Where this runtime keeps the state of <see cref="Random"/>: in the object itself, or behind it since .NET 6.</summary>
    private static class RuntimeFields
    {
        internal static readonly FieldInfo? Table = Field("SeedArray", "_seedArray");
        internal static readonly FieldInfo? Next = Field("inext", "_inext");
        internal static readonly FieldInfo? NextP = Field("inextp", "_inextp");
        internal static readonly FieldInfo? Implementation = typeof(Random).GetField("_impl", Declared);

        private static FieldInfo? Field(string framework, string later) =>
            typeof(Random).GetField(framework, Declared) ?? typeof(Random).GetField(later, Declared);
    }

    private static class SecureFields
    {
        internal static readonly FieldInfo[]? All = Fields("_seedBytes", "_buffer", "_bufferPos", "_counter");

        private static FieldInfo[]? Fields(params string[] names)
        {
            var fields = names.Select(name => typeof(SecureSeededRandom).GetField(name, Declared)).OfType<FieldInfo>().ToArray();
            return fields.Length == names.Length ? fields : null;
        }
    }

    private static bool Find(Type type, out FieldInfo table, out FieldInfo next, out FieldInfo nextP)
    {
        var first = type.GetField("_seedArray", Declared);
        var second = type.GetField("_inext", Declared);
        var third = type.GetField("_inextp", Declared);
        if (first is not null && second is not null && third is not null)
        {
            (table, next, nextP) = (first, second, third);
            return true;
        }

        table = next = nextP = typeof(string).GetField(nameof(string.Empty)) ?? throw new MissingFieldException();
        return false;
    }

    private static FieldInfo[]? WordFields(Type type)
    {
        var fields = new[] { "_s0", "_s1", "_s2", "_s3" }.Select(name => type.GetField(name, Declared)).OfType<FieldInfo>().ToArray();
        return fields.Length == 4 ? fields : null;
    }

    private static FieldInfo[] OwnFields(Type type) =>
        GetStateFields(type).Where(field => field.DeclaringType != typeof(Random)).ToArray();

    private static string ReadTypeName(BinaryReader reader, string name, out bool current)
    {
        try
        {
            string first = reader.ReadString();
            current = string.Equals(first, Marker, StringComparison.Ordinal);
            return current ? reader.ReadString() : first;
        }
        catch (EndOfStreamException ex)
        {
            throw new InvalidDataException($"State '{name}' contains a random-generator state that is cut off.", ex);
        }
    }

    private static byte[] ReadRest(BinaryReader reader)
    {
        using var rest = new MemoryStream();
        reader.BaseStream.CopyTo(rest);
        return rest.ToArray();
    }

    private static BinaryReader Reader(byte[] state) => new(new MemoryStream(state), System.Text.Encoding.UTF8);

    private static void WriteBytes(BinaryWriter writer, byte[] bytes)
    {
        writer.Write(bytes.Length);
        writer.Write(bytes);
    }

    private static byte[] ReadBytes(BinaryReader reader, string name)
    {
        int length = reader.ReadInt32();
        if (length is < 0 or > 64)
            throw new InvalidDataException($"State '{name}' contains invalid random-state array length {length}.");
        return ReadArray(length, reader.ReadByte);
    }

    private static TValue[] ReadArray<TValue>(int length, Func<TValue> read)
    {
        var values = new TValue[length];
        for (int i = 0; i < length; i++) values[i] = read();
        return values;
    }

    private static void WriteFields(BinaryWriter writer, object value, FieldInfo[] fields, int depth, HashSet<object> ancestors)
    {
        writer.Write(fields.Length);
        foreach (FieldInfo field in fields)
        {
            writer.Write(field.DeclaringType?.FullName ?? string.Empty);
            writer.Write(field.Name);
            WriteValue(writer, field.FieldType, field.GetValue(value), depth + 1, ancestors);
        }
    }

    private static void ReadFields(
        BinaryReader reader, object destination, FieldInfo[] fields, string savedType, string stateName, int depth)
    {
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
            object? restored = ReadValue(
                reader, expected.FieldType, current, stateName, depth + 1);
            if (expected.FieldType.IsValueType || !ReferenceEquals(current, restored))
                expected.SetValue(destination, restored);
        }
    }

    private static void WriteObject(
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
            if (value is Random inner)
            {
                // A generator inside a generator: in the same form, with its length because it reads to its end.
                using var state = new MemoryStream();
                using (var stateWriter = new BinaryWriter(state, System.Text.Encoding.UTF8, leaveOpen: true)) Write(stateWriter, inner);
                writer.Write(Marker);
                writer.Write(checked((int)state.Length));
                writer.Write(state.ToArray());
                return;
            }

            Type runtimeType = value.GetType();
            writer.Write(runtimeType.FullName ?? runtimeType.Name);
            WriteFields(writer, value, GetStateFields(runtimeType), depth, ancestors);
        }
        finally
        {
            ancestors.Remove(value);
        }
    }

    private static object? ReadObject(
        BinaryReader reader,
        object destination,
        string stateName,
        int depth)
    {
        if (depth > 32)
            throw new InvalidDataException($"State '{stateName}' exceeded the maximum random-state depth.");

        Type runtimeType = destination.GetType();
        string savedType = reader.ReadString();
        if (savedType == Marker && destination is Random inner)
        {
            int length = reader.ReadInt32();
            byte[] state = length < 0 ? [] : reader.ReadBytes(length);
            if (state.Length != length)
                throw new InvalidDataException($"State '{stateName}' contains a random-generator state that is cut off.");
            using var source = Reader(state);
            Read(source, inner, stateName);
            return destination;
        }

        if (!string.Equals(savedType, runtimeType.FullName, StringComparison.Ordinal))
        {
            throw new InvalidDataException(
                $"State '{stateName}' saved random runtime type '{savedType}', but this runtime "
                + $"constructed '{runtimeType.FullName}'.");
        }

        ReadFields(reader, destination, GetStateFields(runtimeType), savedType, stateName, depth);
        return destination;
    }

    private static void WriteValue(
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
            WriteValue(writer, underlyingType, underlyingValue, depth, ancestors);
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
                WriteValue(
                    writer, (elementType ?? throw new InvalidOperationException("elementType is null where it is required.")), array.GetValue(index), depth + 1, ancestors);
            return;
        }

        if (value is null)
            throw new InvalidOperationException($"Random state value '{declaredType.FullName}' was null.");
        WriteObject(writer, value, depth + 1, ancestors);
    }

    private static object? ReadValue(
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
            object? underlyingValue = ReadValue(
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
                array.SetValue(ReadValue(
                    reader, (elementType ?? throw new InvalidOperationException("elementType is null where it is required.")), array.GetValue(index), stateName, depth + 1), index);
            return array;
        }

        if (current is null)
        {
            throw new InvalidDataException(
                $"State '{stateName}' cannot restore random field '{declaredType.FullName}' because "
                + "the constructor left its destination null.");
        }
        return ReadObject(reader, current, stateName, depth + 1);
    }

    private static FieldInfo[] GetStateFields(Type type)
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

    private sealed class ReferenceComparer : IEqualityComparer<object>
    {
        internal static readonly ReferenceComparer Instance = new();

        public new bool Equals(object? left, object? right) => ReferenceEquals(left, right);

        public int GetHashCode(object value)
            => System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(value);
    }
}
