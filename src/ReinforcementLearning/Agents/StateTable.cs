using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Models;
using AiDotNet.Models.Parameters;

namespace AiDotNet.ReinforcementLearning.Agents;

/// <summary>
/// One row of numbers per state, looked up by the state's (rounded) values. The first columns of a row are the
/// agent's parameters; the others hold what it needs beside them, such as visit counts or traces.
/// </summary>
/// <remarks>
/// Rows are only added while learning; looking up an unknown state changes nothing. Cells are kept as double, and a
/// parameter is rounded to <typeparamref name="T"/> when it is stored, so that saving it as T loses nothing.
/// </remarks>
internal sealed class StateTable<T> : IParameterSource<T>, IParameterTopologySource
{
    private const int StackLimit = 64;
    private static readonly INumericOperations<T> Ops = MathHelper.GetNumericOperations<T>();

    private readonly int _stateSize, _values, _width;
    private readonly int? _decimals;
    private double[] _keys = [], _cells = [];
    private int[] _slots = new int[16]; // open addressing; row + 1, or 0 for a free slot

    internal StateTable(int stateSize, int? decimals, int values, int extras)
    {
        if (decimals is < 0 or > 15)
            throw new ArgumentOutOfRangeException(nameof(decimals), decimals, "StateDecimals must be between 0 and 15, or null.");
        (_stateSize, _decimals, _values, _width) = (stateSize, decimals, values, values + extras);
    }

    /// <summary>The number of states seen.</summary>
    internal int Count { get; private set; }

    /// <summary>The parameters of a row.</summary>
    internal ReadOnlySpan<double> Values(int row) => _cells.AsSpan(row * _width, _values);

    /// <summary>The other columns of a row.</summary>
    internal Span<double> Extras(int row) => _cells.AsSpan(row * _width + _values, _width - _values);

    /// <summary>Stores a parameter.</summary>
    internal void Store(int row, int column, double value) => _cells[row * _width + column] = Round(value);

    /// <summary>Adds <paramref name="scale"/> times <paramref name="step"/> to a row's first parameters.</summary>
    internal void AddScaled(int row, ReadOnlySpan<double> step, double scale)
    {
        var values = _cells.AsSpan(row * _width, step.Length);
        for (int i = 0; i < values.Length; i++) values[i] = Round(values[i] + scale * step[i]);
    }

    /// <summary>The row of <paramref name="state"/>, or -1 for a state never seen.</summary>
    internal int Find(Vector<T> state)
    {
        Span<double> key = _stateSize <= StackLimit ? stackalloc double[_stateSize] : new double[_stateSize];
        ReadKey(state, key);
        return _slots[Slot(key)] - 1;
    }

    /// <summary>The row of <paramref name="state"/>, added with zeros if the state is new.</summary>
    internal int GetOrAdd(Vector<T> state)
    {
        Span<double> key = _stateSize <= StackLimit ? stackalloc double[_stateSize] : new double[_stateSize];
        ReadKey(state, key);
        int slot = Slot(key);
        return _slots[slot] > 0 ? _slots[slot] - 1 : Add(key, slot);
    }

    private int Add(ReadOnlySpan<double> key, int slot)
    {
        int row = Count;
        if ((row + 1) * _stateSize > _keys.Length)
        {
            int capacity = Math.Max(16, 2 * row);
            Array.Resize(ref _keys, capacity * _stateSize);
            Array.Resize(ref _cells, capacity * _width);
        }

        key.CopyTo(_keys.AsSpan(row * _stateSize));
        _slots[slot] = row + 1;
        Count = row + 1;
        if (2 * Count > _slots.Length) Rehash(2 * _slots.Length);
        return row;
    }

    private void Rehash(int size)
    {
        _slots = new int[size];
        for (int row = 0; row < Count; row++) _slots[Slot(_keys.AsSpan(row * _stateSize, _stateSize))] = row + 1;
    }

    // The slot that holds the key, or the free slot where it belongs.
    private int Slot(ReadOnlySpan<double> key)
    {
        ulong hash = 14695981039346656037UL;
        foreach (double value in key)
        {
            hash = (hash ^ (ulong)BitConverter.DoubleToInt64Bits(value)) * 1099511628211UL;
            hash ^= hash >> 32;
        }

        int mask = _slots.Length - 1;
        int slot = (int)(hash & (ulong)mask);
        while (_slots[slot] > 0 && !_keys.AsSpan((_slots[slot] - 1) * _stateSize, _stateSize).SequenceEqual(key))
            slot = (slot + 1) & mask;
        return slot;
    }

    private void ReadKey(Vector<T> state, Span<double> key)
    {
        CopyToDouble(state, key);
        for (int i = 0; i < key.Length; i++)
        {
            if (double.IsNaN(key[i])) throw new ArgumentException("The state contains a value that is not a number.", nameof(state));
            // Adding zero turns -0 into 0, so that both are the same state.
            key[i] = (_decimals is int decimals ? Math.Round(key[i], decimals) : key[i]) + 0.0;
        }
    }

    /// <summary>Copies a vector into a span of doubles.</summary>
    internal static void CopyToDouble(Vector<T> source, Span<double> target)
    {
        if (source.Length != target.Length)
            throw new ArgumentException($"Expected {target.Length} values; got {source.Length}.", nameof(source));
        if (typeof(T) == typeof(double))
        {
            ref double first = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(source.AsSpan()));
            for (int i = 0; i < target.Length; i++) target[i] = Unsafe.Add(ref first, i);
        }
        else if (typeof(T) == typeof(float))
        {
            ref float first = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(source.AsSpan()));
            for (int i = 0; i < target.Length; i++) target[i] = Unsafe.Add(ref first, i);
        }
        else
        {
            source.AsTensor().Cast<double>().AsSpan().CopyTo(target);
        }
    }

    private static double Round(double value)
        => typeof(T) == typeof(double) ? value
            : typeof(T) == typeof(float) ? (float)value
            : Ops.ToDouble(Ops.FromDouble(value));

    /// <summary>Saves the states and every column with the agent.</summary>
    internal void Declare(ModelStateRegistry<T> state, string name)
    {
        state.DeclareDoubleVector(
            $"{name}.states", () => Count == 0 ? null : new Vector<double>(States()), saved => RestoreStates(saved?.ToArray() ?? []));
        state.DeclareDoubleVector(
            $"{name}.cells", () => Count == 0 ? null : new Vector<double>(_cells.AsSpan(0, Count * _width).ToArray()),
            saved => (saved?.ToArray() ?? []).CopyTo(_cells, 0));
    }

    private double[] States() => _keys.AsSpan(0, Count * _stateSize).ToArray();

    private void RestoreStates(double[] states)
    {
        if (states.Length % _stateSize != 0)
            throw new InvalidDataException($"The saved table does not hold states of {_stateSize} values.");
        Count = states.Length / _stateSize;
        _keys = states;
        _cells = new double[Count * _width];
        int size = 16;
        while (size < 2 * Count) size *= 2;
        Rehash(size);
    }

    void IParameterTopologySource.WriteParameterTopology(BinaryWriter writer)
    {
        var states = States();
        writer.Write(states.Length);
        foreach (double value in states) writer.Write(value);
    }

    void IParameterTopologySource.ReadParameterTopology(BinaryReader reader)
    {
        int length = reader.ReadInt32();
        if (length < 0 || length > (reader.BaseStream.Length - reader.BaseStream.Position) / sizeof(double))
            throw new InvalidDataException("The saved table is incomplete.");
        var states = new double[length];
        for (int i = 0; i < length; i++) states[i] = reader.ReadDouble();
        RestoreStates(states);
    }

    /// <inheritdoc/>
    public long ParameterCount => (long)Count * _values;

    /// <inheritdoc/>
    public Vector<T> GetParameters()
    {
        if (Count == 0) return new Vector<T>(0);
        var values = new double[Count * _values];
        for (int row = 0; row < Count; row++) Values(row).CopyTo(values.AsSpan(row * _values));
        return new Vector<double>(values).AsTensor().Cast<T>().ToVector();
    }

    /// <inheritdoc/>
    public void SetParameters(Vector<T> parameters)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        if (parameters.Length != ParameterCount)
            throw new ArgumentException(
                $"This table holds {Count} states with {_values} values each, so it takes {ParameterCount} parameters; got {parameters.Length}. " +
                "An agent's table grows with the states it has seen: load a saved agent to restore its states too.",
                nameof(parameters));
        if (Count == 0) return;
        var values = new double[parameters.Length];
        CopyToDouble(parameters, values);
        for (int row = 0; row < Count; row++) values.AsSpan(row * _values, _values).CopyTo(_cells.AsSpan(row * _width));
    }
}
