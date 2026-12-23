using System.Runtime.CompilerServices;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;

namespace AiDotNet.DistributedTraining;

/// <summary>
/// Exchanges whole numbers and yes/no answers between processes over a backend that carries model values.
/// </summary>
/// <remarks>
/// A number travels as groups of seven bits, which every numeric type holds exactly.
/// </remarks>
internal static class CollectiveValues<T>
{
    private const int BitsPerGroup = 7;
    private const int GroupsPerLong = 10;
    private const int GroupsPerInt = 5;

    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>How many elements <see cref="PackLong"/> fills.</summary>
    public const int ElementsPerLong = GroupsPerLong;

    /// <summary>Writes a whole number as elements that keep it exact in every numeric type.</summary>
    public static void PackLong(Span<T> destination, long value)
        => Write(destination.Slice(0, GroupsPerLong), unchecked((ulong)value));

    /// <summary>Reads what <see cref="PackLong"/> wrote.</summary>
    public static long UnpackLong(ReadOnlySpan<T> source)
        => unchecked((long)Read(source.Slice(0, GroupsPerLong)));

    /// <summary>Whether any process says yes.</summary>
    public static bool Any(ICommunicationBackend<T> backend, bool local)
    {
        var flag = new Vector<T>(new[] { local ? NumOps.One : NumOps.Zero });
        backend.AllReduce(flag, ReductionOperation.Max);
        return NumOps.ToDouble(flag[0]) > 0.0;
    }

    /// <summary>Whether every process holds the same value; all of them get the same answer.</summary>
    public static bool AllEqual(ICommunicationBackend<T> backend, long value)
    {
        long[] values = GatherLongs(backend, value);
        return values.All(other => other == values[0]);
    }

    /// <summary>The value of every process, by rank.</summary>
    public static long[] GatherLongs(ICommunicationBackend<T> backend, long value)
    {
        var mine = new Vector<T>(GroupsPerLong);
        Write(mine.AsWritableSpan(), unchecked((ulong)value));
        Vector<T> all = backend.AllGather(mine);
        var values = new long[backend.WorldSize];
        for (int rank = 0; rank < values.Length; rank++)
        {
            values[rank] = unchecked((long)Read(all.AsSpan().Slice(rank * GroupsPerLong, GroupsPerLong)));
        }

        return values;
    }

    /// <summary>Process 0's value.</summary>
    public static int BroadcastInt(ICommunicationBackend<T> backend, int value)
        => BroadcastFixed(backend, new[] { value }, 1)[0];

    /// <summary>Process 0's values; the other processes need not know how many there are.</summary>
    public static int[] BroadcastInts(ICommunicationBackend<T> backend, int[]? values)
    {
        int count = BroadcastInt(backend, values?.Length ?? 0);
        return count == 0 ? Array.Empty<int>() : BroadcastFixed(backend, values, count);
    }

    /// <summary>A hash of the values, as doubles, and their order.</summary>
    public static long Fingerprint(ReadOnlySpan<T> values, long seed = unchecked((long)14695981039346656037UL))
    {
        long hash = seed;
        for (int i = 0; i < values.Length; i++) hash = Combine(hash, Bits(values[i]));
        return Combine(hash, values.Length);
    }

    /// <summary>Adds one number to a hash.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static long Combine(long hash, long value)
    {
        ulong mixed = unchecked(((ulong)hash ^ (ulong)value) * 0x9E3779B97F4A7C15UL);
        return unchecked((long)(mixed ^ (mixed >> 32)));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static long Bits(T value) => BitConverter.DoubleToInt64Bits(NumOps.ToDouble(value));

    private static int[] BroadcastFixed(ICommunicationBackend<T> backend, int[]? values, int count)
    {
        var packed = new Vector<T>(count * GroupsPerInt);
        if (backend.Rank == 0 && values is not null)
        {
            Span<T> destination = packed.AsWritableSpan();
            for (int i = 0; i < count; i++)
            {
                Write(destination.Slice(i * GroupsPerInt, GroupsPerInt), unchecked((uint)values[i]));
            }
        }

        packed = backend.Broadcast(packed, root: 0);
        var result = new int[count];
        ReadOnlySpan<T> source = packed.AsSpan();
        for (int i = 0; i < count; i++)
        {
            result[i] = unchecked((int)(uint)Read(source.Slice(i * GroupsPerInt, GroupsPerInt)));
        }

        return result;
    }

    [AiDotNet.Attributes.ScalarKernel("Packs one number into at most ten elements")]
    private static void Write(Span<T> destination, ulong bits)
    {
        for (int i = 0; i < destination.Length; i++)
        {
            destination[i] = NumOps.FromDouble((int)((bits >> (i * BitsPerGroup)) & 0x7F));
        }
    }

    [AiDotNet.Attributes.ScalarKernel("Unpacks one number from at most ten elements")]
    private static ulong Read(ReadOnlySpan<T> source)
    {
        ulong bits = 0;
        for (int i = 0; i < source.Length; i++)
        {
            bits |= (ulong)(long)Math.Round(NumOps.ToDouble(source[i])) << (i * BitsPerGroup);
        }

        return bits;
    }
}
