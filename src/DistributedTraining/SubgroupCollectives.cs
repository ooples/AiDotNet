namespace AiDotNet.DistributedTraining;

/// <summary>
/// All-reduce within one group of ranks, on a backend whose collectives always span every rank.
/// </summary>
/// <remarks>
/// <para>
/// The ranks are split into <c>groupCount</c> equal groups, and every rank of every group must call at the same point.
/// The first of these the backend supports is used, cheapest first (n values, W ranks, G groups of W/G):
/// </para>
/// <list type="number">
/// <item><description><see cref="ICommunicationBackend{T}.Send"/> and <see cref="ICommunicationBackend{T}.Receive"/>:
/// each member sends n values to the group's first rank and gets n back.</description></item>
/// <item><description><see cref="ICommunicationBackend{T}.AllReduce"/> over a buffer with one n-value slot per group,
/// where each rank fills its own group's slot and leaves the neutral value in the others. With a ring all-reduce each
/// rank sends about 2 (W-1)/W * G n values, and holds G n.</description></item>
/// <item><description><see cref="ICommunicationBackend{T}.AllGather"/> of every rank's n values, reducing only the
/// group's own. With a ring each rank sends (W-1) n values, and holds W n.</description></item>
/// </list>
/// <para>
/// The slots send 2G/W as much as the gather: the same for groups of two ranks and less for larger ones, in half the
/// memory or less. Either way the groups never mix: one all-reduce over a buffer the groups share would add every
/// group's values together.
/// </para>
/// <para>
/// Groups may reduce different lengths (pipeline stages hold different parameters), so with more than one group the
/// two fallbacks first exchange the lengths, four small numbers per rank, and pad to the longest.
/// </para>
/// </remarks>
internal static class SubgroupCollectives
{
    // Lengths travel as base-1024 digits, which every floating-point type holds exactly, half precision included.
    private const int DigitBase = 1024;
    private const int DigitCount = 4;

    /// <summary>Reduces <paramref name="data"/> in place across the ranks in <paramref name="groupRanks"/>.</summary>
    /// <param name="backend">The backend connecting all ranks.</param>
    /// <param name="data">This rank's values; every member of the group passes the same length.</param>
    /// <param name="groupRanks">The ranks of this rank's group, itself included.</param>
    /// <param name="groupIndex">This group's position among the groups, the same on each of its ranks.</param>
    /// <param name="groupCount">How many groups are reducing.</param>
    /// <param name="operation">The reduction.</param>
    /// <exception cref="NotSupportedException">The backend supports none of the operations above.</exception>
    public static void AllReduce<T>(
        ICommunicationBackend<T> backend, Vector<T> data, IReadOnlyList<int> groupRanks, int groupIndex, int groupCount,
        ReductionOperation operation)
    {
        if (groupRanks.Count == 1) return;

        try
        {
            PointToPoint(backend, data, groupRanks, operation);
            return;
        }
        catch (NotSupportedException)
        {
            // Every rank's first call is a Send or a Receive, so every rank gets here together.
        }

        try
        {
            SlotAllReduce(backend, data, groupRanks.Count, groupIndex, groupCount, operation);
            return;
        }
        catch (NotSupportedException)
        {
            // Try the last alternative.
        }

        try
        {
            Gather(backend, data, groupRanks, groupCount, operation);
        }
        catch (NotSupportedException ex)
        {
            throw new NotSupportedException(
                $"Reducing within a group of {groupRanks.Count} of {backend.WorldSize} ranks needs " +
                $"{nameof(backend.Send)} and {nameof(backend.Receive)}, or {nameof(backend.AllReduce)}, or " +
                $"{nameof(backend.AllGather)}; {backend.GetType().Name} supports none of them for {typeof(T).Name}.", ex);
        }
    }

    private static void PointToPoint<T>(
        ICommunicationBackend<T> backend, Vector<T> data, IReadOnlyList<int> groupRanks, ReductionOperation operation)
    {
        int root = groupRanks[0];
        if (backend.Rank != root)
        {
            backend.Send(data, root, tag: 0);
            DistributedVectorMath.CopyInto(data, backend.Receive(root, data.Length, tag: 0));
            return;
        }

        var all = new List<Vector<T>> { data };
        for (int i = 1; i < groupRanks.Count; i++)
            all.Add(backend.Receive(groupRanks[i], data.Length, tag: 0));

        DistributedVectorMath.CopyInto(data, DistributedVectorMath.Reduce(all, operation));
        for (int i = 1; i < groupRanks.Count; i++)
            backend.Send(data, groupRanks[i], tag: 0);
    }

    private static void SlotAllReduce<T>(
        ICommunicationBackend<T> backend, Vector<T> data, int groupSize, int groupIndex, int groupCount,
        ReductionOperation operation)
    {
        int slot = data.Length;
        if (groupCount > 1)
        {
            var digits = new Vector<T>(new T[backend.WorldSize * DigitCount]);
            LengthDigits<T>(data.Length).CopyTo(digits.AsWritableSpan().Slice(backend.Rank * DigitCount));
            backend.AllReduce(digits, ReductionOperation.Sum);
            slot = LongestLength<T>(digits.AsSpan());
        }

        var numOps = MathHelper.GetNumericOperations<T>();
        T neutral = operation switch
        {
            ReductionOperation.Sum or ReductionOperation.Average => numOps.Zero,
            ReductionOperation.Product => numOps.One,
            ReductionOperation.Min => numOps.MaxValue,
            ReductionOperation.Max => numOps.MinValue,
            _ => throw new ArgumentOutOfRangeException(nameof(operation), operation, "Unknown reduction.")
        };

        var values = new T[checked(slot * groupCount)];
        values.AsSpan().Fill(neutral);
        data.AsSpan().CopyTo(values.AsSpan(groupIndex * slot));
        var slots = new Vector<T>(values);
        // The average is over the group, not over the world the backend would divide by.
        backend.AllReduce(slots, operation == ReductionOperation.Average ? ReductionOperation.Sum : operation);

        slots.AsSpan().Slice(groupIndex * slot, data.Length).CopyTo(data.AsWritableSpan());
        if (operation == ReductionOperation.Average)
            DistributedVectorMath.DivideInPlace(data.AsWritableSpan(), groupSize);
        data.NotifyWrittenThroughLease();
    }

    private static void Gather<T>(
        ICommunicationBackend<T> backend, Vector<T> data, IReadOnlyList<int> groupRanks, int groupCount,
        ReductionOperation operation)
    {
        int slot = groupCount == 1
            ? data.Length
            : LongestLength<T>(backend.AllGather(new Vector<T>(LengthDigits<T>(data.Length))).AsSpan());

        var padded = new T[slot];
        data.AsSpan().CopyTo(padded);
        var gathered = backend.AllGather(new Vector<T>(padded));

        var members = new List<Vector<T>>(groupRanks.Count);
        foreach (int rank in groupRanks)
            members.Add(new Vector<T>(gathered.AsSpan().Slice(rank * slot, data.Length).ToArray()));
        DistributedVectorMath.CopyInto(data, DistributedVectorMath.Reduce(members, operation));
    }

    [AiDotNet.Attributes.ScalarKernel("Four digits of one length, not tensor data.")]
    private static T[] LengthDigits<T>(int length)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var digits = new T[DigitCount];
        for (int i = 0; i < DigitCount; i++, length /= DigitBase)
            digits[i] = numOps.FromDouble(length % DigitBase);
        return digits;
    }

    [AiDotNet.Attributes.ScalarKernel("Four digits per rank, not tensor data.")]
    private static int LongestLength<T>(ReadOnlySpan<T> digits)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        double longest = 0;
        for (int start = 0; start < digits.Length; start += DigitCount)
        {
            double length = 0;
            for (int i = DigitCount - 1; i >= 0; i--)
                length = length * DigitBase + numOps.ToDouble(digits[start + i]);
            longest = Math.Max(longest, length);
        }
        return checked((int)longest);
    }
}
