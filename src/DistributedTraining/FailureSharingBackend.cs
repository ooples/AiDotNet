using System.Text;
using AiDotNet.Interfaces;

namespace AiDotNet.DistributedTraining;

/// <summary>
/// Tells every process of a build when one of them fails, in place of leaving the others waiting for it.
/// </summary>
/// <remarks>
/// <para>
/// Each exchange starts with one number per process that says whether it failed. A process that fails, wherever that is,
/// answers the next exchange with <see cref="ReportFailure"/>. The others stop there with an error that names the process
/// and its error, so the processes also leave at the same point and can go on together after <see cref="Resume"/>.
/// </para>
/// <para>
/// This needs no more than the wrapped backend's own exchanges. It cannot help when a process ends without an exception or
/// the connection itself fails; the wrapped backend's timeout applies then.
/// </para>
/// </remarks>
internal sealed class FailureSharingBackend<T> : CommunicationBackendBase<T>
{
    private const int MaxErrorBytes = 8000;

    private readonly ICommunicationBackend<T> _inner;
    private Exception? _stopped;
    private bool _broken;

    public FailureSharingBackend(ICommunicationBackend<T> inner)
    {
        _inner = inner ?? throw new ArgumentNullException(nameof(inner));
        Initialize();
    }

    /// <inheritdoc/>
    public override int Rank => _inner.Rank;

    /// <inheritdoc/>
    public override int WorldSize => _inner.WorldSize;

    /// <summary>
    /// The wrapped backend for direct transfers. Complete all raw slot barriers before reporting a transfer error
    /// so the failure exchange can safely reuse the shared slots.
    /// </summary>
    public SharedMemoryCommunicationBackend<T>? SharedMemory => _inner as SharedMemoryCommunicationBackend<T>;

    /// <summary>Every rank reports its transfer status once the shared gradient slots are free.</summary>
    internal void CompleteSlotTransfers(Exception? failure)
    {
        ExchangeFailures(failure);
        if (_stopped is { } stopped) throw stopped;
    }

    /// <summary>Stops this process if another one failed.</summary>
    public void Check()
    {
        DrainAsyncCollectives();
        if (_stopped is { } earlier) throw new InvalidOperationException(earlier.Message, earlier);
        ExchangeFailures(null);
    }

    /// <summary>
    /// Tells the other processes that this one failed. Does nothing after an error that came from them or from the
    /// connection.
    /// </summary>
    public void ReportFailure(Exception failure)
    {
        DrainAsyncCollectives();
        if (_stopped is not null) return;
        try
        {
            ExchangeFailures(failure);
        }
        catch (Exception ex)
        {
            // The caller is about to throw its own error, which must not be replaced.
            System.Diagnostics.Trace.TraceWarning($"[AiDotNet] The other processes could not be told of an error: {ex.Message}");
        }
    }

    /// <summary>Goes on after a failure that every process knows of.</summary>
    public void Resume()
    {
        if (!_broken) _stopped = null;
    }

    /// <inheritdoc/>
    public override void Barrier()
    {
        Check();
        Run(() => _inner.Barrier());
    }

    /// <inheritdoc/>
    public override void AllReduce(Vector<T> data, ReductionOperation operation)
    {
        Check();
        Run(() => _inner.AllReduce(data, operation));
    }

    /// <inheritdoc/>
    public override Vector<T> AllGather(Vector<T> sendData)
    {
        Check();
        return Run(() => _inner.AllGather(sendData));
    }

    /// <inheritdoc/>
    public override Vector<T> Broadcast(Vector<T> data, int root = 0)
    {
        Check();
        return Run(() => _inner.Broadcast(data, root));
    }

    /// <inheritdoc/>
    public override Vector<T> Scatter(Vector<T> sendData, int root = 0)
    {
        Check();
        return Run(() => _inner.Scatter(sendData, root));
    }

    /// <inheritdoc/>
    public override Vector<T> ReduceScatter(Vector<T> data, ReductionOperation operation)
    {
        Check();
        return Run(() => _inner.ReduceScatter(data, operation));
    }

    /// <inheritdoc/>
    public override void Send(Vector<T> data, int destinationRank, int tag = 0)
        => Run(() => _inner.Send(data, destinationRank, tag));

    /// <inheritdoc/>
    public override Vector<T> Receive(int sourceRank, int count, int tag = 0)
        => Run(() => _inner.Receive(sourceRank, count, tag));

    /// <inheritdoc/>
    protected override void OnInitialize()
    {
        if (!_inner.IsInitialized) _inner.Initialize();
    }

    [AiDotNet.Attributes.ScalarKernel("Exchanges one flag per process and, after a failure, a short text")]
    private void ExchangeFailures(Exception? own)
    {
        var failed = new Vector<T>(WorldSize);
        if (own is not null) failed[Rank] = NumOps.One;
        Run(() => _inner.AllReduce(failed, ReductionOperation.Sum));
        int first = 0;
        while (first < WorldSize && NumOps.Equals(failed[first], NumOps.Zero)) first++;
        if (first == WorldSize) return;

        _stopped = new InvalidOperationException(
            $"Process {first} failed, so all {WorldSize} processes stopped. Its error: {ShareText(first, own)}", own);
        if (own is null) throw _stopped;
    }

    // Seven bits for the length and one byte per element: every element type holds these exactly.
    [AiDotNet.Attributes.ScalarKernel("Sends one short error text, once per failure")]
    private string ShareText(int root, Exception? own)
    {
        byte[] text = Rank == root && own is not null
            ? Encoding.UTF8.GetBytes($"{own.GetType().Name}: {own.Message}")
            : Array.Empty<byte>();
        int length = Math.Min(text.Length, MaxErrorBytes);
        var header = new Vector<T>(2);
        header[0] = NumOps.FromDouble(length & 0x7F);
        header[1] = NumOps.FromDouble(length >> 7);
        header = Run(() => _inner.Broadcast(header, root));
        length = (int)NumOps.ToDouble(header[0]) + ((int)NumOps.ToDouble(header[1]) << 7);
        if (length == 0) return "unknown";

        var values = new Vector<T>(length);
        for (int i = 0; i < length && i < text.Length; i++) values[i] = NumOps.FromDouble(text[i]);
        values = Run(() => _inner.Broadcast(values, root));
        var received = new byte[length];
        for (int i = 0; i < length; i++) received[i] = (byte)NumOps.ToDouble(values[i]);
        return Encoding.UTF8.GetString(received);
    }

    private void Run(Action exchange) => Run(() =>
    {
        exchange();
        return true;
    });

    private TResult Run<TResult>(Func<TResult> exchange)
    {
        try
        {
            return exchange();
        }
        catch (Exception ex)
        {
            // The processes are no longer at the same exchange, so nothing more can be agreed.
            _broken = true;
            _stopped = ex;
            throw;
        }
    }
}
