using System.IO;
using System.Threading;

namespace AiDotNet.Optimizers;

/// <summary>
/// An immutable byte payload of any length held in fixed-size chunks, so no single array exceeds the runtime's array
/// limit. A compiled plan's fused optimizer state (the moments of every parameter) passes 2 GB at a few hundred million
/// parameters, which a <see cref="MemoryStream"/> or <c>byte[]</c> cannot hold.
/// </summary>
internal sealed class FusedPlanStateBuffer
{
    /// <summary>The logical chunk boundary used by both buffered and streamed states.</summary>
    internal const int ChunkSize = 16 * 1024 * 1024;
    // Back each chunk with fixed-size pages below the large-object threshold. A high
    // water mark no longer requires both a growing 16 MiB array and its replacement.
    private const int PageSize = 64 * 1024;
    private const int PagesPerChunk = ChunkSize / PageSize;

    private readonly byte[][][] _chunks;

    private FusedPlanStateBuffer(byte[][][] chunks, long length)
    {
        _chunks = chunks;
        Length = length;
    }

    /// <summary>The payload length in bytes.</summary>
    public long Length { get; }

    /// <summary>Captures what <paramref name="write"/> writes; <c>null</c> when it reports that it wrote nothing.</summary>
    public static FusedPlanStateBuffer? Capture(Func<Stream, bool> write)
    {
        if (write is null) throw new ArgumentNullException(nameof(write));
        using var stream = new ChunkedWriteStream();
        return write(stream) ? stream.ToBuffer() : null;
    }

    /// <summary>A buffer holding a copy of <paramref name="bytes"/>.</summary>
    public static FusedPlanStateBuffer FromBytes(byte[] bytes)
    {
        if (bytes is null) throw new ArgumentNullException(nameof(bytes));
        using var stream = new ChunkedWriteStream();
        stream.Write(bytes, 0, bytes.Length);
        return stream.ToBuffer();
    }

    /// <summary>
    /// Reads exactly <paramref name="length"/> bytes from <paramref name="source"/>.
    /// </summary>
    /// <exception cref="InvalidDataException">The source ends first.</exception>
    public static FusedPlanStateBuffer ReadFrom(Stream source, long length)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        if (length < 0) throw new ArgumentOutOfRangeException(nameof(length));
        using var stream = new ChunkedWriteStream();
        var scratch = new byte[(int)Math.Min(length, 1024 * 1024)];
        long remaining = length;
        while (remaining > 0)
        {
            int read = source.Read(scratch, 0, (int)Math.Min(remaining, scratch.Length));
            if (read <= 0)
                throw new InvalidDataException(
                    $"Fused optimizer state is truncated: expected {length} bytes, got {length - remaining}.");
            stream.Write(scratch, 0, read);
            remaining -= read;
        }
        return stream.ToBuffer();
    }

    /// <summary>The payload as one array, for consumers that take only an array.</summary>
    /// <exception cref="InvalidOperationException">The payload is longer than an array can be.</exception>
    public byte[] ToArray()
    {
        if (Length > MaxArrayLength)
            throw new InvalidOperationException(
                $"The fused optimizer state is {Length:N0} bytes, more than one array can hold; use a streamed consumer.");
        var bytes = new byte[Length];
        using var source = OpenRead();
        int offset = 0;
        while (offset < bytes.Length)
        {
            int read = source.Read(bytes, offset, bytes.Length - offset);
            if (read <= 0) break;
            offset += read;
        }
        return bytes;
    }

    /// <summary>The largest byte array the runtime allows.</summary>
    private const long MaxArrayLength = 0x7FFFFFC7;

    /// <summary>A new read-only, seekable stream over the payload, positioned at its start.</summary>
    public Stream OpenRead() => new ChunkedReadStream(_chunks, Length);

    /// <summary>Writes the whole payload to <paramref name="destination"/>.</summary>
    public void CopyTo(Stream destination)
    {
        if (destination is null) throw new ArgumentNullException(nameof(destination));
        long remaining = Length;
        foreach (var chunk in _chunks)
        {
            foreach (var page in chunk)
            {
                if (remaining <= 0) return;
                int count = (int)Math.Min(remaining, page.Length);
                destination.Write(page, 0, count);
                remaining -= count;
            }
        }
    }

    /// <summary>An append-only stream of pages. Only the first page can grow.</summary>
    private sealed class ChunkedWriteStream : Stream
    {
        private const int MinFirstPageBytes = 4096;
        private readonly List<byte[][]> _chunks = new();
        private long _length;

        public override bool CanRead => false;
        public override bool CanSeek => false;
        public override bool CanWrite => true;
        public override long Length => _length;
        public override long Position { get => _length; set => throw new NotSupportedException(); }

        public override void Write(byte[] buffer, int offset, int count)
        {
            if (buffer is null) throw new ArgumentNullException(nameof(buffer));
            if (offset < 0 || count < 0 || offset > buffer.Length - count) throw new ArgumentOutOfRangeException(nameof(count));
            Append(buffer.AsSpan(offset, count));
        }

#if NET5_0_OR_GREATER
        public override void Write(ReadOnlySpan<byte> buffer) => Append(buffer);
#endif

        private void Append(ReadOnlySpan<byte> source)
        {
            while (!source.IsEmpty)
            {
                int index = checked((int)(_length / ChunkSize));
                int pageIndex = (int)(_length % ChunkSize) / PageSize;
                int within = (int)(_length % PageSize);
                int take = Math.Min(source.Length, PageSize - within);
                // Small optimizer states need neither a full page nor a full page directory.
                if (index == _chunks.Count)
                    _chunks.Add(new byte[index == 0 ? 1 : PagesPerChunk][]);
                var chunk = _chunks[index];
                if (pageIndex >= chunk.Length)
                {
                    Array.Resize(ref chunk, PagesPerChunk);
                    _chunks[index] = chunk;
                }
                var page = chunk[pageIndex];
                if (page is null)
                {
                    int capacity = _length == 0 ? Math.Max(MinFirstPageBytes, take) : PageSize;
                    page = chunk[pageIndex] = new byte[capacity];
                }
                else if (page.Length < within + take)
                {
                    int capacity = Math.Min(PageSize, Math.Max(2 * page.Length, within + take));
                    Array.Resize(ref page, capacity);
                    chunk[pageIndex] = page;
                }
                source.Slice(0, take).CopyTo(page.AsSpan(within));
                source = source.Slice(take);
                _length += take;
            }
        }

        public override void WriteByte(byte value)
        {
            Span<byte> single = stackalloc byte[1];
            single[0] = value;
            Append(single);
        }

        public FusedPlanStateBuffer ToBuffer() => new(_chunks.ToArray(), _length);

        public override void Flush() { }
        public override int Read(byte[] buffer, int offset, int count) => throw new NotSupportedException();
        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
        public override void SetLength(long value) => throw new NotSupportedException();
    }

    /// <summary>A read-only, seekable view of a buffer's chunks.</summary>
    private sealed class ChunkedReadStream : Stream
    {
        private readonly byte[][][] _chunks;
        private readonly long _length;
        private long _position;

        public ChunkedReadStream(byte[][][] chunks, long length)
        {
            _chunks = chunks;
            _length = length;
        }

        public override bool CanRead => true;
        public override bool CanSeek => true;
        public override bool CanWrite => false;
        public override long Length => _length;

        public override long Position
        {
            get => _position;
            set
            {
                if (value < 0) throw new ArgumentOutOfRangeException(nameof(value));
                _position = value;
            }
        }

        public override int Read(byte[] buffer, int offset, int count)
        {
            if (buffer is null) throw new ArgumentNullException(nameof(buffer));
            if (offset < 0 || count < 0 || offset > buffer.Length - count) throw new ArgumentOutOfRangeException(nameof(count));
            return CopyPages(buffer.AsSpan(offset, count));
        }

#if NET5_0_OR_GREATER
        public override int Read(Span<byte> buffer) => CopyPages(buffer);
#endif

        private int CopyPages(Span<byte> destination)
        {
            int total = 0;
            while (!destination.IsEmpty && _position < _length)
            {
                var chunk = _chunks[(int)(_position / ChunkSize)];
                int pageIndex = (int)(_position % ChunkSize) / PageSize;
                int within = (int)(_position % PageSize);
                int take = (int)Math.Min(Math.Min(destination.Length, PageSize - within), _length - _position);
                chunk[pageIndex].AsSpan(within, take).CopyTo(destination);
                destination = destination.Slice(take);
                total += take;
                _position += take;
            }
            return total;
        }

        public override long Seek(long offset, SeekOrigin origin)
        {
            long target = origin switch
            {
                SeekOrigin.Begin => offset,
                SeekOrigin.Current => _position + offset,
                SeekOrigin.End => _length + offset,
                _ => throw new ArgumentOutOfRangeException(nameof(origin)),
            };
            Position = target;
            return target;
        }

        public override void Flush() { }
        public override void SetLength(long value) => throw new NotSupportedException();
        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    }
}

/// <summary>
/// Carries optimizer state blocks too large for the optimizer's <c>byte[]</c> payload beside that payload rather than
/// inside it: a compiled plan's fused optimizer state, and the eager (tape) moment tensors. Scoped to one thread and one
/// save or restore: <see cref="Models.Checkpoint{T, TInput, TOutput}"/> opens a capture scope around <c>Serialize</c> and
/// a supply scope around <c>Deserialize</c>, and the checkpoint manager stores the captured blocks in their own file.
/// One payload may divert several blocks; each is addressed by the index
/// <see cref="TryDivert(FusedPlanStateBuffer, out int)"/> returns, in capture order.
/// </summary>
internal static class OutOfBandFusedPlanState
{
    /// <summary>The default <see cref="InlineLimitBytes"/>: 1 GiB, well inside one array's 2 GB.</summary>
    internal const long DefaultInlineLimitBytes = 1L << 30;

    private static readonly AsyncLocal<long?> s_inlineLimitOverride = new();

    /// <summary>
    /// A block longer than this goes out of band when a capture scope is open. Smaller blocks stay inline, so their
    /// checkpoints keep everything inside the optimizer payload.
    /// </summary>
    internal static long InlineLimitBytes => s_inlineLimitOverride.Value ?? DefaultInlineLimitBytes;

    /// <summary>
    /// Lowers <see cref="InlineLimitBytes"/> for the calling flow (it follows awaits, and nothing else sees it), so a
    /// test exercises the out-of-band path without allocating gigabytes. Dispose to restore it.
    /// </summary>
    internal static IDisposable OverrideInlineLimit(long bytes)
    {
        var previous = s_inlineLimitOverride.Value;
        s_inlineLimitOverride.Value = bytes;
        return new Restore(() => s_inlineLimitOverride.Value = previous);
    }

    private sealed class Restore : IDisposable
    {
        private Action? _undo;
        public Restore(Action undo) => _undo = undo;
        public void Dispose()
        {
            _undo?.Invoke();
            _undo = null;
        }
    }

    [ThreadStatic] private static Scope? t_scope;

    /// <summary>Opens a scope in which <see cref="TryDivert(FusedPlanStateBuffer, out int)"/> takes large blocks.</summary>
    public static Scope BeginCapture() => Open(capturing: true, supplied: null);

    /// <summary>Opens a scope in which <see cref="TakeSupplied()"/> returns <paramref name="supplied"/> as block 0.</summary>
    public static Scope BeginSupply(FusedPlanStateBuffer? supplied)
        => Open(capturing: false, supplied is null ? null : new[] { supplied });

    /// <summary>Opens a scope in which <see cref="TakeSupplied(int)"/> returns the blocks of <paramref name="supplied"/>.</summary>
    public static Scope BeginSupplyBlocks(IReadOnlyList<FusedPlanStateBuffer>? supplied) => Open(capturing: false, supplied);

    private static Scope Open(bool capturing, IReadOnlyList<FusedPlanStateBuffer>? supplied)
    {
        var scope = new Scope(t_scope, capturing, supplied);
        t_scope = scope;
        return scope;
    }

    /// <summary>
    /// Takes <paramref name="state"/> into the open capture scope when it is over <see cref="InlineLimitBytes"/>.
    /// </summary>
    /// <returns><c>true</c> when the caller must write the out-of-band marker instead of the bytes.</returns>
    public static bool TryDivert(FusedPlanStateBuffer state) => TryDivert(state, out _);

    /// <summary>
    /// Takes <paramref name="state"/> into the open capture scope when it is over <see cref="InlineLimitBytes"/>,
    /// reporting the index it is stored under (blocks are numbered from 0 in capture order).
    /// </summary>
    /// <returns><c>true</c> when the caller must write the out-of-band marker instead of the bytes.</returns>
    public static bool TryDivert(FusedPlanStateBuffer state, out int blockIndex)
    {
        if (state is null) throw new ArgumentNullException(nameof(state));
        blockIndex = -1;
        var scope = t_scope;
        if (scope is null || !scope.Capturing || state.Length <= InlineLimitBytes) return false;
        blockIndex = scope.CapturedList.Count;
        scope.CapturedList.Add(state);
        return true;
    }

    /// <summary>Block 0 supplied for the restore in progress, or <c>null</c> when none was.</summary>
    public static FusedPlanStateBuffer? TakeSupplied() => TakeSupplied(0);

    /// <summary>The block supplied under <paramref name="blockIndex"/> for the restore in progress, or <c>null</c>.</summary>
    public static FusedPlanStateBuffer? TakeSupplied(int blockIndex)
        => t_scope is { Capturing: false, Supplied: { } supplied } && blockIndex >= 0 && blockIndex < supplied.Count
            ? supplied[blockIndex]
            : null;

    /// <summary>One capture or supply scope; disposing it restores the enclosing one.</summary>
    internal sealed class Scope : IDisposable
    {
        private readonly Scope? _outer;
        private bool _disposed;

        internal Scope(Scope? outer, bool capturing, IReadOnlyList<FusedPlanStateBuffer>? supplied)
        {
            _outer = outer;
            Capturing = capturing;
            Supplied = supplied;
        }

        internal bool Capturing { get; }

        internal IReadOnlyList<FusedPlanStateBuffer>? Supplied { get; }

        internal List<FusedPlanStateBuffer> CapturedList { get; } = new();

        /// <summary>The blocks diverted during this capture, by index; empty when every block fitted inline.</summary>
        public IReadOnlyList<FusedPlanStateBuffer> CapturedBlocks => CapturedList;

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            t_scope = _outer;
        }
    }
}
