using System;
using System.IO;

namespace AiDotNet.Helpers;

/// <summary>
/// A seekable view of one byte range of another seekable stream: read-only over a recorded range, or writable from a
/// start offset onward.
/// </summary>
/// <remarks>
/// A model payload streamed from a file sits between the AIMF header and the end of the file, and its own
/// declared-state trailer sits at the end of that range. Readers that find the trailer by seeking to
/// <see cref="Stream.Length"/>, or that must stop at the payload boundary, need the range to look like a whole
/// stream. Copying it into memory would bring back the single-array limit this exists to avoid. Writers get the same
/// view: position zero is the first payload byte, so a writer that seeks back to fill in its own length prefix cannot
/// reach the header in front of it.
/// </remarks>
internal sealed class PayloadWindowStream : Stream
{
    private readonly Stream _inner;
    private readonly long _start;
    private readonly long _length;
    private readonly bool _writable;
    private long _position;

    public PayloadWindowStream(Stream inner, long start, long length)
    {
        _inner = inner ?? throw new ArgumentNullException(nameof(inner));
        if (!inner.CanRead || !inner.CanSeek)
            throw new ArgumentException("A payload window needs a readable, seekable stream.", nameof(inner));
        if (start < 0) throw new ArgumentOutOfRangeException(nameof(start));
        // Compared by subtraction: start + length can overflow for a forged length near long.MaxValue.
        long innerLength = inner.Length;
        if (length < 0 || start > innerLength || length > innerLength - start)
            throw new InvalidDataException(
                $"The payload range of {length} bytes at offset {start} does not fit in a stream of {innerLength} bytes.");
        _start = start;
        _length = length;
    }

    private PayloadWindowStream(Stream inner, long start)
    {
        _inner = inner;
        _start = start;
        _writable = true;
    }

    /// <summary>
    /// Creates a writable window that starts at the current position of <paramref name="inner"/> and extends to its
    /// end, so the payload sees its own first byte as position zero and cannot write before it.
    /// </summary>
    public static PayloadWindowStream ForWriting(Stream inner)
    {
        if (inner is null) throw new ArgumentNullException(nameof(inner));
        if (!inner.CanWrite || !inner.CanSeek)
            throw new ArgumentException("A writable payload window needs a writable, seekable stream.", nameof(inner));
        return new PayloadWindowStream(inner, inner.Position);
    }

    public override bool CanRead => _inner.CanRead;
    public override bool CanSeek => true;
    public override bool CanWrite => _writable;
    public override long Length => _writable ? Math.Max(0, _inner.Length - _start) : _length;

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
        long available = Length - _position;
        if (available <= 0) return 0;
        int toRead = (int)Math.Min(count, available);
        _inner.Position = _start + _position;
        int read = _inner.Read(buffer, offset, toRead);
        _position += read;
        return read;
    }

    public override long Seek(long offset, SeekOrigin origin)
    {
        long target = origin switch
        {
            SeekOrigin.Begin => offset,
            SeekOrigin.Current => _position + offset,
            SeekOrigin.End => Length + offset,
            _ => throw new ArgumentOutOfRangeException(nameof(origin)),
        };
        if (target < 0) throw new IOException("Seek before the beginning of the stream.");
        _position = target;
        return _position;
    }

    public override void Flush()
    {
        if (_writable) _inner.Flush();
    }

    public override void SetLength(long value)
    {
        if (!_writable) throw new NotSupportedException("A payload window is read-only.");
        if (value < 0) throw new ArgumentOutOfRangeException(nameof(value));
        _inner.SetLength(_start + value);
        if (_position > value) _position = value;
    }

    public override void Write(byte[] buffer, int offset, int count)
    {
        if (!_writable) throw new NotSupportedException("A payload window is read-only.");
        if (buffer is null) throw new ArgumentNullException(nameof(buffer));
        if (offset < 0 || count < 0 || offset > buffer.Length - count) throw new ArgumentOutOfRangeException(nameof(count));
        _inner.Position = _start + _position;
        _inner.Write(buffer, offset, count);
        _position += count;
    }
}
