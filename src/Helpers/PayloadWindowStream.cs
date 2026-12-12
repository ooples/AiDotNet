using System;
using System.IO;

namespace AiDotNet.Helpers;

/// <summary>
/// A read-only, seekable view of one byte range of another seekable stream.
/// </summary>
/// <remarks>
/// A model payload streamed from a file sits between the AIMF header and the end of the file, and its own
/// declared-state trailer sits at the end of that range. Readers that find the trailer by seeking to
/// <see cref="Stream.Length"/>, or that must stop at the payload boundary, need the range to look like a whole
/// stream. Copying it into memory would bring back the single-array limit this exists to avoid.
/// </remarks>
internal sealed class PayloadWindowStream : Stream
{
    private readonly Stream _inner;
    private readonly long _start;
    private readonly long _length;
    private long _position;

    public PayloadWindowStream(Stream inner, long start, long length)
    {
        _inner = inner ?? throw new ArgumentNullException(nameof(inner));
        if (!inner.CanRead || !inner.CanSeek)
            throw new ArgumentException("A payload window needs a readable, seekable stream.", nameof(inner));
        if (start < 0) throw new ArgumentOutOfRangeException(nameof(start));
        if (length < 0 || start + length > inner.Length)
            throw new InvalidDataException(
                $"The payload range [{start}, {start + length}) does not fit in a stream of {inner.Length} bytes.");
        _start = start;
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
        if (offset < 0 || count < 0 || offset + count > buffer.Length) throw new ArgumentOutOfRangeException(nameof(count));
        long available = _length - _position;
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
            SeekOrigin.End => _length + offset,
            _ => throw new ArgumentOutOfRangeException(nameof(origin)),
        };
        if (target < 0) throw new IOException("Seek before the beginning of the stream.");
        _position = target;
        return _position;
    }

    public override void Flush() { }

    public override void SetLength(long value) => throw new NotSupportedException("A payload window is read-only.");

    public override void Write(byte[] buffer, int offset, int count)
        => throw new NotSupportedException("A payload window is read-only.");
}
