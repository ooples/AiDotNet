#if !AIDN_LEGACY_TFM
using System.Buffers.Binary;
using System.IO;
using System.Security.Cryptography;

namespace AiDotNet.Helpers;

/// <summary>
/// AES-GCM over a stream: the data is cut into chunks and each chunk has its own tag, so a file of any size is
/// encrypted and checked with one chunk in memory.
/// </summary>
/// <remarks>
/// The nonce of a chunk is a random prefix for the file, the chunk's number and a byte that marks the last chunk.
/// A chunk that is changed, moved, repeated or missing therefore fails its check, and so does a file cut off at a
/// chunk boundary. The associated data binds every chunk to the file's header. This is the published STREAM
/// construction (Hoang, Reyhanitabar, Rogaway and Vizar, "Online Authenticated-Encryption and its Nonce-Reuse
/// Misuse-Resistance", 2015).
/// </remarks>
internal static class SealedChunks
{
    internal const int NoncePrefixSize = 7;
    internal const int NonceSize = 12;
    internal const int TagSize = 16;

    internal static void FillNonce(byte[] nonce, byte[] prefix, uint number, bool last)
    {
        Buffer.BlockCopy(prefix, 0, nonce, 0, NoncePrefixSize);
        BinaryPrimitives.WriteUInt32BigEndian(nonce.AsSpan(NoncePrefixSize, 4), number);
        nonce[NonceSize - 1] = last ? (byte)1 : (byte)0;
    }

    internal static void CheckArguments(byte[] noncePrefix, byte[] associatedData, int chunkSize)
    {
        if (noncePrefix is null) throw new ArgumentNullException(nameof(noncePrefix));
        if (noncePrefix.Length != NoncePrefixSize)
            throw new ArgumentException($"The nonce prefix must be {NoncePrefixSize} bytes.", nameof(noncePrefix));
        if (associatedData is null) throw new ArgumentNullException(nameof(associatedData));
        if (chunkSize <= 0) throw new ArgumentOutOfRangeException(nameof(chunkSize));
    }
}

/// <summary>Encrypts what is written to it. <see cref="Complete"/> writes the last chunk; without it the file is refused.</summary>
internal sealed class SealedChunkWriter : Stream
{
    private readonly Stream _destination;
    private readonly AesGcm _cipher;
    private readonly byte[] _noncePrefix;
    private readonly byte[] _associatedData;
    private readonly byte[] _plain;
    private readonly byte[] _sealed;
    private readonly byte[] _nonce = new byte[SealedChunks.NonceSize];
    private readonly byte[] _tag = new byte[SealedChunks.TagSize];
    private int _count;
    private uint _number;
    private bool _completed;

    internal SealedChunkWriter(Stream destination, byte[] key, byte[] noncePrefix, byte[] associatedData, int chunkSize)
    {
        SealedChunks.CheckArguments(noncePrefix, associatedData, chunkSize);
        _destination = destination ?? throw new ArgumentNullException(nameof(destination));
        _noncePrefix = noncePrefix;
        _associatedData = associatedData;
        _plain = new byte[chunkSize];
        _sealed = new byte[chunkSize];
        _cipher = new AesGcm(key, SealedChunks.TagSize);
    }

    public override bool CanRead => false;
    public override bool CanSeek => false;
    public override bool CanWrite => true;
    public override long Length => throw new NotSupportedException();
    public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); }

    public override void Write(byte[] buffer, int offset, int count)
    {
        if (buffer is null) throw new ArgumentNullException(nameof(buffer));
        if (offset < 0 || count < 0 || offset > buffer.Length - count) throw new ArgumentOutOfRangeException(nameof(count));
        if (_completed) throw new InvalidOperationException("The last chunk has already been written.");
        while (count > 0)
        {
            // Sealed only once more data arrives: until then this chunk may turn out to be the last one.
            if (_count == _plain.Length) Seal(last: false);
            int take = Math.Min(count, _plain.Length - _count);
            Buffer.BlockCopy(buffer, offset, _plain, _count, take);
            _count += take;
            offset += take;
            count -= take;
        }
    }

    internal void Complete()
    {
        if (_completed) return;
        Seal(last: true);
    }

    private void Seal(bool last)
    {
        SealedChunks.FillNonce(_nonce, _noncePrefix, _number, last);
        _cipher.Encrypt(_nonce, _plain.AsSpan(0, _count), _sealed.AsSpan(0, _count), _tag, _associatedData);
        int length = _count;
        // Moved on before anything is written: if the destination fails and the caller tries again, the retry must not
        // encrypt other data under this nonce.
        _count = 0;
        _completed = last;
        if (!last) _number = checked(_number + 1);
        _destination.Write(_sealed, 0, length);
        _destination.Write(_tag, 0, _tag.Length);
    }

    public override void Flush() => _destination.Flush();
    public override int Read(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
    public override void SetLength(long value) => throw new NotSupportedException();

    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            CryptographicOperations.ZeroMemory(_plain);
            _cipher.Dispose();
        }

        base.Dispose(disposing);
    }
}

/// <summary>Decrypts chunks written by <see cref="SealedChunkWriter"/>, checking each before any of it is returned.</summary>
internal sealed class SealedChunkReader : Stream
{
    private readonly Stream _source;
    private readonly AesGcm _cipher;
    private readonly byte[] _noncePrefix;
    private readonly byte[] _associatedData;
    private readonly byte[] _sealed;
    private readonly byte[] _plain;
    private readonly byte[] _nonce = new byte[SealedChunks.NonceSize];
    private readonly int _chunkSize;
    private long _remaining;
    private int _position;
    private int _count;
    private uint _number;
    private bool _last;

    /// <param name="length">The number of encrypted bytes, tags included, that belong to the payload.</param>
    internal SealedChunkReader(
        Stream source, long length, byte[] key, byte[] noncePrefix, byte[] associatedData, int chunkSize)
    {
        SealedChunks.CheckArguments(noncePrefix, associatedData, chunkSize);
        _source = source ?? throw new ArgumentNullException(nameof(source));
        if (length < SealedChunks.TagSize)
            throw new InvalidDataException("The encrypted payload is too short to hold a chunk.");
        _remaining = length;
        _noncePrefix = noncePrefix;
        _associatedData = associatedData;
        _chunkSize = chunkSize;
        // Never more than the payload holds, so a forged chunk size can't force a large allocation.
        int capacity = (int)Math.Min(chunkSize, length - SealedChunks.TagSize);
        _plain = new byte[capacity];
        _sealed = new byte[checked(capacity + SealedChunks.TagSize)];
        _cipher = new AesGcm(key, SealedChunks.TagSize);
    }

    public override bool CanRead => true;
    public override bool CanSeek => false;
    public override bool CanWrite => false;
    public override long Length => throw new NotSupportedException();
    public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); }

    public override int Read(byte[] buffer, int offset, int count)
    {
        if (buffer is null) throw new ArgumentNullException(nameof(buffer));
        if (offset < 0 || count < 0 || offset > buffer.Length - count) throw new ArgumentOutOfRangeException(nameof(count));
        if (count == 0) return 0;
        while (_position == _count)
        {
            if (_last) return 0;
            Open();
        }

        int take = Math.Min(count, _count - _position);
        Buffer.BlockCopy(_plain, _position, buffer, offset, take);
        _position += take;
        return take;
    }

    private void Open()
    {
        long full = (long)_chunkSize + SealedChunks.TagSize;
        bool last = _remaining <= full;
        int size = (int)Math.Min(full, _remaining);
        if (size < SealedChunks.TagSize) throw new InvalidDataException("The encrypted payload is cut off.");

        int read = 0;
        while (read < size)
        {
            int n = _source.Read(_sealed, read, size - read);
            if (n == 0) throw new EndOfStreamException("The encrypted payload is cut off.");
            read += n;
        }

        int length = size - SealedChunks.TagSize;
        SealedChunks.FillNonce(_nonce, _noncePrefix, _number, last);
        _cipher.Decrypt(_nonce, _sealed.AsSpan(0, length), _sealed.AsSpan(length, SealedChunks.TagSize),
            _plain.AsSpan(0, length), _associatedData);
        _remaining -= size;
        _position = 0;
        _count = length;
        _last = last;
        if (!last) _number = checked(_number + 1);
    }

    public override void Flush() { }
    public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
    public override void SetLength(long value) => throw new NotSupportedException();
    public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();

    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            CryptographicOperations.ZeroMemory(_plain);
            _cipher.Dispose();
        }

        base.Dispose(disposing);
    }
}
#endif
