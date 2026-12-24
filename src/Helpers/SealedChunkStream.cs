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

/// <summary>
/// Decrypts chunks written by <see cref="SealedChunkWriter"/>, checking each before any of it is returned. It can move to
/// any position, which models need to find the end of their own data.
/// </summary>
internal sealed class SealedChunkReader : Stream
{
    private readonly Stream _source;
    private readonly long _start;
    private readonly long _sealedLength;
    private readonly long _length;
    private readonly long _chunkCount;
    private readonly int _chunkSize;
    private readonly AesGcm _cipher;
    private readonly byte[] _noncePrefix;
    private readonly byte[] _associatedData;
    private readonly byte[] _sealed;
    private readonly byte[] _plain;
    private readonly byte[] _nonce = new byte[SealedChunks.NonceSize];
    private long _loaded = -1;
    private int _loadedLength;
    private long _position;

    /// <param name="source">A stream that can seek; the payload starts at its current position.</param>
    /// <param name="length">The number of encrypted bytes, tags included, that belong to the payload.</param>
    internal SealedChunkReader(
        Stream source, long length, byte[] key, byte[] noncePrefix, byte[] associatedData, int chunkSize)
    {
        SealedChunks.CheckArguments(noncePrefix, associatedData, chunkSize);
        _source = source ?? throw new ArgumentNullException(nameof(source));
        _start = source.Position;
        if (length < SealedChunks.TagSize || length > source.Length - _start)
            throw new InvalidDataException("The encrypted payload is cut off.");

        long full = (long)chunkSize + SealedChunks.TagSize;
        _chunkCount = (length + full - 1) / full;
        if (length - (_chunkCount - 1) * full < SealedChunks.TagSize)
            throw new InvalidDataException("The encrypted payload is cut off.");
        if (_chunkCount - 1 > uint.MaxValue)
            throw new InvalidDataException("The encrypted payload has more chunks than a file can have.");

        _sealedLength = length;
        _length = length - _chunkCount * SealedChunks.TagSize;
        _noncePrefix = noncePrefix;
        _associatedData = associatedData;
        _chunkSize = chunkSize;
        // Never more than the payload holds, so a forged chunk size can't force a large allocation.
        int capacity = (int)Math.Min(full, length);
        _sealed = new byte[capacity];
        _plain = new byte[capacity - SealedChunks.TagSize];
        _cipher = new AesGcm(key, SealedChunks.TagSize);
    }

    public override bool CanRead => true;
    public override bool CanSeek => true;
    public override bool CanWrite => false;
    public override long Length => _length;

    public override long Position
    {
        get => _position;
        set => _position = value >= 0 ? value : throw new ArgumentOutOfRangeException(nameof(value));
    }

    /// <summary>Checks every chunk, so nothing is used from a file that was changed anywhere.</summary>
    internal void Verify()
    {
        for (long chunk = 0; chunk < _chunkCount; chunk++) Load(chunk);
    }

    public override int Read(byte[] buffer, int offset, int count)
    {
        if (buffer is null) throw new ArgumentNullException(nameof(buffer));
        if (offset < 0 || count < 0 || offset > buffer.Length - count) throw new ArgumentOutOfRangeException(nameof(count));
        if (count == 0 || _position >= _length) return 0;

        long chunk = _position / _chunkSize;
        if (chunk != _loaded) Load(chunk);
        int within = (int)(_position - chunk * _chunkSize);
        int take = Math.Min(count, _loadedLength - within);
        Buffer.BlockCopy(_plain, within, buffer, offset, take);
        _position += take;
        return take;
    }

    private void Load(long chunk)
    {
        _loaded = -1;
        long full = (long)_chunkSize + SealedChunks.TagSize;
        long at = chunk * full;
        int size = (int)Math.Min(full, _sealedLength - at);
        _source.Position = _start + at;
        int read = 0;
        while (read < size)
        {
            int n = _source.Read(_sealed, read, size - read);
            if (n == 0) throw new EndOfStreamException("The encrypted payload is cut off.");
            read += n;
        }

        int length = size - SealedChunks.TagSize;
        SealedChunks.FillNonce(_nonce, _noncePrefix, (uint)chunk, last: chunk == _chunkCount - 1);
        _cipher.Decrypt(_nonce, _sealed.AsSpan(0, length), _sealed.AsSpan(length, SealedChunks.TagSize),
            _plain.AsSpan(0, length), _associatedData);
        _loaded = chunk;
        _loadedLength = length;
    }

    public override long Seek(long offset, SeekOrigin origin) => Position = origin switch
    {
        SeekOrigin.Begin => offset,
        SeekOrigin.Current => _position + offset,
        SeekOrigin.End => _length + offset,
        _ => throw new ArgumentOutOfRangeException(nameof(origin)),
    };

    public override void Flush() { }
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
