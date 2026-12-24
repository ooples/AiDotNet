#if NET8_0_OR_GREATER
using System;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using AiDotNet.Helpers;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Serialization;

public class SealedChunkStreamTests
{
    private const int Chunk = 32;
    private const int Sealed = Chunk + SealedChunks.TagSize;

    private static readonly byte[] Key = Enumerable.Range(0, 32).Select(i => (byte)i).ToArray();
    private static readonly byte[] Prefix = { 1, 2, 3, 4, 5, 6, 7 };
    private static readonly byte[] Header = { 9, 9 };

    private static byte[] Data(int length) => Enumerable.Range(0, length).Select(i => (byte)(i * 7)).ToArray();

    private static byte[] Seal(byte[] data, bool complete = true)
    {
        using var file = new MemoryStream();
        using (var writer = new SealedChunkWriter(file, Key, Prefix, Header, Chunk))
        {
            // In pieces that don't line up with the chunks.
            for (int i = 0; i < data.Length; i += 5) writer.Write(data, i, Math.Min(5, data.Length - i));
            if (complete) writer.Complete();
        }

        return file.ToArray();
    }

    private static byte[] Open(byte[] payload, byte[]? header = null)
    {
        using var reader = new SealedChunkReader(
            new MemoryStream(payload), payload.Length, Key, Prefix, header ?? Header, Chunk);
        using var data = new MemoryStream();
        reader.CopyTo(data);
        return data.ToArray();
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(31)]
    [InlineData(32)]
    [InlineData(33)]
    [InlineData(64)]
    [InlineData(200)]
    public void ReadsBackWhatWasWritten(int length)
    {
        var data = Data(length);
        var payload = Seal(data);
        Assert.Equal(length + SealedChunks.TagSize * Math.Max(1, (length + Chunk - 1) / Chunk), payload.Length);
        Assert.Equal(data, Open(payload));
    }

    /// <summary>Models look for the end of their data first, so the reader has to be able to move.</summary>
    [Fact]
    public void CanReadFromAnyPosition()
    {
        var data = Data(200);
        var payload = Seal(data);
        using var reader = new SealedChunkReader(new MemoryStream(payload), payload.Length, Key, Prefix, Header, Chunk);
        Assert.Equal(data.Length, reader.Length);
        foreach (int at in new[] { 199, 0, 100, 31, 32, 64 })
        {
            reader.Position = at;
            Assert.Equal(data[at], reader.ReadByte());
        }

        reader.Position = 200;
        Assert.Equal(-1, reader.ReadByte());
    }

    [Theory]
    [InlineData(0)]
    [InlineData(Sealed + 3)]
    [InlineData(2 * Sealed + 4)]
    public void ChangedByte_IsRefused(int position)
    {
        var payload = Seal(Data(70));
        payload[position] ^= 1;
        Assert.ThrowsAny<CryptographicException>(() => Open(payload));
    }

    [Fact]
    public void SwappedChunks_AreRefused()
    {
        var payload = Seal(Data(70));
        var swapped = payload.Skip(Sealed).Take(Sealed).Concat(payload.Take(Sealed)).Concat(payload.Skip(2 * Sealed)).ToArray();
        Assert.ThrowsAny<CryptographicException>(() => Open(swapped));
    }

    [Fact]
    public void MissingLastChunk_IsRefused()
    {
        Assert.ThrowsAny<CryptographicException>(() => Open(Seal(Data(70)).Take(2 * Sealed).ToArray()));
    }

    [Fact]
    public void MissingMiddleChunk_IsRefused()
    {
        var payload = Seal(Data(100));
        Assert.ThrowsAny<CryptographicException>(() => Open(payload.Take(Sealed).Concat(payload.Skip(2 * Sealed)).ToArray()));
    }

    [Fact]
    public void UnfinishedFile_IsRefused()
    {
        Assert.ThrowsAny<CryptographicException>(() => Open(Seal(Data(70), complete: false)));
    }

    /// <summary>After a failed write, a retry must not encrypt other data under a nonce that was already used.</summary>
    [Fact]
    public void RetryAfterAFailedWrite_UsesANewNonce()
    {
        var file = new FailingOnce();
        using var writer = new SealedChunkWriter(file, Key, Prefix, Header, Chunk);
        writer.Write(Data(Chunk), 0, Chunk);
        Assert.Throws<IOException>(() => writer.Write(Data(1), 0, 1));
        writer.Write(new byte[Chunk + 1], 0, Chunk + 1);

        var nonce = new byte[SealedChunks.NonceSize];
        SealedChunks.FillNonce(nonce, Prefix, 0, last: false);
        using var cipher = new AesGcm(Key, SealedChunks.TagSize);
        var plain = new byte[Chunk];
        var written = file.Kept.ToArray();
        Assert.ThrowsAny<CryptographicException>(
            () => cipher.Decrypt(nonce, written.AsSpan(0, Chunk), written.AsSpan(Chunk, SealedChunks.TagSize), plain, Header));
        SealedChunks.FillNonce(nonce, Prefix, 1, last: false);
        cipher.Decrypt(nonce, written.AsSpan(0, Chunk), written.AsSpan(Chunk, SealedChunks.TagSize), plain, Header);
        Assert.Equal(new byte[Chunk], plain);
    }

    private sealed class FailingOnce : MemoryStream
    {
        private bool _failed;

        internal MemoryStream Kept { get; } = new();

        public override void Write(byte[] buffer, int offset, int count)
        {
            if (!_failed)
            {
                _failed = true;
                throw new IOException("The disk is full.");
            }

            Kept.Write(buffer, offset, count);
        }
    }

    [Fact]
    public void ChangedHeader_IsRefused()
    {
        Assert.ThrowsAny<CryptographicException>(() => Open(Seal(Data(70)), new byte[] { 9, 8 }));
    }
}
#endif
