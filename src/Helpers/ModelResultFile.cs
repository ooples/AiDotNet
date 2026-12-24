using System.IO;
using System.IO.Compression;
using System.Security.Cryptography;
using AiDotNet.Deployment.Configuration;
using AiDotNet.Enums;
using AiDotNet.Interfaces;

namespace AiDotNet.Helpers;

/// <summary>What a reader has to know about a result file before it reads the payload.</summary>
[Flags]
internal enum ModelResultFileFlags
{
    None = 0,

    /// <summary>Predictions need more than the model: preprocessing or target scaling.</summary>
    PredictionsNeedResult = 1,

    /// <summary>The JSON section holds the best solution as an object.</summary>
    HasBestSolution = 2,

    /// <summary>The model's metadata offered the model's bytes when the file was written.</summary>
    HasMetadataModelData = 4,
}

/// <summary>How the payload of a result file is compressed.</summary>
internal enum ModelResultFileCompression
{
    None = 0,
    Deflate = 1,
    GZip = 2,
    Brotli = 3,
}

/// <summary>
/// Writes and reads a file that holds a complete result: the model together with the preprocessing and target scaling its answers
/// depend on.
/// </summary>
/// <remarks>
/// The payload starts with a byte that names its compression. Two sections follow, compressed together: the result as
/// JSON and the model's own bytes. The JSON is a run of blocks (a 32-bit length and that many bytes) that ends with a
/// length of zero, so it needn't be held in memory to learn its size. The model's bytes run to the end of the payload in
/// one piece, because models look for the end of their data first.
/// </remarks>
internal static class ModelResultFile
{
    internal const int ContentVersion = 1;
    internal const int ChunkSize = 4 * 1024 * 1024;
    internal const int MaxChunkSize = 64 * 1024 * 1024;
    internal const ModelResultFileFlags KnownFlags = ModelResultFileFlags.PredictionsNeedResult
        | ModelResultFileFlags.HasBestSolution | ModelResultFileFlags.HasMetadataModelData;

    /// <param name="licenseKey">The key to encrypt with; <c>null</c> writes the payload unencrypted.</param>
    internal static void Save(
        string filePath,
        IModelSerializer model,
        int[] inputShape,
        int[] outputShape,
        ModelFileMetadata metadata,
        ModelResultFileFlags flags,
        CompressionConfig? compression,
        string? licenseKey,
        byte[]? decryptionToken,
        Action<Stream> writeResult)
    {
        if (model is null) throw new ArgumentNullException(nameof(model));
        if (writeResult is null) throw new ArgumentNullException(nameof(writeResult));

        void WriteContent(Stream payload)
        {
            using var content = new CompressingWriter(payload, compression);
            WriteBlocks(content, writeResult);
            WriterFor(model)(content);
            content.Complete();
        }

        if (licenseKey is null)
        {
            StreamingModelPersistence.WriteAtomically(filePath, file =>
            {
                var positions = ModelFileHeader.WriteResultHeader(file, model, inputShape, outputShape, metadata,
                    PayloadEncryptionScheme.None, null, null, flags, ChunkSize);
                long start = file.Position;
                using var sha = SHA256.Create();
                using (var hashed = new CryptoStream(PayloadWindowStream.ForWriting(file), sha, CryptoStreamMode.Write))
                {
                    WriteContent(hashed);
                }

                ModelFileHeader.CompleteResultHeader(file, positions, file.Length - start, sha.Hash);
            });
            return;
        }

#if AIDN_LEGACY_TFM
        throw new PlatformNotSupportedException(
            "AIMF payload encryption requires .NET Core 3.0 or later (the net8.0 or net10.0 build of AiDotNet).");
#else
        var (key, salt, scheme) = ModelPayloadEncryption.CreateFileKey(licenseKey, decryptionToken);
        try
        {
            var noncePrefix = RandomNumberGenerator.GetBytes(SealedChunks.NoncePrefixSize);
            StreamingModelPersistence.WriteAtomically(filePath, file =>
            {
                var positions = ModelFileHeader.WriteResultHeader(file, model, inputShape, outputShape, metadata,
                    scheme, salt, noncePrefix, flags, ChunkSize);
                long start = file.Position;
                var associatedData = ModelFileHeader.HashResultHeader(file, positions);
                file.Position = start;
                using (var chunks = new SealedChunkWriter(file, key, noncePrefix, associatedData, ChunkSize))
                {
                    WriteContent(chunks);
                    chunks.Complete();
                }

                ModelFileHeader.CompleteResultHeader(file, positions, file.Length - start, digest: null);
            });
        }
        finally
        {
            CryptographicOperations.ZeroMemory(key);
        }
#endif
    }

    /// <summary>
    /// Checks the whole payload, then passes the result's JSON and a stream with the model's bytes to
    /// <paramref name="use"/>. The stream can seek and is closed afterwards.
    /// </summary>
    internal static TRead Read<TRead>(
        Stream file, ModelFileInfo header, string? licenseKey, byte[]? decryptionToken, Func<string, Stream, TRead> use)
    {
        if (header.PayloadLength > file.Length - header.HeaderLength)
        {
            throw new InvalidDataException(
                $"The AIMF file is truncated: the header declares a {header.PayloadLength}-byte payload but only " +
                $"{file.Length - header.HeaderLength} bytes follow it.");
        }

        if (!header.IsEncrypted)
        {
            if (header.PayloadSha256 is null)
                throw new InvalidDataException("The AIMF file holds a result without the digest that protects it.");
            using var payload = new PayloadWindowStream(file, header.HeaderLength, header.PayloadLength);
            ModelFileHeader.VerifyPayloadDigest(header, payload);
            return ReadContent(payload, use);
        }

        if (licenseKey is null || string.IsNullOrWhiteSpace(licenseKey))
            throw new InvalidOperationException("This model is encrypted. Provide a license key to load it.");

#if AIDN_LEGACY_TFM
        throw new PlatformNotSupportedException(
            "AIMF payload encryption requires .NET Core 3.0 or later (the net8.0 or net10.0 build of AiDotNet).");
#else
        if (header.Salt is not { } salt || header.Nonce is not { Length: SealedChunks.NonceSize } nonce)
            throw new InvalidDataException("The encrypted AIMF file is missing its salt or nonce.");

        var associatedData = ModelFileHeader.HashResultHeader(file, header);
        byte[] key = ModelPayloadEncryption.RecreateFileKey(licenseKey, decryptionToken, salt, header.EncryptionScheme);
        try
        {
            file.Position = header.HeaderLength;
            using var chunks = new SealedChunkReader(file, header.PayloadLength, key,
                nonce.AsSpan(0, SealedChunks.NoncePrefixSize).ToArray(), associatedData, header.ChunkSize);
            chunks.Verify();
            return ReadContent(chunks, use);
        }
        finally
        {
            CryptographicOperations.ZeroMemory(key);
        }
#endif
    }

    private static TRead ReadContent<TRead>(Stream payload, Func<string, Stream, TRead> use)
    {
        payload.Position = 0;
        int codec = payload.ReadByte();
        if (codec == (int)ModelResultFileCompression.None)
        {
            string json = ReadJson(payload);
            using var model = new PayloadWindowStream(payload, payload.Position, payload.Length - payload.Position);
            return use(json, model);
        }

        using var plain = Decompress(payload, codec);
        string text = ReadJson(plain);
        // Compressed data can't seek, so the model's bytes are unpacked first.
        using var unpacked = new ChunkedMemoryStream();
        plain.CopyTo(unpacked);
        unpacked.Position = 0;
        return use(text, unpacked);
    }

    private static Stream Decompress(Stream payload, int codec)
    {
        switch ((ModelResultFileCompression)codec)
        {
            case ModelResultFileCompression.Deflate:
                return new DeflateStream(payload, CompressionMode.Decompress, leaveOpen: true);
            case ModelResultFileCompression.GZip:
                return new GZipStream(payload, CompressionMode.Decompress, leaveOpen: true);
#if NET6_0_OR_GREATER
            case ModelResultFileCompression.Brotli:
                return new BrotliStream(payload, CompressionMode.Decompress, leaveOpen: true);
#else
            case ModelResultFileCompression.Brotli:
                throw new PlatformNotSupportedException(
                    "This file is compressed with Brotli, which needs the net8.0 or net10.0 build of AiDotNet.");
#endif
            default:
                throw new InvalidDataException($"The file uses an unknown compression ({codec}).");
        }
    }

    private static string ReadJson(Stream content)
    {
        using var json = new ChunkedMemoryStream();
        var buffer = new byte[1 << 16];
        while (true)
        {
            Fill(content, buffer, 4);
            int left = buffer[0] | (buffer[1] << 8) | (buffer[2] << 16) | (buffer[3] << 24);
            if (left < 0) throw new InvalidDataException("The result in the file has a block of negative length.");
            if (left == 0) break;
            while (left > 0)
            {
                int take = Math.Min(left, buffer.Length);
                Fill(content, buffer, take);
                json.Write(buffer, 0, take);
                left -= take;
            }
        }

        json.Position = 0;
        using var text = new StreamReader(json, System.Text.Encoding.UTF8);
        return text.ReadToEnd();
    }

    private static void Fill(Stream source, byte[] buffer, int count)
    {
        int read = 0;
        while (read < count)
        {
            int n = source.Read(buffer, read, count - read);
            if (n == 0) throw new EndOfStreamException("The result in the file ends too early.");
            read += n;
        }
    }

    private static Action<Stream> WriterFor(IModelSerializer model)
    {
        if (model is IStreamingModelSerializer streaming)
            return StreamingModelPersistence.SelectWriter(model, streaming.Serialize);

        return destination =>
        {
            var bytes = model.Serialize();
            destination.Write(bytes, 0, bytes.Length);
        };
    }

    private static void WriteBlocks(Stream destination, Action<Stream> write)
    {
        using var blocks = new BlockWriter(destination);
        // Serializers may write many small pieces; the buffer turns them into blocks of a useful size.
        using (var buffered = new BufferedStream(blocks, 1 << 16))
        {
            write(buffered);
        }

        blocks.Complete();
    }

    // The same algorithms as CompressionHelper uses.
    private static ModelResultFileCompression CodecFor(CompressionType type)
    {
        switch (type)
        {
            case CompressionType.None:
                return ModelResultFileCompression.None;
            case CompressionType.HuffmanEncoding:
                return ModelResultFileCompression.Deflate;
            case CompressionType.ProductQuantization:
            case CompressionType.HybridClusteringQuantization:
            case CompressionType.HybridClusteringPruning:
            case CompressionType.HybridHuffmanClustering:
#if NET6_0_OR_GREATER
                return ModelResultFileCompression.Brotli;
#else
                return ModelResultFileCompression.GZip;
#endif
            default:
                return ModelResultFileCompression.GZip;
        }
    }

    /// <summary>
    /// Writes one byte that names the compression, then the content compressed that way.
    /// </summary>
    /// <remarks>
    /// Automatic mode depends on the size of the content. The first <see cref="CompressionHelper.LargeDataSize"/> bytes
    /// are held back to find out whether there is less than that; nothing beyond them can change the choice.
    /// </remarks>
    private sealed class CompressingWriter : Stream
    {
        private readonly Stream _destination;
        private MemoryStream? _held;
        private Stream? _body;

        internal CompressingWriter(Stream destination, CompressionConfig? config)
        {
            _destination = destination;
            if (config is null || config.Mode == ModelCompressionMode.None) Start(CompressionType.None);
            else if (config.Mode == ModelCompressionMode.Automatic) _held = new MemoryStream();
            else Start(config.Type);
        }

        public override bool CanRead => false;
        public override bool CanSeek => false;
        public override bool CanWrite => true;
        public override long Length => throw new NotSupportedException();
        public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); }

        public override void Write(byte[] buffer, int offset, int count)
        {
            if (_held is { } held)
            {
                if (held.Length + count < CompressionHelper.LargeDataSize)
                {
                    held.Write(buffer, offset, count);
                    return;
                }

                Release(held, held.Length + count);
            }

            Body.Write(buffer, offset, count);
        }

        /// <summary>Writes what is still held back or buffered. Without it the content is incomplete.</summary>
        internal void Complete()
        {
            if (_held is { } held) Release(held, held.Length);
            if (!ReferenceEquals(Body, _destination)) Body.Dispose();
        }

        private Stream Body => _body ?? throw new InvalidOperationException("The compression has not been chosen yet.");

        private void Release(MemoryStream held, long size)
        {
            _held = null;
            Start(CompressionHelper.ChooseOptimalCompression(size));
            held.Position = 0;
            held.CopyTo(Body);
        }

        private void Start(CompressionType type)
        {
            var codec = CodecFor(type);
            _destination.WriteByte((byte)codec);
            switch (codec)
            {
                case ModelResultFileCompression.None:
                    _body = _destination;
                    break;
                case ModelResultFileCompression.Deflate:
                    _body = new DeflateStream(_destination, CompressionLevel.Optimal, leaveOpen: true);
                    break;
                case ModelResultFileCompression.GZip:
                    _body = new GZipStream(_destination, CompressionLevel.Optimal, leaveOpen: true);
                    break;
#if NET6_0_OR_GREATER
                case ModelResultFileCompression.Brotli:
                    _body = new BrotliStream(_destination, type == CompressionType.HybridHuffmanClustering
                        ? CompressionLevel.SmallestSize : CompressionLevel.Optimal, leaveOpen: true);
                    break;
#endif
                default:
                    throw new PlatformNotSupportedException($"{codec} compression is not available on this version of .NET.");
            }
        }

        public override void Flush() { }
        public override int Read(byte[] buffer, int offset, int count) => throw new NotSupportedException();
        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
        public override void SetLength(long value) => throw new NotSupportedException();
    }

    private sealed class BlockWriter : Stream
    {
        private readonly Stream _destination;

        internal BlockWriter(Stream destination) => _destination = destination;

        public override bool CanRead => false;
        public override bool CanSeek => false;
        public override bool CanWrite => true;
        public override long Length => throw new NotSupportedException();
        public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); }

        public override void Write(byte[] buffer, int offset, int count)
        {
            // A zero length ends the section, so an empty write must not become a block.
            if (count == 0) return;
            WriteLength(count);
            _destination.Write(buffer, offset, count);
        }

        internal void Complete() => WriteLength(0);

        private void WriteLength(int length)
        {
            var bytes = new[] { (byte)length, (byte)(length >> 8), (byte)(length >> 16), (byte)(length >> 24) };
            _destination.Write(bytes, 0, bytes.Length);
        }

        public override void Flush() { }
        public override int Read(byte[] buffer, int offset, int count) => throw new NotSupportedException();
        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
        public override void SetLength(long value) => throw new NotSupportedException();
    }
}
