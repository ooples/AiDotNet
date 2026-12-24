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
/// Writes a complete result to a file: the model together with the preprocessing and target scaling its answers
/// depend on.
/// </summary>
/// <remarks>
/// The payload has two sections, the result as JSON and the model's own bytes. Each section is a run of blocks (a
/// 32-bit length and that many bytes) that ends with a length of zero, so neither has to be held in memory to learn
/// its size.
/// </remarks>
internal static class ModelResultFile
{
    internal const int ContentVersion = 1;
    internal const int ChunkSize = 4 * 1024 * 1024;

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

        var codec = CodecFor(compression);
        void WriteContent(Stream payload) => Compressed(payload, codec, content =>
        {
            WriteSection(content, writeResult);
            WriteSection(content, WriterFor(model));
        });

        if (licenseKey is null)
        {
            StreamingModelPersistence.WriteAtomically(filePath, file =>
            {
                var positions = ModelFileHeader.WriteResultHeader(file, model, inputShape, outputShape, metadata,
                    PayloadEncryptionScheme.None, null, null, flags, codec, ChunkSize);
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
                    scheme, salt, noncePrefix, flags, codec, ChunkSize);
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

    private static void WriteSection(Stream destination, Action<Stream> write)
    {
        using var blocks = new BlockWriter(destination);
        // Serializers may write many small pieces; the buffer turns them into blocks of a useful size.
        using (var buffered = new BufferedStream(blocks, 1 << 16))
        {
            write(buffered);
        }

        blocks.Complete();
    }

    private static ModelResultFileCompression CodecFor(CompressionConfig? config)
    {
        if (config is null || config.Mode == ModelCompressionMode.None) return ModelResultFileCompression.None;

        // The same algorithms as CompressionHelper. Automatic mode chooses by size there; the size isn't known here
        // before the content has been written, so it takes the choice for large data.
        var type = config.Mode == ModelCompressionMode.Automatic ? CompressionType.HybridHuffmanClustering : config.Type;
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

    private static void Compressed(Stream destination, ModelResultFileCompression codec, Action<Stream> write)
    {
        switch (codec)
        {
            case ModelResultFileCompression.None:
                write(destination);
                return;
            case ModelResultFileCompression.Deflate:
                using (var deflate = new DeflateStream(destination, CompressionLevel.Optimal, leaveOpen: true)) write(deflate);
                return;
            case ModelResultFileCompression.GZip:
                using (var gzip = new GZipStream(destination, CompressionLevel.Optimal, leaveOpen: true)) write(gzip);
                return;
#if NET6_0_OR_GREATER
            case ModelResultFileCompression.Brotli:
                using (var brotli = new BrotliStream(destination, CompressionLevel.Optimal, leaveOpen: true)) write(brotli);
                return;
#endif
            default:
                throw new PlatformNotSupportedException($"{codec} compression is not available on this version of .NET.");
        }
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
