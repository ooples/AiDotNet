using System;
using System.IO;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models;

namespace AiDotNet.Helpers;

/// <summary>
/// Shared plumbing for models whose serialized form can pass the 2 GB a single .NET array holds.
/// </summary>
/// <remarks>
/// <para>
/// <see cref="IModelSerializer.Serialize"/> returns one <c>byte[]</c>, and a foundation-scale model does not fit
/// in one: a default SDXL-Lightning stack writes ~3.5 GB of weights, and serializing it into a
/// <see cref="MemoryStream"/> threw "Array dimensions exceeded supported range". Every file save went through that
/// array, so such a model could not be saved at all, whatever memory the machine had.
/// </para>
/// <para>
/// The models that can reach that size implement <see cref="IStreamingModelSerializer"/>, which writes the same
/// payload straight to a stream. File saves and loads route through it here, so the file path never holds the
/// payload in memory, and the array API fails up front with an exception that names the limit and the streaming
/// alternative instead of an out-of-memory error from deep inside a writer.
/// </para>
/// </remarks>
internal static class StreamingModelPersistence
{
    /// <summary>The largest <c>byte[]</c> the runtime allocates (<c>Array.MaxLength</c> on .NET 6+).</summary>
    internal const long MaxByteArrayLength = 0x7FFFFFC7;

    private const int FileBufferSize = 1 << 20;

    /// <summary>
    /// Runs <paramref name="writePayload"/> into a bounded in-memory stream and returns its bytes, failing on the
    /// first write that would make the result too large for one array.
    /// </summary>
    internal static byte[] ToByteArray(IModelSerializer model, Action<Stream> writePayload)
    {
        if (model is null) throw new ArgumentNullException(nameof(model));
        if (writePayload is null) throw new ArgumentNullException(nameof(writePayload));

        using var buffer = new ChunkedMemoryStream(MaxByteArrayLength, length => TooLargeForArray(model, length));
        writePayload(buffer);
        var result = new byte[buffer.Length];
        buffer.Position = 0;
        int read = 0;
        while (read < result.Length)
        {
            int n = buffer.Read(result, read, result.Length - read);
            if (n == 0) throw new EndOfStreamException("The in-memory payload ended before its recorded length.");
            read += n;
        }

        return result;
    }

    /// <summary>
    /// Fails fast when a payload estimated before writing anything already cannot fit in one array.
    /// </summary>
    internal static void ThrowIfTooLargeForArray(IModelSerializer model, long estimatedBytes)
    {
        if (estimatedBytes > MaxByteArrayLength) throw TooLargeForArray(model, estimatedBytes);
    }

    internal static NotSupportedException TooLargeForArray(IModelSerializer model, long bytes)
        => new NotSupportedException(
            $"{model.GetType().Name} serializes to at least {bytes:N0} bytes, which is more than the " +
            $"{MaxByteArrayLength:N0} bytes a single .NET byte array can hold, so Serialize() cannot return it. " +
            $"Use {nameof(IModelSerializer.SaveModel)}(filePath) or " +
            $"{nameof(IStreamingModelSerializer)}.{nameof(IStreamingModelSerializer.Serialize)}(Stream), " +
            "which stream the payload without building it in memory.");

    /// <summary>
    /// Writes an AIMF model file whose payload is streamed by <paramref name="writePayload"/>.
    /// </summary>
    /// <remarks>
    /// A failed save deletes the partial file, matching the array route, which never created the file
    /// before the payload existed.
    /// </remarks>
    internal static void SaveToFile(
        string filePath,
        IModelSerializer model,
        int[] inputShape,
        int[] outputShape,
        DynamicShapeInfo? dynamicShapeInfo,
        Action<Stream> writePayload)
    {
        if (string.IsNullOrWhiteSpace(filePath))
            throw new ArgumentException("File path cannot be null or empty.", nameof(filePath));
        if (model is null) throw new ArgumentNullException(nameof(model));
        if (writePayload is null) throw new ArgumentNullException(nameof(writePayload));

        string fullPath = Path.GetFullPath(filePath);
        string? directory = Path.GetDirectoryName(fullPath);
        if (!string.IsNullOrEmpty(directory) && !Directory.Exists(directory))
            Directory.CreateDirectory(directory);

        bool completed = false;
        try
        {
            using var file = new FileStream(fullPath, FileMode.Create, FileAccess.ReadWrite, FileShare.None, FileBufferSize);
            long lengthOffset = ModelFileHeader.WriteStreamingHeader(
                file, model, inputShape, outputShape, SerializationFormat.Binary, dynamicShapeInfo);
            long payloadStart = file.Position;
            writePayload(file);
            long payloadEnd = file.Position;

            file.Position = lengthOffset;
            using (var writer = new BinaryWriter(file, System.Text.Encoding.UTF8, leaveOpen: true))
            {
                writer.Write(payloadEnd - payloadStart);
                writer.Flush();
            }

            file.Position = payloadEnd;
            file.Flush();
            completed = true;
        }
        finally
        {
            if (!completed && File.Exists(fullPath)) File.Delete(fullPath);
        }
    }

    /// <summary>
    /// Opens an AIMF model file and hands <paramref name="readPayload"/> a read-only window over exactly its
    /// payload, read from disk on demand.
    /// </summary>
    /// <param name="filePath">The model file.</param>
    /// <param name="allowHeaderless">
    /// True for model families that also accept a legacy file with no AIMF header, whose whole content is the
    /// payload.
    /// </param>
    /// <param name="readPayload">Reads the payload from the window it is given.</param>
    internal static void LoadFromFile(string filePath, bool allowHeaderless, Action<Stream> readPayload)
    {
        if (string.IsNullOrWhiteSpace(filePath))
            throw new ArgumentException("File path cannot be null or empty.", nameof(filePath));
        if (readPayload is null) throw new ArgumentNullException(nameof(readPayload));
        if (!File.Exists(filePath))
            throw new FileNotFoundException($"Model file not found: {filePath}", filePath);

        using var file = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read, FileBufferSize);
        long payloadStart;
        long payloadLength;
        if (StartsWithHeader(file))
        {
            file.Position = 0;
            var info = ModelFileHeader.ReadHeaderFromStream(file);
            if (info.IsEncrypted)
                throw new InvalidOperationException(
                    "This model file is encrypted. Load it with ModelLoader.Load and the license key it was saved with.");
            payloadStart = info.HeaderLength;
            payloadLength = info.PayloadLength;
        }
        else if (allowHeaderless)
        {
            payloadStart = 0;
            payloadLength = file.Length;
        }
        else
        {
            throw new InvalidOperationException(
                "Data does not contain a valid AIMF envelope header. " +
                "This is not a valid AIMF model file. " +
                "Models must be saved with the AIMF envelope format.");
        }

        using var window = new PayloadWindowStream(file, payloadStart, payloadLength);
        readPayload(window);
    }

    private static bool StartsWithHeader(Stream stream)
    {
        stream.Position = 0;
        var magic = new byte[sizeof(int)];
        int read = 0;
        while (read < magic.Length)
        {
            int n = stream.Read(magic, read, magic.Length - read);
            if (n == 0) return false;
            read += n;
        }

        return ModelFileHeader.HasHeader(magic);
    }

    /// <summary>
    /// Validates a stream handed to a public <c>Deserialize(Stream)</c>.
    /// </summary>
    internal static void RequireReadableSeekable(Stream source, string parameterName)
    {
        if (source is null) throw new ArgumentNullException(parameterName);
        if (!source.CanRead) throw new ArgumentException("Stream must be readable.", parameterName);
        if (!source.CanSeek)
            throw new ArgumentException(
                "Stream must be seekable: the payload ends with a declared-state trailer that is located from the end.",
                parameterName);
    }

    /// <summary>
    /// Validates a stream handed to a public <c>Serialize(Stream)</c>.
    /// </summary>
    internal static void RequireWritable(Stream destination, string parameterName)
    {
        if (destination is null) throw new ArgumentNullException(parameterName);
        if (!destination.CanWrite) throw new ArgumentException("Stream must be writable.", parameterName);
    }
}
