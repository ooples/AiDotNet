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

        WriteAtomically(filePath, file =>
        {
            long lengthOffset = ModelFileHeader.WriteStreamingHeader(
                file, model, inputShape, outputShape, SerializationFormat.Binary, dynamicShapeInfo);
            long payloadStart = file.Position;
            using (var payload = PayloadWindowStream.ForWriting(file))
            {
                writePayload(payload);
                payload.Flush();
            }

            long payloadLength = file.Length - payloadStart;
            file.Position = lengthOffset;
            using (var writer = new BinaryWriter(file, System.Text.Encoding.UTF8, leaveOpen: true))
            {
                writer.Write(payloadLength);
                writer.Flush();
            }
        });
    }

    /// <summary>
    /// Lets <paramref name="write"/> fill a new file, and puts it at <paramref name="filePath"/> only once it is complete.
    /// </summary>
    internal static void WriteAtomically(string filePath, Action<FileStream> write)
    {
        if (string.IsNullOrWhiteSpace(filePath))
            throw new ArgumentException("File path cannot be null or empty.", nameof(filePath));
        if (write is null) throw new ArgumentNullException(nameof(write));

        string fullPath = Path.GetFullPath(filePath);
        string? directory = Path.GetDirectoryName(fullPath);
        if (!string.IsNullOrEmpty(directory) && !Directory.Exists(directory))
            Directory.CreateDirectory(directory);

        // Written beside the destination and published only once complete, so a failure part-way through (a
        // disk-space check, a serializer throwing) leaves the previous checkpoint exactly as it was.
        string tempPath = Path.Combine(
            string.IsNullOrEmpty(directory) ? "." : directory!,
            "." + Path.GetFileName(fullPath) + "." + Guid.NewGuid().ToString("N") + ".tmp");
        try
        {
            using (var file = new FileStream(tempPath, FileMode.CreateNew, FileAccess.ReadWrite, FileShare.None, FileBufferSize))
            {
                write(file);
                file.Flush(flushToDisk: true);
            }

            Publish(tempPath, fullPath);
        }
        finally
        {
            if (File.Exists(tempPath)) File.Delete(tempPath);
        }
    }

    private static void Publish(string tempPath, string destinationPath)
    {
        if (File.Exists(destinationPath))
        {
            File.Replace(tempPath, destinationPath, destinationBackupFileName: null);
        }
        else
        {
            File.Move(tempPath, destinationPath);
        }
    }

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
            using (var digestWindow = new PayloadWindowStream(file, payloadStart, payloadLength))
            {
                ModelFileHeader.VerifyPayloadDigest(info, digestWindow);
            }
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
    /// <summary>
    /// Returns the writer a file save must use for <paramref name="model"/>: the streaming writer, unless the model's
    /// type overrides <see cref="IModelSerializer.Serialize()"/> below the type that supplies its streaming
    /// <c>Serialize(Stream)</c>. Such an override (a subclass written against the byte-array surface, adding a format
    /// prefix or a field the base does not know about) is what a file save called before streaming existed, so it
    /// keeps being called.
    /// </summary>
    internal static Action<Stream> SelectWriter(IModelSerializer model, Action<Stream> streamingWriter)
    {
        if (model is null) throw new ArgumentNullException(nameof(model));
        if (streamingWriter is null) throw new ArgumentNullException(nameof(streamingWriter));
        if (!ByteArrayOverrideIsMoreDerived(model.GetType(), nameof(IModelSerializer.Serialize), Type.EmptyTypes))
            return streamingWriter;

        return destination =>
        {
            byte[] bytes;
            // The caller has already run the save gate; the override's own call into the base must not run it again.
            using (ModelPersistenceGuard.InternalOperation())
            {
                bytes = model.Serialize();
            }

            destination.Write(bytes, 0, bytes.Length);
        };
    }

    /// <summary>Reads a payload into a model in the way the model supports.</summary>
    // Chosen from the instance, not from its registered type: a factory may hand back a byte-only serializer, or a
    // subclass that overrides Deserialize(byte[]), and that instance receives the payload as one array.
    internal static Action<Stream> ReaderFor(IModelSerializer model)
        => SelectReader(model, model is IStreamingModelSerializer streaming ? (Action<Stream>)streaming.Deserialize : null);

    /// <summary>
    /// Returns the reader a file load must use for <paramref name="model"/>: the streaming reader, unless the model is
    /// not a streaming serializer at all or its type overrides <c>Deserialize(byte[])</c> below the type that supplies
    /// its streaming <c>Deserialize(Stream)</c>. Those models receive the payload as one array, as they always did.
    /// </summary>
    internal static Action<Stream> SelectReader(IModelSerializer model, Action<Stream>? streamingReader)
    {
        if (model is null) throw new ArgumentNullException(nameof(model));
        if (streamingReader is not null
            && !ByteArrayOverrideIsMoreDerived(model.GetType(), nameof(IModelSerializer.Deserialize), new[] { typeof(byte[]) }))
            return streamingReader;

        return source =>
        {
            var bytes = ReadToArray(model, source);
            using (ModelPersistenceGuard.InternalOperation())
            {
                model.Deserialize(bytes);
            }
        };
    }

    private static bool ByteArrayOverrideIsMoreDerived(Type runtimeType, string methodName, Type[] arraySignature)
    {
        const System.Reflection.BindingFlags flags =
            System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.Instance;
        var arrayMethod = runtimeType.GetMethod(methodName, flags, binder: null, arraySignature, modifiers: null);
        var streamMethod = runtimeType.GetMethod(methodName, flags, binder: null, new[] { typeof(Stream) }, modifiers: null);
        if (arrayMethod?.DeclaringType is not { } arrayOwner) return false;
        if (streamMethod?.DeclaringType is not { } streamOwner) return true;
        return arrayOwner != streamOwner && arrayOwner.IsSubclassOf(streamOwner);
    }

    private static byte[] ReadToArray(IModelSerializer model, Stream source)
    {
        long remaining = source.CanSeek ? source.Length - source.Position : -1;
        if (remaining > MaxByteArrayLength) throw TooLargeForArray(model, remaining);
        if (remaining >= 0)
        {
            var result = new byte[remaining];
            int read = 0;
            while (read < result.Length)
            {
                int n = source.Read(result, read, result.Length - read);
                if (n == 0) throw new EndOfStreamException("The model payload ended before its recorded length.");
                read += n;
            }

            return result;
        }

        using var copy = new MemoryStream();
        source.CopyTo(copy);
        return copy.ToArray();
    }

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
