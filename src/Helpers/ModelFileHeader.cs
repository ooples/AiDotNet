using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models;

namespace AiDotNet.Helpers;

/// <summary>
/// Contains parsed metadata from an AIMF (AI Model File) envelope header.
/// </summary>
/// <remarks>
/// <b>For Beginners:</b> When a model file is saved with the AIMF envelope, the header contains
/// metadata that describes the model without needing to load it fully. This record holds
/// all the information extracted from that header.
/// </remarks>
public sealed class ModelFileInfo
{
    /// <summary>
    /// Gets the envelope format version.
    /// </summary>
    public int EnvelopeVersion { get; }

    /// <summary>
    /// Gets the serialization format of the model payload.
    /// </summary>
    public SerializationFormat Format { get; }

    /// <summary>
    /// Gets the short type name of the model (e.g., "ConvolutionalNeuralNetwork`1").
    /// </summary>
    public string TypeName { get; }

    /// <summary>
    /// Gets the assembly-qualified type name for fallback resolution.
    /// </summary>
    public string AssemblyQualifiedName { get; }

    /// <summary>
    /// Gets the input shape of the model, or empty array if not available.
    /// </summary>
    public int[] InputShape { get; }

    /// <summary>
    /// Gets the output shape of the model, or empty array if not available.
    /// </summary>
    public int[] OutputShape { get; }

    /// <summary>
    /// Gets the length of the model payload in bytes.
    /// </summary>
    public long PayloadLength { get; }

    /// <summary>
    /// Gets the byte offset where the payload starts in the original data.
    /// </summary>
    public int HeaderLength { get; }

    /// <summary>
    /// Gets the dynamic shape information describing which dimensions are variable.
    /// </summary>
    public DynamicShapeInfo DynamicShapeInfo { get; }

    /// <summary>
    /// Gets the encryption scheme applied to the payload.
    /// </summary>
    public PayloadEncryptionScheme EncryptionScheme { get; }

    /// <summary>
    /// Gets the PBKDF2 salt used for key derivation when the payload is encrypted, or null if unencrypted.
    /// </summary>
    public byte[]? Salt { get; }

    /// <summary>
    /// Gets the AES-GCM nonce (IV) when the payload is encrypted, or null if unencrypted.
    /// </summary>
    public byte[]? Nonce { get; }

    /// <summary>
    /// Gets the AES-GCM authentication tag when the payload is encrypted, or null if unencrypted.
    /// </summary>
    public byte[]? Tag { get; }

    /// <summary>
    /// Gets whether the payload is encrypted and requires a license key to load.
    /// </summary>
    public bool IsEncrypted => EncryptionScheme != PayloadEncryptionScheme.None;

    /// <summary>
    /// Gets the descriptive and provenance metadata from the header (name, version, SPDX license, authors, tags,
    /// properties, producer and element type). Empty for a version-1 file, which carries none.
    /// </summary>
    public ModelFileMetadata Metadata { get; } = ModelFileMetadata.None;

    /// <summary>
    /// Gets the SHA-256 digest of the stored payload bytes (after encryption, when the payload is encrypted), or
    /// null when the file carries none (a version-1 file, or a payload streamed to disk). Loading checks it, so a
    /// corrupted or truncated file fails with a clear error instead of deserializing damaged weights.
    /// </summary>
    public byte[]? PayloadSha256 { get; }

    /// <summary>What a file that holds a complete result says about it; none for other files.</summary>
    internal ModelResultFileFlags ResultFlags { get; set; }

    /// <summary>The number of bytes encrypted together in a file that holds a complete result.</summary>
    internal int ChunkSize { get; set; }

    /// <summary>
    /// Creates a new ModelFileInfo with the specified header values.
    /// </summary>
    public ModelFileInfo(
        int envelopeVersion,
        SerializationFormat format,
        string typeName,
        string assemblyQualifiedName,
        int[] inputShape,
        int[] outputShape,
        long payloadLength,
        int headerLength,
        DynamicShapeInfo? dynamicShapeInfo = null,
        PayloadEncryptionScheme encryptionScheme = PayloadEncryptionScheme.None,
        byte[]? salt = null,
        byte[]? nonce = null,
        byte[]? tag = null)
    {
        EnvelopeVersion = envelopeVersion;
        Format = format;
        TypeName = typeName ?? string.Empty;
        AssemblyQualifiedName = assemblyQualifiedName ?? string.Empty;
        InputShape = inputShape ?? Array.Empty<int>();
        OutputShape = outputShape ?? Array.Empty<int>();
        PayloadLength = payloadLength;
        HeaderLength = headerLength;
        DynamicShapeInfo = dynamicShapeInfo ?? DynamicShapeInfo.None;
        EncryptionScheme = encryptionScheme;
        Salt = salt;
        Nonce = nonce;
        Tag = tag;
    }

    internal ModelFileInfo(
        int envelopeVersion,
        SerializationFormat format,
        string typeName,
        string assemblyQualifiedName,
        int[] inputShape,
        int[] outputShape,
        long payloadLength,
        int headerLength,
        DynamicShapeInfo? dynamicShapeInfo,
        PayloadEncryptionScheme encryptionScheme,
        byte[]? salt,
        byte[]? nonce,
        byte[]? tag,
        ModelFileMetadata metadata,
        byte[]? payloadSha256)
        : this(envelopeVersion, format, typeName, assemblyQualifiedName, inputShape, outputShape, payloadLength,
            headerLength, dynamicShapeInfo, encryptionScheme, salt, nonce, tag)
    {
        Metadata = metadata ?? ModelFileMetadata.None;
        PayloadSha256 = payloadSha256;
    }
}

/// <summary>
/// Provides methods for reading and writing the AIMF (AI Model File) binary envelope header.
/// </summary>
/// <remarks>
/// <b>For Beginners:</b> When you save a machine learning model, this helper wraps the model data
/// with a small header that describes what type of model it is, its input/output shapes, and
/// what format the data is in. This allows tools to identify and load models automatically
/// without needing to know the model type in advance.
///
/// The envelope format (v1) is:
/// <code>
/// [Magic: 4 bytes "AIMF"]
/// [Envelope version: int32]
/// [Serialization format: int32]
/// [Type name: length-prefixed string]
/// [Assembly-qualified name: length-prefixed string]
/// [Input shape rank: int32] [Input shape dims: int32[]]
/// [Output shape rank: int32] [Output shape dims: int32[]]
/// [Dynamic input dim count: int32] [Dynamic input dim indices: int32[]]
/// [Dynamic output dim count: int32] [Dynamic output dim indices: int32[]]
/// [Encryption scheme: int32]
/// [If encrypted: Salt 16 bytes, Nonce 12 bytes, Tag 16 bytes]
/// [Payload length: int64]
/// [Payload: byte[] - plaintext or AES-256-GCM ciphertext]
/// </code>
///
/// The existing Serialize() output is stored unchanged as the payload (or encrypted).
/// The header is always plaintext, allowing Inspect() to read metadata without a key.
/// </remarks>
public static class ModelFileHeader
{
    /// <summary>
    /// Magic bytes identifying an AIMF envelope: 0x41 0x49 0x4D 0x46 = "AIMF".
    /// </summary>
    public const int AimfMagic = 0x41494D46;

    /// <summary>
    /// Current envelope version. Version 1 includes dynamic shapes and encryption support; version 2 adds the
    /// <see cref="ModelFileMetadata"/> section and the payload's SHA-256 digest. Version-1 files still load.
    /// </summary>
    public const int CurrentEnvelopeVersion = 2;

    /// <summary>Size of the SHA-256 payload digest in bytes.</summary>
    private const int PayloadDigestBytes = 32;

    /// <summary>
    /// Wraps serialized model data with an AIMF envelope header.
    /// </summary>
    /// <param name="payload">The serialized model data from Serialize().</param>
    /// <param name="model">The model instance, used to extract type information.</param>
    /// <param name="inputShape">The input shape of the model. Pass empty array if unknown.</param>
    /// <param name="outputShape">The output shape of the model. Pass empty array if unknown.</param>
    /// <param name="format">The serialization format of the payload.</param>
    /// <param name="dynamicShapeInfo">Optional dynamic shape information. If null, no dynamic dimensions are written.</param>
    /// <returns>A byte array containing the AIMF header followed by the payload.</returns>
    public static byte[] WrapWithHeader(
        byte[] payload,
        IModelSerializer model,
        int[] inputShape,
        int[] outputShape,
        SerializationFormat format,
        DynamicShapeInfo? dynamicShapeInfo = null)
    {
        return WrapWithHeaderInternal(
            payload, model, inputShape, outputShape, format, dynamicShapeInfo,
            PayloadEncryptionScheme.None, null, null, null, null);
    }

    /// <summary>
    /// Wraps serialized model data with an AIMF envelope header that includes encryption metadata.
    /// The payload should already be encrypted before calling this method.
    /// </summary>
    /// <param name="encryptedPayload">The AES-256-GCM encrypted model data.</param>
    /// <param name="model">The model instance, used to extract type information.</param>
    /// <param name="inputShape">The input shape of the model.</param>
    /// <param name="outputShape">The output shape of the model.</param>
    /// <param name="format">The serialization format of the original (pre-encryption) payload.</param>
    /// <param name="salt">The 16-byte PBKDF2 salt used for key derivation.</param>
    /// <param name="nonce">The 12-byte AES-GCM nonce.</param>
    /// <param name="tag">The 16-byte AES-GCM authentication tag.</param>
    /// <param name="dynamicShapeInfo">Optional dynamic shape information.</param>
    /// <returns>A byte array containing the AIMF header followed by the encrypted payload.</returns>
    public static byte[] WrapWithHeaderEncrypted(
        byte[] encryptedPayload,
        IModelSerializer model,
        int[] inputShape,
        int[] outputShape,
        SerializationFormat format,
        byte[] salt,
        byte[] nonce,
        byte[] tag,
        DynamicShapeInfo? dynamicShapeInfo = null)
    {
        if (salt is null)
        {
            throw new ArgumentNullException(nameof(salt));
        }

        if (salt.Length != 16)
        {
            throw new ArgumentException($"Salt must be exactly 16 bytes, got {salt.Length}.", nameof(salt));
        }

        if (nonce is null)
        {
            throw new ArgumentNullException(nameof(nonce));
        }

        if (nonce.Length != 12)
        {
            throw new ArgumentException($"Nonce must be exactly 12 bytes, got {nonce.Length}.", nameof(nonce));
        }

        if (tag is null)
        {
            throw new ArgumentNullException(nameof(tag));
        }

        if (tag.Length != 16)
        {
            throw new ArgumentException($"Tag must be exactly 16 bytes, got {tag.Length}.", nameof(tag));
        }

        return WrapWithHeaderInternal(
            encryptedPayload, model, inputShape, outputShape, format, dynamicShapeInfo,
            PayloadEncryptionScheme.AesGcm256, salt, nonce, tag, null);
    }

    /// <summary>
    /// Wraps an encrypted payload with an AIMF header using a specified encryption scheme.
    /// </summary>
    public static byte[] WrapWithHeaderEncrypted(
        byte[] encryptedPayload,
        IModelSerializer model,
        int[] inputShape,
        int[] outputShape,
        SerializationFormat format,
        byte[] salt,
        byte[] nonce,
        byte[] tag,
        PayloadEncryptionScheme scheme,
        DynamicShapeInfo? dynamicShapeInfo = null)
    {
        if (salt is null)
        {
            throw new ArgumentNullException(nameof(salt));
        }

        if (salt.Length != 16)
        {
            throw new ArgumentException($"Salt must be exactly 16 bytes, got {salt.Length}.", nameof(salt));
        }

        if (nonce is null)
        {
            throw new ArgumentNullException(nameof(nonce));
        }

        if (nonce.Length != 12)
        {
            throw new ArgumentException($"Nonce must be exactly 12 bytes, got {nonce.Length}.", nameof(nonce));
        }

        if (tag is null)
        {
            throw new ArgumentNullException(nameof(tag));
        }

        if (tag.Length != 16)
        {
            throw new ArgumentException($"Tag must be exactly 16 bytes, got {tag.Length}.", nameof(tag));
        }

        return WrapWithHeaderEncrypted(encryptedPayload, model, inputShape, outputShape, format, salt, nonce, tag,
            scheme, dynamicShapeInfo, null);
    }

    /// <summary>
    /// Wraps an encrypted payload with an AIMF header that carries the given descriptive metadata.
    /// </summary>
    internal static byte[] WrapWithHeaderEncrypted(
        byte[] encryptedPayload,
        IModelSerializer model,
        int[] inputShape,
        int[] outputShape,
        SerializationFormat format,
        byte[] salt,
        byte[] nonce,
        byte[] tag,
        PayloadEncryptionScheme scheme,
        DynamicShapeInfo? dynamicShapeInfo,
        ModelFileMetadata? metadata)
    {
        if (salt is null) throw new ArgumentNullException(nameof(salt));
        if (salt.Length != 16)
            throw new ArgumentException($"Salt must be exactly 16 bytes, got {salt.Length}.", nameof(salt));
        if (nonce is null) throw new ArgumentNullException(nameof(nonce));
        if (nonce.Length != 12)
            throw new ArgumentException($"Nonce must be exactly 12 bytes, got {nonce.Length}.", nameof(nonce));
        if (tag is null) throw new ArgumentNullException(nameof(tag));
        if (tag.Length != 16)
            throw new ArgumentException($"Tag must be exactly 16 bytes, got {tag.Length}.", nameof(tag));
        if (scheme == PayloadEncryptionScheme.None)
            throw new ArgumentException("An encrypted payload needs an encryption scheme other than None.", nameof(scheme));

        return WrapWithHeaderInternal(
            encryptedPayload, model, inputShape, outputShape, format, dynamicShapeInfo,
            scheme, salt, nonce, tag, metadata);
    }

    private static byte[] WrapWithHeaderInternal(
        byte[] payload,
        IModelSerializer model,
        int[] inputShape,
        int[] outputShape,
        SerializationFormat format,
        DynamicShapeInfo? dynamicShapeInfo,
        PayloadEncryptionScheme encryptionScheme,
        byte[]? salt,
        byte[]? nonce,
        byte[]? tag,
        ModelFileMetadata? metadata)
    {
        if (payload is null)
        {
            throw new ArgumentNullException(nameof(payload));
        }

        if (model is null)
        {
            throw new ArgumentNullException(nameof(model));
        }

        byte[] digest;
        using (var sha = System.Security.Cryptography.SHA256.Create())
        {
            digest = sha.ComputeHash(payload);
        }

        using var ms = new MemoryStream();
        using var writer = new BinaryWriter(ms);
        WriteHeaderFields(writer, model, inputShape, outputShape, format, dynamicShapeInfo,
            encryptionScheme, salt, nonce, tag, metadata ?? ModelFileMetadata.ProducerOnly(), digest);

        // Payload length
        writer.Write((long)payload.Length);

        // Payload
        writer.Write(payload);

        writer.Flush();
        return ms.ToArray();
    }

    /// <summary>
    /// Writes an AIMF header for a payload that is streamed after it, and returns the stream offset of the
    /// payload-length field, which the caller patches once the payload has been written.
    /// </summary>
    /// <remarks>
    /// <see cref="WrapWithHeader"/> needs the whole payload as one <c>byte[]</c>, which caps a model file at
    /// the 2 GB a single .NET array can hold. The length field is already a 64-bit value, so the format itself
    /// has no such cap; only the in-memory route did. Streaming the payload straight into the file lifts it.
    /// </remarks>
    internal static long WriteStreamingHeader(
        Stream destination,
        IModelSerializer model,
        int[] inputShape,
        int[] outputShape,
        SerializationFormat format,
        DynamicShapeInfo? dynamicShapeInfo)
    {
        if (destination is null) throw new ArgumentNullException(nameof(destination));
        if (!destination.CanSeek)
            throw new ArgumentException("A streamed AIMF payload needs a seekable destination.", nameof(destination));
        if (model is null) throw new ArgumentNullException(nameof(model));

        using var writer = new BinaryWriter(destination, System.Text.Encoding.UTF8, leaveOpen: true);
        // The payload is not known yet, so a streamed file carries no digest.
        WriteHeaderFields(writer, model, inputShape, outputShape, format, dynamicShapeInfo,
            PayloadEncryptionScheme.None, null, null, null, ModelFileMetadata.ProducerOnly(), null);
        writer.Flush();
        long lengthOffset = destination.Position;
        writer.Write(0L);
        writer.Flush();
        return lengthOffset;
    }

    /// <summary>
    /// The version of files that hold a complete result (<see cref="ModelResultFile"/>). Files that hold only a model
    /// keep <see cref="CurrentEnvelopeVersion"/>, so readers of that version still open them.
    /// </summary>
    internal const int ResultEnvelopeVersion = 3;

    /// <summary>Where the fields are that are filled in after the payload has been written.</summary>
    internal readonly struct ResultHeaderPositions
    {
        internal ResultHeaderPositions(long start, long? digest, long payloadLength)
        {
            Start = start;
            Digest = digest;
            PayloadLength = payloadLength;
        }

        internal long Start { get; }
        internal long? Digest { get; }
        internal long PayloadLength { get; }
    }

    /// <summary>
    /// Writes the header of a file that holds a complete result: the fields every AIMF file has, then the content
    /// version, the flags, the chunk size and the payload length.
    /// </summary>
    internal static ResultHeaderPositions WriteResultHeader(
        Stream destination,
        IModelSerializer model,
        int[] inputShape,
        int[] outputShape,
        ModelFileMetadata metadata,
        PayloadEncryptionScheme scheme,
        byte[]? salt,
        byte[]? noncePrefix,
        ModelResultFileFlags flags,
        int chunkSize)
    {
        bool encrypted = scheme != PayloadEncryptionScheme.None;
        byte[]? nonce = null;
        if (encrypted)
        {
            if (noncePrefix is null) throw new ArgumentNullException(nameof(noncePrefix));
            nonce = new byte[12];
            Buffer.BlockCopy(noncePrefix, 0, nonce, 0, noncePrefix.Length);
        }

        long start = destination.Position;
        using var writer = new BinaryWriter(destination, System.Text.Encoding.UTF8, leaveOpen: true);
        // Every chunk of an encrypted payload carries its own tag, so the header's tag stays zero and there is no digest.
        WriteHeaderFields(writer, model, inputShape, outputShape, SerializationFormat.Binary, null, scheme, salt, nonce,
            encrypted ? new byte[16] : null, metadata, encrypted ? null : new byte[PayloadDigestBytes], ResultEnvelopeVersion);
        writer.Flush();
        long? digest = encrypted ? null : destination.Position - PayloadDigestBytes;
        writer.Write(ModelResultFile.ContentVersion);
        writer.Write((int)flags);
        writer.Write(chunkSize);
        writer.Flush();
        long payloadLength = destination.Position;
        writer.Write(0L);
        writer.Flush();
        return new ResultHeaderPositions(start, digest, payloadLength);
    }

    /// <summary>The same hash for a header that has been read.</summary>
    internal static byte[] HashResultHeader(Stream file, ModelFileInfo info)
        => HashResultHeader(file, new ResultHeaderPositions(0, null, info.HeaderLength - sizeof(long)));

    /// <summary>Hashes the header up to the payload length, to bind an encrypted payload to it.</summary>
    internal static byte[] HashResultHeader(Stream file, ResultHeaderPositions positions)
    {
        using var header = new PayloadWindowStream(file, positions.Start, positions.PayloadLength - positions.Start);
        using var sha = System.Security.Cryptography.SHA256.Create();
        return sha.ComputeHash(header);
    }

    /// <summary>Fills in what is known only after the payload has been written.</summary>
    internal static void CompleteResultHeader(
        Stream file, ResultHeaderPositions positions, long payloadLength, byte[]? digest)
    {
        using var writer = new BinaryWriter(file, System.Text.Encoding.UTF8, leaveOpen: true);
        if (positions.Digest is { } digestPosition)
        {
            if (digest is null || digest.Length != PayloadDigestBytes)
                throw new ArgumentException($"The payload digest must be {PayloadDigestBytes} bytes.", nameof(digest));
            file.Position = digestPosition;
            writer.Write(digest);
            writer.Flush();
        }

        file.Position = positions.PayloadLength;
        writer.Write(payloadLength);
        writer.Flush();
    }

    private static void WriteHeaderFields(
        BinaryWriter writer,
        IModelSerializer model,
        int[] inputShape,
        int[] outputShape,
        SerializationFormat format,
        DynamicShapeInfo? dynamicShapeInfo,
        PayloadEncryptionScheme encryptionScheme,
        byte[]? salt,
        byte[]? nonce,
        byte[]? tag,
        ModelFileMetadata metadata,
        byte[]? payloadDigest,
        int envelopeVersion = CurrentEnvelopeVersion)
    {
        inputShape ??= Array.Empty<int>();
        outputShape ??= Array.Empty<int>();

        var modelType = model.GetType();
        string typeName = modelType.Name;
        string assemblyQualifiedName = modelType.AssemblyQualifiedName ?? modelType.FullName ?? typeName;

        // Magic
        writer.Write(AimfMagic);

        // Envelope version
        writer.Write(envelopeVersion);

        // Serialization format
        writer.Write((int)format);

        // Type name (length-prefixed via BinaryWriter.Write(string))
        writer.Write(typeName);

        // Assembly-qualified name
        writer.Write(assemblyQualifiedName);

        // Input shape: rank + dims
        writer.Write(inputShape.Length);
        for (int i = 0; i < inputShape.Length; i++)
        {
            writer.Write(inputShape[i]);
        }

        // Output shape: rank + dims
        writer.Write(outputShape.Length);
        for (int i = 0; i < outputShape.Length; i++)
        {
            writer.Write(outputShape[i]);
        }

        // Dynamic shape dimensions
        var dynInfo = dynamicShapeInfo ?? DynamicShapeInfo.None;
        writer.Write(dynInfo.DynamicInputDimensions.Length);
        for (int i = 0; i < dynInfo.DynamicInputDimensions.Length; i++)
        {
            writer.Write(dynInfo.DynamicInputDimensions[i]);
        }

        writer.Write(dynInfo.DynamicOutputDimensions.Length);
        for (int i = 0; i < dynInfo.DynamicOutputDimensions.Length; i++)
        {
            writer.Write(dynInfo.DynamicOutputDimensions[i]);
        }

        // Encryption scheme
        writer.Write((int)encryptionScheme);

        if (encryptionScheme != PayloadEncryptionScheme.None)
        {
            // Salt (16 bytes), Nonce (12 bytes), Tag (16 bytes)
            writer.Write(salt ?? throw new InvalidOperationException("Salt is required for encrypted payloads."));
            writer.Write(nonce ?? throw new InvalidOperationException("Nonce is required for encrypted payloads."));
            writer.Write(tag ?? throw new InvalidOperationException("Tag is required for encrypted payloads."));
        }

        // Version 2: metadata section (length-prefixed UTF-8 JSON) and the optional payload digest.
        byte[] metadataJson = metadata.ToJsonBytes();
        writer.Write(metadataJson.Length);
        writer.Write(metadataJson);
        if (payloadDigest is null)
        {
            writer.Write((byte)0);
        }
        else
        {
            if (payloadDigest.Length != PayloadDigestBytes)
                throw new InvalidOperationException($"The payload digest must be {PayloadDigestBytes} bytes.");
            writer.Write((byte)1);
            writer.Write(payloadDigest);
        }
    }

    /// <summary>
    /// Checks whether the given data starts with the AIMF magic bytes.
    /// </summary>
    /// <param name="data">The data to check.</param>
    /// <returns>True if the data has an AIMF envelope header.</returns>
    public static bool HasHeader(byte[] data)
    {
        if (data is null || data.Length < 4)
        {
            return false;
        }

        int magic = data[0] | (data[1] << 8) | (data[2] << 16) | (data[3] << 24);
        return magic == AimfMagic;
    }

    /// <summary>
    /// Checks whether a file starts with the AIMF magic bytes by reading only the first 4 bytes.
    /// </summary>
    /// <param name="filePath">The path to the file to check.</param>
    /// <returns>True if the file has an AIMF envelope header.</returns>
    public static bool HasHeader(string filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath) || !File.Exists(filePath))
        {
            return false;
        }

        var buffer = new byte[4];
        using var fs = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read);
        if (fs.Read(buffer, 0, 4) < 4)
        {
            return false;
        }

        return HasHeader(buffer);
    }

    /// <summary>
    /// Reads the AIMF envelope header from a byte array.
    /// </summary>
    /// <param name="data">The data containing the AIMF envelope.</param>
    /// <returns>A ModelFileInfo containing the parsed header information.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the data does not contain a valid AIMF header.</exception>
    /// <exception cref="InvalidDataException">Thrown when the data ends inside the header.</exception>
    public static ModelFileInfo ReadHeader(byte[] data)
    {
        if (data is null)
        {
            throw new ArgumentNullException(nameof(data));
        }

        using var stream = new MemoryStream(data, writable: false);
        return ReadHeaderFromStream(stream);
    }

    // Both callers open seekable streams at the start of the envelope. Stop at the payload boundary. A stream that
    // ends inside the header is truncated (InvalidDataException, as for a short payload); a value out of range is
    // malformed (InvalidOperationException).
    internal static ModelFileInfo ReadHeaderFromStream(Stream stream)
    {
        try
        {
            return ReadHeaderFields(stream);
        }
        catch (EndOfStreamException ex)
        {
            throw new InvalidDataException("The AIMF file is truncated: it ends inside the header.", ex);
        }
    }

    private static ModelFileInfo ReadHeaderFields(Stream stream)
    {
        using var reader = new BinaryReader(stream, System.Text.Encoding.UTF8, leaveOpen: true);
        if (stream.Length < sizeof(int) || reader.ReadInt32() != AimfMagic)
        {
            throw new InvalidOperationException(
                "Data does not contain a valid AIMF envelope header. " +
                "This is not a valid AIMF model file. " +
                "Models must be saved with the AIMF envelope format.");
        }

        // Envelope version
        int envelopeVersion = reader.ReadInt32();
        if (envelopeVersion < 1)
        {
            throw new InvalidOperationException($"AIMF envelope version {envelopeVersion} is not valid.");
        }

        if (envelopeVersion > ResultEnvelopeVersion)
        {
            throw new InvalidOperationException(
                $"AIMF envelope version {envelopeVersion} is not supported. " +
                $"Maximum supported version is {ResultEnvelopeVersion}. " +
                "Please update AiDotNet to the latest version.");
        }

        // Serialization format (validate against known values)
        int formatRaw = reader.ReadInt32();
        if (!Enum.IsDefined(typeof(SerializationFormat), formatRaw))
        {
            throw new InvalidOperationException(
                $"AIMF header contains unknown serialization format value {formatRaw}.");
        }
        var format = (SerializationFormat)formatRaw;

        // Type name
        string typeName = reader.ReadString();

        // Assembly-qualified name
        string assemblyQualifiedName = reader.ReadString();

        // Input shape (bounded to prevent DoS from malicious files)
        const int MaxShapeRank = 32;
        int inputRank = reader.ReadInt32();
        if (inputRank < 0 || inputRank > MaxShapeRank)
        {
            throw new InvalidOperationException(
                $"AIMF header has invalid input shape rank {inputRank}. Maximum supported rank is {MaxShapeRank}.");
        }

        var inputShape = new int[inputRank];
        for (int i = 0; i < inputRank; i++)
        {
            inputShape[i] = reader.ReadInt32();
        }

        // Output shape
        int outputRank = reader.ReadInt32();
        if (outputRank < 0 || outputRank > MaxShapeRank)
        {
            throw new InvalidOperationException(
                $"AIMF header has invalid output shape rank {outputRank}. Maximum supported rank is {MaxShapeRank}.");
        }

        var outputShape = new int[outputRank];
        for (int i = 0; i < outputRank; i++)
        {
            outputShape[i] = reader.ReadInt32();
        }

        // Dynamic shape dimensions
        int dynInputCount = reader.ReadInt32();
        if (dynInputCount < 0 || dynInputCount > MaxShapeRank)
        {
            throw new InvalidOperationException(
                $"AIMF header has invalid dynamic input dimension count {dynInputCount}.");
        }

        var dynInputDims = new int[dynInputCount];
        for (int i = 0; i < dynInputCount; i++)
        {
            dynInputDims[i] = reader.ReadInt32();
        }

        int dynOutputCount = reader.ReadInt32();
        if (dynOutputCount < 0 || dynOutputCount > MaxShapeRank)
        {
            throw new InvalidOperationException(
                $"AIMF header has invalid dynamic output dimension count {dynOutputCount}.");
        }

        var dynOutputDims = new int[dynOutputCount];
        for (int i = 0; i < dynOutputCount; i++)
        {
            dynOutputDims[i] = reader.ReadInt32();
        }

        var dynamicShapeInfo = new DynamicShapeInfo
        {
            DynamicInputDimensions = dynInputDims,
            DynamicOutputDimensions = dynOutputDims
        };

        // Encryption scheme (validate against known values)
        int encryptionRaw = reader.ReadInt32();
        if (!Enum.IsDefined(typeof(PayloadEncryptionScheme), encryptionRaw))
        {
            throw new InvalidOperationException(
                $"AIMF header contains unknown encryption scheme value {encryptionRaw}.");
        }
        var encryptionScheme = (PayloadEncryptionScheme)encryptionRaw;
        byte[]? salt = null;
        byte[]? nonce = null;
        byte[]? tag = null;

        if (encryptionScheme != PayloadEncryptionScheme.None)
        {
            salt = reader.ReadBytes(16);
            nonce = reader.ReadBytes(12);
            tag = reader.ReadBytes(16);
        }

        var metadata = ModelFileMetadata.None;
        byte[]? payloadSha256 = null;
        if (envelopeVersion >= 2)
        {
            int metadataLength = reader.ReadInt32();
            if (metadataLength < 0 || metadataLength > ModelFileMetadata.MaxSerializedBytes)
            {
                throw new InvalidOperationException(
                    $"AIMF header has invalid metadata length {metadataLength}.");
            }

            if (metadataLength > stream.Length - stream.Position)
            {
                throw new InvalidDataException(
                    $"The AIMF file is truncated: the header declares {metadataLength} bytes of metadata but only " +
                    $"{stream.Length - stream.Position} remain.");
            }

            metadata = ModelFileMetadata.FromJsonBytes(reader.ReadBytes(metadataLength));

            byte digestFlag = reader.ReadByte();
            if (digestFlag == 1)
            {
                payloadSha256 = reader.ReadBytes(PayloadDigestBytes);
                if (payloadSha256.Length != PayloadDigestBytes)
                    throw new InvalidDataException("The AIMF file is truncated: it ends inside the payload digest.");
            }
            else if (digestFlag != 0)
            {
                throw new InvalidOperationException($"AIMF header has invalid payload digest flag {digestFlag}.");
            }
        }

        var resultFlags = ModelResultFileFlags.None;
        int chunkSize = 0;
        if (envelopeVersion >= ResultEnvelopeVersion)
        {
            int contentVersion = reader.ReadInt32();
            if (contentVersion != ModelResultFile.ContentVersion)
            {
                throw new InvalidOperationException(
                    $"The file holds a result in format {contentVersion}; this version of AiDotNet reads format " +
                    $"{ModelResultFile.ContentVersion}. Please update AiDotNet to the latest version.");
            }

            resultFlags = (ModelResultFileFlags)reader.ReadInt32();
            if ((resultFlags & ~ModelResultFile.KnownFlags) != 0)
            {
                throw new InvalidOperationException(
                    $"The file needs something this version of AiDotNet doesn't know (flags {(int)resultFlags}). " +
                    "Please update AiDotNet to the latest version.");
            }

            chunkSize = reader.ReadInt32();
            if (chunkSize <= 0 || chunkSize > ModelResultFile.MaxChunkSize)
                throw new InvalidOperationException($"AIMF header has invalid chunk size {chunkSize}.");
        }

        // Payload length
        long payloadLength = reader.ReadInt64();
        if (payloadLength < 0)
        {
            throw new InvalidOperationException($"AIMF header has invalid payload length {payloadLength}.");
        }

        int headerLength = checked((int)stream.Position);

        return new ModelFileInfo(
            envelopeVersion,
            format,
            typeName,
            assemblyQualifiedName,
            inputShape,
            outputShape,
            payloadLength,
            headerLength,
            dynamicShapeInfo,
            encryptionScheme,
            salt,
            nonce,
            tag,
            metadata,
            payloadSha256)
        {
            ResultFlags = resultFlags,
            ChunkSize = chunkSize
        };
    }

    /// <summary>
    /// Extracts the model payload from data that has an AIMF envelope header.
    /// </summary>
    /// <param name="data">The full data including the AIMF header.</param>
    /// <param name="info">The parsed header info from ReadHeader. If null, the header will be read first.</param>
    /// <returns>The payload bytes (the original Serialize() output).</returns>
    public static byte[] ExtractPayload(byte[] data, ModelFileInfo? info = null)
    {
        if (data is null)
        {
            throw new ArgumentNullException(nameof(data));
        }

        info ??= ReadHeader(data);
        if (info.EnvelopeVersion >= ResultEnvelopeVersion)
        {
            throw new InvalidOperationException(
                "This file holds a complete result, not only a model. Load it with AiModelBuilder.LoadModel or " +
                "AiModelResult.LoadModel.");
        }

        if (info.PayloadLength > data.Length - (long)info.HeaderLength)
        {
            throw new InvalidDataException(
                $"The AIMF file is truncated: the header declares a {info.PayloadLength}-byte payload but only " +
                $"{data.Length - (long)info.HeaderLength} bytes follow it.");
        }

        var payload = new byte[info.PayloadLength];
        Array.Copy(data, info.HeaderLength, payload, 0, (int)info.PayloadLength);
        VerifyPayloadDigest(info, payload);
        return payload;
    }

    /// <summary>
    /// Checks a payload against the SHA-256 digest recorded in its header; does nothing when the header has none.
    /// </summary>
    /// <exception cref="InvalidDataException">The payload does not match the digest.</exception>
    internal static void VerifyPayloadDigest(ModelFileInfo info, byte[] payload)
    {
        if (info.PayloadSha256 is not { } expected) return;
        byte[] actual;
        using (var sha = System.Security.Cryptography.SHA256.Create())
        {
            actual = sha.ComputeHash(payload);
        }

        ThrowIfDigestMismatch(expected, actual);
    }

    /// <summary>
    /// Checks a payload read from a stream (<paramref name="payloadLength"/> bytes from the current position)
    /// against the header's SHA-256 digest; does nothing when the header has none. The position is restored.
    /// </summary>
    internal static void VerifyPayloadDigest(ModelFileInfo info, Stream payload)
    {
        if (info.PayloadSha256 is not { } expected) return;
        long start = payload.Position;
        byte[] actual;
        using (var sha = System.Security.Cryptography.SHA256.Create())
        {
            actual = sha.ComputeHash(payload);
        }

        payload.Position = start;
        ThrowIfDigestMismatch(expected, actual);
    }

    private static void ThrowIfDigestMismatch(byte[] expected, byte[] actual)
    {
        int diff = expected.Length ^ actual.Length;
        for (int i = 0; i < Math.Min(expected.Length, actual.Length); i++) diff |= expected[i] ^ actual[i];
        if (diff != 0)
        {
            throw new InvalidDataException(
                "The model payload does not match the SHA-256 digest in its AIMF header: the file is corrupted or " +
                "was modified after it was saved.");
        }
    }
}
