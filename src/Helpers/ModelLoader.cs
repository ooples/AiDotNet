using System.Security.Cryptography;
using AiDotNet.Enums;
using AiDotNet.Interfaces;

namespace AiDotNet.Helpers;

/// <summary>
/// Provides static methods for loading self-describing AIMF model files with automatic type detection.
/// </summary>
/// <remarks>
/// <b>For Beginners:</b> When you save a model using the new AIMF envelope format, the file contains
/// metadata about what type of model it is. ModelLoader reads this metadata and automatically creates
/// the correct model instance, so you don't need to know the exact model type in advance.
///
/// Example usage:
/// <code>
/// // Save a model (automatically adds AIMF header)
/// myNetwork.SaveModel("model.aimf");
///
/// // Load it back - ModelLoader figures out the type automatically
/// var model = ModelLoader.Load&lt;double&gt;("model.aimf");
///
/// // Inspect a model file without loading it
/// var info = ModelLoader.Inspect("model.aimf");
/// // Result is available in the returned value
/// // Result is available in the returned value
/// </code>
///
/// All model files must use the AIMF envelope format. Files saved with SaveModel()
/// automatically include the AIMF header.
/// </remarks>
public static class ModelLoader
{
    /// <summary>
    /// Loads a self-describing AIMF model file, automatically detecting and instantiating the correct model type.
    /// </summary>
    /// <typeparam name="T">
    /// The numeric type used by the model (e.g., double, float).
    /// This must match the type the model was originally trained with.
    /// </typeparam>
    /// <param name="filePath">The path to the AIMF model file.</param>
    /// <param name="licenseKey">
    /// Optional license key for encrypted models. If the model is encrypted and no key is provided,
    /// an <see cref="InvalidOperationException"/> is thrown.
    /// </param>
    /// <returns>The deserialized model instance.</returns>
    /// <exception cref="ArgumentException">Thrown when the file path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown when the file does not exist.</exception>
    /// <exception cref="InvalidOperationException">
    /// Thrown when the file does not have an AIMF header, the model type cannot be resolved,
    /// or the model is encrypted and no license key is provided.
    /// </exception>
    /// <exception cref="CryptographicException">
    /// Thrown when the license key is incorrect or the encrypted data has been tampered with.
    /// </exception>
    public static IModelSerializer Load<T>(string filePath, string? licenseKey = null, byte[]? decryptionToken = null)
    {
        if (string.IsNullOrWhiteSpace(filePath))
        {
            throw new ArgumentException("File path cannot be null or empty.", nameof(filePath));
        }

        if (!File.Exists(filePath))
        {
            throw new FileNotFoundException($"Model file not found: {filePath}", filePath);
        }

        // An unencrypted file for a model that streams its payload is read from disk on demand. Reading the
        // whole file into one array first capped every loadable model at ~2 GB, whatever memory was free.
        using (var file = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20))
        {
            if (TryLoadStreaming<T>(file, decryptionToken) is { } streamed)
                return streamed;
        }

        byte[] data = File.ReadAllBytes(filePath);
        return LoadFromBytes<T>(data, licenseKey, decryptionToken);
    }

    /// <summary>
    /// Loads an unencrypted AIMF file straight from <paramref name="file"/> when the model it names implements
    /// <see cref="IStreamingModelSerializer"/>. Returns null, having loaded nothing, for anything else.
    /// </summary>
    private static IModelSerializer? TryLoadStreaming<T>(Stream file, byte[]? decryptionToken)
    {
        var magic = new byte[sizeof(int)];
        int read = 0;
        while (read < magic.Length)
        {
            int n = file.Read(magic, read, magic.Length - read);
            if (n == 0) return null;
            read += n;
        }
        if (!ModelFileHeader.HasHeader(magic)) return null;

        file.Position = 0;
        var info = ModelFileHeader.ReadHeaderFromStream(file);
        if (info.IsEncrypted) return null;

        var openGenericType = ModelTypeRegistry.Resolve(info.TypeName, info.AssemblyQualifiedName);
        // Decided from the type before the licence gate runs, so a fallback to LoadFromBytes is not counted twice.
        if (openGenericType is null || !typeof(IStreamingModelSerializer).IsAssignableFrom(openGenericType)) return null;

        // Same gate as LoadFromBytes, checked before any instance is built.
        if (decryptionToken is null || decryptionToken.Length == 0)
        {
            ModelPersistenceGuard.EnforceBeforeLoad();
        }

        IModelSerializer instance;
        using (var saved = new PayloadWindowStream(file, info.HeaderLength, info.PayloadLength))
        {
            instance = ModelTypeRegistry.CreateInstance<T>(openGenericType, saved);
        }

        // Chosen from the instance the registered factory returned, not from the registered type: a factory may
        // hand back a byte-only serializer (or a subclass that overrides Deserialize(byte[])), and that instance
        // receives the payload as one array, under the same scopes and without running the factory or gate again.
        var readPayload = StreamingModelPersistence.SelectReader(
            instance, instance is IStreamingModelSerializer streaming ? (Action<Stream>)streaming.Deserialize : null);

        using (var digestWindow = new PayloadWindowStream(file, info.HeaderLength, info.PayloadLength))
        {
            ModelFileHeader.VerifyPayloadDigest(info, digestWindow);
        }

        using (var payload = new PayloadWindowStream(file, info.HeaderLength, info.PayloadLength))
        using (ModelPersistenceGuard.InternalOperation())
        using (AiDotNet.NeuralNetworks.SerializedArchitectureAdoption.Begin())
        {
            readPayload(payload);
        }

        if (instance is IModelShape shapeModel)
        {
            ValidateShapes(shapeModel, info);
        }

        return instance;
    }

    /// <summary>
    /// Loads a self-describing AIMF model from a byte array.
    /// </summary>
    /// <typeparam name="T">The numeric type used by the model.</typeparam>
    /// <param name="data">The byte array containing the AIMF-enveloped model.</param>
    /// <param name="licenseKey">
    /// Optional license key for encrypted models. If the model is encrypted and no key is provided,
    /// an <see cref="InvalidOperationException"/> is thrown.
    /// </param>
    /// <returns>The deserialized model instance.</returns>
    /// <exception cref="ArgumentNullException">Thrown when data is null.</exception>
    /// <exception cref="InvalidOperationException">
    /// Thrown when the data does not have an AIMF header, the model type cannot be resolved,
    /// the model is encrypted and no license key is provided, or the file also holds the scaling of an agent's
    /// observations, which only <c>AiModelBuilder.LoadModel</c> applies.
    /// </exception>
    /// <exception cref="CryptographicException">
    /// Thrown when the license key is incorrect or the encrypted data has been tampered with.
    /// </exception>
    public static IModelSerializer LoadFromBytes<T>(byte[] data, string? licenseKey = null, byte[]? decryptionToken = null)
    {
        var model = LoadWithPreprocessing<T>(data, licenseKey, decryptionToken, out string? observationPipeline);
        // The model alone would act on raw observations and choose wrong actions without any sign of it.
        if (observationPipeline is not null)
            throw new InvalidOperationException(
                "The file holds an agent together with the scaling of its observations, which this method cannot return. " +
                "Load it with AiModelBuilder.LoadModel.");
        return model;
    }

    /// <summary>
    /// <see cref="LoadFromBytes{T}(byte[], string, byte[])"/> that also returns the saved scaling of an agent's observations,
    /// and restores into <paramref name="into"/> when that is a model of the saved type. An agent saved with its options is
    /// built from those instead.
    /// </summary>
    internal static IModelSerializer LoadWithPreprocessing<T>(
        byte[] data, string? licenseKey, byte[]? decryptionToken, out string? observationPipeline, IModelSerializer? into = null)
    {
        observationPipeline = null;
        if (data is null)
        {
            throw new ArgumentNullException(nameof(data));
        }

        // A server-issued decryption token is proof of server-side validation (server keys are escrow-
        // signed and cannot be verified offline). When present, skip the offline guard — the token gates
        // decryption. No token → full enforcement (build-key offline / trial), fail-closed preserved.
        if (decryptionToken is null || decryptionToken.Length == 0)
        {
            ModelPersistenceGuard.EnforceBeforeLoad();
        }

        if (!ModelFileHeader.HasHeader(data))
        {
            throw new InvalidOperationException(
                "The data does not contain an AIMF envelope header. " +
                "This is not a valid AIMF model file. " +
                "Models must be saved with the AIMF envelope format.");
        }

        // Read header
        var info = ModelFileHeader.ReadHeader(data);

        // Resolve the model type
        var openGenericType = ModelTypeRegistry.Resolve(info.TypeName, info.AssemblyQualifiedName);
        if (openGenericType is null)
        {
            throw new InvalidOperationException(ModelTypeRegistry.ExplainRemoved(
                string.IsNullOrWhiteSpace(info.AssemblyQualifiedName) ? info.TypeName : info.AssemblyQualifiedName) ??
                $"Cannot resolve model type '{info.TypeName}'. " +
                $"Assembly-qualified name: '{info.AssemblyQualifiedName}'. " +
                (RemovedModels.Advice(info.TypeName)
                    ?? "The model type may not be available in the current assembly. " +
                       "Register external model types using ModelTypeRegistry.Register() or ModelTypeRegistry.RegisterAssembly()."));
        }

        // Extract payload (raw bytes, possibly encrypted)
        byte[] payload = ModelFileHeader.ExtractPayload(data, info);

        // Handle encryption
        if (info.IsEncrypted)
        {
            if (licenseKey is null || string.IsNullOrWhiteSpace(licenseKey))
            {
                throw new InvalidOperationException(
                    "This model is encrypted. Provide a license key to load it.");
            }

            byte[] salt = info.Salt ?? throw new InvalidOperationException(
                "Encrypted AIMF file is missing required salt parameter.");
            byte[] nonce = info.Nonce ?? throw new InvalidOperationException(
                "Encrypted AIMF file is missing required nonce parameter.");
            byte[] tag = info.Tag ?? throw new InvalidOperationException(
                "Encrypted AIMF file is missing required tag parameter.");

            var aad = ModelPayloadEncryption.BuildAad(info.TypeName, info.InputShape, info.OutputShape);

            if (info.EncryptionScheme == PayloadEncryptionScheme.AesGcm256Signed)
            {
                payload = ModelPayloadEncryption.DecryptSigned(payload, licenseKey, salt, nonce, tag, aad, decryptionToken);
            }
            else if (info.EncryptionScheme == PayloadEncryptionScheme.AesGcm256)
            {
                payload = ModelPayloadEncryption.Decrypt(payload, licenseKey, salt, nonce, tag, aad);
            }
            else
            {
                throw new InvalidOperationException(
                    $"Unknown encryption scheme '{info.EncryptionScheme}'. " +
                    "Cannot decrypt this model. Please update AiDotNet to the latest version.");
            }
        }

        // Created only now: for an encrypted file the payload has been authenticated (the type name is part of
        // the AAD), so no model constructor runs for a header that was not written by the key holder.
        var restored = info.IsEncrypted
            ? ReinforcementLearning.Training.NormalizedAgentArtifact<T>.Unpack(openGenericType, ref payload, out observationPipeline)
            : null;
        IModelSerializer model;
        if (restored is not null)
        {
            model = restored;
        }
        else if (into is not null && IsSameModel(into.GetType(), openGenericType))
        {
            model = into;
        }
        else
        {
            using var saved = new MemoryStream(payload, writable: false);
            model = ModelTypeRegistry.CreateInstance<T>(openGenericType, saved);
        }

        // The persistence check already ran. The registry created the deserialization target,
        // so a network restores its saved architecture along with its fitted layers.
        using (ModelPersistenceGuard.InternalOperation())
        using (AiDotNet.NeuralNetworks.SerializedArchitectureAdoption.Begin())
        {
            model.Deserialize(payload);
        }

        // Optional shape validation if the model implements IModelShape
        if (model is IModelShape shapeModel)
        {
            ValidateShapes(shapeModel, info);
        }

        return model;
    }

    /// <summary>
    /// Saves a model to an encrypted AIMF file that requires a license key to load.
    /// </summary>
    /// <param name="model">The model to save. Must implement <see cref="IModelSerializer"/>.</param>
    /// <param name="filePath">The output file path.</param>
    /// <param name="licenseKey">The license key used to encrypt the model weights.</param>
    /// <param name="inputShape">The input shape of the model. Pass empty array if unknown.</param>
    /// <param name="outputShape">The output shape of the model. Pass empty array if unknown.</param>
    /// <param name="format">The serialization format of the payload.</param>
    /// <param name="dynamicShapeInfo">Optional dynamic shape information.</param>
    /// <exception cref="ArgumentNullException">Thrown when model is null.</exception>
    /// <exception cref="ArgumentException">Thrown when filePath or licenseKey is null/empty.</exception>
    /// <exception cref="PlatformNotSupportedException">Thrown on .NET Framework 4.7.1.</exception>
    public static void SaveEncrypted(
        IModelSerializer model,
        string filePath,
        string licenseKey,
        int[] inputShape,
        int[] outputShape,
        SerializationFormat format = SerializationFormat.Binary,
        DynamicShapeInfo? dynamicShapeInfo = null,
        byte[]? decryptionToken = null)
    {
        SaveEncryptedWithMetadata(model, filePath, licenseKey, inputShape, outputShape, format, dynamicShapeInfo,
            decryptionToken, metadata: null);
    }

    /// <summary>
    /// Saves a model as an encrypted AIMF file whose header carries <paramref name="metadata"/> (the producer only
    /// when null).
    /// </summary>
    internal static void SaveEncryptedWithMetadata(
        IModelSerializer model,
        string filePath,
        string licenseKey,
        int[] inputShape,
        int[] outputShape,
        SerializationFormat format,
        DynamicShapeInfo? dynamicShapeInfo,
        byte[]? decryptionToken,
        ModelFileMetadata? metadata,
        Func<byte[], byte[]>? packModel = null)
    {
        if (model is null)
        {
            throw new ArgumentNullException(nameof(model));
        }

        if (string.IsNullOrWhiteSpace(filePath))
        {
            throw new ArgumentException("File path cannot be null or empty.", nameof(filePath));
        }

        if (string.IsNullOrWhiteSpace(licenseKey))
        {
            throw new ArgumentException("License key cannot be null or empty.", nameof(licenseKey));
        }

        inputShape ??= Array.Empty<int>();
        outputShape ??= Array.Empty<int>();

        // A server-issued decryption token is proof the license server already validated this key
        // (tier/seat/revocation). Server-issued keys are escrow-signed, NOT build-key-signed, so they
        // cannot be verified offline — running offline enforcement here would wrongly reject a key the
        // server already validated. When such a token is supplied we skip the offline guard (the token
        // gates the actual encryption). Keys WITHOUT a server token (build-key-signed offline keys, or
        // the free trial) still go through full enforcement, preserving the fail-closed guarantee.
        if (decryptionToken is null || decryptionToken.Length == 0)
        {
            ModelPersistenceGuard.EnforceBeforeSave();
        }

        // Serialize the model — wrap in InternalOperation so that Serialize()
        // guard does not double-count (SaveEncrypted is already a guarded path)
        byte[] plaintext;
        using (ModelPersistenceGuard.InternalOperation())
        {
            plaintext = model.Serialize();
            if (packModel is not null) plaintext = packModel(plaintext);
        }

        // Build AAD from model metadata
        var modelType = model.GetType();
        string typeName = modelType.Name;
        var aad = ModelPayloadEncryption.BuildAad(typeName, inputShape, outputShape);

        // Choose encryption scheme based on whether this is an official build
        EncryptedPayload encrypted;
        PayloadEncryptionScheme scheme;

        if (BuildKeyProvider.IsOfficialBuild)
        {
            encrypted = ModelPayloadEncryption.EncryptSigned(plaintext, licenseKey, aad, decryptionToken);
            scheme = PayloadEncryptionScheme.AesGcm256Signed;
        }
        else
        {
            encrypted = ModelPayloadEncryption.Encrypt(plaintext, licenseKey, aad);
            scheme = PayloadEncryptionScheme.AesGcm256;
        }

        // Wrap with header
        byte[] enveloped = ModelFileHeader.WrapWithHeaderEncrypted(
            encrypted.Ciphertext,
            model,
            inputShape,
            outputShape,
            format,
            encrypted.Salt,
            encrypted.Nonce,
            encrypted.Tag,
            scheme,
            dynamicShapeInfo,
            metadata);

        string? directory = Path.GetDirectoryName(filePath);
        if (directory is not null && !Directory.Exists(directory))
            Directory.CreateDirectory(directory);

        File.WriteAllBytes(filePath, enveloped);
    }

    /// <summary>
    /// Reads only the header of an AIMF model file without loading the full model.
    /// This is useful for inspecting model metadata (type, shapes) without the cost of full deserialization.
    /// </summary>
    /// <param name="filePath">The path to the AIMF model file.</param>
    /// <returns>A ModelFileInfo containing the header metadata.</returns>
    /// <exception cref="ArgumentException">Thrown when the file path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown when the file does not exist.</exception>
    /// <exception cref="InvalidOperationException">Thrown when the file does not have an AIMF header.</exception>
    public static ModelFileInfo Inspect(string filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath))
        {
            throw new ArgumentException("File path cannot be null or empty.", nameof(filePath));
        }

        if (!File.Exists(filePath))
        {
            throw new FileNotFoundException($"Model file not found: {filePath}", filePath);
        }

        using var stream = File.OpenRead(filePath);
        return ModelFileHeader.ReadHeaderFromStream(stream);
    }

    /// <summary>
    /// Checks whether a file is a self-describing AIMF model file by reading only the first 4 bytes.
    /// </summary>
    /// <param name="filePath">The path to the file to check.</param>
    /// <returns>True if the file starts with the AIMF magic bytes.</returns>
    public static bool IsSelfDescribing(string filePath)
    {
        return ModelFileHeader.HasHeader(filePath);
    }

    /// <summary>
    /// Validates that the deserialized model's shapes match those stored in the header.
    /// Throws if shapes don't match to prevent loading corrupted or mismatched models.
    /// </summary>
    private static void ValidateShapes(IModelShape model, ModelFileInfo headerInfo)
    {
        // Only validate if header had shape info (non-empty arrays)
        if (headerInfo.InputShape.Length == 0 && headerInfo.OutputShape.Length == 0)
        {
            return;
        }

        var actualInput = model.GetInputShape();
        var actualOutput = model.GetOutputShape();

        if (headerInfo.InputShape.Length > 0 && actualInput.Length == 0)
        {
            // Header has shape info but model returned empty - shape validation cannot verify integrity.
            // This may indicate the model did not restore shape info correctly.
            System.Diagnostics.Trace.TraceWarning(
                "[AIMF] Header has input shape [{0}] but deserialized model returned empty input shape. Shape validation skipped.",
                string.Join(", ", headerInfo.InputShape));
        }
        else if (headerInfo.InputShape.Length > 0 && actualInput.Length > 0 && !ShapesMatch(actualInput, headerInfo.InputShape))
        {
            throw new InvalidOperationException(
                $"Input shape mismatch. " +
                $"Header: [{string.Join(", ", headerInfo.InputShape)}], " +
                $"Model: [{string.Join(", ", actualInput)}]. " +
                "The model file may be corrupted or was saved with a different configuration.");
        }

        if (headerInfo.OutputShape.Length > 0 && actualOutput.Length == 0)
        {
            System.Diagnostics.Trace.TraceWarning(
                "[AIMF] Header has output shape [{0}] but deserialized model returned empty output shape. Shape validation skipped.",
                string.Join(", ", headerInfo.OutputShape));
        }
        else if (headerInfo.OutputShape.Length > 0 && actualOutput.Length > 0 && !ShapesMatch(actualOutput, headerInfo.OutputShape))
        {
            throw new InvalidOperationException(
                $"Output shape mismatch. " +
                $"Header: [{string.Join(", ", headerInfo.OutputShape)}], " +
                $"Model: [{string.Join(", ", actualOutput)}]. " +
                "The model file may be corrupted or was saved with a different configuration.");
        }
    }

    private static bool ShapesMatch(int[] a, int[] b)
    {
        if (a.Length != b.Length)
        {
            return false;
        }

        for (int i = 0; i < a.Length; i++)
        {
            // -1 means dynamic dimension, always matches
            if (a[i] == -1 || b[i] == -1)
            {
                continue;
            }

            if (a[i] != b[i])
            {
                return false;
            }
        }

        return true;
    }

    private static bool IsSameModel(Type supplied, Type saved)
        => supplied == saved || (supplied.IsGenericType && supplied.GetGenericTypeDefinition() == saved);
}
