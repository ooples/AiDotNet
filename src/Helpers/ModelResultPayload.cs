namespace AiDotNet.Helpers;

/// <summary>
/// Marks the payload of a model file that holds a complete result (the model with its preprocessing and target
/// scaling), so that it can be told apart from files that hold only the model's own bytes.
/// </summary>
/// <remarks>
/// The file's header keeps naming the model's type, so inspecting a file still shows which model it holds.
/// </remarks>
internal static class ModelResultPayload
{
    private const byte CurrentVersion = 1;

    // "AIDNRSLT" in ASCII. A model's own payload is mistaken for a result only if
    // all eight of its first bytes agree.
    private static readonly byte[] Marker = { 0x41, 0x49, 0x44, 0x4E, 0x52, 0x53, 0x4C, 0x54 };

    /// <summary>Puts the marker and the format version in front of a serialized result.</summary>
    internal static byte[] Wrap(byte[] serializedResult)
    {
        if (serializedResult is null) throw new ArgumentNullException(nameof(serializedResult));

        var payload = new byte[checked(Marker.Length + 1 + serializedResult.Length)];
        Buffer.BlockCopy(Marker, 0, payload, 0, Marker.Length);
        payload[Marker.Length] = CurrentVersion;
        Buffer.BlockCopy(serializedResult, 0, payload, Marker.Length + 1, serializedResult.Length);
        return payload;
    }

    /// <summary>
    /// Returns true and the serialized result when <paramref name="payload"/> holds one; false when it holds only a
    /// model's own bytes.
    /// </summary>
    /// <exception cref="InvalidOperationException">The payload was written by a newer version of the library.</exception>
    internal static bool TryUnwrap(byte[] payload, out byte[] serializedResult)
    {
        if (payload is null) throw new ArgumentNullException(nameof(payload));

        serializedResult = Array.Empty<byte>();
        if (payload.Length <= Marker.Length) return false;
        for (int i = 0; i < Marker.Length; i++)
        {
            if (payload[i] != Marker[i]) return false;
        }

        byte version = payload[Marker.Length];
        if (version != CurrentVersion)
        {
            throw new InvalidOperationException(
                $"This model file uses result format {version}; this version of AiDotNet reads format {CurrentVersion}. " +
                "Update AiDotNet to load it.");
        }

        serializedResult = new byte[payload.Length - Marker.Length - 1];
        Buffer.BlockCopy(payload, Marker.Length + 1, serializedResult, 0, serializedResult.Length);
        return true;
    }
}
