using System.IO;

namespace AiDotNet.Helpers;

/// <summary>
/// A header in front of a hand-written model payload, so data in another layout is refused with the reason instead of
/// being read under the wrong layout. Payloads from before the header (0.236.1 and earlier) are recognized by
/// <see cref="IsEarlierLayout"/>.
/// </summary>
internal static class SavedModelFormat
{
    // Never a plausible first value of an older payload, which starts with a small setting such as the tree depth.
    private const int Marker = unchecked((int)0xA1D0F0A7);

    private const int HeaderLength = 2 * sizeof(int);

    /// <summary>Writes the header; must be the first thing written.</summary>
    /// <param name="writer">The payload writer.</param>
    /// <param name="version">The layout version that follows.</param>
    public static void Write(BinaryWriter writer, int version)
    {
        writer.Write(Marker);
        writer.Write(version);
    }

    /// <summary>
    /// True for a model saved before payloads had a header: it starts with a setting and ends with a state block, which
    /// holds everything the release needed to predict.
    /// </summary>
    /// <param name="data">The whole payload.</param>
    public static bool IsEarlierLayout(byte[] data)
    {
        if (data is null) throw new ArgumentNullException(nameof(data));
        return data.Length >= HeaderLength && BitConverter.ToInt32(data, 0) != Marker
            && AiDotNet.Models.ModelStateEnvelope.HasState(data);
    }

    /// <summary>The error for a model of an earlier version that this version cannot load faithfully.</summary>
    /// <param name="modelType">The model being loaded.</param>
    /// <param name="reason">A full sentence with what changed or what the file lacks.</param>
    public static InvalidDataException EarlierVersion(Type modelType, string reason)
        => new($"This {modelType.Name.Split('`')[0]} cannot be loaded: it was saved by an earlier AiDotNet version. {reason} " +
            "Train the model again and save it, or load it with the AiDotNet version that saved it.");

    /// <summary>Checks the header before anything on the loading model changes.</summary>
    /// <param name="data">The whole payload.</param>
    /// <param name="modelType">The model being loaded, for the message.</param>
    /// <param name="version">The layout version this library reads.</param>
    /// <exception cref="InvalidDataException">The payload has no header or another version.</exception>
    public static void Check(byte[] data, Type modelType, int version)
    {
        if (data is null) throw new ArgumentNullException(nameof(data));

        string name = modelType.Name.Split('`')[0];
        if (data.Length < HeaderLength || BitConverter.ToInt32(data, 0) != Marker)
        {
            throw new InvalidDataException(
                $"This {name} cannot be loaded: it was saved by an earlier AiDotNet version, whose saved format lacks " +
                "settings and split details this version needs, or the data is not a saved model. Train the model again " +
                "and save it, or load it with the AiDotNet version that saved it.");
        }

        int saved = BitConverter.ToInt32(data, sizeof(int));
        if (saved != version)
        {
            throw new InvalidDataException(
                $"This {name} cannot be loaded: it was saved in format version {saved}, and this AiDotNet version " +
                $"reads version {version}. Load it with the AiDotNet version that saved it, or train and save it again.");
        }
    }

    /// <summary>Moves a reader past a header that <see cref="Check"/> accepted.</summary>
    /// <param name="reader">The payload reader, at the start of the payload.</param>
    public static void Skip(BinaryReader reader)
    {
        reader.ReadInt32();
        reader.ReadInt32();
    }
}
