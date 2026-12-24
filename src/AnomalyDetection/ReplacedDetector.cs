using System.IO;
using System.Text;

namespace AiDotNet.AnomalyDetection;

/// <summary>
/// A removed detector whose saved files its replacement reads: its full name, and which of its state is which of the replacement's.
/// </summary>
internal sealed class ReplacedDetector
{
    private readonly string _fullName;
    private readonly (string Old, string New, bool ToVector)[] _state;

    /// <param name="fullName">The full name without type arguments.</param>
    /// <param name="state">The names of the state to keep; <c>ToVector</c> makes a vector of one element from a number.</param>
    internal ReplacedDetector(string fullName, params (string Old, string New, bool ToVector)[] state)
    {
        _fullName = fullName;
        _state = state;
    }

    /// <summary>
    /// The file as one of the replacement, or null when it is not a file of the removed detector. The parameter vector is left out:
    /// everything in it is in the named state too.
    /// </summary>
    /// <param name="data">What <c>Serialize</c> of the removed detector returned.</param>
    /// <param name="magic">The number a model state starts with.</param>
    /// <param name="liveType">The full name of the replacement, with its type arguments.</param>
    internal byte[]? Convert(byte[] data, int magic, string liveType)
    {
        int arguments = liveType.IndexOf('[');
        if (arguments < 0 || data.Length <= sizeof(int) || BitConverter.ToInt32(data, 0) != magic) return null;

        using var reader = new BinaryReader(new MemoryStream(data, writable: false), Encoding.UTF8);
        using var converted = new MemoryStream(data.Length);
        using var writer = new BinaryWriter(converted, Encoding.UTF8);
        bool isRemovedType = false;
        try
        {
            writer.Write(reader.ReadInt32());
            if (!string.Equals(reader.ReadString(), _fullName + liveType.Substring(arguments), StringComparison.Ordinal)) return null;
            isRemovedType = true;
            writer.Write(liveType);

            int parameters = reader.ReadInt32();
            if (parameters < 0 || parameters > (data.Length - reader.BaseStream.Position) / sizeof(double)) throw new EndOfStreamException();
            reader.BaseStream.Position += (long)sizeof(double) * parameters;
            writer.Write(0);

            int entries = reader.ReadInt32();
            writer.Write(entries);
            int found = 0;
            for (int i = 0; i < entries; i++)
            {
                string name = reader.ReadString();
                int length = reader.ReadInt32();
                if (length < 0 || length > data.Length - reader.BaseStream.Position) throw new EndOfStreamException();
                byte[] value = reader.ReadBytes(length);

                int kept = Array.FindIndex(_state, entry => string.Equals(entry.Old, name, StringComparison.Ordinal));
                if (kept >= 0) found++;
                bool toVector = kept >= 0 && _state[kept].ToVector;
                writer.Write(kept >= 0 ? _state[kept].New : name);
                writer.Write(toVector ? sizeof(int) + length : length);
                if (toVector) writer.Write(1);
                writer.Write(value);
            }

            if (found != _state.Length) throw new EndOfStreamException();
            writer.Flush();
            return converted.ToArray();
        }
        catch (Exception ex) when (ex is IOException || ex is FormatException)
        {
            if (!isRemovedType) return null;
            throw new InvalidDataException(
                $"This file of the removed {_fullName.Substring(_fullName.LastIndexOf('.') + 1).Split('`')[0]} is incomplete or damaged. " +
                $"Train {liveType.Substring(0, arguments).Substring(liveType.LastIndexOf('.', arguments) + 1).Split('`')[0]} " +
                "on the data and save it.", ex);
        }
    }
}
