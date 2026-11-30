using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using Newtonsoft.Json.Linq;

namespace AiDotNet.ModelLoading;

/// <summary>The Hub publishes raw SHA-256 for LFS objects and Git blob SHA-1 for ordinary files.</summary>
internal sealed class HubFileDigest
{
    private readonly long _size;
    private readonly string _hex;

    private HubFileDigest(long size, string hex)
    {
        _size = size;
        _hex = hex;
    }

    internal string Receipt => _size.ToString(CultureInfo.InvariantCulture) + " " + _hex;

    internal static HubFileDigest FromEntry(JToken entry)
    {
        var lfs = entry["lfs"];
        bool largeFile = lfs != null && lfs.Type != JTokenType.Null;
        var metadata = largeFile ? lfs as JObject : entry as JObject;
        var oid = (string?)metadata?["oid"];
        var size = metadata?["size"];
        if (!ValidHex(oid, largeFile ? 64 : 40) || size?.Type != JTokenType.Integer
            || !long.TryParse(size.ToString(), NumberStyles.None, CultureInfo.InvariantCulture, out long bytes))
            throw new InvalidDataException($"Invalid content metadata for hub file '{entry["path"]}'.");
        return new HubFileDigest(bytes, oid!);
    }

    internal static HubFileDigest? ParseReceipt(string text)
    {
        var parts = text.Split(' ');
        return parts.Length == 2 && (ValidHex(parts[1], 40) || ValidHex(parts[1], 64))
            && long.TryParse(parts[0], NumberStyles.None, CultureInfo.InvariantCulture, out long size)
            ? new HubFileDigest(size, parts[1]) : null;
    }

    private static bool ValidHex(string? hex, int length)
        => hex != null && hex.Length == length && hex.All(Uri.IsHexDigit);

    internal async Task<bool> MatchesFileAsync(string path, CancellationToken token)
    {
        token.ThrowIfCancellationRequested();
        if (!File.Exists(path)) return false;
        using var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete, 81920, true);
        return file.Length == _size && await VerifyAsync(file, null, null, token).ConfigureAwait(false);
    }

    internal async Task<bool> VerifyAsync(Stream source, Stream? destination, string? progressName, CancellationToken token)
    {
        using HashAlgorithm hash = _hex.Length == 64 ? (HashAlgorithm)SHA256.Create() : SHA1.Create();
        if (_hex.Length == 40)
        {
            // Git includes the object type and byte count in its object ID.
            var header = Encoding.ASCII.GetBytes("blob " + _size.ToString(CultureInfo.InvariantCulture) + "\0");
            hash.TransformBlock(header, 0, header.Length, header, 0);
        }

        var buffer = new byte[81920];
        long processed = 0;
        int lastPercent = -1;
        int count;
        while ((count = await source.ReadAsync(buffer, 0, buffer.Length, token).ConfigureAwait(false)) != 0)
        {
            processed += count;
            if (processed > _size) return false;
            hash.TransformBlock(buffer, 0, count, buffer, 0);
            if (destination != null)
                await destination.WriteAsync(buffer, 0, count, token).ConfigureAwait(false);
            if (progressName != null && _size > 0)
            {
                int percent = (int)(100d * processed / _size);
                if (percent != lastPercent && percent % 10 == 0)
                {
                    Console.WriteLine($"    {progressName}: {percent}% ({processed / 1024 / 1024:N0} MB / {_size / 1024 / 1024:N0} MB)");
                    lastPercent = percent;
                }
            }
        }
        token.ThrowIfCancellationRequested();
        hash.TransformFinalBlock(Array.Empty<byte>(), 0, 0);
        return processed == _size && string.Equals(BitConverter.ToString(hash.Hash!).Replace("-", ""), _hex, StringComparison.OrdinalIgnoreCase);
    }
}
