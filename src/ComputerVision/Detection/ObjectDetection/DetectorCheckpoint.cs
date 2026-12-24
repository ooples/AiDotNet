using System.IO;
using System.Linq;
using System.Net.Http;
using AiDotNet.ComputerVision.Weights;
using AiDotNet.ModelLoading;

namespace AiDotNet.ComputerVision.Detection.ObjectDetection;

/// <summary>Recognizes and opens published PyTorch checkpoints (.pt, .pth, .safetensors) for the detectors.</summary>
internal static class DetectorCheckpoint
{
    // Where a checkpoint keeps the network: RT-DETR's averaged copy under "ema", preferred over "model", which DETR's and
    // DINO's use as well; MMDetection's under "state_dict"; CRAFT's training code's under "craft"; torchvision's bare. Training on
    // several devices adds "module.".
    private static readonly string[] Roots = { "ema.module.", "model.", "state_dict.", "craft.module.", "craft.", "module.", "" };

    /// <summary>The local file, or the cached download of an address.</summary>
    internal static async Task<string> ResolveFileAsync(WeightDownloader downloader, string pathOrUrl, CancellationToken cancellationToken)
    {
        if (pathOrUrl is null) throw new ArgumentNullException(nameof(pathOrUrl));
        cancellationToken.ThrowIfCancellationRequested();
        if (!pathOrUrl.StartsWith("http://", StringComparison.OrdinalIgnoreCase)
            && !pathOrUrl.StartsWith("https://", StringComparison.OrdinalIgnoreCase))
            return pathOrUrl;

        try
        {
            return await downloader.DownloadIfNeededAsync(pathOrUrl, CacheName(pathOrUrl), cancellationToken: cancellationToken).ConfigureAwait(false);
        }
        catch (Exception error) when (error is HttpRequestException or IOException
            || (error is OperationCanceledException && !cancellationToken.IsCancellationRequested))
        {
            throw new HttpRequestException($"Could not download the weights from {WithoutQuery(pathOrUrl)}: {error.Message} "
                + "Try again, or download the file yourself and pass its path to LoadWeightsAsync.", error);
        }
    }

    /// <summary>
    /// Checks a downloaded file against its published name, which by PyTorch's convention ends in the first eight digits of
    /// its SHA-256 (<c>detr-r50-e632da11.pth</c>). A file that differs is removed from the cache. Other names are not checked.
    /// </summary>
    /// <exception cref="InvalidDataException">The file is not the published one.</exception>
    internal static void VerifyDownload(string address, string path)
    {
        string name = Path.GetFileNameWithoutExtension(new Uri(address, UriKind.Absolute).AbsolutePath);
        string expected = name.Substring(name.LastIndexOf('-') + 1);
        if (expected.Length != 8 || expected.Length == name.Length || !expected.All(c => c is >= '0' and <= '9' or >= 'a' and <= 'f')) return;

        string actual;
        using (var stream = File.OpenRead(path))
        using (var hash = System.Security.Cryptography.SHA256.Create())
            actual = BitConverter.ToString(hash.ComputeHash(stream)).Replace("-", string.Empty).ToLowerInvariant();
        if (actual.StartsWith(expected, StringComparison.Ordinal)) return;

        File.Delete(path);
        throw new InvalidDataException($"The file downloaded from {WithoutQuery(address)} is damaged or not the published one: its SHA-256 "
            + $"starts with {actual.Substring(0, 8)}, not {expected}. It was removed from the cache; load the weights again to download it anew.");
    }

    // A query can hold an access token, which does not belong in an error message.
    private static string WithoutQuery(string address)
    {
        var uri = new Uri(address, UriKind.Absolute);
        return $"{uri.Scheme}://{uri.Authority}{uri.AbsolutePath}";
    }

    // Hash the entire address (including query parameters), but keep a short file-type suffix for the loader.
    internal static string CacheName(string address)
    {
        var extension = Path.GetExtension(new Uri(address, UriKind.Absolute).AbsolutePath);
        if (extension.Length > 16 || !extension.Skip(1).All(char.IsLetterOrDigit)) extension = string.Empty;
        using var hash = System.Security.Cryptography.SHA256.Create();
        var digest = hash.ComputeHash(System.Text.Encoding.UTF8.GetBytes(address));
        return BitConverter.ToString(digest).Replace("-", string.Empty) + extension;
    }

    /// <summary>
    /// Whether the file is a PyTorch checkpoint rather than this library's own weight file, judged by its content: a zip
    /// archive or a legacy pickle (torch.save), or a safetensors header.
    /// </summary>
    internal static bool IsTorch(string path)
    {
        using var stream = File.OpenRead(path);
        var head = new byte[9];
        int read = 0;
        while (read < head.Length)
        {
            int count = stream.Read(head, read, head.Length - read);
            if (count == 0) break;
            read += count;
        }
        if (read >= 4 && head[0] == 'P' && head[1] == 'K' && head[2] == 3 && head[3] == 4) return true;
        if (read >= 2 && head[0] == 0x80 && head[1] >= 2 && head[1] <= 5) return true;
        if (read < head.Length || head[8] != '{') return false;
        long headerLength = BitConverter.ToInt64(head, 0);
        return headerLength > 0 && headerLength <= stream.Length - 8;
    }

    /// <summary>The error for this library's own weight file of another version: who wrote it, and what to do instead.</summary>
    /// <param name="model">The model's name.</param>
    /// <param name="version">The version the file has.</param>
    /// <param name="current">The version this build reads and writes.</param>
    /// <param name="writers">The AiDotNet releases that wrote each earlier version.</param>
    internal static InvalidDataException UnsupportedVersion(string model, int version, int current, params (int Version, string Releases)[] writers)
    {
        if (version > current)
            return new InvalidDataException($"This {model} weight file has version {version}, written by a newer AiDotNet; this build reads version {current}. "
                + "Update AiDotNet to load it.");
        string releases = writers.Where(w => w.Version == version).Select(w => $"written by AiDotNet {w.Releases}").FirstOrDefault()
            ?? "which no AiDotNet release wrote";
        return new InvalidDataException($"This {model} weight file has version {version}, {releases}; this build reads version {current}. "
            + $"{model}'s network has changed since, so its weights cannot be converted. Load the authors' published checkpoint with LoadWeightsAsync, "
            + "train the model again, or keep using the file with the release that wrote it.");
    }

    /// <summary>Whether the checkpoint holds a tensor of this name in one of the places a network is kept.</summary>
    internal static bool Holds(string path, string probe)
    {
        using var file = TorchCheckpointFile.Open(path, strictAxes: true, include: name => name.EndsWith(probe, StringComparison.Ordinal));
        return Roots.Any(root => file.Contains(root + probe));
    }

    /// <summary>
    /// Opens the checkpoint, finds the network in it by a tensor every checkpoint of the model has, loads it, and
    /// rejects a file that holds tensors the model has no place for.
    /// </summary>
    /// <param name="path">The checkpoint file.</param>
    /// <param name="model">The model's name, for error messages.</param>
    /// <param name="probe">A tensor name every checkpoint of the model has.</param>
    /// <param name="load">Copies the tensors into the model.</param>
    /// <param name="unused">Names, relative to the network, that carry nothing to load.</param>
    internal static void Load(string path, string model, string probe, Action<TorchTensorSource> load, Func<string, bool> unused)
    {
        using var file = TorchCheckpointFile.Open(path, strictAxes: true, include: name => !name.StartsWith("optimizer", StringComparison.Ordinal));
        string root = Roots.FirstOrDefault(candidate => file.Contains(candidate + probe))
            ?? throw new InvalidDataException($"The checkpoint {path} holds no {model} network: it has no tensor '{probe}'.");
        load(file.WithPrefix(root));
        file.RequireAllUsed(model, name => !name.StartsWith(root, StringComparison.Ordinal) || unused(name.Substring(root.Length)));
    }
}
