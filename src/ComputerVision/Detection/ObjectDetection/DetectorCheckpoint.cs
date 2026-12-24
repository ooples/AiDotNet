using System.IO;
using System.Linq;
using AiDotNet.ComputerVision.Weights;
using AiDotNet.ModelLoading;

namespace AiDotNet.ComputerVision.Detection.ObjectDetection;

/// <summary>Recognizes and opens published PyTorch checkpoints (.pt, .pth, .safetensors) for the detectors.</summary>
internal static class DetectorCheckpoint
{
    // Where a checkpoint keeps the network: DETR's under "model", MMDetection's under "state_dict", torchvision's bare.
    private static readonly string[] Roots = { "model.", "state_dict.", "" };

    /// <summary>The local file, or the cached download of an address.</summary>
    internal static async Task<string> ResolveFileAsync(WeightDownloader downloader, string pathOrUrl, CancellationToken cancellationToken)
    {
        if (pathOrUrl is null) throw new ArgumentNullException(nameof(pathOrUrl));
        cancellationToken.ThrowIfCancellationRequested();
        if (!pathOrUrl.StartsWith("http://", StringComparison.OrdinalIgnoreCase)
            && !pathOrUrl.StartsWith("https://", StringComparison.OrdinalIgnoreCase))
            return pathOrUrl;

        return await downloader.DownloadIfNeededAsync(pathOrUrl, CacheName(pathOrUrl), cancellationToken: cancellationToken).ConfigureAwait(false);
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

    /// <summary>Use the same content check for dispatch and loading, including downloads without a suffix.</summary>
    internal static bool IsTorch(string path) => TorchCheckpointFile.DetectFormat(path) != TorchCheckpointFile.Format.Unknown;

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
        using var file = TorchCheckpointFile.Open(path, strictAxes: true,
            include: name => !name.StartsWith("optimizer", StringComparison.Ordinal),
            detectedFormat: TorchCheckpointFile.DetectFormat(path));
        string root = Roots.FirstOrDefault(candidate => file.Contains(candidate + probe))
            ?? throw new InvalidDataException($"The checkpoint {path} holds no {model} network: it has no tensor '{probe}'.");
        load(file.WithPrefix(root));
        file.RequireAllUsed(model, name => !name.StartsWith(root, StringComparison.Ordinal) || unused(name.Substring(root.Length)));
    }
}
