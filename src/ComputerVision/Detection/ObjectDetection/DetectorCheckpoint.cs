using System.IO;
using System.Linq;
using AiDotNet.ComputerVision.Weights;
using AiDotNet.ModelLoading;

namespace AiDotNet.ComputerVision.Detection.ObjectDetection;

/// <summary>Recognizes and opens published PyTorch checkpoints (.pt, .pth, .safetensors) for the detectors.</summary>
internal static class DetectorCheckpoint
{
    // Where a checkpoint keeps the network: ultralytics prefers the averaged copy ("ema") over "model"; others wrap the
    // state dict or save it bare.
    private static readonly string[] Roots = { "ema.module.", "ema.", "model.", "state_dict.", "model_state_dict.", "" };

    /// <summary>The local file, or the cached download of an address.</summary>
    internal static async Task<string> ResolveFileAsync(WeightDownloader downloader, string pathOrUrl, CancellationToken cancellationToken)
    {
        if (pathOrUrl is null) throw new ArgumentNullException(nameof(pathOrUrl));
        cancellationToken.ThrowIfCancellationRequested();
        if (!pathOrUrl.StartsWith("http://", StringComparison.OrdinalIgnoreCase)
            && !pathOrUrl.StartsWith("https://", StringComparison.OrdinalIgnoreCase))
            return pathOrUrl;

        // The whole address names the cached file, so two releases' "yolov8n.pt" do not collide; the extension stays last.
        var name = new string(pathOrUrl.Select(ch => char.IsLetterOrDigit(ch) || ch == '.' || ch == '-' ? ch : '_').ToArray());
        return await downloader.DownloadIfNeededAsync(pathOrUrl, name, cancellationToken: cancellationToken).ConfigureAwait(false);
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
