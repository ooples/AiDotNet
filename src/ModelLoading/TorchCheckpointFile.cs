using AiDotNet.Agentic.Models.Local;

namespace AiDotNet.ModelLoading;

/// <summary>
/// One released checkpoint opened as a <see cref="TorchTensorSource"/>: a <c>.safetensors</c> file is read through its
/// stream and decoded chunk by chunk into the loader's storage; a PyTorch <c>.pt</c>/<c>.pth</c>/<c>.tar</c>/<c>.bin</c> state dict is
/// unpickled by <see cref="ComputerVision.Weights.WeightLoader"/>. Dispose it when loading is done: the file stays open
/// until then.
/// </summary>
/// <remarks>A weight-norm parametrization's names (<c>parametrizations.weight.original0/1</c>) also find a checkpoint saved
/// with the older <c>weight_g</c>/<c>weight_v</c> spelling.</remarks>
internal sealed class TorchCheckpointFile : TorchTensorSource, IDisposable
{
    private readonly string _path;
    private readonly FileStream? _stream;
    private readonly SafetensorsFile? _safetensors;
    private readonly Dictionary<string, Tensor<float>>? _state;
    private readonly Pretrained.ShardedSafetensorsSource? _shards;
    private bool _strictAxes;

    private TorchCheckpointFile(string path, FileStream? stream, SafetensorsFile? safetensors, Dictionary<string, Tensor<float>>? state,
        Pretrained.ShardedSafetensorsSource? shards = null)
    {
        _shards = shards;
        _path = path;
        _stream = stream;
        _safetensors = safetensors;
        _state = state;
    }

    /// <summary>Opens a checkpoint using the requested format, its suffix or a recognized header.</summary>
    /// <param name="path">The checkpoint.</param>
    /// <param name="strictAxes">Whether a shape the loader gives must equal the stored axes (otherwise only the counts
    /// must agree).</param>
    /// <param name="include">For a PyTorch archive, which tensors to unpickle (a training checkpoint's optimizer state need
    /// not be held); a safetensors file reads only what the loader asks for anyway.</param>
    /// <param name="detectedFormat">A detector's content-based choice, independent of the downloaded file name.</param>
    public static TorchCheckpointFile Open(string path, bool strictAxes = false, Func<string, bool>? include = null,
        Format? detectedFormat = null)
    {
        if (!File.Exists(path)) throw new FileNotFoundException($"The checkpoint {path} is missing.", path);
        // Other callers retain explicit format requests. In particular, a .safetensors file must
        // not silently fall back to a pickle. Unknown suffixes still get content detection.
        var format = detectedFormat ?? (Path.GetExtension(path).ToLowerInvariant() switch
        {
            ".safetensors" => Format.Safetensors,
            ".pt" or ".pth" or ".tar" or ".ckpt" or ".bin" or ".pkl" or ".npz" => Format.ByExtension,
            _ => DetectFormat(path),
        });
        if (format is Format.Torch or Format.NumPyPickle or Format.ByExtension)
        {
            var loader = new ComputerVision.Weights.WeightLoader();
            var state = format switch
            {
                Format.Torch => loader.LoadPyTorchWeights(path, include),
                Format.NumPyPickle => loader.LoadNumPyPickle(path, include),
                _ => include is null ? loader.LoadWeights(path) : loader.LoadWeights(path, include),
            };
            return new TorchCheckpointFile(path, null, null, state) { _strictAxes = strictAxes };
        }
        var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 16, FileOptions.RandomAccess);
        try
        {
            return new TorchCheckpointFile(path, stream, SafetensorsReader.Read(stream), null) { _strictAxes = strictAxes };
        }
        catch
        {
            stream.Dispose();
            throw;
        }
    }

    internal enum Format { Unknown, Torch, NumPyPickle, Safetensors, ByExtension }

    // A torch.save file may have any name. The pre-ZIP format starts with the pickled
    // PyTorch magic integer 0x1950a86a20f9469cfc6c. Protocols 4 and 5 may frame that LONG1.
    internal static Format DetectFormat(string path)
    {
        using var stream = File.OpenRead(path);
        var head = new byte[24];
        int read = 0;
        while (read < head.Length)
        {
            int count = stream.Read(head, read, head.Length - read);
            if (count == 0) break;
            read += count;
        }
        if (read >= 4 && head[0] == 'P' && head[1] == 'K' && head[2] == 3 && head[3] == 4)
            return Format.Torch;
        if (read >= 9 && head[8] == '{')
        {
            long length = BitConverter.ToInt64(head, 0);
            if (length > 0 && length <= stream.Length - 8) return Format.Safetensors;
        }
        if (read < 2 || head[0] != 0x80 || head[1] is < 2 or > 5) return Format.Unknown;
        int start = read >= 11 && head[2] == 0x95 ? 11 : 2;
        ReadOnlySpan<byte> magic = [0x8A, 10, 0x6C, 0xFC, 0x9C, 0x46, 0xF9, 0x20, 0x6A, 0xA8, 0x50, 0x19, 0x2E];
        return head.AsSpan(start, read - start).StartsWith(magic) ? Format.Torch : Format.NumPyPickle;
    }

    /// <summary>Opens a Hugging Face model directory's safetensors weights (its <c>model.safetensors.index.json</c> shards,
    /// else <c>model.safetensors</c>, else every <c>*.safetensors</c> file) as one source.</summary>
    public static TorchCheckpointFile OpenDirectory(string directory, bool strictAxes = false) =>
        new(directory, null, null, null, Pretrained.ShardedSafetensorsSource.Open(directory)) { _strictAxes = strictAxes };

    /// <inheritdoc />
    protected override string Description => $"the checkpoint {_path}";

    /// <summary>Every stored tensor's name.</summary>
    public IReadOnlyCollection<string> Names =>
        _state is not null ? _state.Keys : _safetensors is not null ? _safetensors.Names : _shards!.TensorNames;

    private readonly HashSet<string> _used = new(StringComparer.Ordinal);

    /// <summary>Throws when a stored tensor was never read and <paramref name="unused"/> does not expect that.</summary>
    /// <param name="what">The checkpoint's name in the message.</param>
    /// <param name="unused">Whether a stored name is expected to go unread (buffers, modules the model does not build).</param>
    public void RequireAllUsed(string what, Func<string, bool>? unused = null)
    {
        var left = Names.Where(k => !_used.Contains(k) && (unused is null || !unused(k))).ToList();
        if (left.Count > 0)
            throw new InvalidDataException($"The {what} checkpoint has {left.Count} tensors this model has no place for (first: '{left[0]}').");
    }

    /// <inheritdoc />
    public override bool Contains(string name) => Stored(name) || Stored(LegacyWeightNormName(name));

    private bool Stored(string name) => _state is not null ? _state.ContainsKey(name) : FileOf(name)?.Get(name) is not null;

    // The safetensors file holding the tensor: the one file, or its shard.
    private SafetensorsFile? FileOf(string name) => _safetensors ?? _shards?.FileOf(name);

    private string Resolve(string name) => Stored(name) ? name : LegacyWeightNormName(name);

    private static string LegacyWeightNormName(string name) => name
        .Replace(".parametrizations.weight.original0", ".weight_g")
        .Replace(".parametrizations.weight.original1", ".weight_v");

    /// <inheritdoc />
    public override long[]? ShapeOf(string name)
    {
        name = Resolve(name);
        return _state is not null
            ? _state.TryGetValue(name, out var t) ? t.Shape.ToArray().Select(d => (long)d).ToArray() : null
            : FileOf(name)?.Get(name)?.Shape.ToArray();
    }

    /// <inheritdoc />
    protected override long Decode(string name, int[] shape, SafetensorsFile.DecodedChunk sink)
    {
        if (_strictAxes && shape.Length > 0 && ShapeOf(name) is { Length: > 0 } axes && !axes.SequenceEqual(shape.Select(d => (long)d)))
            throw new InvalidDataException($"'{name}' is [{string.Join(", ", axes)}] in {Description} but [{string.Join(", ", shape)}] in this model; "
                + "build the model with the checkpoint's configuration.");
        name = Resolve(name);
        _used.Add(name);
        if (_state is null)
        {
            var file = FileOf(name);
            var entry = file?.Get(name) ?? throw new InvalidDataException($"{Description} has no tensor '{name}'.");
            if (entry.DataType == "I64")
            {
                // An int64 scalar such as num_batches_tracked.
                sink(0, new[] { (double)BitConverter.ToInt64(file!.GetRawBytes(name), 0) });
                return 1;
            }
            long count = 0;
            file!.Decode(name, (start, values) =>
            {
                sink(start, values);
                count += values.Length;
            });
            return count;
        }
        var tensor = _state.TryGetValue(name, out var t) ? t : throw new InvalidDataException($"{Description} has no tensor '{name}'.");
        return DecodeFloats(tensor.AsSpan(), sink);
    }

    public void Dispose()
    {
        _stream?.Dispose();
        _shards?.Dispose();
    }
}
