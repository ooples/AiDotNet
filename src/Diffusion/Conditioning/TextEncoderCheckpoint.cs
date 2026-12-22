using System.Linq;
using AiDotNet.ModelLoading;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Models;
using AiDotNet.Tokenization.HuggingFace;
using AiDotNet.Tokenization.Interfaces;
using Newtonsoft.Json.Linq;

namespace AiDotNet.Diffusion.Conditioning;

/// <summary>
/// A published text encoder: its <c>config.json</c>, its tokenizer and its weights, from a local directory or the hub.
/// </summary>
/// <remarks>
/// <para>The weights are read, in this order, from <c>model.safetensors</c>, a sharded safetensors index,
/// <c>pytorch_model.bin</c> (the only form google/t5-v1_1-* publishes) or a sharded PyTorch index. A PyTorch file is parsed
/// for its tensors; nothing pickled in it is executed. Every file from the hub is checked against its published digest, and
/// files already in the cache are used without a request. A missing file throws: nothing falls back to random weights.</para>
/// <para>A hub locator may name a folder of a pipeline repository: <c>owner/repository/text_encoder</c>. Its tokenizer is
/// then read from the matching <c>tokenizer</c> folder.</para>
/// </remarks>
internal sealed class TextEncoderCheckpoint : IDisposable
{
    private static readonly string[] WeightFiles =
    {
        "model.safetensors", "model.safetensors.index.json", "pytorch_model.bin", "pytorch_model.bin.index.json",
    };

    private static readonly string[] TokenizerFiles =
    {
        "tokenizer.json", "tokenizer_config.json", "spiece.model", "tokenizer.model", "vocab.json", "vocab.txt", "merges.txt",
    };

    private readonly List<TorchCheckpointFile> _files = new();

    private TextEncoderCheckpoint()
    {
    }

    /// <summary>The tensors of every weight file.</summary>
    public TorchTensorSource Weights => _files.Skip(1).Aggregate((TorchTensorSource)_files[0], (all, next) => all.Or(next));

    /// <summary>
    /// The options a conditioner builds itself from: a copy of <paramref name="options"/> of its own, holding the
    /// checkpoint's configuration when its <c>Pretrained</c> source names one.
    /// </summary>
    public static TOptions Prepare<TOptions>(TOptions? options) where TOptions : TextConditionerOptions, new()
    {
        var own = (options ?? new TOptions()).Snapshot<TOptions>();
        if (SourceOf(own) is not { } source)
            own.CheckpointConfig = null;
        else if (own.CheckpointConfig is null || !CloneEngine.IsRebuildingModel)
            own.CheckpointConfig = ReadConfig(source);
        return own;
    }

    /// <summary><paramref name="tokenizer"/>, or the one <paramref name="options"/>' checkpoint was published with.</summary>
    public static ITokenizer Tokenizer(ITokenizer? tokenizer, TextConditionerOptions options)
    {
        if (tokenizer is not null) return tokenizer;
        if (SourceOf(options) is not { } source)
            throw new ArgumentNullException(nameof(tokenizer),
                "Pass the encoder's tokenizer, or set the options' Pretrained source to load the published one with its weights.");
        if (source.TokenizerLocator is { } locator)
            return AutoTokenizer.FromPretrained(System.IO.Directory.Exists(locator)
                ? locator
                : new Location(source, locator).FetchTokenizer());

        var location = new Location(source, source.Locator);
        string directory = location.FetchTokenizer();
        if (!HasTokenizer(directory) && location.TokenizerSibling() is { } sibling) directory = sibling.FetchTokenizer();
        if (!HasTokenizer(directory))
            throw new FileNotFoundException($"'{source}' has no tokenizer files. Pass a tokenizer, or name one with WithTokenizer.", directory);
        return AutoTokenizer.FromPretrained(directory);
    }

    /// <summary>
    /// Opens the weights <paramref name="options"/> name, or returns null when there are none to read: no source is set, or
    /// the model is a copy that receives its original's weights.
    /// </summary>
    /// <param name="options">The conditioner's own options.</param>
    /// <param name="include">Whether a stored tensor belongs to the text encoder. The rest of a PyTorch file (a decoder, an
    /// image tower) is not read.</param>
    public static TextEncoderCheckpoint? OpenWeights(TextConditionerOptions options, Func<string, bool> include)
    {
        if (SourceOf(options) is not { } source || CloneEngine.IsRebuildingModel) return null;
        var location = new Location(source, source.Locator);
        if (location.FetchFirst(WeightFiles) is not { } found)
            throw new FileNotFoundException(
                $"The text encoder '{source}' has no weights: expected {string.Join(", ", WeightFiles)}.", location.Directory);
        var checkpoint = new TextEncoderCheckpoint();
        try
        {
            string path = Path.Combine(location.Directory, found);
            if (found == "model.safetensors.index.json")
            {
                // The sharded reader opens every shard its index names.
                location.FetchAll(Shards(path, _ => true));
                checkpoint._files.Add(TorchCheckpointFile.OpenDirectory(location.Directory));
            }
            else if (found.EndsWith(".index.json", StringComparison.Ordinal))
            {
                var shards = Shards(path, include);
                if (shards.Count == 0) throw new InvalidDataException($"{path} lists no tensor of the text encoder.");
                location.FetchAll(shards);
                foreach (var shard in shards)
                    checkpoint._files.Add(TorchCheckpointFile.Open(Path.Combine(location.Directory, shard), include: include));
            }
            else
            {
                checkpoint._files.Add(TorchCheckpointFile.Open(path, include: include));
            }
            return checkpoint;
        }
        catch
        {
            checkpoint.Dispose();
            throw;
        }
    }

    private static PretrainedSource? SourceOf(TextConditionerOptions options) => (options as IPretrainedTextOptions)?.Pretrained;

    private static JObject ReadConfig(PretrainedSource source)
    {
        if (source.ArchitectureOverride is not null || source.DType != PretrainedDType.Auto)
            throw new NotSupportedException(
                "A text encoder is built from its own config.json and computes in its numeric type T; WithArchitecture and Dtype do not apply.");
        var location = new Location(source, source.Locator);
        if (location.FetchFirst("config.json") is not { } config)
            throw new FileNotFoundException($"The text encoder '{source}' has no config.json.", Path.Combine(location.Directory, "config.json"));
        return JObject.Parse(File.ReadAllText(Path.Combine(location.Directory, config)));
    }

    /// <summary>The shard files of a Hugging Face weight index that hold a tensor <paramref name="include"/> accepts.</summary>
    private static List<string> Shards(string indexPath, Func<string, bool> include)
    {
        if (JObject.Parse(File.ReadAllText(indexPath))["weight_map"] is not JObject map)
            throw new InvalidDataException($"{indexPath} has no weight_map.");
        var shards = new List<string>();
        foreach (var entry in map)
        {
            string file = (string?)entry.Value ?? throw new InvalidDataException($"{indexPath} names no file for '{entry.Key}'.");
            // An index names files beside itself; anything else would leave the model's directory.
            if (file != Path.GetFileName(file)) throw new InvalidDataException($"{indexPath} names '{file}', which is not beside it.");
            if (include(entry.Key) && !shards.Contains(file)) shards.Add(file);
        }
        return shards;
    }

    private static bool HasTokenizer(string directory) =>
        HuggingFaceTokenizerLoader.HasCompleteTokenizer(directory)
        || (File.Exists(Path.Combine(directory, "vocab.json")) && File.Exists(Path.Combine(directory, "merges.txt")));

    /// <inheritdoc/>
    public void Dispose()
    {
        foreach (var file in _files) file.Dispose();
    }

    /// <summary>One folder of a source: a local directory, or a hub repository folder and its cache.</summary>
    private sealed class Location
    {
        private readonly PretrainedSource _source;
        private readonly string? _repository;
        private readonly string? _folder;

        public Location(PretrainedSource source, string locator)
        {
            _source = source;
            if (source.Kind == PretrainedModelKind.Safetensors)
            {
                if (!System.IO.Directory.Exists(locator))
                    throw new DirectoryNotFoundException($"The model directory '{locator}' does not exist.");
                Directory = locator;
                return;
            }
            if (source.Kind != PretrainedModelKind.HuggingFace)
                throw new NotSupportedException($"A text encoder loads from the Hugging Face hub or a local directory, not from {source.Kind}.");
            var parts = locator.Split('/');
            _repository = string.Join("/", parts.Take(2));
            _folder = parts.Length > 2 ? string.Join("/", parts.Skip(2)) : null;
            using var loader = Loader();
            string root = loader.GetCachePath(_repository, source.Revision);
            Directory = _folder is null ? root : Path.Combine(root, _folder);
        }

        /// <summary>The local directory the files are in, or are downloaded to.</summary>
        public string Directory { get; }

        /// <summary>The <c>tokenizer</c> folder beside a pipeline's <c>text_encoder</c> folder, or null.</summary>
        public Location? TokenizerSibling()
        {
            const string encoder = "text_encoder";
            string name = Path.GetFileName(Directory.TrimEnd('/', '\\'));
            if (!name.StartsWith(encoder, StringComparison.Ordinal)) return null;
            string sibling = "tokenizer" + name.Substring(encoder.Length);
            if (_repository is not null)
                return _folder == name ? new Location(_source, $"{_repository}/{sibling}") : null;
            string path = Path.Combine(Path.GetDirectoryName(Path.GetFullPath(Directory).TrimEnd('/', '\\')) ?? string.Empty, sibling);
            return System.IO.Directory.Exists(path) ? new Location(_source, path) : null;
        }

        /// <summary>Fetches the first of <paramref name="names"/> that exists and returns it, or null.</summary>
        public string? FetchFirst(params string[] names)
        {
            // What a complete cache holds is used before the hub is asked for a form it does not have.
            foreach (var name in names)
                if (File.Exists(Path.Combine(Directory, name)))
                {
                    if (_repository is not null) FetchAll(new[] { name });
                    return name;
                }
            if (_repository is null) return null;
            foreach (var name in names)
                if (Download(new[] { name }) > 0) return name;
            return null;
        }

        /// <summary>Fetches every one of <paramref name="names"/>, checking each against its published digest.</summary>
        public void FetchAll(IReadOnlyCollection<string> names)
        {
            if (_repository is null) return;
            using var loader = Loader();
            foreach (var name in names)
                loader.DownloadFileAsync(_repository, _source.Revision, At(name)).ConfigureAwait(false).GetAwaiter().GetResult();
        }

        /// <summary>Fetches the tokenizer files the folder has and returns the local directory.</summary>
        public string FetchTokenizer()
        {
            if (_repository is not null && !HasTokenizer(Directory)) Download(TokenizerFiles);
            return Directory;
        }

        private int Download(string[] names)
        {
            string repository = _repository ?? throw new InvalidOperationException("A local directory has nothing to download.");
            using var loader = Loader();
            return loader.DownloadFolderAsync(repository, _source.Revision, _folder, names.Select(At))
                .ConfigureAwait(false).GetAwaiter().GetResult().Count;
        }

        private string At(string name) => _folder is null ? name : $"{_folder}/{name}";

        private HuggingFaceModelLoader<float> Loader() => new(_source.CacheDirectory);
    }
}
