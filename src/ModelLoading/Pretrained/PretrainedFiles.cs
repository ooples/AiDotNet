using System.Linq;
using System.Net.Http;
using System.Threading.Tasks;
using AiDotNet.Tokenization.HuggingFace;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Validation;
using Newtonsoft.Json.Linq;

namespace AiDotNet.ModelLoading.Pretrained;

/// <summary>
/// The files of a published model: its configuration, weights and tokenizer, from a local directory
/// (<see cref="PretrainedSource.Safetensors"/>) or the Hugging Face hub (<see cref="PretrainedSource.HuggingFace"/>).
/// </summary>
/// <remarks>
/// <para>Hub files go to the source's cache directory, or the usual Hugging Face cache, and are checked against the digest
/// the hub publishes. A file already verified there is used without a request, so a cached model loads offline. What cannot
/// be found or fetched throws, naming the file, the source and the cache; nothing falls back to random weights.</para>
/// <para>A locator may name a folder of a pipeline repository, <c>owner/repository/text_encoder</c>.</para>
/// </remarks>
internal sealed class PretrainedFiles
{
    /// <summary>The weight files of a transformers model, in the order they are looked for.</summary>
    public static IReadOnlyList<string> TransformersWeights { get; } = new[]
    {
        "model.safetensors", "model.safetensors.index.json", "pytorch_model.bin", "pytorch_model.bin.index.json",
    };

    /// <summary>The weight files of a diffusers model, in the order they are looked for.</summary>
    public static IReadOnlyList<string> DiffusersWeights { get; } = new[]
    {
        "diffusion_pytorch_model.safetensors", "diffusion_pytorch_model.safetensors.index.json",
        "diffusion_pytorch_model.bin", "diffusion_pytorch_model.bin.index.json",
    };

    private static readonly string[] TokenizerFiles =
    {
        "tokenizer.json", "tokenizer_config.json", "spiece.model", "tokenizer.model", "tiktoken.model", "vocab.json", "vocab.txt", "merges.txt",
    };

    private readonly PretrainedSource _source;
    private readonly string _locator;
    private readonly string? _repository;
    private readonly string? _folder;
    private readonly HttpMessageHandler? _handler;

    /// <summary>Finds the files of <paramref name="source"/>, or of <paramref name="locator"/> under its settings.</summary>
    /// <param name="source">The published model.</param>
    /// <param name="locator">Another repository, folder or directory to read instead of the source's own.</param>
    /// <param name="handler">Answers the hub requests in place of the network, for tests.</param>
    /// <exception cref="NotSupportedException">The source is ONNX or GGUF, or sets an architecture or a dtype, neither of
    /// which applies to a model that is built from its own configuration in its numeric type.</exception>
    /// <exception cref="DirectoryNotFoundException">The local directory does not exist.</exception>
    public PretrainedFiles(PretrainedSource source, string? locator = null, HttpMessageHandler? handler = null)
    {
        Guard.NotNull(source);
        if (source.ArchitectureOverride is not null || source.DType != PretrainedDType.Auto)
            throw new NotSupportedException(
                "This model is built from its own config.json and computes in its numeric type T; WithArchitecture and Dtype do not apply.");
        _source = source;
        _handler = handler;
        _locator = locator ?? source.Locator;
        if (source.Kind == PretrainedModelKind.Safetensors)
        {
            if (!System.IO.Directory.Exists(_locator))
                throw new DirectoryNotFoundException($"The model directory '{_locator}' does not exist.");
            Directory = _locator;
            return;
        }
        if (source.Kind != PretrainedModelKind.HuggingFace)
            throw new NotSupportedException($"This model loads from the Hugging Face hub or a local directory, not from {source.Kind}.");
        var parts = _locator.Split('/');
        _repository = string.Join("/", parts.Take(2));
        _folder = parts.Length > 2 ? string.Join("/", parts.Skip(2)) : null;
        using var loader = Loader();
        string root = loader.GetCachePath(_repository, source.Revision);
        Directory = _folder is null ? root : Path.Combine(root, _folder);
    }

    /// <summary>The local directory the files are in, or are downloaded to.</summary>
    public string Directory { get; }

    /// <summary>The folder <paramref name="name"/> below this one: a component of a diffusers pipeline.</summary>
    public PretrainedFiles Folder(string name) =>
        new(_source, _repository is null ? Path.Combine(_locator, name) : $"{_locator}/{name}", _handler);

    /// <summary>Reads the JSON file <paramref name="name"/>.</summary>
    /// <exception cref="FileNotFoundException">The model has no such file.</exception>
    public JObject ReadConfig(string name = "config.json")
    {
        if (FetchFirst(name) is null)
            throw new FileNotFoundException($"The model '{_locator}' has no {name}.", Path.Combine(Directory, name));
        return JObject.Parse(File.ReadAllText(Path.Combine(Directory, name)));
    }

    /// <summary>Opens the first of <paramref name="weightFiles"/> the model has. Dispose the result after copying from it.</summary>
    /// <param name="weightFiles"><see cref="TransformersWeights"/>, <see cref="DiffusersWeights"/> or another list. A name
    /// ending in <c>.index.json</c> is a shard index.</param>
    /// <param name="include">Which stored tensors belong to the model. Shards without one are not downloaded.</param>
    /// <exception cref="FileNotFoundException">The model has none of the files.</exception>
    public PretrainedWeights OpenWeights(IReadOnlyList<string> weightFiles, Func<string, bool> include)
    {
        if (FetchFirst(weightFiles.ToArray()) is not { } found)
            throw new FileNotFoundException(
                $"The model '{_locator}' has no weights: expected {string.Join(", ", weightFiles)}.", Directory);
        IReadOnlyList<string> files = new[] { found };
        if (found.EndsWith(".index.json", StringComparison.Ordinal))
        {
            files = Shards(Path.Combine(Directory, found), include);
            FetchAll(files);
        }
        return new PretrainedWeights(files.Select(file => Path.Combine(Directory, file)), include);
    }

    /// <summary>The tokenizer published with <paramref name="source"/>: the one its <c>WithTokenizer</c> names, the model's
    /// own, or for a pipeline's <c>text_encoder</c> folder the matching <c>tokenizer</c> folder.</summary>
    /// <exception cref="FileNotFoundException">There is none.</exception>
    public static ITokenizer OpenTokenizer(PretrainedSource source, HttpMessageHandler? handler = null)
    {
        if (source.TokenizerLocator is { } locator)
        {
            if (File.Exists(locator)) return HuggingFaceTokenizerLoader.LoadFromTokenizerJson(locator);
            if (System.IO.Directory.Exists(locator)) return HuggingFaceTokenizerLoader.LoadFromDirectory(locator);
            if (Path.IsPathRooted(locator) || locator.StartsWith(".", StringComparison.Ordinal))
                throw new FileNotFoundException($"The tokenizer path '{locator}' does not exist.", locator);

            // A separate repository has its own revision history. Share only the cache location.
            var tokenizer = PretrainedSource.HuggingFace(locator);
            if (source.CacheDirectory is { } cache) tokenizer.WithCacheDirectory(cache);
            source = tokenizer;
        }

        var files = new PretrainedFiles(source, handler: handler);
        if (HasTokenizer(files.Directory)) return HuggingFaceTokenizerLoader.LoadFromDirectory(files.FetchTokenizer());
        var sibling = files.TokenizerSibling();
        if (sibling is not null && HasTokenizer(sibling.Directory))
            return HuggingFaceTokenizerLoader.LoadFromDirectory(sibling.Directory);

        string directory = files.FetchTokenizer();
        if (!HasTokenizer(directory) && sibling is not null) directory = sibling.FetchTokenizer();
        if (!HasTokenizer(directory))
            throw new FileNotFoundException($"'{source}' has no tokenizer files. Pass a tokenizer, or name one with WithTokenizer.", directory);
        return HuggingFaceTokenizerLoader.LoadFromDirectory(directory);
    }

    /// <summary>Fetches the first of <paramref name="names"/> that exists and returns it, or null.</summary>
    public string? FetchFirst(params string[] names)
    {
        // What a complete cache holds is used before the hub is asked for a form it does not have.
        foreach (var name in names)
            if (File.Exists(Path.Combine(Directory, name)))
            {
                FetchAll(new[] { name });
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
        if (_repository is not { } repository) return;
        using var loader = Loader();
        foreach (var name in names)
            Wait(() => loader.DownloadFileAsync(repository, _source.Revision, At(name)), name);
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
        return shards.Count > 0 ? shards : throw new InvalidDataException($"{indexPath} lists no tensor of this model.");
    }

    private static bool HasTokenizer(string directory) =>
        HuggingFaceTokenizerLoader.HasCompleteTokenizer(directory)
        || (File.Exists(Path.Combine(directory, "tokenizer_config.json"))
            && File.Exists(Path.Combine(directory, "vocab.json")) && File.Exists(Path.Combine(directory, "merges.txt")));

    private string FetchTokenizer()
    {
        if (_repository is not null)
        {
            if (!HasTokenizer(Directory)) Download(TokenizerFiles);
            else FetchAll(TokenizerFiles.Where(name => File.Exists(Path.Combine(Directory, name))).ToArray());
        }
        return Directory;
    }

    private PretrainedFiles? TokenizerSibling()
    {
        const string encoder = "text_encoder";
        string name = Path.GetFileName(Directory.TrimEnd('/', '\\'));
        if (!name.StartsWith(encoder, StringComparison.Ordinal)) return null;
        string sibling = "tokenizer" + name.Substring(encoder.Length);
        if (_repository is not null)
            return _folder == name ? new PretrainedFiles(_source, $"{_repository}/{sibling}", _handler) : null;
        string path = Path.Combine(Path.GetDirectoryName(Path.GetFullPath(Directory).TrimEnd('/', '\\')) ?? string.Empty, sibling);
        return System.IO.Directory.Exists(path) ? new PretrainedFiles(_source, path) : null;
    }

    private int Download(string[] names)
    {
        string repository = _repository ?? throw new InvalidOperationException("A local directory has nothing to download.");
        using var loader = Loader();
        return Wait(() => loader.DownloadFolderAsync(repository, _source.Revision, _folder, names.Select(At)), string.Join(", ", names)).Count;
    }

    // Constructors load synchronously. A request that fails leaves the loader as one of three exceptions, none of which
    // names the model or the cache.
    private TResult Wait<TResult>(Func<Task<TResult>> fetch, string what)
    {
        try
        {
            return Task.Run(fetch).GetAwaiter().GetResult();
        }
        catch (Exception ex) when (ex is HttpRequestException or TaskCanceledException
            || (ex is InvalidOperationException && ex.InnerException is HttpRequestException))
        {
            throw new InvalidOperationException(
                $"Could not fetch {what} of '{_locator}' (revision {_source.Revision}) from the Hugging Face hub, and it is not in the cache " +
                $"'{Directory}'. Check the connection, the repository name and, for a gated repository, the HF_TOKEN variable. {ex.Message}", ex);
        }
    }

    private string At(string name) => _folder is null ? name : $"{_folder}/{name}";

    private HuggingFaceModelLoader<float> Loader() =>
        _handler is null ? new(_source.CacheDirectory) : new(_source.CacheDirectory, null, false, _handler);
}

/// <summary>The open weight files of a published model. A PyTorch file is parsed for its tensors; nothing pickled in it
/// is executed.</summary>
internal sealed class PretrainedWeights : IDisposable
{
    private readonly List<TorchCheckpointFile> _files = new();
    private readonly Func<string, bool> _include;

    public PretrainedWeights(IEnumerable<string> paths, Func<string, bool> include)
    {
        _include = include;
        try
        {
            foreach (var path in paths) _files.Add(TorchCheckpointFile.Open(path, strictAxes: true, include: include));
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>The tensors of every file, under their published names.</summary>
    public TorchTensorSource Weights => _files.Skip(1).Aggregate((TorchTensorSource)_files[0], (all, next) => all.Or(next));

    /// <summary>Throws when a stored tensor that belongs to the model was never read.</summary>
    /// <param name="unused">Whether a name is expected to go unread, such as a buffer or a tied copy.</param>
    /// <exception cref="InvalidDataException">The model has no place for a stored tensor.</exception>
    public void RequireAllUsed(Func<string, bool>? unused = null)
    {
        foreach (var file in _files) file.RequireAllUsed("published", name => !_include(name) || unused?.Invoke(name) == true);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        foreach (var file in _files) file.Dispose();
    }
}
