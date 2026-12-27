using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tokenization.HuggingFace;
using AiDotNet.Tokenization.Interfaces;

namespace AiDotNet.ModelLoading.Pretrained;

/// <summary>
/// Resolves a <see cref="PretrainedSource"/> to a ready-to-use model: it downloads (for hub sources),
/// reads <c>config.json</c>, looks the architecture up in <see cref="PretrainedArchitectures{T}"/>,
/// reconstructs the network, and loads its pretrained weights. This is the engine behind the
/// <c>AiModelBuilder.ConfigureModel(PretrainedSource)</c> facade overload.
/// </summary>
/// <typeparam name="T">The numeric type used for computation.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Give it a recipe card (<see cref="PretrainedSource"/>) and it hands back a
/// finished model — downloading, unpacking, and wiring the weights for you.
/// </para>
/// </remarks>
public static class PretrainedLoader<T>
{
    /// <summary>
    /// Loads the model described by <paramref name="source"/>. Blocks on any required download.
    /// </summary>
    /// <param name="source">The pretrained-source descriptor.</param>
    /// <returns>A ready model as an <see cref="IFullModel{T, TInput, TOutput}"/> over <see cref="Tensor{T}"/>:
    /// a weight-loaded decoder for safetensors/hub sources, or an ONNX-graph adapter for ONNX sources.</returns>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="source"/> is null.</exception>
    /// <exception cref="NotSupportedException">Thrown for source kinds not yet wired through the facade
    /// (GGUF) or for an unrecognized architecture.</exception>
    public static IFullModel<T, Tensor<T>, Tensor<T>> Load(PretrainedSource source) =>
        LoadAsync(source, CancellationToken.None).GetAwaiter().GetResult();

    /// <summary>Asynchronous variant of <see cref="Load"/>.</summary>
    /// <param name="source">The pretrained-source descriptor.</param>
    /// <param name="cancellationToken">Cancellation for the download phase.</param>
    public static async Task<IFullModel<T, Tensor<T>, Tensor<T>>> LoadAsync(PretrainedSource source, CancellationToken cancellationToken = default)
        => (await LoadWithEosTokenIdsAsync(source, cancellationToken).ConfigureAwait(false)).Model;

    /// <summary>
    /// Loads the model and also returns every end-of-sequence id its config declares
    /// (<see cref="HuggingFaceConfig.EosTokenIds"/>), so the builder can make generation stop on any of them.
    /// ONNX sources carry no such config and return an empty list.
    /// </summary>
    internal static async Task<(IFullModel<T, Tensor<T>, Tensor<T>> Model, IReadOnlyList<int> EosTokenIds)> LoadWithEosTokenIdsAsync(
        PretrainedSource source, CancellationToken cancellationToken = default)
    {
        Guard.NotNull(source);

        switch (source.Kind)
        {
            case PretrainedModelKind.Safetensors:
            {
                var (model, config) = LoadFromDirectory(source.Locator, source);
                return (model, config.EosTokenIds);
            }

            case PretrainedModelKind.HuggingFace:
            {
                using var loader = new HuggingFaceModelLoader<T>(cacheDir: source.CacheDirectory);
                return await LoadFromHubWithEosTokenIdsAsync(source, loader, cancellationToken).ConfigureAwait(false);
            }

            case PretrainedModelKind.Onnx when source.OutputClasses is not null:
                throw new NotSupportedException(
                    LastLayerIsFixed(source));

            case PretrainedModelKind.Onnx:
                // Run the ONNX graph through the runtime, adapted to the IFullModel contract.
                return (OnnxFullModelAdapter<T>.FromFile(source.Locator), Array.Empty<int>());

            case PretrainedModelKind.Gguf:
            {
                using var gguf = GgufModelSource.Open(source.Locator);
                return (BuildGgufModel(gguf, source), gguf.Config.EosTokenIds);
            }

            default:
                throw new NotSupportedException($"Unknown pretrained source kind '{source.Kind}'.");
        }
    }

    internal static async Task<IFullModel<T, Tensor<T>, Tensor<T>>> LoadFromHubAsync(PretrainedSource source,
        HuggingFaceModelLoader<T> loader, CancellationToken cancellationToken)
        => (await LoadFromHubWithEosTokenIdsAsync(source, loader, cancellationToken).ConfigureAwait(false)).Model;

    private static async Task<(IFullModel<T, Tensor<T>, Tensor<T>> Model, IReadOnlyList<int> EosTokenIds)> LoadFromHubWithEosTokenIdsAsync(
        PretrainedSource source, HuggingFaceModelLoader<T> loader, CancellationToken cancellationToken)
    {
        var files = await loader.DownloadModelAsync(source.Locator, source.Revision,
            new[] { "*.safetensors", "*.json", "model_weights.bin" }, cancellationToken).ConfigureAwait(false);
        var (model, config) = LoadFromDirectory(loader.GetCachePath(source.Locator, source.Revision), source, files);
        return (model, config.EosTokenIds);
    }

    private static (NeuralNetworkBase<T> Model, HuggingFaceConfig Config) LoadFromDirectory(string directory, PretrainedSource source,
        IReadOnlyDictionary<string, string>? verifiedFiles = null)
    {
        var (model, config) = LoadFiles(directory, source, verifiedFiles);
        model.PublishedOrigin = new PublishedOrigin(
            source, directory, PublishedReference.WeightFilesIn(directory, verifiedFiles), config.EosTokenIds);
        return (model, config);
    }

    /// <summary>Every end-of-sequence id the configuration in <paramref name="directory"/> declares.</summary>
    internal static IReadOnlyList<int> EosTokenIdsIn(string directory)
    {
        string path = Path.Combine(directory, "config.json");
        if (!File.Exists(path)) path = Path.Combine(directory, "model_config.json");
        return File.Exists(path) ? HuggingFaceConfig.FromFile(path).EosTokenIds : Array.Empty<int>();
    }

    /// <summary>The tokenizer whose files are in <paramref name="directory"/>, or null without any.</summary>
    internal static ITokenizer? TokenizerIn(string directory)
        => Directory.Exists(directory) && HasLocalTokenizerFiles(directory) ? HuggingFaceTokenizerLoader.LoadFromDirectory(directory) : null;

    /// <summary>Builds the network of a directory, from the named files only when they are given.</summary>
    internal static (NeuralNetworkBase<T> Model, HuggingFaceConfig Config) LoadFiles(string directory, PretrainedSource source,
        IReadOnlyDictionary<string, string>? verifiedFiles)
    {
        if (string.IsNullOrWhiteSpace(directory) || !Directory.Exists(directory))
            throw new DirectoryNotFoundException($"Model directory not found: {directory}");

        string? FindFile(string name)
        {
            if (verifiedFiles is not null)
                return verifiedFiles.TryGetValue(name, out var verified) ? verified : null;
            string local = Path.Combine(directory, name);
            return File.Exists(local) ? local : null;
        }

        string? configPath = FindFile("config.json");
        string? packageWeights = null;
        if (configPath is null)
        {
            configPath = FindFile("model_config.json");
            if (configPath is null)
            {
                if (verifiedFiles is not null)
                    throw new InvalidDataException("The hub listing contains neither config.json nor model_config.json.");
                throw new FileNotFoundException("Model configuration not found.", Path.Combine(directory, "config.json"));
            }
            packageWeights = FindFile("model_weights.bin")
                ?? throw new FileNotFoundException("Model package weights not found.", Path.Combine(directory, "model_weights.bin"));
        }
        var config = HuggingFaceConfig.FromFile(configPath, source.OutputClasses);

        if (!PretrainedArchitectures<T>.TryResolve(config, source.ArchitectureOverride, out var factory))
        {
            string declared = config.Architectures.Count > 0
                ? string.Join(", ", config.Architectures)
                : $"model_type={config.ModelType}";
            throw new NotSupportedException(
                $"Architecture [{declared}] is not supported. Registered architectures: " +
                $"{string.Join(", ", PretrainedArchitectures<T>.RegisteredNames)}.");
        }

        // The tensor source is only needed during construction (Build copies every weight into the
        // model's own tensors), so it is safe to dispose immediately afterwards.
        using var weights = ShardedSafetensorsSource.Open(directory, verifiedFiles, packageWeights);
        var model = factory(config, weights);
        if (source.OutputClasses is { } classes) RequireOutputs(model, classes);
        return (model, config);
    }

    // An architecture whose factory does not read the requested number would otherwise answer with the old classes.
    private static void RequireOutputs(NeuralNetworkBase<T> model, int classes)
    {
        int[] shape = model.LastLayer?.GetOutputShape() ?? [];
        if (shape.Length > 0 && shape[shape.Length - 1] == classes) return;
        model.Dispose();
        throw new NotSupportedException(
            $"{model.GetType().Name.Split('`')[0]} cannot be loaded with {classes} output classes: its last layer keeps the " +
            $"size it was published with. Remove {nameof(PretrainedSource.WithOutputClasses)}.");
    }

    /// <summary>
    /// Loads a GGUF checkpoint as both a decoder model and its matching tokenizer from a single file open,
    /// so a server has everything it needs to run the model at parity with llama.cpp. The weights are read
    /// once; the tokenizer comes from the same file's <c>tokenizer.ggml.*</c> metadata.
    /// </summary>
    /// <param name="path">Path to the <c>.gguf</c> file.</param>
    /// <param name="source">Optional descriptor (for an architecture override); defaults to a plain GGUF source.</param>
    /// <returns>The weight-loaded decoder and the tokenizer it was trained with.</returns>
    public static (NeuralNetworkBase<T> Model, ITokenizer Tokenizer) LoadGgufWithTokenizer(
        string path, PretrainedSource? source = null)
    {
        var (model, tokenizer, _) = LoadGgufWithTokenizerAndEosTokenIds(path, source);
        return (model, tokenizer);
    }

    /// <summary>
    /// <see cref="LoadGgufWithTokenizer"/> plus every end-of-sequence id the file's metadata declares, so the
    /// builder can make generation stop on any of them.
    /// </summary>
    internal static (NeuralNetworkBase<T> Model, ITokenizer Tokenizer, IReadOnlyList<int> EosTokenIds) LoadGgufWithTokenizerAndEosTokenIds(
        string path, PretrainedSource? source = null)
    {
        source ??= PretrainedSource.Gguf(path);
        using var gguf = GgufModelSource.Open(path);
        // GGUF is self-describing: its metadata yields the config and its tensors are exposed under Hugging
        // Face names, so the same architecture registry + builder reconstruct and weight-load the decoder.
        var model = BuildGgufModel(gguf, source);
        var tokenizer = gguf.BuildTokenizer();
        return (model, tokenizer, gguf.Config.EosTokenIds);
    }

    private static string LastLayerIsFixed(PretrainedSource source)
        => $"{nameof(PretrainedSource.WithOutputClasses)} does not work with {source.Kind} files, whose last layer cannot be replaced.";

    private static NeuralNetworkBase<T> BuildGgufModel(GgufModelSource gguf, PretrainedSource source)
    {
        if (source.OutputClasses is not null) throw new NotSupportedException(LastLayerIsFixed(source));
        if (!PretrainedArchitectures<T>.TryResolve(gguf.Config, source.ArchitectureOverride, out var factory))
            throw new NotSupportedException(
                $"GGUF architecture '{gguf.Config.ModelType}' is not supported. Registered architectures: " +
                $"{string.Join(", ", PretrainedArchitectures<T>.RegisteredNames)}.");
        return factory(gguf.Config, gguf);
    }

    /// <summary>
    /// Best-effort discovery and loading of the checkpoint's companion tokenizer so
    /// <c>ConfigureModel(PretrainedSource)</c> makes <c>GenerateText</c> / <c>PredictNextWord</c> /
    /// <c>Tokenize</c> work out-of-the-box without requiring manual loader calls.
    /// </summary>
    internal static ITokenizer? TryLoadTokenizer(PretrainedSource source)
    {
        Guard.NotNull(source);

        if (!string.IsNullOrWhiteSpace(source.TokenizerLocator))
        {
            string explicitLocator = source.TokenizerLocator!;
            if (File.Exists(explicitLocator))
                return HuggingFaceTokenizerLoader.LoadFromTokenizerJson(explicitLocator);
            return AutoTokenizer.FromPretrained(explicitLocator, source.CacheDirectory);
        }

        switch (source.Kind)
        {
            case PretrainedModelKind.Safetensors:
                if (Directory.Exists(source.Locator) && HasLocalTokenizerFiles(source.Locator))
                    return HuggingFaceTokenizerLoader.LoadFromDirectory(source.Locator);
                return null;

            case PretrainedModelKind.Onnx:
            {
                string? dir = Path.GetDirectoryName(Path.GetFullPath(source.Locator));
                for (int depth = 0; depth < 3 && !string.IsNullOrEmpty(dir); depth++)
                {
                    if (Directory.Exists(dir) && HasLocalTokenizerFiles(dir))
                        return HuggingFaceTokenizerLoader.LoadFromDirectory(dir);
                    dir = Path.GetDirectoryName(dir);
                }
                return null;
            }

            case PretrainedModelKind.HuggingFace:
            {
                try
                {
                    var hubLoader = new HuggingFaceModelLoader<T>(cacheDir: source.CacheDirectory);
                    string hubCacheDir = hubLoader.GetCachePath(source.Locator, source.Revision);
                    if (Directory.Exists(hubCacheDir) && HasLocalTokenizerFiles(hubCacheDir))
                        return HuggingFaceTokenizerLoader.LoadFromDirectory(hubCacheDir);

                    return AutoTokenizer.FromPretrained(source.Locator, source.CacheDirectory);
                }
                catch (Exception ex) when (ex is IOException or UnauthorizedAccessException
                    or System.Net.Http.HttpRequestException or Newtonsoft.Json.JsonException or NotSupportedException)
                {
                    System.Diagnostics.Trace.TraceWarning($"[PretrainedLoader] Could not load optional tokenizer: {ex}");
                    return null;
                }
            }

            default:
                return null;
        }
    }

    internal static bool HasLocalTokenizerFiles(string directory)
    {
        return File.Exists(Path.Combine(directory, "tokenizer.json"))
            || (File.Exists(Path.Combine(directory, "tokenizer_config.json")) &&
                (File.Exists(Path.Combine(directory, "vocab.json")) ||
                 File.Exists(Path.Combine(directory, "vocab.txt"))));
    }
}
