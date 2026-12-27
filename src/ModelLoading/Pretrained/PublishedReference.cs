using System.Collections.Concurrent;
using System.Security.Cryptography;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tokenization.Interfaces;

namespace AiDotNet.ModelLoading.Pretrained;

/// <summary>Where a network's published weights were read from.</summary>
[InfraType(InfraType.Persistence)]
internal sealed class PublishedOrigin
{
    internal PublishedOrigin(PretrainedSource source, string directory, IReadOnlyList<string> files, IReadOnlyList<int> eosTokenIds)
    {
        Guard.NotNull(source, nameof(source));
        Guard.NotNull(directory, nameof(directory));
        Guard.NotNull(files, nameof(files));
        Guard.NotNull(eosTokenIds, nameof(eosTokenIds));
        Kind = source.Kind;
        Locator = source.Kind == PretrainedModelKind.Safetensors ? Path.GetFullPath(source.Locator) : source.Locator;
        Revision = source.Kind == PretrainedModelKind.HuggingFace ? source.Revision : null;
        CacheDirectory = source.CacheDirectory;
        Architecture = source.ArchitectureOverride;
        OutputClasses = source.OutputClasses;
        Directory = Path.GetFullPath(directory);
        Files = files;
        EosTokenIds = eosTokenIds;
    }

    internal PretrainedModelKind Kind { get; }
    internal string Locator { get; }
    internal string? Revision { get; }
    internal string? CacheDirectory { get; }
    internal string? Architecture { get; }
    internal int? OutputClasses { get; }

    /// <summary>The directory the files are in: the caller's, or the hub cache's.</summary>
    internal string Directory { get; }

    /// <summary>The names of the files that decide the network and its weights.</summary>
    internal IReadOnlyList<string> Files { get; }

    internal IReadOnlyList<int> EosTokenIds { get; }

    /// <summary>The tokenizer that was read from <see cref="Directory"/>, if one was.</summary>
    internal ITokenizer? Tokenizer { get; set; }

    /// <summary>Keeps the network whose weights this one shares, so that the next one that is opened shares them too.</summary>
    internal object? Published { get; set; }
}

/// <summary>A published file, by content.</summary>
[InfraType(InfraType.Persistence)]
internal sealed class PublishedFile
{
    public string Name { get; set; } = string.Empty;
    public long Length { get; set; }
    public string Sha256 { get; set; } = string.Empty;
}

/// <summary>A layer whose values are in the published files and not in the saved result.</summary>
[InfraType(InfraType.Persistence)]
internal sealed class PublishedLayer
{
    public int Index { get; set; }

    /// <summary>SHA-256 of the layer's values as the network holds them.</summary>
    public string Sha256 { get; set; } = string.Empty;
}

/// <summary>
/// What a result that was saved without its published weights needs to be opened: which files, by content, and which layers
/// take their values from them.
/// </summary>
[InfraType(InfraType.Persistence)]
internal sealed class PublishedReference
{
    private static readonly string[] TokenizerFileNames =
    [
        "tokenizer.json", "tokenizer_config.json", "vocab.json", "vocab.txt", "merges.txt", "special_tokens_map.json",
        "added_tokens.json", "tokenizer.model", "spiece.model", "sentencepiece.bpe.model",
    ];

    // Hashing hundreds of megabytes takes about a second, so a file that did not change is hashed once per process.
    private static readonly ConcurrentDictionary<string, (long Length, DateTime Written, string Sha256)> Hashed =
        new(StringComparer.Ordinal);

    public PretrainedModelKind Kind { get; set; }

    /// <summary>The directory or the Hugging Face repository.</summary>
    public string Locator { get; set; } = string.Empty;

    public string? Revision { get; set; }
    public string? CacheDirectory { get; set; }
    public string? Architecture { get; set; }
    public int? OutputClasses { get; set; }

    /// <summary>The network's type, for people who read the file.</summary>
    public string Network { get; set; } = string.Empty;

    public List<PublishedFile> Files { get; set; } = new();

    /// <summary>The files of the tokenizer, when it came with the published weights.</summary>
    public List<PublishedFile> TokenizerFiles { get; set; } = new();

    public List<PublishedLayer> Layers { get; set; } = new();

    /// <summary>The settings the result encoded its texts with.</summary>
    public AiDotNet.Tokenization.Configuration.TokenizationConfig? Tokenization { get; set; }

    /// <summary>Names the files of a directory that decide the network: its configuration and its weights.</summary>
    internal static IReadOnlyList<string> WeightFilesIn(string directory, IReadOnlyDictionary<string, string>? verifiedFiles)
    {
        var names = verifiedFiles?.Keys ?? System.IO.Directory.GetFiles(directory).Select(path => Path.GetFileName(path));
        return names.Where(name => IsPlainName(name)
                && (name is "config.json" or "model_config.json" or "model_weights.bin"
                    || name.EndsWith(".safetensors", StringComparison.Ordinal)
                    || name.EndsWith(".safetensors.index.json", StringComparison.Ordinal)))
            .OrderBy(name => name, StringComparer.Ordinal)
            .ToList();
    }

    /// <summary>Describes the files as they are now.</summary>
    internal static PublishedReference Describe(PublishedOrigin origin, bool withTokenizer)
        => new()
        {
            Kind = origin.Kind,
            Locator = origin.Locator,
            Revision = origin.Revision,
            CacheDirectory = origin.CacheDirectory,
            Architecture = origin.Architecture,
            OutputClasses = origin.OutputClasses,
            Files = origin.Files.Select(name => Describe(origin.Directory, name)).ToList(),
            TokenizerFiles = withTokenizer
                ? TokenizerFileNames.Where(name => File.Exists(Path.Combine(origin.Directory, name)))
                    .Select(name => Describe(origin.Directory, name)).ToList()
                : new List<PublishedFile>(),
        };

    /// <summary>The settings the network was loaded with.</summary>
    internal PretrainedSource ToSource()
    {
        var source = Kind switch
        {
            PretrainedModelKind.Safetensors => PretrainedSource.Safetensors(Locator),
            PretrainedModelKind.HuggingFace => PretrainedSource.HuggingFace(Locator),
            _ => throw new InvalidDataException($"The saved result refers to published weights of the unknown kind '{Kind}'."),
        };
        if (Revision is { } revision) source.WithRevision(revision);
        if (CacheDirectory is { } cache) source.WithCacheDirectory(cache);
        if (Architecture is { } architecture) source.WithArchitecture(architecture);
        if (OutputClasses is { } classes) source.WithOutputClasses(classes);
        return source;
    }

    /// <summary>What makes two references need the same network.</summary>
    internal string NetworkKey
        => string.Join("|", Files.Select(file => file.Name + ":" + file.Sha256)
            .Concat([Architecture ?? string.Empty, OutputClasses?.ToString(System.Globalization.CultureInfo.InvariantCulture) ?? string.Empty]));

    /// <summary>The first of the directories that has exactly the recorded files.</summary>
    /// <exception cref="FileNotFoundException">A file is missing in all of them.</exception>
    /// <exception cref="InvalidDataException">A file is there with other content.</exception>
    internal string Locate(IEnumerable<string> directories)
    {
        if (Files.Count == 0) throw new InvalidDataException("The saved result does not say which published files it needs.");
        foreach (var file in Files.Concat(TokenizerFiles))
        {
            // The names come from the saved file and must not lead out of the directory.
            if (!IsPlainName(file.Name)) throw new InvalidDataException($"'{file.Name}' is not the name of a published file.");
        }

        Exception? refusal = null;
        foreach (string directory in directories.Distinct(StringComparer.Ordinal))
        {
            var problem = Check(directory);
            if (problem is null) return directory;
            // A file with other content says more than a place without the file.
            if (refusal is null || problem is InvalidDataException && refusal is not InvalidDataException) refusal = problem;
        }

        throw refusal ?? new FileNotFoundException($"The published weights {this} were not found. {Remedy}");
    }

    private Exception? Check(string directory)
    {
        foreach (var file in Files.Concat(TokenizerFiles))
        {
            string path = Path.Combine(directory, file.Name);
            string needed = $"This result was saved without the published weights it was trained from and needs {file.Name} of {this} "
                + $"({file.Length} bytes, SHA-256 {file.Sha256})";
            if (!File.Exists(path)) return new FileNotFoundException($"{needed}, which is not in {directory}. {Remedy}", path);
            var found = Describe(directory, file.Name);
            if (found.Length != file.Length || !string.Equals(found.Sha256, file.Sha256, StringComparison.OrdinalIgnoreCase))
            {
                return new InvalidDataException(
                    $"{needed}, but {path} is another file ({found.Length} bytes, SHA-256 {found.Sha256}). {Remedy}");
            }
        }

        return null;
    }

    private string Remedy => Kind == PretrainedModelKind.HuggingFace
        ? "Download that revision again by configuring a builder with the same PretrainedSource, and open the result with that builder."
        : "Put the file back, or configure a builder with a PretrainedSource for its new directory and open the result with that builder.";

    public override string ToString() => Revision is null ? Locator : $"{Locator}@{Revision}";

    private static bool IsPlainName(string name)
        => name.Length > 0 && name is not ("." or "..") && name.IndexOfAny(['/', '\\', ':']) < 0;

    private static PublishedFile Describe(string directory, string name)
    {
        string path = Path.GetFullPath(Path.Combine(directory, name));
        var info = new FileInfo(path);
        if (!info.Exists) throw new FileNotFoundException($"The published file {path} is missing.", path);
        if (!Hashed.TryGetValue(path, out var known) || known.Length != info.Length || known.Written != info.LastWriteTimeUtc)
        {
            using var stream = File.OpenRead(path);
            using var sha = SHA256.Create();
            known = (info.Length, info.LastWriteTimeUtc, Hex(sha.ComputeHash(stream)));
            Hashed[path] = known;
        }

        return new PublishedFile { Name = name, Length = known.Length, Sha256 = known.Sha256 };
    }

    /// <summary>SHA-256 of a layer's values, bit for bit as the network holds them.</summary>
    internal static string DigestOf<T>(ILayer<T> layer)
    {
        const int Block = 8192;
        var numOps = MathHelper.GetNumericOperations<T>();
        bool single = typeof(T) == typeof(float);
        int width = single ? sizeof(float) : sizeof(double);
        var singles = new float[single ? Block : 0];
        var doubles = new double[single ? 0 : Block];
        var bytes = new byte[Block * width];
        using var sha = SHA256.Create();
        var values = layer.GetParameters();
        for (int start = 0; start < values.Length; start += Block)
        {
            int count = Math.Min(Block, values.Length - start);
            for (int i = 0; i < count; i++)
            {
                double value = numOps.ToDouble(values[start + i]);
                if (single) singles[i] = (float)value;
                else doubles[i] = value;
            }

            System.Buffer.BlockCopy(single ? singles : doubles, 0, bytes, 0, count * width);
            sha.TransformBlock(bytes, 0, count * width, null, 0);
        }

        sha.TransformFinalBlock(bytes, 0, 0);
        return Hex(sha.Hash ?? []);
    }

    private static string Hex(byte[] hash) => BitConverter.ToString(hash).Replace("-", string.Empty).ToLowerInvariant();
}
