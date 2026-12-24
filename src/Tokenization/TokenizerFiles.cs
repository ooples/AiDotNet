using System.IO.Compression;

namespace AiDotNet.Tokenization;

/// <summary>
/// The published files a tokenizer is read from: a directory's, or those kept in a saved model. It remembers every file that
/// was read, compressed, so that a model can store its tokenizer and read it again in exactly the same way.
/// </summary>
internal sealed class TokenizerFiles
{
    private readonly string? _directory;
    private readonly string? _tokenizerJson;
    private readonly Dictionary<string, byte[]> _compressed;

    /// <param name="directory">The directory of the files.</param>
    /// <param name="tokenizerJson">The path to read as <c>tokenizer.json</c> when it has another name.</param>
    public TokenizerFiles(string directory, string? tokenizerJson = null)
    {
        _directory = directory;
        _tokenizerJson = tokenizerJson;
        _compressed = new Dictionary<string, byte[]>(StringComparer.Ordinal);
    }

    /// <param name="compressed">The gzip data of each file, as <see cref="Compressed"/> gives it.</param>
    public TokenizerFiles(IReadOnlyDictionary<string, byte[]> compressed) =>
        _compressed = compressed.ToDictionary(pair => pair.Key, pair => pair.Value, StringComparer.Ordinal);

    /// <summary>Records exactly the two files passed to the CLIP factory, under the published names.
    /// The factory supplies the tokenizer class, even if neither file has its usual name or directory.</summary>
    public static TokenizerFiles FromClipPair(string vocabulary, string merges) =>
        new(new Dictionary<string, byte[]>
        {
            ["vocab.json"] = Compress(File.ReadAllBytes(vocabulary)),
            ["merges.txt"] = Compress(File.ReadAllBytes(merges)),
            ["tokenizer_config.json"] = Compress(System.Text.Encoding.UTF8.GetBytes("{\"tokenizer_class\":\"CLIPTokenizer\"}")),
        });

    /// <summary>The gzip data of every file read so far.</summary>
    public IReadOnlyDictionary<string, byte[]> Compressed => _compressed;

    /// <summary>The first id the files leave free: tokens from there on were added to the vocabulary later.</summary>
    public int FirstFreeId { get; set; }

    /// <summary>The <see cref="TokenizerState.Fingerprint"/> of the vocabulary as the files give it.</summary>
    public ulong VocabularyFingerprint { get; set; }

    /// <summary>The file's path, or its name when it is kept in memory; for messages.</summary>
    public string Describe(string name) => _directory is null
        ? name
        : name == "tokenizer.json" && _tokenizerJson is not null ? _tokenizerJson : Path.Combine(_directory, name);

    public bool Exists(string name) => _compressed.ContainsKey(name) || (_directory is not null && File.Exists(Describe(name)));

    public byte[] Bytes(string name)
    {
        if (_compressed.TryGetValue(name, out var kept)) return Decompress(kept);
        if (!Exists(name)) throw new FileNotFoundException($"{name} not found: {Describe(name)}", Describe(name));
        var bytes = File.ReadAllBytes(Describe(name));
        _compressed[name] = Compress(bytes);
        return bytes;
    }

    private static byte[] Compress(byte[] bytes)
    {
        using var target = new MemoryStream();
        using (var gzip = new GZipStream(target, CompressionLevel.Fastest, leaveOpen: true)) gzip.Write(bytes, 0, bytes.Length);
        return target.ToArray();
    }

    /// <summary>The file as text, UTF-8 unless it starts with another byte order mark.</summary>
    public string Text(string name)
    {
        using var reader = new StreamReader(new MemoryStream(Bytes(name)), System.Text.Encoding.UTF8, detectEncodingFromByteOrderMarks: true);
        return reader.ReadToEnd();
    }

    public string[] Lines(string name)
    {
        using var reader = new StringReader(Text(name));
        var lines = new List<string>();
        while (reader.ReadLine() is { } line) lines.Add(line);
        return lines.ToArray();
    }

    private static byte[] Decompress(byte[] data)
    {
        using var gzip = new GZipStream(new MemoryStream(data), CompressionMode.Decompress);
        using var target = new MemoryStream();
        gzip.CopyTo(target);
        return target.ToArray();
    }
}
