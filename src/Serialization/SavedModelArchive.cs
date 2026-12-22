using System.IO.Compression;
using System.Security.Cryptography;
using Newtonsoft.Json;

namespace AiDotNet.Serialization;

/// <summary>Where the content of a <see cref="SavedModelPart"/> comes from after loading.</summary>
internal enum SavedModelPartKind
{
    /// <summary>One of the library's classes. The model that owns the part creates it.</summary>
    BuiltIn,

    /// <summary>A class of the user's own, which the user hands in again.</summary>
    Own,

    /// <summary>Content that stayed outside the file, which the user hands in again.</summary>
    Reference,
}

/// <summary>One entry of a saved model's manifest.</summary>
internal sealed class SavedModelPart
{
    /// <summary>The part's role in the model, such as "vae". A label, never a path.</summary>
    [JsonProperty("name")]
    public string Name { get; set; } = "";

    [JsonProperty("kind")]
    public string KindText { get; set; } = "";

    /// <summary>The class name, to compare with the part handed in and to show in errors. No object is created from it.</summary>
    [JsonProperty("type")]
    public string Type { get; set; } = "";

    [JsonProperty("settings")]
    public string Settings { get; set; } = "";

    /// <summary>The number of the zip entry with the content, or null for a reference.</summary>
    [JsonProperty("entry", NullValueHandling = NullValueHandling.Ignore)]
    public int? Entry { get; set; }

    [JsonProperty("length")]
    public long Length { get; set; }

    /// <summary>The SHA-256 of the content, in lowercase hexadecimal.</summary>
    [JsonProperty("sha256")]
    public string Sha256 { get; set; } = "";

    /// <summary>Parts of one group are files that belong in one folder.</summary>
    [JsonProperty("group", NullValueHandling = NullValueHandling.Ignore)]
    public string? Group { get; set; }

    /// <summary>The plain file name the part needs when it is unpacked, or null.</summary>
    [JsonProperty("fileName", NullValueHandling = NullValueHandling.Ignore)]
    public string? FileName { get; set; }

    [JsonIgnore]
    public SavedModelPartKind Kind
    {
        get => KindText switch
        {
            "builtin" => SavedModelPartKind.BuiltIn,
            "own" => SavedModelPartKind.Own,
            "reference" => SavedModelPartKind.Reference,
            _ => throw new InvalidDataException($"The saved part '{Name}' has the unknown kind '{KindText}'."),
        };
        set => KindText = value switch
        {
            SavedModelPartKind.BuiltIn => "builtin",
            SavedModelPartKind.Own => "own",
            SavedModelPartKind.Reference => "reference",
            _ => throw new ArgumentOutOfRangeException(nameof(value)),
        };
    }
}

/// <summary>
/// The zip layout of a model saved in parts: <c>parts/0</c>, <c>parts/1</c>, ... hold the content, and <c>manifest.json</c>,
/// written last, says what each is.
/// </summary>
internal static class SavedModelArchive
{
    internal const string Format = "aidotnet-model";
    internal const int Version = 1;
    internal const string ManifestName = "manifest.json";
    internal const int MaxManifestBytes = 16 * 1024 * 1024;

    internal sealed class Manifest
    {
        [JsonProperty("format")]
        public string Format { get; set; } = "";

        [JsonProperty("version")]
        public int Version { get; set; }

        [JsonProperty("parts")]
        public List<SavedModelPart> Parts { get; set; } = new();
    }

    internal static JsonSerializerSettings JsonSettings => new() { TypeNameHandling = TypeNameHandling.None, MaxDepth = 8 };

    internal static string EntryName(int entry) => "parts/" + entry.ToString(System.Globalization.CultureInfo.InvariantCulture);

    /// <summary>Whether a file that starts with <paramref name="start"/> is a zip archive.</summary>
    internal static bool IsArchive(ReadOnlySpan<byte> start) =>
        start.Length >= 4 && start[0] == (byte)'P' && start[1] == (byte)'K' && start[2] == 3 && start[3] == 4;

    /// <summary>Checks everything about the parts that can be checked without their content.</summary>
    internal static void Validate(IReadOnlyList<SavedModelPart> parts)
    {
        var names = new HashSet<string>(StringComparer.Ordinal);
        var files = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var part in parts)
        {
            if (part is null || string.IsNullOrWhiteSpace(part.Name)) throw new InvalidDataException("A saved part has no name.");
            if (!names.Add(part.Name)) throw new InvalidDataException($"The saved model has two parts called '{part.Name}'.");
            if ((part.Kind == SavedModelPartKind.Reference) != part.Entry is null)
                throw new InvalidDataException($"The saved part '{part.Name}' must have either content or a reference.");
            if (part.Length < 0) throw new InvalidDataException($"The saved part '{part.Name}' has a negative length.");
            if (part.Sha256 is not { Length: 64 } || !part.Sha256.All(c => c is >= '0' and <= '9' or >= 'a' and <= 'f'))
                throw new InvalidDataException($"The saved part '{part.Name}' has no valid SHA-256.");
            if (part.FileName is null) continue;
            if (!IsPlainFileName(part.FileName))
                throw new InvalidDataException($"The saved part '{part.Name}' has the file name '{part.FileName}', which is not a plain file name.");
            if (!files.Add((part.Group ?? "") + "\0" + part.FileName))
                throw new InvalidDataException($"The saved model has two files called '{part.FileName}' in one group.");
        }
    }

    /// <summary>Whether <paramref name="name"/> names a file in the current folder on every operating system.</summary>
    internal static bool IsPlainFileName(string name)
    {
        if (name.Length is 0 or > 255 || name[name.Length - 1] is '.' or ' ') return false;
        if (name.Any(c => c < ' ' || "<>:\"/\\|?*".IndexOf(c) >= 0)) return false;
        int dot = name.IndexOf('.');
        string stem = (dot < 0 ? name : name.Substring(0, dot)).TrimEnd(' ').ToUpperInvariant();
        if (stem is "CON" or "PRN" or "AUX" or "NUL" or "CONIN$" or "CONOUT$" or "CLOCK$") return false;
        return !(stem.Length == 4 && (stem.StartsWith("COM", StringComparison.Ordinal) || stem.StartsWith("LPT", StringComparison.Ordinal))
            && "0123456789\u00B9\u00B2\u00B3".IndexOf(stem[3]) >= 0);
    }

    internal static string Hex(byte[] hash) => string.Concat(hash.Select(b => b.ToString("x2", System.Globalization.CultureInfo.InvariantCulture)));
}

/// <summary>Writes a <see cref="SavedModelArchive"/>. Without <see cref="Complete"/> the file has no manifest and is refused.</summary>
internal sealed class SavedModelWriter : IDisposable
{
    private readonly ZipArchive _zip;
    private readonly List<SavedModelPart> _parts = new();
    private int _entries;
    private bool _completed;

    /// <param name="destination">Receives the archive, and stays open.</param>
    internal SavedModelWriter(Stream destination) => _zip = new ZipArchive(destination, ZipArchiveMode.Create, leaveOpen: true);

    /// <summary>Adds a part whose content <paramref name="write"/> puts straight into the file.</summary>
    internal void Add(SavedModelPart part, Action<Stream> write)
    {
        if (_completed) throw new InvalidOperationException("The saved model is already complete.");
        if (part.Kind == SavedModelPartKind.Reference) throw new ArgumentException("A reference has no content.", nameof(part));
        part.Entry = _entries++;
        using (var entry = _zip.CreateEntry(SavedModelArchive.EntryName(part.Entry.Value), CompressionLevel.NoCompression).Open())
        using (var content = new HashedStream(entry, "the part being saved"))
        {
            write(content);
            part.Length = content.Count;
            part.Sha256 = content.Hash();
        }
        Keep(part);
    }

    /// <summary>Adds a part that stays outside the file; its length and SHA-256 are those of the outside content.</summary>
    internal void AddReference(SavedModelPart part)
    {
        if (_completed) throw new InvalidOperationException("The saved model is already complete.");
        if (part.Kind != SavedModelPartKind.Reference) throw new ArgumentException("Only a reference has no content.", nameof(part));
        Keep(part);
    }

    private void Keep(SavedModelPart part)
    {
        _parts.Add(part);
        SavedModelArchive.Validate(_parts);
    }

    /// <summary>Writes the manifest.</summary>
    internal void Complete()
    {
        if (_completed) throw new InvalidOperationException("The saved model is already complete.");
        var manifest = new SavedModelArchive.Manifest { Format = SavedModelArchive.Format, Version = SavedModelArchive.Version, Parts = _parts };
        var bytes = System.Text.Encoding.UTF8.GetBytes(JsonConvert.SerializeObject(manifest, SavedModelArchive.JsonSettings));
        if (bytes.Length > SavedModelArchive.MaxManifestBytes)
            throw new InvalidOperationException("The settings of the model's parts are too large to save.");
        using (var entry = _zip.CreateEntry(SavedModelArchive.ManifestName, CompressionLevel.NoCompression).Open())
            entry.Write(bytes, 0, bytes.Length);
        _completed = true;
    }

    public void Dispose() => _zip.Dispose();
}

/// <summary>Reads a <see cref="SavedModelArchive"/>. Nothing is unpacked and no object is created from the file.</summary>
internal sealed class SavedModelReader : IDisposable
{
    private readonly ZipArchive _zip;
    private readonly FileStream? _copy;
    private readonly Dictionary<string, ZipArchiveEntry> _entries = new(StringComparer.Ordinal);

    /// <param name="source">The archive, which stays open. One that cannot seek is first copied to a temporary file.</param>
    internal SavedModelReader(Stream source)
    {
        if (!source.CanSeek)
        {
            _copy = new FileStream(Path.Combine(Path.GetTempPath(), Path.GetRandomFileName()), FileMode.CreateNew, FileAccess.ReadWrite,
                FileShare.None, 81920, FileOptions.DeleteOnClose);
        }
        ZipArchive? zip = null;
        try
        {
            if (_copy is not null)
            {
                source.CopyTo(_copy);
                _copy.Position = 0;
            }
            zip = new ZipArchive(_copy ?? source, ZipArchiveMode.Read, leaveOpen: true);
            Parts = ReadManifest(zip);
            _zip = zip;
        }
        catch
        {
            zip?.Dispose();
            _copy?.Dispose();
            throw;
        }
    }

    internal IReadOnlyList<SavedModelPart> Parts { get; }

    private List<SavedModelPart> ReadManifest(ZipArchive zip)
    {
        foreach (var entry in zip.Entries)
        {
            if (_entries.ContainsKey(entry.FullName)) throw new InvalidDataException($"The saved model has two entries called '{entry.FullName}'.");
            // .NET Framework marks uncompressed entries as deflated, so the sizes decide.
            if (entry.CompressedLength < entry.Length) throw new InvalidDataException($"The saved model's entry '{entry.FullName}' is compressed.");
            _entries.Add(entry.FullName, entry);
        }
        if (!_entries.TryGetValue(SavedModelArchive.ManifestName, out var manifestEntry))
            throw new InvalidDataException("This is not a saved model, or it was not saved completely: it has no manifest.");
        if (manifestEntry.Length > SavedModelArchive.MaxManifestBytes) throw new InvalidDataException("The saved model's manifest is too large.");

        SavedModelArchive.Manifest manifest;
        using (var stream = manifestEntry.Open())
        using (var bounded = new HashedStream(stream, "manifest", manifestEntry.Length))
        using (var text = new StreamReader(bounded, System.Text.Encoding.UTF8))
        {
            try
            {
                manifest = JsonConvert.DeserializeObject<SavedModelArchive.Manifest>(text.ReadToEnd(), SavedModelArchive.JsonSettings)
                    ?? throw new InvalidDataException("The saved model's manifest is empty.");
            }
            catch (JsonException error)
            {
                throw new InvalidDataException("The saved model's manifest cannot be read.", error);
            }
        }
        if (manifest.Format != SavedModelArchive.Format) throw new InvalidDataException($"The file has the unknown format '{manifest.Format}'.");
        if (manifest.Version != SavedModelArchive.Version)
            throw new InvalidDataException($"The saved model has version {manifest.Version}; this version of AiDotNet reads version {SavedModelArchive.Version}.");
        var parts = manifest.Parts ?? throw new InvalidDataException("The saved model's manifest lists no parts.");
        SavedModelArchive.Validate(parts);

        var listed = new HashSet<string>(StringComparer.Ordinal) { SavedModelArchive.ManifestName };
        foreach (var part in parts)
        {
            if (part.Entry is not { } index) continue;
            string name = SavedModelArchive.EntryName(index);
            if (!_entries.TryGetValue(name, out var entry)) throw new InvalidDataException($"The saved model lacks the content of its part '{part.Name}'.");
            if (!listed.Add(name)) throw new InvalidDataException($"The saved part '{part.Name}' shares its content with another part.");
            if (entry.Length != part.Length)
                throw new InvalidDataException($"The saved part '{part.Name}' has {entry.Length} bytes instead of {part.Length}.");
        }
        if (_entries.Keys.FirstOrDefault(name => !listed.Contains(name)) is { } extra)
            throw new InvalidDataException($"The saved model has the entry '{extra}', which its manifest does not list.");
        return parts;
    }

    internal SavedModelPart? Find(string name) => Parts.FirstOrDefault(part => part.Name == name);

    /// <summary>
    /// Hands the content of a part to <paramref name="read"/>, and then checks its length and SHA-256. What was read must not be
    /// used when this throws.
    /// </summary>
    internal void Read(SavedModelPart part, Action<Stream> read)
    {
        if (part.Entry is not { } index)
            throw new InvalidOperationException($"The part '{part.Name}' is not in the file: it was saved as a reference.");
        using var entry = _entries[SavedModelArchive.EntryName(index)].Open();
        using var content = new HashedStream(entry, part.Name, part.Length);
        read(content);
        content.Drain();
        if (content.Hash() != part.Sha256) throw new InvalidDataException($"The saved part '{part.Name}' is damaged: its SHA-256 differs.");
    }

    public void Dispose()
    {
        _zip.Dispose();
        _copy?.Dispose();
    }
}

/// <summary>
/// A one-way stream over another that counts and hashes what passes. When reading, it ends after the stated length and
/// throws if the content ends before that. It leaves the other stream open.
/// </summary>
internal sealed class HashedStream : Stream
{
    private readonly Stream _inner;
    private readonly string _name;
    private readonly long? _length;
    private readonly SHA256 _hash = SHA256.Create();

    /// <summary>A stream to write to.</summary>
    internal HashedStream(Stream inner, string name) => (_inner, _name) = (inner, name);

    /// <summary>A stream to read <paramref name="length"/> bytes from.</summary>
    internal HashedStream(Stream inner, string name, long length) : this(inner, name) => _length = length;

    internal long Count { get; private set; }

    /// <summary>The SHA-256 of what passed. Nothing may follow.</summary>
    internal string Hash()
    {
        _hash.TransformFinalBlock(Array.Empty<byte>(), 0, 0);
        return SavedModelArchive.Hex(_hash.Hash ?? throw new InvalidOperationException("There is no hash."));
    }

    /// <summary>Reads what is left.</summary>
    internal void Drain()
    {
        var buffer = new byte[81920];
        while (Read(buffer, 0, buffer.Length) > 0) { }
    }

    public override bool CanRead => _length is not null;
    public override bool CanWrite => _length is null;
    public override bool CanSeek => false;
    public override long Length => _length ?? throw new NotSupportedException();
    public override long Position { get => Count; set => throw new NotSupportedException(); }

    public override int Read(byte[] buffer, int offset, int count)
    {
        if (_length is not { } length) throw new NotSupportedException();
        int wanted = (int)Math.Min(count, length - Count);
        if (wanted <= 0) return 0;
        int read = _inner.Read(buffer, offset, wanted);
        if (read == 0) throw new InvalidDataException($"The saved content '{_name}' ends after {Count} of {length} bytes.");
        _hash.TransformBlock(buffer, offset, read, null, 0);
        Count += read;
        return read;
    }

    public override void Write(byte[] buffer, int offset, int count)
    {
        if (_length is not null) throw new NotSupportedException();
        _inner.Write(buffer, offset, count);
        _hash.TransformBlock(buffer, offset, count, null, 0);
        Count += count;
    }

    public override void Flush() => _inner.Flush();
    public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
    public override void SetLength(long value) => throw new NotSupportedException();

    protected override void Dispose(bool disposing)
    {
        if (disposing) _hash.Dispose();
        base.Dispose(disposing);
    }
}
