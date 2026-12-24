using System.Globalization;
using System.Text;
using Newtonsoft.Json;

namespace AiDotNet.HyperparameterOptimization;

/// <summary>
/// The trials of a hyperparameter search in a folder, written as they finish, so that an interrupted search can go on.
/// </summary>
/// <remarks>
/// <para>
/// A search proposes the same trials again when it starts from the same seed and is given the same scores. So a continued
/// search runs from its beginning, and every trial that is in the folder is answered from there instead of trained.
/// </para>
/// <para>
/// Each file is written under a temporary name and then renamed, and holds a hash of its contents. A trial whose file is
/// missing or damaged is trained again.
/// </para>
/// <para>
/// A trial that a search may promote keeps its training in a second file, until the promoted trial has finished.
/// </para>
/// </remarks>
internal sealed class SearchJournal : IDisposable
{
    /// <summary>The name of the setting that identifies the weights a network starts from.</summary>
    public const string StartingWeights = "model weights";

    private const string HeaderName = "search.json";
    private readonly string _folder;
    private readonly FileStream _lock;
    private readonly ISplitState? _splits;
    private int _next;
    private bool _abandoned;
    private string? _trainingNotKept;

    private SearchJournal(string folder, FileStream folderLock, int seed, ISplitState? splits)
    {
        _folder = folder;
        _lock = folderLock;
        _splits = splits;
        Seed = seed;
    }

    /// <summary>The seed the search draws from.</summary>
    public int Seed { get; }

    /// <summary>The trial that <see cref="Next"/> started last.</summary>
    public int Current => _next - 1;

    /// <summary>How many trials were answered from the folder.</summary>
    public int Replayed { get; private set; }

    /// <summary>Opens a folder: a new or empty one, or that of an earlier search with the same settings.</summary>
    /// <param name="describe">Everything that decides what the trials do, given the seed of the search.</param>
    /// <param name="seed">The seed for a new search.</param>
    /// <param name="splits">The cross-validator whose random splits go on where they stopped, or null.</param>
    /// <exception cref="InvalidOperationException">
    /// The folder belongs to a search with other settings, or another search is using it.
    /// </exception>
    public static SearchJournal Open(
        string folder, Func<int, IReadOnlyDictionary<string, string>> describe, int seed, ISplitState? splits = null)
    {
        folder = Path.GetFullPath(folder);
        Directory.CreateDirectory(folder);
        FileStream folderLock;
        try
        {
            folderLock = new FileStream(Path.Combine(folder, "search.lock"), FileMode.OpenOrCreate, FileAccess.ReadWrite,
                FileShare.None, 1, FileOptions.DeleteOnClose);
        }
        catch (IOException ex)
        {
            throw new InvalidOperationException($"Another hyperparameter search is using the folder {folder}.", ex);
        }

        try
        {
            string path = Path.Combine(folder, HeaderName);
            if (!File.Exists(path))
            {
                if (Directory.GetFiles(folder, "trial-*.json").Length > 0)
                {
                    throw new InvalidOperationException(
                        $"The folder {folder} holds trials but no {HeaderName}, so it is unknown which search they belong to. " +
                        "Choose an empty folder.");
                }

                var described = describe(seed);
                Write(path, new Header
                {
                    Seed = seed,
                    Splits = splits?.Save(),
                    Settings = described.ToDictionary(entry => entry.Key, entry => entry.Value),
                });
                return new SearchJournal(folder, folderLock, seed, splits);
            }

            var header = Read<Header>(path) ?? throw new InvalidOperationException(
                $"{path} is damaged, so the search cannot be continued. Choose an empty folder.");
            var settings = describe(header.Seed);
            var different = settings.Keys.Union(header.Settings.Keys, StringComparer.Ordinal)
                .Where(name => !settings.TryGetValue(name, out string? now)
                    || !header.Settings.TryGetValue(name, out string? before) || now != before)
                .OrderBy(name => name, StringComparer.Ordinal).ToList();
            if (different.Count > 0)
            {
                throw new InvalidOperationException(
                    $"The folder {folder} belongs to a hyperparameter search with other settings, so its trials do not compare " +
                    $"with new ones. Different: {string.Join("; ", different.Take(5).Select(Difference))}" +
                    $"{(different.Count > 5 ? $"; and {different.Count - 5} more" : string.Empty)}. Choose an empty folder, or " +
                    "restore the settings." + (different.Contains(StartingWeights)
                        ? " To continue with the saved search, give the network the weights that search started from."
                        : string.Empty));
            }

            if (header.Splits is { } state) splits?.Restore(state);
            return new SearchJournal(folder, folderLock, header.Seed, splits);

            string Difference(string name)
            {
                string Shown(IReadOnlyDictionary<string, string> from)
                    => from.TryGetValue(name, out string? value) ? value.Length > 60 ? "other contents" : value : "not set";
                return $"{name} (was {Shown(header.Settings)}, is {Shown(settings)})";
            }
        }
        catch
        {
            folderLock.Dispose();
            throw;
        }
    }

    /// <summary>Starts the next trial and looks for its result in the folder.</summary>
    /// <returns>The recorded trial, or null when it has to be trained.</returns>
    public Trial? Next(IReadOnlyDictionary<string, object> values)
    {
        string path = PathOf(_next++);
        _trainingNotKept = null;
        if (_abandoned || !File.Exists(path)) return null;
        var trial = Read<Trial>(path);
        if (trial is null) return null;
        var settings = Texts(values);
        if (settings.Count == trial.Settings.Count
            && settings.All(entry => trial.Settings.TryGetValue(entry.Key, out string? value) && value == entry.Value))
        {
            Replayed++;
            if (trial.Splits is { } state) _splits?.Restore(state);
            return trial;
        }

        // A trial before this one scored differently when it was trained again, so the search went another way.
        _abandoned = true;
        return null;
    }

    /// <summary>Writes down the trial that <see cref="Next"/> started last.</summary>
    /// <param name="epochScores">The scores after each epoch that a pruner saw, or none.</param>
    public void Record(
        IReadOnlyDictionary<string, object> values, double score, Exception? error, IReadOnlyList<double>? epochScores = null)
        => Write(PathOf(_next - 1), new Trial
        {
            Settings = Texts(values),
            Splits = _splits?.Save(),
            TrainingNotKept = _trainingNotKept,
            Score = Text(score),
            EpochScores = epochScores is { Count: > 0 } ? epochScores.Select(Text).ToList() : null,
            PrunedAfter = (error as TrialPrunedException)?.Epoch,
            Error = error is TrialPrunedException ? null : error?.Message,
            InvalidSettings = error is ArgumentException,
        });

    /// <summary>
    /// Keeps the training of the current trial. Call it before <see cref="Record"/>, so that a recorded trial has it.
    /// </summary>
    /// <returns>Null, or why it cannot be kept.</returns>
    public string? SaveTraining(Action<BinaryWriter> write)
    {
        string path = TrainingOf(Current);
        string temporary = path + ".tmp";
        try
        {
            using (var file = new FileStream(temporary, FileMode.Create, FileAccess.ReadWrite, FileShare.None))
            {
                var writer = new BinaryWriter(file);
                writer.Write(TrainingFormat);
                write(writer);
                writer.Flush();
                file.Position = 0;
                byte[] hash = HashOf(file, file.Length);
                file.Write(hash, 0, hash.Length);
                file.Flush(flushToDisk: true);
            }
        }
        catch (Exception ex) when (ex is NotSupportedException or InvalidOperationException)
        {
            File.Delete(temporary);
            return _trainingNotKept = ex.Message;
        }

        MoveOver(temporary, path);
        return null;
    }

    /// <summary>Reads the training that <see cref="SaveTraining"/> kept of a trial.</summary>
    /// <returns>Null, or why there is none.</returns>
    public string? LoadTraining(int trial, Action<BinaryReader> read)
    {
        string path = TrainingOf(trial);
        if (!File.Exists(path)) return "its folder holds the score but not the training";
        using var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        long length = file.Length - HashLength;
        if (length <= 0 || !HashOf(file, length).SequenceEqual(new BinaryReader(file).ReadBytes(HashLength)))
        {
            return "the file with its training is damaged";
        }

        file.Position = 0;
        var reader = new BinaryReader(file);
        if (reader.ReadString() != TrainingFormat) return "its training was saved by another version";
        try
        {
            read(reader);
            return null;
        }
        catch (Exception ex) when (ex is InvalidDataException or EndOfStreamException)
        {
            return $"its training does not fit the model ({ex.Message})";
        }
    }

    /// <summary>Removes the training of all trials: the search has ended, so none is promoted any more.</summary>
    /// <param name="keep">A trial whose training stays, because the search has no other way to its model, or null.</param>
    public void DropAllTraining(int? keep = null)
    {
        string? kept = keep is { } trial ? TrainingOf(trial) : null;
        foreach (string path in Directory.GetFiles(_folder, "trial-*.training"))
        {
            if (kept is null || Path.GetFileName(path) != Path.GetFileName(kept)) File.Delete(path);
        }
    }

    /// <summary>Removes the training of a trial that another one has gone on with and finished.</summary>
    public void DropTraining(int trial) => File.Delete(TrainingOf(trial));

    public void Dispose() => _lock.Dispose();

    private const string TrainingFormat = "AiDotNet paused training 1";
    private const int HashLength = 32;

    private static byte[] HashOf(Stream content, long length)
    {
        using var hash = System.Security.Cryptography.SHA256.Create();
        var buffer = new byte[128 * 1024];
        while (length > 0)
        {
            int read = content.Read(buffer, 0, (int)Math.Min(buffer.Length, length));
            if (read == 0) throw new EndOfStreamException("The file became shorter while it was read.");
            hash.TransformBlock(buffer, 0, read, null, 0);
            length -= read;
        }

        hash.TransformFinalBlock(buffer, 0, 0);
        return hash.Hash ?? Array.Empty<byte>();
    }

    private string TrainingOf(int trial) => Path.ChangeExtension(PathOf(trial), ".training");

    private string PathOf(int trial) => Path.Combine(_folder, $"trial-{trial.ToString("D5", CultureInfo.InvariantCulture)}.json");

    private static string Text(double score) => score.ToString("R", CultureInfo.InvariantCulture);

    private static double Number(string score) => double.Parse(score, NumberStyles.Float, CultureInfo.InvariantCulture);

    private static Dictionary<string, string> Texts(IReadOnlyDictionary<string, object> values)
        => values.ToDictionary(entry => entry.Key,
            entry => $"{entry.Value.GetType().Name} {SettingsDescription<double>.Text(entry.Value)}");

    private static void Write(string path, object content)
    {
        string text = JsonConvert.SerializeObject(content, Formatting.Indented);
        string temporary = path + ".tmp";
        using (var file = new FileStream(temporary, FileMode.Create, FileAccess.Write, FileShare.None))
        {
            byte[] bytes = Encoding.UTF8.GetBytes(SettingsDescription<double>.HashOf(Encoding.UTF8.GetBytes(text)) + "\n" + text);
            file.Write(bytes, 0, bytes.Length);
            file.Flush(flushToDisk: true);
        }

        MoveOver(temporary, path);
    }

    private static void MoveOver(string temporary, string path)
    {
        if (File.Exists(path)) File.Replace(temporary, path, destinationBackupFileName: null);
        else File.Move(temporary, path);
    }

    private static TContent? Read<TContent>(string path) where TContent : class
    {
        string text = File.ReadAllText(path, Encoding.UTF8);
        int end = text.IndexOf('\n');
        if (end < 0) return null;
        string content = text.Substring(end + 1);
        return text.Substring(0, end) == SettingsDescription<double>.HashOf(Encoding.UTF8.GetBytes(content))
            ? JsonConvert.DeserializeObject<TContent>(content)
            : null;
    }

    /// <summary>The random numbers that a cross-validator draws its splits from.</summary>
    internal interface ISplitState
    {
        byte[] Save();

        void Restore(byte[] state);
    }

    private sealed class Header
    {
        public int Seed { get; set; }

        /// <summary>Where the cross-validator's random numbers stood before the first trial.</summary>
        public byte[]? Splits { get; set; }

        public Dictionary<string, string> Settings { get; set; } = new();
    }

    /// <summary>A finished trial.</summary>
    internal sealed class Trial
    {
        public Dictionary<string, string> Settings { get; set; } = new();

        /// <summary>Where the cross-validator's random numbers stood after the trial.</summary>
        public byte[]? Splits { get; set; }

        /// <summary>Why the training of a trial that may be promoted is not in the folder, or null.</summary>
        public string? TrainingNotKept { get; set; }

        /// <summary>The score in the direction of its metric, as text that gives the same number back.</summary>
        public string Score { get; set; } = string.Empty;

        /// <summary>The scores after each epoch, when the search has a pruner.</summary>
        public List<string>? EpochScores { get; set; }

        /// <summary>The epoch after which the pruner stopped the trial, or null.</summary>
        public int? PrunedAfter { get; set; }

        /// <summary>Why the trial failed, or null.</summary>
        public string? Error { get; set; }

        /// <summary>Whether it failed because its settings are not allowed.</summary>
        public bool InvalidSettings { get; set; }

        public IEnumerable<double> ReadEpochScores() => EpochScores?.Select(Number) ?? Enumerable.Empty<double>();

        /// <summary>Gives the score, or ends the way the trial did.</summary>
        public double ScoreOrThrow()
        {
            if (PrunedAfter is { } epoch) throw new TrialPrunedException(epoch);
            if (Error is null) return Number(Score);
            throw InvalidSettings ? new ArgumentException(Error) : new InvalidOperationException(Error);
        }
    }
}
