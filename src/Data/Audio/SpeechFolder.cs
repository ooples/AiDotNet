using System.Collections;
using AiDotNet.Audio;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.TextToSpeech;
using AiDotNet.TextToSpeech.FrontEnd;

namespace AiDotNet.Data.Audio;

/// <summary>
/// A folder of WAV recordings and one text file that says what is spoken in each, as the training samples of a given
/// speech model for <c>AiModelBuilder.Build(samples)</c>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The text file has the form of LJ Speech's <c>metadata.csv</c>: one line per recording, <c>file name|text</c>, or
/// <c>file name|text|text with the numbers in words</c>, of which the last is used. The name may leave out <c>.wav</c>, and
/// the recordings are in the folder itself or in its <c>wavs</c> folder.
/// </para>
/// <para>
/// Each recording is mixed to one channel and brought to the model's sample rate. The model makes its own mel spectrogram
/// from it, with its own window and mel settings, and reads the text with its own front end; a vocoder ignores the text. A
/// recording is read when its sample is asked for and is not kept, so a large collection does not fill the memory.
/// </para>
/// </remarks>
internal sealed class SpeechFolder<T> : IReadOnlyList<TtsTrainingSample<T>>
{
    /// <summary>The usual name of the text file.</summary>
    internal const string DefaultTranscripts = "metadata.csv";

    /// <summary>The longest recording, in seconds. The memory of a training step grows with the length.</summary>
    internal const int LongestSeconds = 30;

    // -60 dB of full scale: below it a recording holds no speech that could be learned.
    private const double SilentPeak = 1e-3;

    // The recognizers read 100 mel frames a second and join every four; CTC gives each label a joined frame of its own.
    private const int LabelsPerSecond = 25;

    private const TtsSupervision Supplied = TtsSupervision.Recording | TtsSupervision.Text;

    private readonly TtsModelBase<T>? _voice;
    private readonly AudioNeuralNetworkBase<T>? _recognizer;
    private readonly int _sampleRate;
    private readonly int _longest;
    private readonly List<(string Name, string Path, string Text)> _recordings;
    private readonly Tensor<T>?[] _tokens;

    /// <summary>Checks the model, the text file and that every recording exists. The recordings are not read yet.</summary>
    /// <exception cref="DirectoryNotFoundException">The folder does not exist.</exception>
    /// <exception cref="FileNotFoundException">The text file, or a recording it names, does not exist.</exception>
    /// <exception cref="InvalidDataException">The text file is not of the described form.</exception>
    /// <exception cref="NotSupportedException">The model cannot be trained on recordings and their texts alone.</exception>
    internal SpeechFolder(NeuralNetworkBase<T> model, string folder, string transcripts = DefaultTranscripts)
    {
        Guard.NotNull(model);
        Guard.NotNull(folder);
        Guard.NotNull(transcripts);
        _voice = model as TtsModelBase<T>;
        _recognizer = model as AudioNeuralNetworkBase<T>;
        RequireTrainable(model);
        _sampleRate = _voice?.SampleRate ?? _recognizer?.SampleRate ?? 0;
        if (_sampleRate <= 0) throw new ArgumentException($"{NameOf(model)} has no sample rate.", nameof(model));
        _longest = Math.Min(LongestSeconds, _recognizer?.LongestTranscribedSeconds ?? LongestSeconds);

        if (!Directory.Exists(folder)) throw new DirectoryNotFoundException($"The folder with recordings does not exist: {folder}");
        _recordings = ReadTranscripts(Path.GetFullPath(folder), transcripts);
        _tokens = new Tensor<T>?[_recordings.Count];
    }

    /// <inheritdoc/>
    public int Count => _recordings.Count;

    /// <summary>Reads recording <paramref name="index"/> and its text.</summary>
    /// <exception cref="InvalidDataException">The recording cannot be read, is silent, too long or too short for its text, or
    /// the model cannot read the text.</exception>
    public TtsTrainingSample<T> this[int index]
    {
        get
        {
            if (index < 0 || index >= _recordings.Count) throw new ArgumentOutOfRangeException(nameof(index));
            var (name, path, text) = _recordings[index];
            var tokens = _tokens[index] ??= ReadText(name, text);
            var samples = ReadRecording(name, path);
            RequireRoomForText(name, samples.Length, tokens);
            return new TtsTrainingSample<T>
            {
                Tokens = tokens,
                Audio = new Tensor<double>(samples, new[] { samples.Length }).Cast<T>(),
                Text = text,
            };
        }
    }

    /// <inheritdoc/>
    public IEnumerator<TtsTrainingSample<T>> GetEnumerator()
    {
        for (int i = 0; i < Count; i++) yield return this[i];
    }

    IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();

    private static string NameOf(object model) => model.GetType().Name.Split('`')[0];

    private void RequireTrainable(NeuralNetworkBase<T> model)
    {
        if (_recognizer is not null)
        {
            if (!_recognizer.TrainsOnTranscripts)
                throw new NotSupportedException(
                    $"{NameOf(model)} cannot be trained on recordings and their texts: it has no vocabulary to write them with, "
                    + "or no objective of its own for them.");
            return;
        }

        if (_voice is null || !_voice.SupportsTraining
            || (!_voice.TrainsOnSampleObjective && _voice is not ITrainingObjectiveProvider<T>))
            throw new NotSupportedException($"{NameOf(model)} does not train on recordings and their texts.");

        var missing = _voice.TrainingSupervision & ~Supplied;
        if (missing != TtsSupervision.None)
            throw new NotSupportedException(
                $"{NameOf(model)} also trains on {missing}, which recordings and their texts do not carry. Fill "
                + $"{nameof(TtsTrainingSample<T>)} yourself, or use a model that finds the alignment itself, such as GlowTTS.");
    }

    private static List<(string Name, string Path, string Text)> ReadTranscripts(string folder, string transcripts)
    {
        string list = Path.Combine(folder, transcripts);
        if (!File.Exists(list)) throw new FileNotFoundException($"The file with the texts does not exist: {list}", list);

        string[] lines;
        try
        {
            lines = File.ReadAllLines(list, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false, throwOnInvalidBytes: true));
        }
        catch (DecoderFallbackException error)
        {
            throw new InvalidDataException($"'{transcripts}' is not UTF-8 text. Save it as UTF-8.", error);
        }

        var recordings = new List<(string Name, string Path, string Text)>();
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        for (int i = 0; i < lines.Length; i++)
        {
            if (string.IsNullOrWhiteSpace(lines[i])) continue;
            string where = $"Line {i + 1} of '{transcripts}'";
            var fields = lines[i].Split('|');
            if (fields.Length is < 2 or > 3)
                throw new InvalidDataException($"{where} is not of the form 'file name|text'.");

            string name = fields[0].Trim();
            string text = fields[fields.Length - 1].Trim();
            if (text.Length == 0) text = fields[1].Trim();
            if (name.Length == 0) throw new InvalidDataException($"{where} names no recording.");
            if (text.Length == 0) throw new InvalidDataException($"{where} has no text for '{name}'.");

            string path = Locate(folder, name, where);
            if (!seen.Add(path)) throw new InvalidDataException($"{where} names '{name}' a second time.");
            recordings.Add((name, path, text));
        }

        if (recordings.Count == 0) throw new InvalidDataException($"'{transcripts}' names no recordings.");
        return recordings;
    }

    // The recording a line names. A name is a file name only: the list may come from someone else's archive, and must not
    // reach files outside the folder.
    private static string Locate(string folder, string name, string where)
    {
        string file = name.StartsWith("wavs/", StringComparison.OrdinalIgnoreCase) ? name.Substring(5) : name;
        if (file.IndexOfAny(new[] { '/', '\\', ':', '\0' }) >= 0 || file is "." or "..")
            throw new InvalidDataException($"{where}: '{name}' is not the name of a file in the folder.");

        string wavs = Path.Combine(folder, "wavs");
        foreach (string place in new[] { folder, wavs })
        {
            string path = Path.Combine(place, file);
            if (file.EndsWith(".wav", StringComparison.OrdinalIgnoreCase))
            {
                if (File.Exists(path)) return path;
            }
            else if (File.Exists(path + ".wav"))
            {
                return path + ".wav";
            }
            else if (File.Exists(path))
            {
                throw new InvalidDataException($"{where}: '{name}' is not a WAV file. Convert the recording to WAV first.");
            }
        }

        throw new FileNotFoundException($"{where}: the recording '{name}' does not exist.", Path.Combine(folder, file));
    }

    private Tensor<T> ReadText(string name, string text)
    {
        if (_voice is VocoderBase<T>) return new Tensor<T>(new[] { 1 });
        try
        {
            if (_recognizer is not null) return _recognizer.TranscriptLabels(text);
            var voice = _voice ?? throw new InvalidOperationException("The model reads no text.");
            ModelText.LastWasCut = null;
            var tokens = voice.TextToTokens(text);
            // The front ends cut a long text off. Where one does not say so, a text that reads the same with more behind it was cut.
            if (voice is AiDotNet.TextToSpeech.Interfaces.ITtsModel<T> { MaxTextLength: > 0 } reader
                && (ModelText.LastWasCut
                    ?? (tokens.Length >= reader.MaxTextLength && voice.TextToTokens(text + " and a").Length == tokens.Length)))
                throw new ArgumentException(
                    $"it is longer than the {reader.MaxTextLength} symbols the model reads. Split the recording, or raise MaxTextLength.");
            return tokens;
        }
        catch (Exception error) when (error is ArgumentException or NotSupportedException)
        {
            throw new InvalidDataException($"{NameOf((object?)_voice ?? _recognizer ?? (object)this)} cannot read the text of '{name}': {error.Message}", error);
        }
    }

    private double[] ReadRecording(string name, string path)
    {
        AudioHelper<double>.AudioLoadResult sound;
        try
        {
            using var stream = File.OpenRead(path);
            sound = AudioHelper<double>.LoadWavStart(stream, normalize: true, rate => (long)rate * _longest + 1);
        }
        catch (Exception error) when (error is InvalidDataException or EndOfStreamException or NotSupportedException)
        {
            throw new InvalidDataException($"'{name}' cannot be read as a WAV file: {error.Message}", error);
        }

        if (sound.Audio.Shape[2] > (long)sound.SampleRate * _longest)
            throw new InvalidDataException($"'{name}' is longer than {_longest} seconds. Split it into sentences, each with its own line.");

        double[] samples = AudioHelper<double>.ToMono(sound.Audio).ToArray();
        if (samples.Any(value => double.IsNaN(value) || double.IsInfinity(value)))
            throw new InvalidDataException($"'{name}' holds samples that are not numbers.");
        if (samples.Length == 0 || samples.Max(value => Math.Abs(value)) < SilentPeak)
            throw new InvalidDataException($"'{name}' is silent.");
        return AudioHelper<double>.ResampleSamples(samples, sound.SampleRate, _sampleRate);
    }

    // Checked before training: an alignment that does not fit has an infinite loss, which would spoil the weights.
    private void RequireRoomForText(string name, int samples, Tensor<T> tokens)
    {
        if (_voice is VocoderBase<T>) return;
        long room = samples / Math.Max(1, _voice?.HopSize ?? 1), needed = tokens.Length;
        if (_recognizer is not null)
        {
            // The convolutions lose two joined frames at the edges, and CTC puts a blank between equal neighbors.
            room = (long)samples * LabelsPerSecond / _sampleRate - 2;
            double[] labels = tokens.Cast<double>().ToArray();
            needed = _recognizer.NeedsFramePerLabel
                ? needed + Enumerable.Range(1, labels.Length - 1).Count(i => labels[i].Equals(labels[i - 1]))
                : 1;
        }

        if (room < needed)
            throw new InvalidDataException(
                $"'{name}' is too short for its text: {(double)samples / _sampleRate:0.##} seconds give the model {Math.Max(0, room)} "
                + $"steps, and it needs {needed}. Check that the recording and the text belong together.");
    }
}
