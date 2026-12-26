using AiDotNet.Data.Loaders;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Validation;

namespace AiDotNet.Data.Audio;

/// <summary>
/// Loads audio files from directories for audio classification and processing tasks.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// Reads WAV files (PCM and floating point), and .pcm and .raw files of signed 16-bit samples of one channel. Audio is
/// loaded as raw waveform samples at the sample rate of the options: a WAV file of another rate is resampled, a file
/// without a header is taken to have that rate already.
/// </para>
/// <para><b>For Beginners:</b> Organize your audio files into class folders (like ImageFolder),
/// and this loader reads the raw waveforms into tensors for training.
/// </para>
/// </remarks>
public class AudioFileDataset<T> : InputOutputDataLoaderBase<T, Tensor<T>, Tensor<T>>
{
    private static readonly string[] s_readableExtensions = { "wav", "pcm", "raw" };

    private readonly AudioFileDatasetOptions _options;
    private int _sampleCount;
    private int _samplesPerFile;
    private int _numClasses;
    private List<string> _classNames = new List<string>();

    /// <inheritdoc/>
    public override string Name => "AudioFile";

    /// <inheritdoc/>
    public override string Description => $"Audio file dataset from {_options.RootDirectory}";

    /// <inheritdoc/>
    public override int TotalCount => _sampleCount;

    /// <inheritdoc/>
    public override int FeatureCount => _samplesPerFile;

    /// <inheritdoc/>
    public override int OutputDimension => _numClasses;

    /// <summary>
    /// Gets the class names discovered from directory names.
    /// </summary>
    public IReadOnlyList<string> ClassNames => _classNames;

    /// <summary>
    /// Creates a new AudioFileDataset with the specified options.
    /// </summary>
    public AudioFileDataset(AudioFileDatasetOptions options)
    {
        Guard.NotNull(options);
        _options = options;

        if (string.IsNullOrWhiteSpace(options.RootDirectory))
        {
            throw new ArgumentException("Root directory cannot be empty.", nameof(options));
        }

        if (options.SampleRate <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(options), "SampleRate must be greater than zero.");
        }

        if (options.DurationSeconds <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(options), "DurationSeconds must be greater than zero.");
        }

        if (options.Extensions is null || options.Extensions.Length == 0)
        {
            throw new ArgumentException("At least one file extension must be specified.", nameof(options));
        }

        // Anything else would have to be decoded first; read as plain samples it is noise.
        var unreadable = options.Extensions
            .Where(extension => !s_readableExtensions.Contains(extension.TrimStart('.'), StringComparer.OrdinalIgnoreCase))
            .ToArray();
        if (unreadable.Length > 0)
        {
            throw new ArgumentException(
                $"AudioFileDataset cannot decode {string.Join(", ", unreadable)}. It reads .wav files, and .pcm and .raw files "
                + "of signed 16-bit samples. Convert the other files to WAV first.", nameof(options));
        }

        _samplesPerFile = (int)(options.SampleRate * options.DurationSeconds);

        if (_samplesPerFile <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(options),
                $"SampleRate ({options.SampleRate}) * DurationSeconds ({options.DurationSeconds}) must produce a positive sample count.");
        }
    }

    /// <inheritdoc/>
    protected override Task LoadDataCoreAsync(CancellationToken cancellationToken)
    {
        string rootDir = _options.RootDirectory;
        if (!Directory.Exists(rootDir))
        {
            throw new DirectoryNotFoundException($"Audio folder root directory not found: {rootDir}");
        }

        var extensions = new HashSet<string>(
            _options.Extensions.Select(e => e.StartsWith(".", StringComparison.Ordinal) ? e : "." + e),
            StringComparer.OrdinalIgnoreCase);

        List<(string FilePath, int ClassIndex)> samples;

        if (_options.UseDirectoryLabels)
        {
            var classDirs = Directory.GetDirectories(rootDir)
                .OrderBy(d => Path.GetFileName(d), StringComparer.OrdinalIgnoreCase)
                .ToList();

            _classNames = classDirs
                .Select(d => Path.GetFileName(d) ?? string.Empty)
                .Where(n => n.Length > 0)
                .ToList();
            _numClasses = _classNames.Count;

            samples = new List<(string, int)>();
            for (int classIdx = 0; classIdx < classDirs.Count; classIdx++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var files = Directory.GetFiles(classDirs[classIdx], "*.*", SearchOption.TopDirectoryOnly)
                    .Where(f => extensions.Contains(Path.GetExtension(f)))
                    .ToList();

                foreach (var file in files)
                {
                    samples.Add((file, classIdx));
                }
            }
        }
        else
        {
            _classNames = new List<string> { "default" };
            _numClasses = 1;

            samples = Directory.GetFiles(rootDir, "*.*", SearchOption.TopDirectoryOnly)
                .Where(f => extensions.Contains(Path.GetExtension(f)))
                .Select(f => (f, 0))
                .ToList();
        }

        if (_options.MaxSamples.HasValue && _options.MaxSamples.Value < samples.Count)
        {
            var random = _options.RandomSeed.HasValue
                ? RandomHelper.CreateSeededRandom(_options.RandomSeed.Value)
                : RandomHelper.CreateSecureRandom();
            samples = samples.OrderBy(_ => random.Next()).Take(_options.MaxSamples.Value).ToList();
        }

        _sampleCount = samples.Count;
        if (_sampleCount == 0)
        {
            throw new InvalidOperationException("No audio files found matching the specified extensions.");
        }

        // Build tensors: features [N, SamplesPerFile], labels [N, NumClasses]
        var featuresData = new T[_sampleCount * _samplesPerFile];
        var labelsData = new int[_sampleCount * _numClasses];

        for (int i = 0; i < _sampleCount; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();

            var (filePath, classIndex) = samples[i];
            var audioSamples = LoadAudioSamples(filePath);

            int featureOffset = i * _samplesPerFile;
            int copyLen = Math.Min(audioSamples.Length, _samplesPerFile);
            Array.Copy(audioSamples, 0, featuresData, featureOffset, copyLen);

            int labelOffset = i * _numClasses;
            labelsData[labelOffset + classIndex] = 1;
        }

        var features = new Tensor<T>(featuresData, new[] { _sampleCount, _samplesPerFile });
        var labels = new Tensor<int>(labelsData, new[] { _sampleCount, _numClasses }).Cast<T>();

        LoadedFeatures = features;
        LoadedLabels = labels;
        InitializeIndices(_sampleCount);

        return Task.CompletedTask;
    }

    /// <inheritdoc/>
    protected override void UnloadDataCore()
    {
        LoadedFeatures = default;
        LoadedLabels = default;
        Indices = null;
        _sampleCount = 0;
        _classNames = new List<string>();
    }

    /// <inheritdoc/>
    protected override (Tensor<T> Features, Tensor<T> Labels) ExtractBatch(int[] indices)
    {
        var features = LoadedFeatures ?? throw new InvalidOperationException("Features not loaded.");
        var labels = LoadedLabels ?? throw new InvalidOperationException("Labels not loaded.");

        var batchFeatures = ExtractTensorBatch(features, indices);
        var batchLabels = ExtractTensorBatch(labels, indices);

        return (batchFeatures, batchLabels);
    }

    /// <inheritdoc/>
    public override (IInputOutputDataLoader<T, Tensor<T>, Tensor<T>> Train,
        IInputOutputDataLoader<T, Tensor<T>, Tensor<T>> Validation,
        IInputOutputDataLoader<T, Tensor<T>, Tensor<T>> Test) Split(
        double trainRatio = 0.7,
        double validationRatio = 0.15,
        int? seed = null)
    {
        EnsureLoaded();
        ValidateSplitRatios(trainRatio, validationRatio);

        var (trainSize, valSize, _) = ComputeSplitSizes(_sampleCount, trainRatio, validationRatio);
        var random = seed.HasValue
            ? RandomHelper.CreateSeededRandom(seed.Value)
            : RandomHelper.CreateSecureRandom();
        var shuffled = Enumerable.Range(0, _sampleCount).OrderBy(_ => random.Next()).ToArray();

        return (
            CreateSubset(shuffled.Take(trainSize).ToArray()),
            CreateSubset(shuffled.Skip(trainSize).Take(valSize).ToArray()),
            CreateSubset(shuffled.Skip(trainSize + valSize).ToArray())
        );
    }

    private InMemoryDataLoader<T, Tensor<T>, Tensor<T>> CreateSubset(int[] indices)
    {
        return new InMemoryDataLoader<T, Tensor<T>, Tensor<T>>(
            ExtractTensorBatch((LoadedFeatures ?? throw new InvalidOperationException("LoadedFeatures is null where it is required.")), indices),
            ExtractTensorBatch((LoadedLabels ?? throw new InvalidOperationException("LoadedLabels is null where it is required.")), indices));
    }

    /// <summary>
    /// The first <c>DurationSeconds</c> of a file, as one channel at <c>SampleRate</c>. Files without a header (.pcm, .raw)
    /// cannot tell their rate and are taken to have that one already.
    /// </summary>
    private T[] LoadAudioSamples(string filePath)
    {
        using var file = File.OpenRead(filePath);
        return Path.GetExtension(filePath).Equals(".wav", StringComparison.OrdinalIgnoreCase)
            ? LoadWavSamples(filePath, file)
            : LoadRawSamples(file);
    }

    private T[] LoadWavSamples(string filePath, Stream file)
    {
        AudioHelper<double>.AudioLoadResult sound;
        try
        {
            sound = AudioHelper<double>.LoadWavStart(file, _options.Normalize, FramesNeeded);
        }
        catch (Exception ex) when (ex is InvalidDataException or EndOfStreamException or NotSupportedException)
        {
            throw new InvalidDataException($"'{filePath}' cannot be read as a WAV file: {ex.Message}", ex);
        }

        int channels = sound.Audio.Shape[1], frames = sound.Audio.Shape[2];
        if (channels > 1 && !_options.Mono)
        {
            throw new InvalidOperationException(
                $"Multi-channel audio ({channels} channels) requires Mono=true. " +
                "Set AudioFileDatasetOptions.Mono = true to average channels, or provide mono audio files.");
        }

        if (frames == 0) return Array.Empty<T>();

        var audio = sound.Audio.Reshape(new[] { channels, frames });
        var mono = channels == 1
            ? audio.ToArray()
            : AiDotNetEngine.Current.TensorDivideScalar(
                AiDotNetEngine.Current.ReduceSum(audio, new[] { 0 }, false), (double)channels).ToArray();

        if (sound.SampleRate != _options.SampleRate)
        {
            mono = AudioHelper<double>.ResampleSamples(mono, sound.SampleRate, _options.SampleRate);
        }

        return ConversionsHelper.FromDoubles<T>(mono);
    }

    // The frames of a file at this rate that are kept, and those after them that the filter of the resampler reaches.
    private long FramesNeeded(int sampleRate)
    {
        if (sampleRate == _options.SampleRate) return _samplesPerFile;
        double ratio = sampleRate / (double)_options.SampleRate;
        return (long)(Math.Ceiling(_samplesPerFile * ratio) + 64 * Math.Ceiling(Math.Max(1.0, ratio)));
    }

    // Samples without a header: signed 16-bit, little-endian, one channel.
    private T[] LoadRawSamples(Stream file)
    {
        using var reader = new BinaryReader(file, System.Text.Encoding.ASCII, leaveOpen: true);
        byte[] bytes = reader.ReadBytes((int)Math.Min(file.Length, 2L * _samplesPerFile));
        int frames = bytes.Length / 2;
        return frames == 0
            ? Array.Empty<T>()
            : Benchmarks.AudioLoaderHelper.DecodePcmSamples<T>(bytes, 0, frames, 16, 2, _options.Normalize).ToArray();
    }

    private static Tensor<T> ExtractTensorBatch(Tensor<T> source, int[] indices)
    {
        var result = TensorCopyHelper.CreateEmptyBatchLike(source, indices.Length);

        for (int i = 0; i < indices.Length; i++)
        {
            TensorCopyHelper.CopySample(source, result, indices[i], i);
        }

        return result;
    }
}
