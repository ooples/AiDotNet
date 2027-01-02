using AiDotNet.Data.Loaders;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Data.Geometry;

/// <summary>
/// Loads the KITTI 3D object detection dataset (LiDAR point clouds with 3D bounding boxes).
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// KITTI expects:
/// <code>
/// {DataPath}/
///   training/
///     velodyne/     (.bin files, 4 floats per point: x, y, z, reflectance)
///     label_2/      (.txt files, KITTI format annotations)
///   testing/
///     velodyne/
/// </code>
/// Features are point cloud Tensor[N, PointsPerSample * Channels].
/// Labels are the dominant object class per frame Tensor[N, 1] (0=Car, 1=Van, 2=Truck,
/// 3=Pedestrian, 4=Person_sitting, 5=Cyclist, 6=Tram, 7=Misc).
/// </para>
/// </remarks>
public class KittiDataLoader<T> : InputOutputDataLoaderBase<T, Tensor<T>, Tensor<T>>
{
    private readonly KittiDataLoaderOptions _options;
    private readonly string _dataPath;
    private int _sampleCount;
    private int _channels;

    // KITTI 3D object detection class mapping (8 classes + DontCare ignored)
    private static readonly Dictionary<string, int> KittiClassMap = new(StringComparer.OrdinalIgnoreCase)
    {
        ["Car"] = 0,
        ["Van"] = 1,
        ["Truck"] = 2,
        ["Pedestrian"] = 3,
        ["Person_sitting"] = 4,
        ["Cyclist"] = 5,
        ["Tram"] = 6,
        ["Misc"] = 7
    };

    /// <inheritdoc />
    public override string Name => "KITTI";
    /// <inheritdoc />
    public override string Description => "KITTI 3D object detection (LiDAR)";
    /// <inheritdoc />
    public override int TotalCount => _sampleCount;
    /// <inheritdoc />
    public override int FeatureCount => _options.PointsPerSample * _channels;
    /// <inheritdoc />
    public override int OutputDimension => 1;

    public KittiDataLoader(KittiDataLoaderOptions? options = null)
    {
        _options = options ?? new KittiDataLoaderOptions();
        _options.Validate();
        _dataPath = _options.DataPath ?? DatasetDownloader.GetDefaultDataPath("kitti");
        _channels = _options.IncludeReflectance ? 4 : 3;
    }

    /// <inheritdoc />
    protected override async Task LoadDataCoreAsync(CancellationToken cancellationToken)
    {
        string splitDir = _options.Split == DatasetSplit.Test
            ? Path.Combine(_dataPath, "testing")
            : Path.Combine(_dataPath, "training");

        string veloDir = Path.Combine(splitDir, "velodyne");
        if (!Directory.Exists(veloDir))
            veloDir = splitDir;

        if (!Directory.Exists(veloDir))
            throw new DirectoryNotFoundException($"KITTI data not found at {veloDir}.");

        var binFiles = Directory.GetFiles(veloDir, "*.bin");
        Array.Sort(binFiles, StringComparer.OrdinalIgnoreCase);

        int totalSamples = binFiles.Length;
        if (_options.MaxSamples.HasValue && _options.MaxSamples.Value < totalSamples)
            totalSamples = _options.MaxSamples.Value;

        _sampleCount = totalSamples;
        int featureSize = _options.PointsPerSample * _channels;
        var featuresData = new T[totalSamples * featureSize];
        var rawLabels = new double[totalSamples];
        var sampleFeatures = new double[featureSize];

        // Find label directory (KITTI uses label_2/ for 3D detection)
        string labelDir = Path.Combine(splitDir, "label_2");
        if (!Directory.Exists(labelDir))
            labelDir = Path.Combine(splitDir, "label");

        for (int i = 0; i < totalSamples; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            byte[] bytes = await FilePolyfill.ReadAllBytesAsync(binFiles[i], cancellationToken).ConfigureAwait(false);

            // Binary format: 4 floats (x, y, z, reflectance) per point
            int floatsPerPoint = 4;
            int bytesPerFloat = 4;
            int totalPoints = bytes.Length / (floatsPerPoint * bytesPerFloat);
            int pointsToRead = Math.Min(totalPoints, _options.PointsPerSample);

            int featureOffset = i * featureSize;
            int count = pointsToRead * _channels;
            for (int p = 0; p < pointsToRead; p++)
            {
                int byteBase = p * floatsPerPoint * bytesPerFloat;
                for (int c = 0; c < _channels; c++)
                {
                    if (byteBase + (c + 1) * bytesPerFloat <= bytes.Length)
                    {
                        sampleFeatures[p * _channels + c] = BitConverter.ToSingle(bytes, byteBase + c * bytesPerFloat);
                    }
                    else
                    {
                        sampleFeatures[p * _channels + c] = 0.0;
                    }
                }
            }

            if (count > 0)
            {
                ConversionsHelper.FromDoubles<T>(
                    new ReadOnlySpan<double>(sampleFeatures, 0, count),
                    featuresData.AsSpan(featureOffset, count));
            }

            // Parse label file: KITTI format is "type truncated occluded alpha bbox(4) dims(3) loc(3) ry [score]"
            // Extract dominant (most frequent non-DontCare) object class in the frame
            rawLabels[i] = ParseKittiLabelFile(labelDir, binFiles[i]);
        }

        var labelsData = ConversionsHelper.FromDoubles<T>(rawLabels);
        LoadedFeatures = new Tensor<T>(featuresData, new[] { totalSamples, featureSize });
        LoadedLabels = new Tensor<T>(labelsData, new[] { totalSamples, 1 });
        InitializeIndices(totalSamples);
    }

    /// <summary>
    /// Parses a KITTI label file and returns the dominant object class index.
    /// KITTI label format: type truncated occluded alpha bbox(4) dimensions(3) location(3) rotation_y [score]
    /// </summary>
    private static int ParseKittiLabelFile(string labelDir, string binFilePath)
    {
        string labelFile = Path.Combine(labelDir,
            Path.GetFileNameWithoutExtension(binFilePath) + ".txt");

        if (!File.Exists(labelFile))
            return -1; // No label file found — return sentinel value

        var classCounts = new Dictionary<int, int>();
        foreach (string line in File.ReadAllLines(labelFile))
        {
            if (string.IsNullOrWhiteSpace(line)) continue;
            string typeName = line.Split(new[] { ' ' }, StringSplitOptions.RemoveEmptyEntries)[0];
            if (typeName.Equals("DontCare", StringComparison.OrdinalIgnoreCase)) continue;

            if (KittiClassMap.TryGetValue(typeName, out int classId))
            {
                classCounts.TryGetValue(classId, out int count);
                classCounts[classId] = count + 1;
            }
        }

        if (classCounts.Count == 0)
            return -1; // No labeled objects found — return sentinel value

        // Return the most frequent class
        int bestClass = 0, bestCount = 0;
        foreach (var kvp in classCounts)
        {
            if (kvp.Value > bestCount)
            {
                bestClass = kvp.Key;
                bestCount = kvp.Value;
            }
        }

        return bestClass;
    }

    /// <inheritdoc />
    protected override void UnloadDataCore()
    {
        LoadedFeatures = default; LoadedLabels = default; Indices = null; _sampleCount = 0;
    }

    /// <inheritdoc />
    protected override (Tensor<T> Features, Tensor<T> Labels) ExtractBatch(int[] indices)
    {
        var features = LoadedFeatures ?? throw new InvalidOperationException("Features not loaded.");
        var labels = LoadedLabels ?? throw new InvalidOperationException("Labels not loaded.");
        // Clone the shape arrays. The cast `(int[])tensor._shape` returns the
        // underlying TensorShape's backing array by reference — mutating
        // nfs[0] / nls[0] without cloning would mutate the SOURCE tensor's
        // shape in place, which corrupts every subsequent ExtractBatch
        // against the same Loaded* tensor. (Manifested as
        // KittiDataLoader_SplitsData failing with "Source index 8 is out of
        // range. Valid range: 0 to 6." on the second CreateSplit call —
        // the first call had shrunk LoadedFeatures._shape[0] from 10 to 7.)
        // The Ade20k / CelebA loaders already use this Clone() pattern; the
        // rest of the Data/Geometry, Data/Graph, Data/Text loaders were
        // missing it.
        var nfs = (int[])features._shape.Clone(); nfs[0] = indices.Length;
        var nls = (int[])labels._shape.Clone(); nls[0] = indices.Length;
        var bf = new Tensor<T>(nfs);
        var bl = new Tensor<T>(nls);
        for (int i = 0; i < indices.Length; i++)
        {
            TensorCopyHelper.CopySample(features, bf, indices[i], i);
            TensorCopyHelper.CopySample(labels, bl, indices[i], i);
        }
        return (bf, bl);
    }

    /// <inheritdoc />
    public override (IInputOutputDataLoader<T, Tensor<T>, Tensor<T>> Train,
        IInputOutputDataLoader<T, Tensor<T>, Tensor<T>> Validation,
        IInputOutputDataLoader<T, Tensor<T>, Tensor<T>> Test) Split(
        double trainRatio = 0.7, double validationRatio = 0.15, int? seed = null)
    {
        EnsureLoaded();
        ValidateSplitRatios(trainRatio, validationRatio);
        var (trainSize, valSize, _) = ComputeSplitSizes(_sampleCount, trainRatio, validationRatio);
        var random = seed.HasValue ? RandomHelper.CreateSeededRandom(seed.Value) : RandomHelper.CreateSecureRandom();
        var shuffled = Enumerable.Range(0, _sampleCount).OrderBy(_ => random.Next()).ToArray();
        return (
            CreateSplit(shuffled.Take(trainSize).ToArray()),
            CreateSplit(shuffled.Skip(trainSize).Take(valSize).ToArray()),
            CreateSplit(shuffled.Skip(trainSize + valSize).ToArray())
        );
    }

    private InMemoryDataLoader<T, Tensor<T>, Tensor<T>> CreateSplit(int[] indices)
    {
        var (bf, bl) = ExtractBatch(indices);
        return new InMemoryDataLoader<T, Tensor<T>, Tensor<T>>(bf, bl);
    }
}
