using AiDotNet.Data.Loaders;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Validation;

namespace AiDotNet.Data.Vision;

/// <summary>
/// Loads images from a directory structure where each subdirectory is a class label.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// Mirrors PyTorch's <c>torchvision.datasets.ImageFolder</c>. Expects a directory structure:
/// <code>
/// root/
///   class1/
///     image1.png
///     image2.jpg
///   class2/
///     image3.png
///     image4.jpg
/// </code>
/// </para>
/// <para><b>For Beginners:</b> Organize your images into folders named after the classes,
/// and this loader handles the rest:
/// <code>
/// var loader = new ImageFolderDataset&lt;float&gt;(new ImageFolderDatasetOptions
/// {
///     RootDirectory = "data/images",
///     ImageWidth = 28,
///     ImageHeight = 28,
///     Channels = 1
/// });
/// await loader.LoadAsync();
/// </code>
/// </para>
/// </remarks>
public class ImageFolderDataset<T> : InputOutputDataLoaderBase<T, Tensor<T>, Tensor<T>>
{
    private readonly ImageFolderDatasetOptions _options;
    private int _sampleCount;
    private int _featureCount;
    private int _numClasses;
    private List<string> _classNames = new List<string>();

    /// <inheritdoc/>
    public override string Name => "ImageFolder";

    /// <inheritdoc/>
    public override string Description => $"Image folder dataset from {_options.RootDirectory}";

    /// <inheritdoc/>
    public override int TotalCount => _sampleCount;

    /// <inheritdoc/>
    public override int FeatureCount => _featureCount;

    /// <inheritdoc/>
    public override int OutputDimension => _numClasses;

    /// <summary>
    /// Gets the class names discovered from directory names.
    /// </summary>
    public IReadOnlyList<string> ClassNames => _classNames;

    /// <summary>
    /// Gets the number of classes.
    /// </summary>
    public int NumClasses => _numClasses;

    /// <summary>
    /// Creates a new ImageFolderDataset with the specified options.
    /// </summary>
    public ImageFolderDataset(ImageFolderDatasetOptions options)
    {
        Guard.NotNull(options);
        _options = options;

        if (string.IsNullOrWhiteSpace(options.RootDirectory))
        {
            throw new ArgumentException("Root directory cannot be empty.", nameof(options));
        }

        if (options.Layout is not (Benchmarks.ImageTensorLayout.NCHW or Benchmarks.ImageTensorLayout.NHWC))
        {
            throw new ArgumentOutOfRangeException(
                nameof(options.Layout), options.Layout, "ImageFolderDatasetOptions.Layout is neither NCHW nor NHWC.");
        }
    }

    /// <inheritdoc/>
    protected override Task LoadDataCoreAsync(CancellationToken cancellationToken)
    {
        string rootDir = _options.RootDirectory;
        if (!Directory.Exists(rootDir))
        {
            throw new DirectoryNotFoundException($"Image folder root directory not found: {rootDir}");
        }

        bool channelFirst = _options.Layout switch
        {
            Benchmarks.ImageTensorLayout.NCHW => true,
            Benchmarks.ImageTensorLayout.NHWC => false,
            _ => throw new ArgumentOutOfRangeException(
                nameof(_options.Layout), _options.Layout, "ImageFolderDatasetOptions.Layout is neither NCHW nor NHWC."),
        };

        // Discover class directories
        var classDirs = Directory.GetDirectories(rootDir)
            .OrderBy(d => Path.GetFileName(d), StringComparer.OrdinalIgnoreCase)
            .ToList();

        _classNames = classDirs
            .Select(d => Path.GetFileName(d) ?? string.Empty)
            .Where(n => n.Length > 0)
            .ToList();
        _numClasses = _classNames.Count;

        if (_numClasses == 0)
        {
            throw new InvalidOperationException($"No class subdirectories found in {rootDir}.");
        }

        // Collect all image files with their class index
        var samples = new List<(string FilePath, int ClassIndex)>();
        var extensions = new HashSet<string>(
            _options.Extensions.Select(e => e.StartsWith(".", StringComparison.Ordinal) ? e : "." + e),
            StringComparer.OrdinalIgnoreCase);

        for (int classIdx = 0; classIdx < classDirs.Count; classIdx++)
        {
            cancellationToken.ThrowIfCancellationRequested();

            var searchOption = _options.Recursive
                ? SearchOption.AllDirectories
                : SearchOption.TopDirectoryOnly;

            // Sorted, as torchvision's ImageFolder does: the file system promises no order.
            var files = Directory.GetFiles(classDirs[classIdx], "*.*", searchOption)
                .OrderBy(file => file, StringComparer.Ordinal)
                .Where(f => extensions.Contains(Path.GetExtension(f)))
                .ToList();

            foreach (var file in files)
            {
                samples.Add((file, classIdx));
            }
        }

        // Apply max samples limit
        if (_options.MaxSamples.HasValue && _options.MaxSamples.Value < samples.Count)
        {
            var random = _options.RandomSeed.HasValue
                ? RandomHelper.CreateSeededRandom(_options.RandomSeed.Value)
                : RandomHelper.CreateSecureRandom();

            samples = samples.OrderBy(_ => random.Next()).Take(_options.MaxSamples.Value).ToList();
        }

        _sampleCount = samples.Count;
        int width = _options.ImageWidth;
        int height = _options.ImageHeight;
        int channels = _options.Channels;
        _featureCount = width * height * channels;

        if (_sampleCount == 0)
        {
            throw new InvalidOperationException("No image files found matching the specified extensions.");
        }

        // Build tensors - features: [N, C, H, W], or [N, H, W, C] for the NHWC layout, labels: [N, numClasses] one-hot
        var featuresData = new T[_sampleCount * height * width * channels];
        var labelsData = new T[_sampleCount * _numClasses];

        for (int i = 0; i < _sampleCount; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();

            var (filePath, classIndex) = samples[i];

            // Read raw image bytes and convert to pixel values
            var pixelData = LoadImagePixels(filePath, width, height, channels);
            int featureOffset = i * height * width * channels;
            if (channelFirst)
            {
                // The pixels are read channel-last. One image at a time, so the folder is never in memory twice.
                AiDotNetEngine.Current.TensorPermute(new Tensor<T>(pixelData, new[] { height, width, channels }), [2, 0, 1])
                    .CopyTo(featuresData.AsSpan(featureOffset, pixelData.Length));
            }
            else
            {
                Array.Copy(pixelData, 0, featuresData, featureOffset, pixelData.Length);
            }

            // One-hot encode the label
            int labelOffset = i * _numClasses;
            labelsData[labelOffset + classIndex] = NumOps.One;
        }

        var features = new Tensor<T>(featuresData, channelFirst
            ? new[] { _sampleCount, channels, height, width }
            : new[] { _sampleCount, height, width, channels });
        var labels = new Tensor<T>(labelsData, new[] { _sampleCount, _numClasses });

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

        var trainFeatures = ExtractTensorBatch((LoadedFeatures ?? throw new InvalidOperationException("LoadedFeatures is null where it is required.")), shuffled.Take(trainSize).ToArray());
        var trainLabels = ExtractTensorBatch((LoadedLabels ?? throw new InvalidOperationException("LoadedLabels is null where it is required.")), shuffled.Take(trainSize).ToArray());
        var valFeatures = ExtractTensorBatch(LoadedFeatures, shuffled.Skip(trainSize).Take(valSize).ToArray());
        var valLabels = ExtractTensorBatch(LoadedLabels, shuffled.Skip(trainSize).Take(valSize).ToArray());
        var testFeatures = ExtractTensorBatch(LoadedFeatures, shuffled.Skip(trainSize + valSize).ToArray());
        var testLabels = ExtractTensorBatch(LoadedLabels, shuffled.Skip(trainSize + valSize).ToArray());

        return (
            new InMemoryDataLoader<T, Tensor<T>, Tensor<T>>(trainFeatures, trainLabels),
            new InMemoryDataLoader<T, Tensor<T>, Tensor<T>>(valFeatures, valLabels),
            new InMemoryDataLoader<T, Tensor<T>, Tensor<T>>(testFeatures, testLabels)
        );
    }

    private T[] LoadImagePixels(string filePath, int targetWidth, int targetHeight, int targetChannels)
    {
        // Load image using ImageHelper which properly decodes BMP, PPM, PGM formats
        // ImageHelper returns [1, C, H, W] in CHW format
        Tensor<T> imageTensor = ImageHelper<T>.LoadImage(filePath, _options.NormalizePixels);

        // Bilinear resize (align_corners) from source to target dimensions, converting CHW -> HWC.
        // A grayscale source is replicated across colour channels; other missing channels are zero.
        return Benchmarks.VisionLoaderHelper.ResizeChwToHwc(imageTensor, targetHeight, targetWidth, targetChannels,
            Benchmarks.VisionLoaderHelper.ExtraChannelFill.Zero).ToArray();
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
