using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;

namespace AiDotNet.VisionLanguage.Encoders;

/// <summary>
/// The base of the image encoders whose published network is a vision transformer (Dosovitskiy et al. 2021): each model
/// describes its variant, and this class runs, trains and loads it.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>Images are RGB with values in 0..1, <c>[3, H, W]</c> or <c>[B, 3, H, W]</c>, at any size of at least one patch: the learned
/// positions are resized to the image, as the published models do. Pixels beyond the last whole patch are ignored.</para>
/// <para><b>For Beginners:</b> These models cut an image into small squares and describe it with a list of numbers. Similar images
/// get similar lists, so a small classifier on top of them is often enough to recognize things.</para>
/// </remarks>
public abstract partial class VisionTransformerEncoderBase<T> : VisionLanguageModelBase<T>, IVisualEncoder<T>
{
    private VisionTower<T>? _tower;
    private bool _disposed;
    private Random _trainingRandom = Tensors.Helpers.RandomHelper.CreateSeededRandom(43);

    private protected VisionTransformerEncoderBase(NeuralNetworkArchitecture<T> architecture, double maxGradNorm)
        : base(architecture, maxGradNorm: maxGradNorm)
    {
        if (architecture.InputType == InputType.ThreeDimensional && architecture.InputDepth > 0 && architecture.InputDepth != 3)
            throw new ArgumentException("The encoder reads RGB images (InputDepth must be 3).", nameof(architecture));
        base.ImageChannels = 3;
    }

    /// <summary>The model's options.</summary>
    private protected abstract VisionEncoderOptions EncoderOptions { get; }

    /// <summary>The network the options describe.</summary>
    private protected abstract VisionTowerConfiguration TowerConfiguration();

    /// <summary>The names a released checkpoint gives the network's weights.</summary>
    private protected abstract VisionTowerNames CheckpointNames(TorchTensorSource checkpoint);

    /// <summary>The network; it exists in native mode only.</summary>
    internal VisionTower<T> Tower => _tower
        ?? throw new InvalidOperationException($"{GetType().Name.Split('`')[0]} runs an ONNX graph and has no native network.");

    /// <summary>The width of <see cref="EncodeImage"/>'s embedding.</summary>
    public int EmbeddingDimension => EmbeddingDim;

    int IVisualEncoder<T>.ImageSize => ImageSize;

    int IVisualEncoder<T>.ImageChannels => 3;

    /// <summary>Takes the sizes of the options over; the architecture's image height, when it has one, is the expected input size.</summary>
    private protected void UseOptions()
    {
        base.ImageSize = Architecture.InputType == InputType.ThreeDimensional && Architecture.InputHeight > 0
            ? Architecture.InputHeight
            : EncoderOptions.ImageSize;
        base.EmbeddingDim = EncoderOptions.EmbeddingDim;
    }

    /// <summary>Opens the ONNX graph at <paramref name="modelPath"/>.</summary>
    private protected void UseOnnx(string modelPath)
    {
        if (string.IsNullOrWhiteSpace(modelPath))
            throw new ArgumentException("Model path cannot be null or empty.", nameof(modelPath));
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"ONNX model not found: {modelPath}", modelPath);
        EncoderOptions.ModelPath = modelPath;
        OnnxModel = new Onnx.OnnxModel<T>(modelPath, EncoderOptions.OnnxOptions);
    }

    /// <inheritdoc />
    protected override void InitializeLayers()
    {
        // The base constructor may call this before the options are there.
        if (EncoderOptions is null || IsOnnxMode || _tower is not null) return;
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException($"{GetType().Name.Split('`')[0]} builds the paper's network; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        _tower = new VisionTower<T>(Engine, layers, TowerConfiguration());
        int seed = EncoderOptions.Seed ?? 42;
        _tower.InitializeLikeReference(Tensors.Helpers.RandomHelper.CreateSeededRandom(seed));
        _trainingRandom = Tensors.Helpers.RandomHelper.CreateSeededRandom(seed + 1);
        Layers.AddRange(layers);
    }

    /// <summary>
    /// Loads a released checkpoint: a <c>.safetensors</c> file, a PyTorch <c>.pth</c> or <c>.bin</c> file, or a folder with
    /// safetensors files. The options must describe the checkpoint's network.
    /// </summary>
    /// <param name="path">The file or folder.</param>
    /// <exception cref="InvalidDataException">The checkpoint does not fit the options; the message names the weight.</exception>
    public void LoadPretrainedWeights(string path)
    {
        if (string.IsNullOrWhiteSpace(path)) throw new ArgumentException("The checkpoint path cannot be null or empty.", nameof(path));
        var tower = Tower;
        using var checkpoint = Directory.Exists(path)
            ? TorchCheckpointFile.OpenDirectory(path, strictAxes: true)
            : TorchCheckpointFile.Open(path, strictAxes: true);
        tower.LoadTorchWeights(checkpoint, CheckpointNames(checkpoint));
        checkpoint.RequireAllUsed(GetType().Name.Split('`')[0]);
    }

    /// <summary>Loads a released state dict.</summary>
    internal void LoadTorchWeights(TorchTensorSource source) => Tower.LoadTorchWeights(source, CheckpointNames(source));

    private static Tensor<T> RequireImage(Tensor<T> image)
    {
        if (image is null) throw new ArgumentNullException(nameof(image));
        return image.Rank is 3 or 4 ? image
            : throw new ArgumentException("An image is [3, H, W] and a batch of images [B, 3, H, W].", nameof(image));
    }

    /// <summary>Runs the network on images in 0..1; <paramref name="random"/> draws what training drops.</summary>
    private VisionTowerOutput<T> Run(Tensor<T> image, Random? random)
    {
        var normalized = PreprocessImage(image);
        if (normalized.Rank == 3)
            normalized = Engine.Reshape(normalized, new[] { 1, normalized.Shape[0], normalized.Shape[1], normalized.Shape[2] });
        return Tower.Forward(normalized, new VisionTowerCall<T> { DropPath = random });
    }

    private Tensor<T> Embed(Tensor<T> image, Random? random)
    {
        var pooled = Run(image, random).Pooled ?? throw new InvalidOperationException("The network has no image embedding.");
        return image.Rank == 3 ? Engine.Reshape(pooled, new[] { pooled.Shape[1] }) : pooled;
    }

    /// <summary>
    /// The embedding of images in 0..1: <c>[EmbeddingDimension]</c> for one image <c>[3, H, W]</c>, <c>[B, EmbeddingDimension]</c>
    /// for a batch. It is the published model's output, not scaled to length 1.
    /// </summary>
    /// <param name="image">The images.</param>
    public Tensor<T> EncodeImage(Tensor<T> image)
    {
        ThrowIfDisposed();
        RequireImage(image);
        return IsOnnxMode && OnnxModel is not null ? OnnxModel.Run(PreprocessImage(image)) : Embed(image, null);
    }

    /// <summary>
    /// One feature vector per patch, after the final norm, as a map: <c>[EmbeddingDim, rows, columns]</c> for one image,
    /// <c>[B, EmbeddingDim, rows, columns]</c> for a batch. Segmentation and depth models read these.
    /// </summary>
    /// <param name="image">The images, in 0..1.</param>
    /// <exception cref="InvalidOperationException">The model runs an ONNX graph.</exception>
    public Tensor<T> EncodePatches(Tensor<T> image)
    {
        ThrowIfDisposed();
        RequireImage(image);
        var output = Run(image, null);
        var map = Tower.PatchMap(output.Tokens, output.GridHeight, output.GridWidth);
        return image.Rank == 3 ? Engine.Reshape(map, new[] { map.Shape[1], map.Shape[2], map.Shape[3] }) : map;
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input) => EncodeImage(input);

    /// <inheritdoc />
    public override Tensor<T> ForwardForTraining(Tensor<T> input) =>
        Embed(RequireImage(input), IsTrainingMode ? _trainingRandom : null);

    /// <inheritdoc />
    protected override Tensor<T> PreprocessImage(Tensor<T> image) =>
        NormalizeImage(image, EncoderOptions.ImageMean, EncoderOptions.ImageStd);

    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> output) => output;

    /// <inheritdoc />
    public override IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) =>
        inputRank == 4 ? PooledEmbeddingContract(inputRank) : null;

    /// <inheritdoc />
    /// <remarks>Every layer is sized at construction and <see cref="NeuralNetworkBase{T}.Layers"/> is not a chain.</remarks>
    protected override void ResolveLazyLayerShapes()
    {
    }

    /// <inheritdoc />
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input) => ObservedLayerActivations(input);

    private void ThrowIfDisposed()
    {
        if (_disposed) throw new ObjectDisposedException(GetType().FullName);
    }

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        if (_disposed) return;
        _disposed = true;
        base.Dispose(disposing);
    }
}
