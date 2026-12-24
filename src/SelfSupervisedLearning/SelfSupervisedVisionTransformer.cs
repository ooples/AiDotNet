using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.LossFunctions;
using AiDotNet.ModelLoading;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;
using AiDotNet.Validation;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>
/// A vision transformer without a classification head, the encoder that MAE, DINO, iBOT and MoCo v3 pretrain.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>Images <c>[B, C, H, W]</c> become patch tokens; a class token is put in front; pre-normalized blocks and a last layer
/// normalization follow. <see cref="SelfSupervisedVisionTransformerOptions.Features"/> chooses what comes out.</para>
/// <para><b>For Beginners:</b> Pretrain this network on images without labels, for example with <see cref="MAE{T}"/>, and use its
/// output as the description of an image for a small classifier.</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelTask(ModelTask.Embedding)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Masked Autoencoders Are Scalable Vision Learners", "https://arxiv.org/abs/2111.06377", Year = 2022, Authors = "Kaiming He, Xinlei Chen, Saining Xie, Yanghao Li, Piotr Dollár, Ross Girshick")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input, BatchOptional = true)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output, Note = "The class token or the mean of the patches")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output, Note = "With Features set to all tokens")]
public partial class SelfSupervisedVisionTransformer<T> : NeuralNetworkBase<T>, IPatchEncoder<T>
{
    private readonly SelfSupervisedVisionTransformerOptions _options;

    // Computes with the layers of this network's own list.
    private VisionTower<T>? _tower;

    // Together they decide what a training step drops, so a loaded or copied network goes on with the same draws.
    private int _dropSeed;
    private long _dropDraws;

    /// <summary>Creates the network.</summary>
    /// <param name="options">The settings; null for MAE's ViT-Base/16.</param>
    public SelfSupervisedVisionTransformer(SelfSupervisedVisionTransformerOptions? options = null)
        : base(ArchitectureOf(options ??= new SelfSupervisedVisionTransformerOptions()), new MeanSquaredErrorLoss<T>())
    {
        _options = options;
        Options = _options;
        _dropSeed = options.Seed ?? RandomHelper.CreateSecureRandom().Next();
        InitializeLayers();
    }

    private static NeuralNetworkArchitecture<T> ArchitectureOf(SelfSupervisedVisionTransformerOptions options)
    {
        options.Validate();
        int tokens = options.Features == VisionTransformerFeatures.AllTokens
            ? 1 + options.ImageHeight / options.PatchSize * (options.ImageWidth / options.PatchSize)
            : 1;
        return new NeuralNetworkArchitecture<T>(InputType.ThreeDimensional, NeuralNetworkTaskType.Regression, NetworkComplexity.Deep,
            inputDepth: options.Channels, inputHeight: options.ImageHeight, inputWidth: options.ImageWidth,
            outputSize: tokens * options.EmbeddingDimension) { RandomSeed = options.Seed };
    }

    private int Rows => _options.ImageHeight / _options.PatchSize;
    private int Columns => _options.ImageWidth / _options.PatchSize;

    /// <inheritdoc />
    public int PatchSize => _options.PatchSize;

    /// <inheritdoc />
    public int Channels => _options.Channels;

    /// <inheritdoc />
    public int EmbeddingDimension => _options.EmbeddingDimension;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <summary>The shared vision transformer that computes this encoder.</summary>
    internal VisionTower<T> Tower => _tower ?? throw new InvalidOperationException("The encoder has no layers yet.");

    /// <inheritdoc />
    protected override void InitializeLayers()
    {
        // The base constructor may call this before the settings are there.
        if (_options is null) return;
        ClearLayers();
        var layers = new List<LayerBase<T>>();
        _tower = new VisionTower<T>(Engine, layers, Configuration);
        Layers.AddRange(layers);
        VisionTransformerInitialization.Draw(_tower, _options.UniformInitialization, Random);
    }

    private VisionTowerConfiguration Configuration => new()
    {
        ImageHeight = _options.ImageHeight,
        ImageWidth = _options.ImageWidth,
        PatchSize = _options.PatchSize,
        Channels = _options.Channels,
        Hidden = _options.EmbeddingDimension,
        Layers = _options.Depth,
        Heads = _options.Heads,
        Intermediate = (int)(_options.EmbeddingDimension * _options.FeedForwardRatio),
        NormEpsilon = _options.LayerNormEpsilon,
        Positions = _options.PositionEncoding == PatchPositionEncoding.Learned ? VisionPositions.ClassAndPatches : VisionPositions.None,
        PositionResize = VisionPositionResize.BicubicOffset,
        Dropout = _options.DropoutRate,
        AttentionDropout = _options.AttentionDropoutRate,
        DropPathRate = _options.DropPathRate,
        DropPathIncreases = true,
        Pooling = VisionPooling.None,
    };

    /// <inheritdoc />
    public Tensor<T> EmbedPatches(Tensor<T> images)
    {
        Guard.NotNull(images);
        if (images.Rank != 4 || images.Shape[1] != Channels)
            throw new ArgumentException($"Expected images [batch, {Channels}, height, width]; got [{string.Join(", ", images.Shape.ToArray())}].", nameof(images));
        if (images.Shape[2] % PatchSize != 0 || images.Shape[3] % PatchSize != 0)
            throw new ArgumentException($"An image of {images.Shape[2]} by {images.Shape[3]} pixels does not divide into patches of {PatchSize} pixels.", nameof(images));
        return Tower.EmbedPatches(images);
    }

    /// <inheritdoc />
    public Tensor<T> AddPositions(Tensor<T> tokens, int rows, int columns)
    {
        Guard.NotNull(tokens);
        return _options.PositionEncoding == PatchPositionEncoding.Learned
            ? Tower.AddPositions(tokens, rows, columns)
            : Engine.TensorAdd(tokens, Engine.TensorBroadcastTo(Engine.Reshape(
                ImagePatches.SineCosinePositions<T>(rows, columns, EmbeddingDimension), new[] { 1, rows * columns, EmbeddingDimension }), tokens.Shape.ToArray()));
    }

    /// <inheritdoc />
    public Tensor<T> EncodeTokens(Tensor<T> tokens)
    {
        Guard.NotNull(tokens);
        bool drops = IsTrainingMode && (_options.DropoutRate > 0 || _options.AttentionDropoutRate > 0 || _options.DropPathRate > 0);
        // Neither the positions nor the attention look at the grid here, so any subset of the patches passes as one row.
        return Tower.Encode(tokens, 1, tokens.Shape[1], new VisionTowerCall<T>
        {
            DropPath = drops ? RandomHelper.CreateSeededRandom(unchecked(_dropSeed * 31 + (int)_dropDraws++)) : null,
        }).Tokens;
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input) => Accelerate(input, () => Encode(input));

    /// <inheritdoc />
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Encode(input);

    private Tensor<T> Encode(Tensor<T> input)
    {
        Guard.NotNull(input);
        var images = input.Rank == 3
            ? Engine.Reshape(input, new[] { 1, input.Shape[0], input.Shape[1], input.Shape[2] })
            : input;
        var tokens = EmbedPatches(images);
        var output = EncodeTokens(AddPositions(tokens, images.Shape[2] / PatchSize, images.Shape[3] / PatchSize));
        int batch = output.Shape[0], count = output.Shape[1], width = output.Shape[2];
        return _options.Features switch
        {
            VisionTransformerFeatures.AllTokens => output,
            VisionTransformerFeatures.MeanOfPatches => Engine.ReduceMean(
                Engine.TensorSlice(output, new[] { 0, 1, 0 }, new[] { batch, count - 1, width }), new[] { 1 }, keepDims: false),
            _ => Engine.Reshape(Engine.TensorSlice(output, new[] { 0, 0, 0 }, new[] { batch, 1, width }), new[] { batch, width }),
        };
    }

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        Name = "SelfSupervisedVisionTransformer",
        FeatureCount = _options.Channels * _options.ImageHeight * _options.ImageWidth,
        Complexity = ParameterCount,
        Description = $"Vision transformer encoder with {_options.Depth} blocks and patches of {PatchSize} pixels",
        AdditionalInfo = new Dictionary<string, object>
        {
            ["EmbeddingDimension"] = EmbeddingDimension,
            ["Depth"] = _options.Depth,
            ["Heads"] = _options.Heads,
            ["PatchSize"] = PatchSize,
            ["PositionEncoding"] = _options.PositionEncoding.ToString(),
        },
    };
}

/// <summary>Draws the untrained weights the way MAE, or DINO and iBOT, do.</summary>
internal static class VisionTransformerInitialization
{
    /// <summary>Glorot's uniform distribution for projections, or a normal one of deviation 0.02; tokens and positions are always normal.</summary>
    internal static void Draw<T>(VisionTower<T> tower, bool uniform, Random random)
        => tower.LoadTorchWeights(TorchTensorSource.From((name, shape) =>
        {
            var values = new double[shape.Aggregate(1, (product, length) => product * length)];
            if (name.EndsWith(".bias", StringComparison.Ordinal)) return values;
            bool norm = name.Contains("norm"), projection = name.EndsWith(".weight", StringComparison.Ordinal);
            double limit = Math.Sqrt(6.0 / (shape[0] + (double)values.Length / shape[0]));
            for (int i = 0; i < values.Length; i++)
                values[i] = norm ? 1 : uniform && projection ? (2 * random.NextDouble() - 1) * limit : 0.02 * random.NextGaussian();
            return values;
        }), VisionTowerNames.Timm);

    /// <summary>The query, key and value projections of every block, which the official code clips as one tensor.</summary>
    internal static IEnumerable<IReadOnlyList<Tensor<T>>> JointProjections<T>(VisionTower<T> tower)
    {
        foreach (var block in tower.Blocks)
        {
            var parts = new[] { block.Query, block.Key, block.Value }.Cast<DenseLayer<T>>().ToList();
            yield return parts.Select(part => part.GetWeights()).ToList();
            yield return parts.Select(part => part.GetBiases()).ToList();
        }
    }
}

/// <summary>Cutting images into patches, and the positions of the patches.</summary>
internal static class ImagePatches
{
    /// <summary>
    /// Cuts images <c>[B, C, H, W]</c> into <c>[B, N, C * p * p]</c>, row by row. The values of a patch are ordered channel,
    /// row, column, or row, column, channel with <paramref name="channelsLast"/> (MAE's targets).
    /// </summary>
    internal static Tensor<T> Split<T>(Tensor<T> images, int size, bool channelsLast)
    {
        int batch = images.Shape[0], channels = images.Shape[1], height = images.Shape[2], width = images.Shape[3];
        if (height < size || width < size || height % size != 0 || width % size != 0)
            throw new ArgumentException($"An image of {height} by {width} pixels does not divide into patches of {size} pixels.", nameof(images));
        int rows = height / size, columns = width / size;
        var engine = AiDotNetEngine.Current;
        var blocks = engine.Reshape(images.Contiguous(), new[] { batch, channels, rows, size, columns, size });
        var ordered = engine.TensorPermute(blocks, channelsLast ? new[] { 0, 2, 4, 3, 5, 1 } : new[] { 0, 2, 4, 1, 3, 5 });
        return engine.Reshape(ordered.Contiguous(), new[] { batch, rows * columns, channels * size * size });
    }

    /// <summary>
    /// The fixed positions of MAE, <c>[rows * columns, width]</c>: the first half of a token describes the column, the second the
    /// row; each half is sines followed by cosines at frequencies 10000^(-k / (width / 4)).
    /// </summary>
    internal static Tensor<T> SineCosinePositions<T>(int rows, int columns, int width)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        int quarter = width / 4;
        var table = new Tensor<T>(new[] { rows * columns, width });
        var values = table.AsWritableSpan();
        for (int row = 0; row < rows; row++)
            for (int column = 0; column < columns; column++)
                for (int k = 0; k < quarter; k++)
                {
                    double frequency = Math.Pow(10000, -(double)k / quarter);
                    int start = (row * columns + column) * width + k;
                    values[start] = numOps.FromDouble(Math.Sin(column * frequency));
                    values[start + quarter] = numOps.FromDouble(Math.Cos(column * frequency));
                    values[start + 2 * quarter] = numOps.FromDouble(Math.Sin(row * frequency));
                    values[start + 3 * quarter] = numOps.FromDouble(Math.Cos(row * frequency));
                }

        return table;
    }

    /// <summary>Keys' cubic interpolation kernel.</summary>
    internal static double Cubic(double x, double a)
    {
        x = Math.Abs(x);
        if (x <= 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
        return x < 2 ? (((x - 5) * x + 8) * x - 4) * a : 0;
    }
}
