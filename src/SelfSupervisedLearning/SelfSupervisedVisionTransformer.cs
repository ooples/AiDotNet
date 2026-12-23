using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.LossFunctions;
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
public partial class SelfSupervisedVisionTransformer<T> : NeuralNetworkBase<T>, IPatchEncoder<T>
{
    private readonly SelfSupervisedVisionTransformerOptions _options;

    [TrainableParameter]
    private Tensor<T> _classToken;

    // Learned positions of the class token and of every patch; the fixed ones are calculated.
    [TrainableParameter(Optional = true)]
    private Tensor<T>? _positions;

    /// <summary>Creates the network.</summary>
    /// <param name="options">The settings; null for MAE's ViT-Base/16.</param>
    public SelfSupervisedVisionTransformer(SelfSupervisedVisionTransformerOptions? options = null)
        : base(ArchitectureOf(options ??= new SelfSupervisedVisionTransformerOptions()), new MeanSquaredErrorLoss<T>())
    {
        _options = options;
        Options = _options;
        _classToken = new Tensor<T>(new[] { 1, 1, options.EmbeddingDimension });
        if (options.PositionEncoding == PatchPositionEncoding.Learned)
            _positions = new Tensor<T>(new[] { 1, 1 + Rows * Columns, options.EmbeddingDimension });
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

    internal DenseLayer<T> PatchProjection => (DenseLayer<T>)Layers[0];
    internal IEnumerable<PreNormTransformerBlockLayer<T>> Blocks => Layers.OfType<PreNormTransformerBlockLayer<T>>();
    internal LayerNormalizationLayer<T> FinalNormalization => (LayerNormalizationLayer<T>)Layers[^1];
    internal Tensor<T> ClassToken => _classToken;
    internal Tensor<T>? LearnedPositions => _positions;

    /// <inheritdoc />
    protected override void InitializeLayers()
    {
        // The base constructor may call this before the settings are there.
        if (_options is null) return;
        ClearLayers();
        int width = _options.EmbeddingDimension;
        var projection = new DenseLayer<T>(width, new IdentityActivation<T>() as IActivationFunction<T>, biasMode: BiasMode.Always);
        VisionTransformerInitialization.Linear(Engine, projection, _options.Channels * PatchSize * PatchSize, width,
            _options.UniformInitialization, Random);
        Layers.Add(projection);
        for (int i = 0; i < _options.Depth; i++)
        {
            double dropPath = _options.Depth > 1 ? _options.DropPathRate * i / (_options.Depth - 1) : 0;
            Layers.Add(new PreNormTransformerBlockLayer<T>(width, _options.Heads, (int)(width * _options.FeedForwardRatio),
                _options.DropoutRate, _options.AttentionDropoutRate, dropPath, _options.LayerNormEpsilon, _options.UniformInitialization));
        }

        Layers.Add(new LayerNormalizationLayer<T>(width, _options.LayerNormEpsilon));
        VisionTransformerInitialization.Normal(_classToken, Random);
        if (_positions is not null) VisionTransformerInitialization.Normal(_positions, Random);
    }

    /// <inheritdoc />
    public Tensor<T> EmbedPatches(Tensor<T> images)
    {
        Guard.NotNull(images);
        if (images.Rank != 4 || images.Shape[1] != Channels)
            throw new ArgumentException($"Expected images [batch, {Channels}, height, width]; got [{string.Join(", ", images.Shape.ToArray())}].", nameof(images));
        return PatchProjection.Forward(ImagePatches.Split(images, PatchSize, channelsLast: false));
    }

    /// <inheritdoc />
    public Tensor<T> AddPositions(Tensor<T> tokens, int rows, int columns)
    {
        Guard.NotNull(tokens);
        int width = EmbeddingDimension;
        if (_positions is null)
            return Engine.TensorAdd(tokens, Engine.Reshape(
                ImagePatches.SineCosinePositions<T>(rows, columns, width), new[] { 1, rows * columns, width }));

        var table = Engine.TensorSlice(_positions, new[] { 0, 1, 0 }, new[] { 1, Rows * Columns, width });
        if (rows != Rows || columns != Columns)
            table = Engine.Reshape(Engine.TensorMatMul(
                ImagePatches.BicubicTableResize<T>(Rows, Columns, rows, columns),
                Engine.Reshape(table, new[] { Rows * Columns, width })), new[] { 1, rows * columns, width });
        return Engine.TensorAdd(tokens, table);
    }

    /// <inheritdoc />
    public Tensor<T> EncodeTokens(Tensor<T> tokens)
    {
        Guard.NotNull(tokens);
        int batch = tokens.Shape[0], width = EmbeddingDimension;
        var first = _positions is null
            ? _classToken
            : Engine.TensorAdd(_classToken, Engine.TensorSlice(_positions, new[] { 0, 0, 0 }, new[] { 1, 1, width }));
        var sequence = Engine.TensorConcatenate(
            new[] { Engine.TensorBroadcastTo(first, new[] { batch, 1, width }), tokens }, axis: 1);
        for (int i = 1; i < Layers.Count; i++) sequence = Layers[i].Forward(sequence);
        return sequence;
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

/// <summary>Starting weights of vision transformers.</summary>
internal static class VisionTransformerInitialization
{
    /// <summary>Draws a linear layer's weights from Glorot's uniform or a normal (0.02) distribution; its bias is zero.</summary>
    internal static void Linear<T>(IEngine engine, DenseLayer<T> layer, int inputs, int outputs, bool uniform, Random random)
    {
        double limit = Math.Sqrt(6.0 / (inputs + outputs));
        TorchParameters.Linear(engine, layer, inputs, outputs,
            uniform ? () => (2 * random.NextDouble() - 1) * limit : () => 0.02 * random.NextGaussian(), () => 0);
    }

    /// <summary>Fills a tensor from a normal distribution with standard deviation 0.02.</summary>
    internal static void Normal<T>(Tensor<T> tensor, Random random)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var values = tensor.AsWritableSpan();
        for (int i = 0; i < values.Length; i++) values[i] = numOps.FromDouble(0.02 * random.NextGaussian());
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

    /// <summary>
    /// The matrix <c>[toRows * toColumns, fromRows * fromColumns]</c> that resizes a table of positions as DINO does: PyTorch's
    /// bicubic interpolation with 0.1 added to the wanted size.
    /// </summary>
    internal static Tensor<T> BicubicTableResize<T>(int fromRows, int fromColumns, int toRows, int toColumns)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var alongRows = Weights(fromRows, toRows);
        var alongColumns = Weights(fromColumns, toColumns);
        var matrix = new Tensor<T>(new[] { toRows * toColumns, fromRows * fromColumns });
        var values = matrix.AsWritableSpan();
        for (int i = 0; i < toRows; i++)
            for (int j = 0; j < toColumns; j++)
                for (int r = 0; r < fromRows; r++)
                    for (int c = 0; c < fromColumns; c++)
                        values[(i * toColumns + j) * fromRows * fromColumns + r * fromColumns + c] =
                            numOps.FromDouble(alongRows[i, r] * alongColumns[j, c]);
        return matrix;
    }

    private static double[,] Weights(int from, int to)
    {
        var weights = new double[to, from];
        double scale = from / (to + 0.1);
        for (int i = 0; i < to; i++)
        {
            double centre = (i + 0.5) * scale - 0.5;
            int start = (int)Math.Floor(centre);
            for (int k = -1; k <= 2; k++)
            {
                int source = Math.Min(from - 1, Math.Max(0, start + k));
                weights[i, source] += Cubic(centre - (start + k), -0.75);
            }
        }

        return weights;
    }

    /// <summary>Keys' cubic interpolation kernel.</summary>
    internal static double Cubic(double x, double a)
    {
        x = Math.Abs(x);
        if (x <= 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
        return x < 2 ? (((x - 5) * x + 8) * x - 4) * a : 0;
    }
}
