using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.ComputerVision.Segmentation;
using AiDotNet.Enums;
using AiDotNet.Exceptions;
using AiDotNet.Helpers;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LossFunctions;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Implements the Vision Transformer (ViT) architecture for image classification tasks.
/// </summary>
/// <typeparam name="T">The numeric type used for computations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// The Vision Transformer applies transformer architecture, originally designed for natural language processing,
/// to computer vision tasks. It divides images into fixed-size patches, linearly embeds them, adds positional
/// embeddings, and processes the sequence through transformer encoder layers.
/// </para>
/// <para>
/// <b>For Beginners:</b> The Vision Transformer (ViT) is a modern approach to understanding images using transformers.
///
/// Unlike traditional neural networks that process images pixel by pixel or with sliding windows (convolutions),
/// ViT treats an image like a sentence of words:
/// - First, it cuts the image into small square patches (like breaking a sentence into words)
/// - Each patch gets converted to a numerical representation (like word embeddings)
/// - Position information is added so the model knows where each patch came from
/// - A special classification token is added to gather information about the whole image
/// - Transformer layers process all patches together, learning relationships between them
/// - Finally, the classification token's output is used to predict the image class
///
/// This approach has been very successful and often outperforms traditional convolutional neural networks,
/// especially when trained on large datasets.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Published ViT-B/16 weights, with a new final layer for 10 classes of your own.
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(
///     inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
///     inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 10);
/// var network = new VisionTransformer&lt;float&gt;(architecture, 224, 224, 3, patchSize: 16, numClasses: 10,
///     options: new VisionTransformerOptions { WeightsFile = "vit_b_16.pth", LoadClassifier = false });
/// var result = await new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(network)
///     .ConfigureDataLoader(new InMemoryDataLoader&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;(images, labels))
///     .BuildAsync();
/// var scores = result.Predict(images);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale", "https://arxiv.org/abs/2010.11929", Year = 2021, Authors = "Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly, Jakob Uszkoreit, Neil Houlsby")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 3e-3, Beta1 = 0.9, Beta2 = 0.999, WeightDecay = 0.3, ReferenceBatchSize = 4096,
                Epochs = 300, WarmupSteps = 10000, Schedule = LearningRateSchedulerType.CosineAnnealing, MaxGradientNorm = 1,
                Source = "Dosovitskiy et al. 2021, Sec. 4.1 and Table 3 (ViT-B/16 on ImageNet): Adam with betas 0.9 and 0.999, batch 4096, base rate 3e-3, cosine decay after 10k steps of linear warm-up, weight decay 0.3, 300 epochs, gradients clipped at norm 1. The decay is decoupled and reaches every parameter, as in torchvision's recipe for the same settings.")]
public partial class VisionTransformer<T> : ImageClassifierNetworkBase<T>
{
    private readonly VisionTransformerOptions _options;

    /// <summary>The optimizer that <c>Train</c> uses.</summary>
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    private readonly int _patchSize;
    private readonly int _imageHeight;
    private readonly int _imageWidth;
    private readonly int _channels;
    private readonly int _numClasses;

    /// <summary>The learned token whose final state is classified, <c>[width]</c>.</summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T> _clsToken;

    /// <summary>One learned vector per position, <c>[patches + 1, width]</c>; the class token's is first.</summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T> _positionalEmbeddings;

    /// <summary>
    /// Creates ViT-Base with 16x16 patches for 224x224 color images and 1000 classes.
    /// </summary>
    public VisionTransformer()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.ThreeDimensional,
            taskType: Enums.NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 224, inputWidth: 224, inputDepth: 3,
            outputSize: 1000),
            imageHeight: 224, imageWidth: 224, channels: 3, patchSize: 16, numClasses: 1000)
    {
    }

    /// <summary>
    /// Creates a Vision Transformer.
    /// </summary>
    /// <param name="architecture">The network's input and output. With layers of its own, the first one makes the patches and
    /// the last one, a dense layer, classifies the class token.</param>
    /// <param name="imageHeight">The images' height; divisible by <paramref name="patchSize"/>.</param>
    /// <param name="imageWidth">The images' width; divisible by <paramref name="patchSize"/>.</param>
    /// <param name="channels">The images' channels.</param>
    /// <param name="patchSize">The height and width of a patch.</param>
    /// <param name="numClasses">The number of classes.</param>
    /// <param name="lossFunction">The loss; null for cross-entropy.</param>
    /// <param name="options">The network's settings; null for ViT-Base.</param>
    /// <param name="optimizer">The optimizer; null for the paper's training recipe.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Smaller patches see finer detail and take longer: halving the patch size makes four times
    /// as many patches.</para>
    /// </remarks>
    public VisionTransformer(
        NeuralNetworkArchitecture<T> architecture,
        int imageHeight,
        int imageWidth,
        int channels,
        int patchSize,
        int numClasses,
        ILossFunction<T>? lossFunction = null,
        VisionTransformerOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, lossFunction ?? DefaultLoss(architecture), (options ??= new VisionTransformerOptions()).MaxGradNorm)
    {
        _options = new VisionTransformerOptions(options);
        _options.Validate();
        Options = _options;

        static int Positive(int value, string name) => value > 0
            ? value
            : throw new ArgumentOutOfRangeException(name, value, "The value must be greater than 0.");
        _imageHeight = Positive(imageHeight, nameof(imageHeight));
        _imageWidth = Positive(imageWidth, nameof(imageWidth));
        _channels = Positive(channels, nameof(channels));
        _patchSize = Positive(patchSize, nameof(patchSize));
        _numClasses = Positive(numClasses, nameof(numClasses));
        if (imageHeight % patchSize != 0)
            throw new ArgumentException($"Image height ({imageHeight}) must be divisible by patch size ({patchSize}).", nameof(imageHeight));
        if (imageWidth % patchSize != 0)
            throw new ArgumentException($"Image width ({imageWidth}) must be divisible by patch size ({patchSize}).", nameof(imageWidth));
        if (!architecture.GetInputShape().SequenceEqual(ImageShape) || architecture.OutputSize != numClasses)
            throw new ArgumentException(
                $"The architecture describes [{string.Join(", ", architecture.GetInputShape())}] images and {architecture.OutputSize} outputs, " +
                $"not [{string.Join(", ", ImageShape)}] images and {numClasses} classes.", nameof(architecture));

        int width = _options.HiddenDim;
        _clsToken = new Tensor<T>(new[] { width });
        _positionalEmbeddings = new Tensor<T>(new[] { Rows * Columns + 1, width });
        if (_options.WeightsFile is null)
            TorchParameters.Gaussian<T>(RandomHelper.CreateSeededRandom(unchecked((_options.Seed ?? 42) - 1)), _positionalEmbeddings.Length, 0.02)
                .AsSpan().CopyTo(_positionalEmbeddings.AsWritableSpan());

        _optimizer = optimizer ?? PublishedRecipe();

        InitializeLayers();

        // The head and the loss must agree: logits for the logits loss, probabilities for a probability loss.
        ClassificationHeadContract.Validate(HeadEmitsProbabilities(Layers[^1]), LossFunction, nameof(lossFunction));
    }

    private int Rows => _imageHeight / _patchSize;

    private int Columns => _imageWidth / _patchSize;

    private static ILossFunction<T> DefaultLoss(NeuralNetworkArchitecture<T> architecture)
        => architecture?.Layers is { Count: > 0 } layers && HeadEmitsProbabilities(layers[^1])
            ? new CategoricalCrossEntropyLoss<T>()
            : new CrossEntropyWithLogitsLoss<T>();

    private static bool HeadEmitsProbabilities(ILayer<T> head)
    {
        if (head is not LayerBase<T> layer)
            return false;
        object? activation = (object?)layer.VectorActivation ?? layer.ScalarActivation;
        return activation switch
        {
            null or IdentityActivation<T> => false,
            SoftmaxActivation<T> => true,
            _ => throw new ArgumentException(
                $"The classification head's activation must be identity (logits) or softmax, not {activation.GetType().Name}.")
        };
    }

    private protected override ImageClassifierOptions Settings => _options;

    private protected override int ClassCount => _numClasses;

    private protected override int[] ImageShape => new[] { _channels, _imageHeight, _imageWidth };

    private protected override string ClassifierName => "heads.head.";

    // ViT-Base has 86 million weights: they are drawn when they are needed, not in the constructor.
    private protected override bool StartsOnFirstUse => true;

    private protected override bool DecaysEveryParameter => true;

    private protected override IEnumerable<ILayer<T>> BuildLayers() =>
        LayerHelper<T>.CreateVisionTransformerLayers(_options, _channels, _patchSize, _numClasses);

    /// <inheritdoc/>
    protected override void ValidateCustomLayers(List<ILayer<T>> layers)
    {
        if (layers.Count < 2 || layers[^1] is not DenseLayer<T>)
            throw new ArgumentException("The first layer must make the patches, and the last one must be a dense layer that classifies the class token.");
    }

    // Only the final layer is ever started here, after a checkpoint was loaded without it: at 0, as torchvision does.
    private protected override void Start(Random random, string name, int[] shape, Span<double> values) => values.Clear();

    /// <inheritdoc/>
    private protected override Tensor<T> Compute(Tensor<T> images)
    {
        if (images.Shape[2] != _imageHeight || images.Shape[3] != _imageWidth)
            throw new TensorShapeMismatchException(
                $"The network has positions for {_imageHeight}x{_imageWidth} images, not {images.Shape[2]}x{images.Shape[3]}.");
        int batch = images.Shape[0], width = _options.HiddenDim;

        // Eq. 1. Views of the parameters, so gradients reach them.
        var token = Engine.TensorBroadcastTo(Engine.Reshape(_clsToken, new[] { 1, 1, width }), new[] { batch, 1, width });
        var current = Engine.TensorAdd(
            Engine.TensorConcatenate(new[] { token, Layers[0].Forward(images) }, axis: 1),
            Engine.Reshape(_positionalEmbeddings, new[] { 1, _positionalEmbeddings.Shape[0], width }));

        // The final layer normalization and dense layers treat every token alone, so only the class token goes through them.
        int head = Layers.Count - 1;
        while (head > 1 && Layers[head - 1] is LayerNormalizationLayer<T> or DenseLayer<T>) head--;
        for (int i = 1; i < head; i++) current = Layers[i].Forward(current);
        current = Engine.Reshape(Engine.TensorSlice(current, new[] { 0, 0, 0 }, new[] { batch, 1, width }), new[] { batch, width });
        for (int i = head; i < Layers.Count; i++) current = Layers[i].Forward(current);
        return Engine.Reshape(current, new[] { batch, _numClasses });
    }

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        EnsureLayerRandomSeedsWired();
        return Forward(input);
    }

    // ---- torchvision's names ----

    /// <summary>torchvision's published files still have the feed-forward layers' older names.</summary>
    private protected override string? PublishedName(string name) =>
        name.Contains(".mlp.0.") ? name.Replace(".mlp.0.", ".mlp.linear_1.")
        : name.Contains(".mlp.3.") ? name.Replace(".mlp.3.", ".mlp.linear_2.")
        : null;

    private protected override void ReadWeights(TorchTensorSource source)
    {
        int width = _options.HiddenDim;
        var patches = ((LayerBase<T>)Layers[0]).GetTrainableParameters();
        source.CopyTransposedTo("conv_proj.weight", new[] { width, _channels, _patchSize, _patchSize }, width, _channels * _patchSize * _patchSize, patches[0]);
        source.CopyTo("conv_proj.bias", new[] { width }, patches[1]);
        source.CopyTo("class_token", new[] { 1, 1, width }, _clsToken);
        ReadPositions(source);
        foreach (var tensor in new[] { patches[0], patches[1], _clsToken, _positionalEmbeddings }) Engine.InvalidatePersistentTensor(tensor);

        int number = 0;
        foreach (var block in Layers.OfType<TransformerEncoderBlock<T>>())
        {
            string name = $"encoder.layers.encoder_layer_{number++}.";
            TorchParameters.LayerNorm(Engine, (LayerNormalizationLayer<T>)block.Norm1Layer, source, name + "ln_1.weight", name + "ln_1.bias");
            ReadAttention(source, (MultiHeadAttentionLayer<T>)block.AttentionLayer, name + "self_attention.");
            TorchParameters.LayerNorm(Engine, (LayerNormalizationLayer<T>)block.Norm2Layer, source, name + "ln_2.weight", name + "ln_2.bias");
            ReadLinear(source, block.FfnUpLayer, name + "mlp.0.");
            ReadLinear(source, block.FfnDownLayer, name + "mlp.3.");
        }
        TorchParameters.LayerNorm(Engine, Layers.OfType<LayerNormalizationLayer<T>>().Single(), source, "encoder.ln.weight", "encoder.ln.bias");
        if (_options.RepresentationSize is not null) ReadLinear(source, Layers[^2], "heads.pre_logits.");
        ReadLinear(source, Layers[^1], "heads.head.");
    }

    // nn.MultiheadAttention stacks the query, key and value weights in one [3 width, width] matrix.
    private void ReadAttention(TorchTensorSource source, MultiHeadAttentionLayer<T> attention, string name)
    {
        int width = _options.HiddenDim;
        var stacked = source.Read(name + "in_proj_weight", new[] { 3 * width, width });
        var bias = source.Read(name + "in_proj_bias", new[] { 3 * width });
        var part = new double[width * width];
        void Matrix(int index, Tensor<T> target)
        {
            for (int output = 0; output < width; output++)
                for (int input = 0; input < width; input++)
                    part[input * width + output] = stacked[(index * width + output) * width + input];
            Write(part, target);
        }
        void Vector(int index, Tensor<T>? target) => Write(new ReadOnlySpan<double>(bias, index * width, width),
            target ?? throw new InvalidOperationException("The attention has no bias to load."));
        Matrix(0, attention.GetQueryWeights());
        Matrix(1, attention.GetKeyWeights());
        Matrix(2, attention.GetValueWeights());
        // The keys' bias changes no output, so the layer has none.
        Vector(0, attention.GetQueryBias());
        Vector(2, attention.GetValueBias());
        source.CopyTransposedTo(name + "out_proj.weight", width, width, attention.GetOutputWeights());
        source.CopyTo(name + "out_proj.bias", new[] { width }, attention.GetOutputBias());
        Engine.InvalidatePersistentTensor(attention.GetOutputWeights());
        Engine.InvalidatePersistentTensor(attention.GetOutputBias());
    }

    private void Write(ReadOnlySpan<double> values, Tensor<T> target)
    {
        ConversionsHelper.FromDoubles<T>(values, target.AsWritableSpan());
        target.IncrementVersion();
        Engine.InvalidatePersistentTensor(target);
    }

    // A checkpoint for another image size has another number of positions. Section 3.2: they are interpolated.
    private void ReadPositions(TorchTensorSource source)
    {
        const string name = "encoder.pos_embedding";
        int width = _options.HiddenDim, count = Rows * Columns + 1;
        var stored = source.ShapeOf(name);
        if (stored is not { Length: 3 } || stored[2] != width || (stored[1] == count && (Rows == Columns || Side(count) is null)))
        {
            source.CopyTo(name, new[] { 1, count, width }, _positionalEmbeddings);
            return;
        }
        int positions = checked((int)stored[1]);
        if (Side(positions) is null)
            throw new System.IO.InvalidDataException($"The checkpoint has {positions - 1} patch positions, which is no square grid, so they can't be fitted to {Rows}x{Columns}.");
        Write(ResizePositions(source.Read(name, new[] { 1, positions, width }), width, Rows, Columns), _positionalEmbeddings);
    }

    // The side of a square grid with this many positions, one of them the class token's.
    private static int? Side(int positions)
    {
        int side = (int)Math.Round(Math.Sqrt(positions - 1));
        return side > 0 && side * side == positions - 1 ? side : null;
    }

    /// <summary>Fits the positions of a square grid to another grid, as torchvision's <c>interpolate_embeddings</c> does:
    /// bicubic with aligned corners. The class token's position stays.</summary>
    internal static double[] ResizePositions(double[] stored, int width, int rows, int columns)
    {
        int side = Side(stored.Length / width) ?? throw new ArgumentException("The positions must form a square grid.", nameof(stored));
        var vertical = SpatialResampling.Bicubic(side, rows, alignCorners: true);
        var horizontal = SpatialResampling.Bicubic(side, columns, alignCorners: true);
        var resized = new double[(rows * columns + 1) * width];
        Array.Copy(stored, resized, width);
        for (int row = 0; row < rows; row++)
            for (int column = 0; column < columns; column++)
                for (int i = 0; i < side; i++)
                    for (int j = 0; j < side; j++)
                    {
                        double weight = vertical[row, i] * horizontal[column, j];
                        if (weight == 0) continue;
                        int from = (i * side + j + 1) * width, to = (row * columns + column + 1) * width;
                        for (int k = 0; k < width; k++) resized[to + k] += weight * stored[from + k];
                    }
        return resized;
    }

    /// <summary>
    /// Describes the network: its size, its patches and its images.
    /// </summary>
    /// <returns>The description.</returns>
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        Name = "VisionTransformer",
        FeatureCount = _imageHeight * _imageWidth * _channels,
        Complexity = ParameterCount,
        Description = $"Vision Transformer with {_options.NumLayers} layers, {_options.NumHeads} attention heads, and {Rows * Columns} patches",
        AdditionalInfo = new Dictionary<string, object>
        {
            { "ImageHeight", _imageHeight },
            { "ImageWidth", _imageWidth },
            { "Channels", _channels },
            { "PatchSize", _patchSize },
            { "NumClasses", _numClasses },
            { "HiddenDim", _options.HiddenDim },
            { "NumLayers", _options.NumLayers },
            { "NumHeads", _options.NumHeads },
            { "MlpDim", _options.MlpDim },
            { "NumPatches", Rows * Columns }
        },
        ModelDataProvider = () => SerializeForMetadata()
    };
}
