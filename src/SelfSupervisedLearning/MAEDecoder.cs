using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>
/// The decoder of <see cref="MAE{T}"/>: narrows the encoder's tokens, puts a learned token in every hidden place, adds fixed
/// positions and predicts the pixels of every patch (He et al. 2022, section 3).
/// </summary>
[ModelMetadataExempt]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input, Note = "Encoded tokens, the class token first")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output, Note = "The pixel values of every patch")]
internal sealed partial class MAEDecoder<T> : NeuralNetworkBase<T>
{
    private readonly int _encoderWidth;
    private readonly int _width;
    private readonly int _depth;
    private readonly int _heads;
    private readonly double _feedForwardRatio;
    private readonly int _patchValues;

    // Computes with the layers of this network's own list.
    private VisionTower<T>? _tower;

    internal MAEDecoder(int encoderWidth, int width, int depth, int heads, double feedForwardRatio, int patchValues, int? seed = null)
        : base(new NeuralNetworkArchitecture<T>(InputType.TwoDimensional, NeuralNetworkTaskType.Regression, NetworkComplexity.Medium,
            inputHeight: 1, inputWidth: encoderWidth, outputSize: patchValues) { RandomSeed = seed }, new MeanSquaredErrorLoss<T>())
    {
        _encoderWidth = encoderWidth;
        _width = width;
        _depth = depth;
        _heads = heads;
        _feedForwardRatio = feedForwardRatio;
        _patchValues = patchValues;
        InitializeLayers();
    }

    public override bool SupportsTraining => true;

    /// <summary>The shared vision transformer, with the encoded tokens as its patches.</summary>
    internal VisionTower<T> Tower => _tower ?? throw new InvalidOperationException("The decoder has no layers yet.");
    private Tensor<T> MaskToken => (Tower.MaskToken ?? throw new InvalidOperationException("The decoder has no mask token."))
        .Forward(Tensor<T>.CreateDefault(new[] { 1, 1 }, NumOps.One));

    internal DenseLayer<T> Prediction => (DenseLayer<T>)Layers[^1];

    protected override void InitializeLayers()
    {
        // The base constructor may call this before the settings are there.
        if (_width == 0) return;
        ClearLayers();
        var layers = new List<LayerBase<T>>();
        _tower = new VisionTower<T>(Engine, layers, Configuration);
        Layers.AddRange(layers);
        VisionTransformerInitialization.Draw(_tower, uniform: true, Random);
        var prediction = new DenseLayer<T>(_patchValues, new IdentityActivation<T>() as IActivationFunction<T>, biasMode: BiasMode.Always);
        double limit = Math.Sqrt(6.0 / (_width + _patchValues));
        TorchParameters.Linear(Engine, prediction, _width, _patchValues, () => (2 * Random.NextDouble() - 1) * limit, () => 0);
        Layers.Add(prediction);
    }

    private VisionTowerConfiguration Configuration => new()
    {
        ImageHeight = 1,
        ImageWidth = 1,
        PatchSize = 1,
        Channels = _encoderWidth,
        Hidden = _width,
        Layers = _depth,
        Heads = _heads,
        Intermediate = (int)(_width * _feedForwardRatio),
        ClassToken = false,
        MaskToken = true,
        Positions = VisionPositions.None,
        Pooling = VisionPooling.None,
    };

    /// <summary>Predicts all patches, <c>[B, rows * columns, values]</c>.</summary>
    /// <param name="encoded">The encoder's output, <c>[B, 1 + visible, E]</c>, the class token first.</param>
    /// <param name="visible">The patches that were encoded, in their order, per sample.</param>
    /// <param name="rows">Rows of patches in the image.</param>
    /// <param name="columns">Columns of patches in the image.</param>
    internal Tensor<T> Reconstruct(Tensor<T> encoded, int[][] visible, int rows, int columns)
    {
        int batch = encoded.Shape[0], tokens = encoded.Shape[1], patches = rows * columns;
        var narrowed = Tower.PatchEmbedding.Forward(Engine.Reshape(encoded, new[] { batch * tokens, _encoderWidth }));

        // Every place of the full sequence reads its row of the encoded tokens, or the mask token behind them.
        var source = Engine.TensorConcatenate(new[] { narrowed, MaskToken }, axis: 0);
        var places = new int[batch * (patches + 1)];
        for (int b = 0; b < batch; b++)
        {
            var row = places.AsSpan(b * (patches + 1), patches + 1);
            row.Fill(batch * tokens);
            row[0] = b * tokens;
            for (int i = 0; i < visible[b].Length; i++) row[1 + visible[b][i]] = b * tokens + 1 + i;
        }

        var sequence = Engine.Reshape(Engine.TensorIndexSelect(source, new Tensor<int>(places, new[] { places.Length }), 0),
            new[] { batch, patches + 1, _width });

        // The class token's position is zero.
        var positions = Engine.TensorConcatenate(new[]
        {
            new Tensor<T>(new[] { 1, _width }), ImagePatches.SineCosinePositions<T>(rows, columns, _width),
        }, axis: 0);
        sequence = Engine.TensorAdd(sequence, Engine.Reshape(positions, new[] { 1, patches + 1, _width }));
        sequence = Tower.Encode(sequence, 1, patches + 1).Tokens;
        sequence = Engine.Reshape(Prediction.Forward(Engine.Reshape(sequence, new[] { batch * (patches + 1), _width })), new[] { batch, patches + 1, _patchValues });
        return Engine.TensorSlice(sequence, new[] { 0, 1, 0 }, new[] { batch, patches, _patchValues });
    }

    protected override Tensor<T> PredictCore(Tensor<T> input) => ForwardForTraining(input);

    /// <summary>Encoded tokens of images without hidden patches; the patches count as one row.</summary>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        int patches = input.Shape[1] - 1;
        var all = Enumerable.Range(0, patches).ToArray();
        return Reconstruct(input, Enumerable.Repeat(all, input.Shape[0]).ToArray(), 1, patches);
    }

    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        Name = "MAEDecoder",
        Complexity = ParameterCount,
        Description = $"Decoder of a masked autoencoder with {_depth} blocks",
    };
}
