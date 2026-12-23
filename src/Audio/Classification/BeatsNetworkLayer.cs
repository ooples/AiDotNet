using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Audio.Foundations;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.Audio.Classification;

/// <summary>
/// BEATs' encoder with its classifier (Chen et al. 2023, Sec. 3): scaled filterbanks <c>[B, 1, T, F]</c> to every event's score in the clip,
/// <c>[B, classes]</c>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>The spectrogram is cut into square patches. A convolution along them tells where they are, and transformer blocks compare them. A
/// linear layer scores the events in every patch, and the clip's score is the mean.</para>
/// <para><b>For Beginners:</b> The model treats a sound like a picture cut into tiles, and reads the tiles like the words of a sentence.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class BeatsNetworkLayer<T> : LayerBase<T>, IShapeContract
{
    // The position embedding of the released models.
    private const int PositionKernel = 128;
    private const int PositionGroups = 16;
    private const int PositionBuckets = 320;
    private const int FarthestPosition = 800;

    private readonly int _patch;
    private readonly int _stride;
    private readonly int _patchWidth;
    private readonly int _width;
    private readonly int _blockCount;
    private readonly int _heads;
    private readonly int _hidden;
    private readonly int _classes;
    private readonly double _dropoutRate;
    private readonly double _attentionDropoutRate;
    private readonly double _layerDropRate;
    private readonly double _gradientDecay;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _patches;
    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _positions;
    private readonly Wav2Vec2PositionalConvLayer<T>[] _positionConvolution;
    // Of the patches, then of the first block's input.
    private readonly LayerNormalizationLayer<T>[] _norms;
    // From a patch to a token, then from a token to the events.
    private readonly DenseLayer<T>[] _linear;
    private readonly BeatsBlockLayer<T>[] _blocks;
    private readonly DropoutLayer<T>[] _dropout;
    private Random _random;

    /// <summary>Initializes the network.</summary>
    /// <param name="patch">Frames and mel bands of a patch.</param>
    /// <param name="stride">Frames and mel bands from one patch to the next.</param>
    /// <param name="patchWidth">Features of a patch.</param>
    /// <param name="width">Features of a token.</param>
    /// <param name="blocks">Transformer blocks.</param>
    /// <param name="heads">Attention heads.</param>
    /// <param name="hidden">Hidden units of the feed-forward networks.</param>
    /// <param name="classes">Events.</param>
    /// <param name="dropoutRate">Dropout of the first block's input and of what each block adds.</param>
    /// <param name="attentionDropoutRate">Dropout of the attention's shares.</param>
    /// <param name="layerDropRate">How often training skips a block.</param>
    /// <param name="gradientDecay">What each block passes on of the gradient, so that early blocks learn more slowly.</param>
    public BeatsNetworkLayer([LayerState] int patch, [LayerState] int stride, [LayerState] int patchWidth, [LayerState] int width,
        [LayerState] int blocks, [LayerState] int heads, [LayerState] int hidden, [LayerState] int classes, [LayerState] double dropoutRate,
        [LayerState] double attentionDropoutRate, [LayerState] double layerDropRate, [LayerState] double gradientDecay)
        : base(new[] { 1, -1, -1 }, new[] { classes })
    {
        if (patch <= 0) throw new ArgumentOutOfRangeException(nameof(patch));
        if (stride <= 0) throw new ArgumentOutOfRangeException(nameof(stride));
        if (patchWidth <= 0) throw new ArgumentOutOfRangeException(nameof(patchWidth));
        if (width <= 0 || width % PositionGroups != 0) throw new ArgumentException($"The position embedding needs a multiple of {PositionGroups} features.", nameof(width));
        if (blocks <= 0) throw new ArgumentOutOfRangeException(nameof(blocks));
        if (classes <= 0) throw new ArgumentOutOfRangeException(nameof(classes));
        if (!(layerDropRate >= 0 && layerDropRate < 1)) throw new ArgumentOutOfRangeException(nameof(layerDropRate));
        if (!(gradientDecay > 0 && gradientDecay <= 1)) throw new ArgumentOutOfRangeException(nameof(gradientDecay));
        _patch = patch;
        _stride = stride;
        _patchWidth = patchWidth;
        _width = width;
        _blockCount = blocks;
        _heads = heads;
        _hidden = hidden;
        _classes = classes;
        _dropoutRate = dropoutRate;
        _attentionDropoutRate = attentionDropoutRate;
        _layerDropRate = layerDropRate;
        _gradientDecay = gradientDecay;

        _random = RandomSeed.HasValue
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();
        _patches = new Tensor<T>(new[] { patchWidth, 1, patch, patch });
        _positions = new Tensor<T>(new[] { PositionBuckets, heads });
        _positionConvolution = new[] { new Wav2Vec2PositionalConvLayer<T>(width, PositionKernel, PositionGroups) };
        _norms = new[] { new LayerNormalizationLayer<T>(patchWidth, 1e-5), new LayerNormalizationLayer<T>(width, 1e-5) };
        _linear = new[] { width, classes }.Select(outputs => new DenseLayer<T>(outputs, new IdentityActivation<T>() as IActivationFunction<T>, biasMode: BiasMode.Always)).ToArray();
        Draw(_random);
        _blocks = Enumerable.Range(0, blocks).Select(_ => new BeatsBlockLayer<T>(width, heads, hidden, blocks, dropoutRate, attentionDropoutRate)).ToArray();
        _dropout = new[] { new DropoutLayer<T>(dropoutRate), new DropoutLayer<T>(dropoutRate) };
        RegisterTrainableParameter(_patches, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_positions, PersistentTensorRole.Weights);
        NoteConstructorInitialization(Drawn);
    }

    private Tensor<T>[] Drawn => new[] { _patches, _positions }.Concat(_linear.SelectMany(layer => new[] { layer.GetWeights(), layer.GetBiases() })).ToArray();

    private void Draw(Random random)
    {
        double Even() => (2 * random.NextDouble()) - 1;
        double Normal() => Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());
        void Fill(Tensor<T> tensor, Func<double> draw, double scale)
        {
            var values = new double[tensor.Length];
            for (int i = 0; i < values.Length; i++) values[i] = scale * draw();
            new Tensor<double>(values, tensor.Shape.ToArray()).Cast<T>().AsSpan().CopyTo(tensor.AsWritableSpan());
            Engine.InvalidatePersistentTensor(tensor);
        }

        Fill(_patches, Even, 1.0 / _patch);
        Fill(_positions, Normal, 0.02);
        for (int i = 0; i < _linear.Length; i++)
        {
            int inputs = i == 0 ? _patchWidth : _width;
            double bound = 1 / Math.Sqrt(inputs);
            TorchParameters.Linear(Engine, _linear[i], inputs, i == 0 ? _width : _classes, () => bound * Even(), () => bound * Even());
        }
    }

    /// <inheritdoc />
    /// <remarks>A layer that a caller built before the model existed starts again from the model's seed.</remarks>
    protected override void OnRandomSeedAssigned()
    {
        // The base constructor can assign a seed before there is anything to draw.
        if (_linear is null || RandomSeed is not int seed) return;
        var drawn = Drawn;
        if (TryBeginSeededReinitialization(drawn, out var random))
        {
            Draw(random);
            CompleteSeededReinitialization(drawn);
        }
        _random = random ?? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        PropagateSeedToSubLayers();
    }

    internal Tensor<T> Patches => _patches;
    internal Tensor<T> Positions => _positions;
    internal Wav2Vec2PositionalConvLayer<T> PositionConvolution => _positionConvolution[0];
    internal IReadOnlyList<LayerNormalizationLayer<T>> Norms => _norms;
    internal IReadOnlyList<DenseLayer<T>> Linear => _linear;
    internal IReadOnlyList<BeatsBlockLayer<T>> Blocks => _blocks;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 4 ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Features, AxisRelation.Fixed(_classes)),
        ];

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 4 || input.Shape[1] != 1 || input.Shape[2] < _patch || input.Shape[3] < _patch)
            throw new ArgumentException($"Expected [batch, 1, time, frequency] with at least one patch of {_patch} by {_patch}, got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        var x = Engine.Conv2D(input, _patches, new[] { _stride, _stride }, new[] { 0, 0 }, new[] { 1, 1 });
        int batch = x.Shape[0], tokens = x.Shape[2] * x.Shape[3];
        x = Engine.TensorPermute(Engine.Reshape(x, new[] { batch, _patchWidth, tokens }), new[] { 0, 2, 1 }).Contiguous();
        x = _linear[0].Forward(_norms[0].Forward(x));
        x = Engine.TensorAdd(x, AiDotNet.Helpers.ActivationHelper.ExactGelu(PositionConvolution.Forward(x), Engine));
        x = _dropout[0].Forward(_norms[1].Forward(x));

        var bias = PositionBias(tokens);
        foreach (var block in _blocks)
        {
            if (IsTrainingMode && _gradientDecay < 1)
                x = Engine.TensorAdd(Engine.TensorMultiplyScalar(x, NumOps.FromDouble(_gradientDecay)), Engine.TensorMultiplyScalar(Engine.StopGradient(x), NumOps.FromDouble(1 - _gradientDecay)));
            if (IsTrainingMode && _layerDropRate > 0)
                x = AiDotNet.Training.CompiledStepRandom<T>.Gated(Engine, AiDotNet.Training.CompiledStepRandom<T>.KeepGate(_random, _layerDropRate), block.Forward(x, bias), x);
            else
                x = block.Forward(x, bias);
        }

        return Engine.ReduceMean(_linear[1].Forward(_dropout[1].Forward(x)), new[] { 1 }, keepDims: false);
    }

    /// <summary>What every head adds for every distance between two tokens, <c>[heads, N, N]</c>.</summary>
    private Tensor<T> PositionBias(int tokens)
    {
        var buckets = new int[tokens * tokens];
        for (int i = 0; i < tokens; i++)
            for (int j = 0; j < tokens; j++)
                buckets[(i * tokens) + j] = WavLmNetwork<T>.RelativeBucket(j - i, PositionBuckets, FarthestPosition);
        var values = Engine.TensorIndexSelect(_positions, new Tensor<int>(new[] { buckets.Length }, new Vector<int>(buckets)), 0);
        return Engine.Reshape(Engine.TensorTranspose(values).Contiguous(), new[] { _heads, tokens, tokens });
    }

    private IEnumerable<LayerBase<T>> Parts => _positionConvolution.Concat<LayerBase<T>>(_norms).Concat(_linear).Concat(_blocks).Concat(_dropout);

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        foreach (var layer in Parts) layer.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var layer in Parts) layer.ResetState();
    }

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        try
        {
            if (disposing) AiDotNet.Helpers.DisposeOnceGuard.DisposeAll(Parts, GetType().Name);
        }
        finally
        {
            base.Dispose(disposing);
        }
    }

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var metadata = base.GetMetadata();
        metadata["Patch"] = _patch.ToString(culture);
        metadata["Stride"] = _stride.ToString(culture);
        metadata["PatchWidth"] = _patchWidth.ToString(culture);
        metadata["Width"] = _width.ToString(culture);
        metadata["Blocks"] = _blockCount.ToString(culture);
        metadata["Heads"] = _heads.ToString(culture);
        metadata["Hidden"] = _hidden.ToString(culture);
        metadata["Classes"] = _classes.ToString(culture);
        metadata["DropoutRate"] = _dropoutRate.ToString("R", culture);
        metadata["AttentionDropoutRate"] = _attentionDropoutRate.ToString("R", culture);
        metadata["LayerDropRate"] = _layerDropRate.ToString("R", culture);
        metadata["GradientDecay"] = _gradientDecay.ToString("R", culture);
        return metadata;
    }
}
