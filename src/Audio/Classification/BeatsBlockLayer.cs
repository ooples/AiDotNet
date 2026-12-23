using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.Audio.Classification;

/// <summary>
/// A transformer block of BEATs (Chen et al. 2023): attention with a gated relative position bias and a feed-forward network, each followed
/// by DeepNorm.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>Takes tokens <c>[B, N, C]</c> and the position bias <c>[heads, N, N]</c> that all blocks share. Each head's query decides how much of
/// the bias to use.</para>
/// <para><b>For Beginners:</b> Every patch of the spectrogram looks at every other patch. How far apart two patches are counts too, more
/// for some patches than for others.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class BeatsBlockLayer<T> : LayerBase<T>, IShapeContract
{
    private const int GateValues = 8;

    private readonly int _width;
    private readonly int _heads;
    private readonly int _hidden;
    private readonly int _blocks;
    private readonly double _dropoutRate;
    private readonly double _attentionDropoutRate;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _gateScale;
    // Query, key, value, output, gate, then the two of the feed-forward network.
    private readonly DenseLayer<T>[] _linear;
    private readonly LayerNormalizationLayer<T>[] _norms;
    // Of the attention's shares, of its output, then of the feed-forward network's.
    private readonly DropoutLayer<T>[] _dropout;

    /// <summary>Initializes the block.</summary>
    /// <param name="width">Features of a token.</param>
    /// <param name="heads">Attention heads.</param>
    /// <param name="hidden">Hidden units of the feed-forward network.</param>
    /// <param name="blocks">Blocks in the whole network, which DeepNorm depends on.</param>
    /// <param name="dropoutRate">Dropout of what the attention and the feed-forward network add.</param>
    /// <param name="attentionDropoutRate">Dropout of the attention's shares.</param>
    public BeatsBlockLayer([LayerState] int width, [LayerState] int heads, [LayerState] int hidden, [LayerState] int blocks,
        [LayerState] double dropoutRate, [LayerState] double attentionDropoutRate)
        : base(new[] { -1, width }, new[] { -1, width })
    {
        if (width <= 0) throw new ArgumentOutOfRangeException(nameof(width));
        if (heads <= 0 || width % heads != 0) throw new ArgumentException($"{heads} heads do not divide {width} features.", nameof(heads));
        if (hidden <= 0) throw new ArgumentOutOfRangeException(nameof(hidden));
        if (blocks <= 0) throw new ArgumentOutOfRangeException(nameof(blocks));
        _width = width;
        _heads = heads;
        _hidden = hidden;
        _blocks = blocks;
        _dropoutRate = dropoutRate;
        _attentionDropoutRate = attentionDropoutRate;

        var random = RandomSeed.HasValue
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();
        _linear = Sizes.Select(s => new DenseLayer<T>(s.Out, new IdentityActivation<T>() as IActivationFunction<T>, biasMode: BiasMode.Always)).ToArray();
        Draw(random);
        _norms = new[] { new LayerNormalizationLayer<T>(width, 1e-5), new LayerNormalizationLayer<T>(width, 1e-5) };
        _dropout = new[] { new DropoutLayer<T>(attentionDropoutRate), new DropoutLayer<T>(dropoutRate), new DropoutLayer<T>(dropoutRate) };
        _gateScale = Tensor<T>.CreateDefault(new[] { heads }, NumOps.One);
        RegisterTrainableParameter(_gateScale, PersistentTensorRole.Weights);
        NoteConstructorInitialization(Drawn);
    }

    private (int In, int Out, double Deviation)[] Sizes
    {
        get
        {
            // DeepNorm: Xavier, smaller for all that goes into the sums.
            double small = Math.Pow(8 * _blocks, -0.25);
            (int In, int Out, double Deviation) Xavier(int from, int to, double gain) => (from, to, gain * Math.Sqrt(2.0 / (from + to)));
            return
            [
                Xavier(_width, _width, 1), Xavier(_width, _width, 1), Xavier(_width, _width, small), Xavier(_width, _width, small),
                (_width / _heads, GateValues, 0.02), Xavier(_width, _hidden, small), Xavier(_hidden, _width, small),
            ];
        }
    }

    private Tensor<T>[] Drawn => _linear.SelectMany(layer => new[] { layer.GetWeights(), layer.GetBiases() }).ToArray();

    private void Draw(Random random)
    {
        double Normal() => Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());
        var sizes = Sizes;
        for (int i = 0; i < sizes.Length; i++)
        {
            double deviation = sizes[i].Deviation;
            TorchParameters.Linear(Engine, _linear[i], sizes[i].In, sizes[i].Out, () => deviation * Normal(), () => 0);
        }
    }

    /// <inheritdoc />
    /// <remarks>A layer that a caller built before the model existed starts again from the model's seed.</remarks>
    protected override void OnRandomSeedAssigned()
    {
        // The base constructor can assign a seed before there is anything to draw.
        if (_linear is null) return;
        var drawn = Drawn;
        if (TryBeginSeededReinitialization(drawn, out var random))
        {
            Draw(random);
            CompleteSeededReinitialization(drawn);
        }

        PropagateSeedToSubLayers();
    }

    internal IReadOnlyList<DenseLayer<T>> Linear => _linear;
    internal IReadOnlyList<LayerNormalizationLayer<T>> Norms => _norms;
    internal Tensor<T> GateScale => _gateScale;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public override bool RequiresMultipleInputs => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 3 ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
            new(TensorAxis.Features, AxisRelation.Same(TensorAxis.Features)),
        ];

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
        => throw new NotSupportedException("The block needs the tokens and the position bias.");

    /// <inheritdoc />
    protected override Tensor<T> ForwardTracedMany(params Tensor<T>[] inputs)
    {
        if (inputs.Length != 2) throw new ArgumentException("The block needs the tokens and the position bias.", nameof(inputs));
        Tensor<T> x = inputs[0], bias = inputs[1];
        if (x.Rank != 3 || x.Shape[2] != _width) throw new ArgumentException($"Expected [batch, tokens, {_width}], got [{string.Join(",", x.Shape.ToArray())}].", nameof(inputs));
        var kept = NumOps.FromDouble(Math.Pow(2 * _blocks, 0.25));
        x = _norms[0].Forward(Engine.TensorAdd(Engine.TensorMultiplyScalar(x, kept), _dropout[1].Forward(Attention(x, bias))));
        var hidden = AiDotNet.Helpers.ActivationHelper.ExactGelu(_linear[5].Forward(x), Engine);
        return _norms[1].Forward(Engine.TensorAdd(Engine.TensorMultiplyScalar(x, kept), _dropout[2].Forward(_linear[6].Forward(hidden))));
    }

    private Tensor<T> Attention(Tensor<T> x, Tensor<T> bias)
    {
        int batch = x.Shape[0], tokens = x.Shape[1], size = _width / _heads, rows = batch * _heads;
        Tensor<T> Heads(int linear) => Engine.Reshape(Engine.TensorPermute(Engine.Reshape(_linear[linear].Forward(x), new[] { batch, tokens, _heads, size }),
            new[] { 0, 2, 1, 3 }).Contiguous(), new[] { rows, tokens, size });
        Tensor<T> query = Heads(0), key = Heads(1), value = Heads(2);

        // Two gates per query and head: a (b c - 1) + 2.
        var gates = Engine.Reshape(_linear[4].Forward(Engine.Reshape(query, new[] { rows * tokens, size })), new[] { rows * tokens, 2, GateValues / 2 });
        gates = Engine.Sigmoid(Engine.ReduceSum(gates, new[] { 2 }, keepDims: false));
        Tensor<T> Gate(int which) => Engine.Reshape(Engine.TensorSlice(gates, new[] { 0, which }, new[] { rows * tokens, 1 }), new[] { batch, _heads, tokens });
        var scale = Engine.TensorBroadcastTo(Engine.Reshape(_gateScale, new[] { 1, _heads, 1 }), new[] { batch, _heads, tokens });
        var gate = Engine.TensorAddScalar(Engine.TensorMultiply(Gate(0), Engine.TensorAddScalar(Engine.TensorMultiply(Gate(1), scale), NumOps.FromDouble(-1))), NumOps.FromDouble(2));
        var gated = Engine.TensorMultiply(Engine.TensorBroadcastTo(Engine.Reshape(gate, new[] { rows, tokens, 1 }), new[] { rows, tokens, tokens }),
            batch == 1 ? bias : Engine.TensorTile(bias, new[] { batch, 1, 1 }));

        var scores = Engine.BatchMatMul(query, Engine.TensorPermute(key, new[] { 0, 2, 1 }).Contiguous());
        scores = Engine.TensorAdd(Engine.TensorMultiplyScalar(scores, NumOps.FromDouble(1 / Math.Sqrt(size))), gated);
        var mixed = Engine.BatchMatMul(_dropout[0].Forward(Engine.Softmax(scores, 2)), value);
        mixed = Engine.TensorPermute(Engine.Reshape(mixed, new[] { batch, _heads, tokens, size }), new[] { 0, 2, 1, 3 }).Contiguous();
        return _linear[3].Forward(Engine.Reshape(mixed, new[] { batch, tokens, _width }));
    }

    private IEnumerable<LayerBase<T>> Parts => _linear.Concat<LayerBase<T>>(_norms).Concat(_dropout);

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
        metadata["Width"] = _width.ToString(culture);
        metadata["Heads"] = _heads.ToString(culture);
        metadata["Hidden"] = _hidden.ToString(culture);
        metadata["Blocks"] = _blocks.ToString(culture);
        metadata["DropoutRate"] = _dropoutRate.ToString("R", culture);
        metadata["AttentionDropoutRate"] = _attentionDropoutRate.ToString("R", culture);
        return metadata;
    }
}
