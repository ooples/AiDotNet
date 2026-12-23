using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.SelfSupervisedLearning;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// A vision transformer block: attention and a feed-forward network, each applied to the layer-normalized tokens and added to
/// them (Dosovitskiy et al. 2020).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>Takes and gives tokens <c>[B, N, C]</c>. Training can leave a branch out for some samples (drop path).</para>
/// <para><b>For Beginners:</b> Every patch looks at every other patch and takes over what it needs.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class PreNormTransformerBlockLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _width;
    private readonly int _heads;
    private readonly int _hidden;
    private readonly double _dropoutRate;
    private readonly double _attentionDropoutRate;
    private readonly double _dropPathRate;
    private readonly double _layerNormEpsilon;
    private readonly bool _uniformInitialization;

    // Query, key and value in one, output, then the two of the feed-forward network.
    private readonly DenseLayer<T>[] _linear;
    private readonly LayerNormalizationLayer<T>[] _norms;
    // Of the attention's shares, then of its output and the feed-forward network.
    private readonly DropoutLayer<T>[] _dropout;
    private Random _random;

    /// <summary>Initializes the block.</summary>
    /// <param name="width">Features of a token.</param>
    /// <param name="heads">Attention heads.</param>
    /// <param name="hidden">Hidden units of the feed-forward network.</param>
    /// <param name="dropoutRate">Dropout of the attention's output and of the feed-forward network.</param>
    /// <param name="attentionDropoutRate">Dropout of the attention's shares.</param>
    /// <param name="dropPathRate">How often training leaves a branch out for a sample.</param>
    /// <param name="layerNormEpsilon">Value added to the variance in the layer normalizations.</param>
    /// <param name="uniformInitialization">Whether the weights start from Glorot's uniform distribution (MAE) instead of a normal one
    /// with standard deviation 0.02 (DINO).</param>
    public PreNormTransformerBlockLayer([LayerState] int width, [LayerState] int heads, [LayerState] int hidden, [LayerState] double dropoutRate,
        [LayerState] double attentionDropoutRate, [LayerState] double dropPathRate, [LayerState] double layerNormEpsilon,
        [LayerState] bool uniformInitialization)
        : base(new[] { -1, width }, new[] { -1, width })
    {
        if (width <= 0) throw new ArgumentOutOfRangeException(nameof(width));
        if (heads <= 0 || width % heads != 0) throw new ArgumentException($"{heads} heads do not divide {width} features.", nameof(heads));
        if (hidden <= 0) throw new ArgumentOutOfRangeException(nameof(hidden));
        if (!(dropPathRate >= 0 && dropPathRate < 1)) throw new ArgumentOutOfRangeException(nameof(dropPathRate));
        _width = width;
        _heads = heads;
        _hidden = hidden;
        _dropoutRate = dropoutRate;
        _attentionDropoutRate = attentionDropoutRate;
        _dropPathRate = dropPathRate;
        _layerNormEpsilon = layerNormEpsilon;
        _uniformInitialization = uniformInitialization;

        _random = RandomSeed.HasValue
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();
        _linear = Sizes.Select(s => new DenseLayer<T>(s.Out, new IdentityActivation<T>() as IActivationFunction<T>, biasMode: BiasMode.Always)).ToArray();
        Draw(_random);
        _norms = new[] { new LayerNormalizationLayer<T>(width, layerNormEpsilon), new LayerNormalizationLayer<T>(width, layerNormEpsilon) };
        _dropout = new[] { new DropoutLayer<T>(attentionDropoutRate), new DropoutLayer<T>(dropoutRate) };
        NoteConstructorInitialization(Drawn);
    }

    private (int In, int Out)[] Sizes => [(_width, 3 * _width), (_width, _width), (_width, _hidden), (_hidden, _width)];

    private Tensor<T>[] Drawn => _linear.SelectMany(layer => new[] { layer.GetWeights(), layer.GetBiases() }).ToArray();

    private void Draw(Random random)
    {
        foreach (var (layer, size) in _linear.Zip(Sizes, (layer, size) => (layer, size)))
            VisionTransformerInitialization.Linear(Engine, layer, size.In, size.Out, _uniformInitialization, random);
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

    internal IReadOnlyList<DenseLayer<T>> Linear => _linear;
    internal IReadOnlyList<LayerNormalizationLayer<T>> Norms => _norms;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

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
    {
        if (input.Rank != 3 || input.Shape[2] != _width) throw new ArgumentException($"Expected [batch, tokens, {_width}], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        var x = Engine.TensorAdd(input, SometimesLeftOut(Attention(_norms[0].Forward(input))));
        var hidden = _dropout[1].Forward(AiDotNet.Helpers.ActivationHelper.ExactGelu(_linear[2].Forward(_norms[1].Forward(x)), Engine));
        return Engine.TensorAdd(x, SometimesLeftOut(_dropout[1].Forward(_linear[3].Forward(hidden))));
    }

    private Tensor<T> SometimesLeftOut(Tensor<T> branch)
    {
        if (!IsTrainingMode || _dropPathRate <= 0) return branch;
        var kept = AiDotNet.Training.CompiledStepRandom<T>.InvertedDropoutMask(new[] { branch.Shape[0], 1, 1 }, _random, _dropPathRate);
        return Engine.TensorMultiply(branch, Engine.TensorBroadcastTo(kept, branch._shape));
    }

    private Tensor<T> Attention(Tensor<T> x)
    {
        int batch = x.Shape[0], tokens = x.Shape[1], size = _width / _heads, rows = batch * _heads;
        var all = Engine.TensorPermute(Engine.Reshape(_linear[0].Forward(x), new[] { batch, tokens, 3, _heads, size }), new[] { 2, 0, 3, 1, 4 }).Contiguous();
        Tensor<T> Part(int part) => Engine.Reshape(Engine.TensorSlice(all, new[] { part, 0, 0, 0, 0 }, new[] { 1, batch, _heads, tokens, size }), new[] { rows, tokens, size });
        var scores = Engine.BatchMatMul(Engine.TensorMultiplyScalar(Part(0), NumOps.FromDouble(1 / Math.Sqrt(size))), Engine.TensorPermute(Part(1), new[] { 0, 2, 1 }).Contiguous());
        var mixed = Engine.BatchMatMul(_dropout[0].Forward(Engine.Softmax(scores, 2)), Part(2));
        mixed = Engine.TensorPermute(Engine.Reshape(mixed, new[] { batch, _heads, tokens, size }), new[] { 0, 2, 1, 3 }).Contiguous();
        return _dropout[1].Forward(_linear[1].Forward(Engine.Reshape(mixed, new[] { batch, tokens, _width })));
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
        metadata["DropoutRate"] = _dropoutRate.ToString("R", culture);
        metadata["AttentionDropoutRate"] = _attentionDropoutRate.ToString("R", culture);
        metadata["DropPathRate"] = _dropPathRate.ToString("R", culture);
        metadata["LayerNormEpsilon"] = _layerNormEpsilon.ToString("R", culture);
        metadata["UniformInitialization"] = _uniformInitialization.ToString(culture);
        return metadata;
    }
}
