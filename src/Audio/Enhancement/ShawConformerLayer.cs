using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.Enhancement;

/// <summary>
/// CMGAN's conformer block (Cao et al. 2022, Sec. 2.1.2) over <c>[B, L, C]</c>: half a feed-forward network, self-attention with
/// learned relative positions (Shaw et al. 2018), a convolution module and the other half, each in a residual branch.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Attention relates distant parts of the sound, and the convolution looks at close neighbors. The
/// block needs both, because speech has slow patterns such as intonation and fast ones such as consonants.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class ShawConformerLayer<T> : LayerBase<T>, IShapeContract
{
    /// <summary>Positions further apart than this share an embedding.</summary>
    internal const int MaxDistance = 512;

    /// <summary>Attention scores computed at once, at most, unless one sequence alone needs more.</summary>
    internal long MostScores { get; set; } = 1L << 26;

    private readonly int _channels;
    private readonly int _heads;
    private readonly int _kernelSize;
    private readonly double _dropoutRate;
    private readonly int _headDim;

    private readonly LayerNormalizationLayer<T>[] _norms;
    // The first network's two layers, then the second's.
    [SubLayerInput("1, 1, _channels")]
    private readonly DenseLayer<T> _expandFirst;
    [SubLayerInput("1, 1, 4 * _channels")]
    private readonly DenseLayer<T> _reduceFirst;
    [SubLayerInput("1, 1, _channels")]
    private readonly DenseLayer<T> _expandLast;
    [SubLayerInput("1, 1, 4 * _channels")]
    private readonly DenseLayer<T> _reduceLast;
    [SubLayerInput("1, 1, _channels")]
    private readonly DenseLayer<T> _query;
    [SubLayerInput("1, 1, _channels")]
    private readonly DenseLayer<T> _keyValue;
    [SubLayerInput("1, 1, _heads * _headDim")]
    private readonly DenseLayer<T> _attentionOut;
    [SubLayerInput("1, 1, _channels")]
    private readonly DenseLayer<T> _convolutionIn;
    private readonly DepthwiseConv1DLayer<T> _depthwise;
    private readonly BatchNormalizationLayer<T> _batchNorm;
    [SubLayerInput("1, 1, 2 * _channels")]
    private readonly DenseLayer<T> _convolutionOut;
    private readonly DropoutLayer<T>[] _dropout;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _positions;

    /// <summary>Initializes the block.</summary>
    /// <param name="channels">Channels in and out.</param>
    /// <param name="heads">Attention heads, which share the channels.</param>
    /// <param name="kernelSize">Odd width of the depthwise convolution.</param>
    /// <param name="dropoutRate">Dropout in the feed-forward networks and after attention.</param>
    public ShawConformerLayer([LayerState] int channels, [LayerState] int heads, [LayerState] int kernelSize, [LayerState] double dropoutRate)
        : base(new[] { -1, channels }, new[] { -1, channels })
    {
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels));
        if (heads <= 0 || heads > channels) throw new ArgumentOutOfRangeException(nameof(heads));
        if (kernelSize <= 0 || kernelSize % 2 == 0) throw new ArgumentOutOfRangeException(nameof(kernelSize), "The kernel must span an odd number of positions.");
        _channels = channels;
        _heads = heads;
        _kernelSize = kernelSize;
        _dropoutRate = dropoutRate;
        _headDim = channels / heads;

        DenseLayer<T> Linear(int outputs, bool bias = true)
            => new(outputs, new IdentityActivation<T>() as IActivationFunction<T>, biasMode: bias ? BiasMode.Always : BiasMode.Never);
        _norms = Enumerable.Range(0, 5).Select(_ => new LayerNormalizationLayer<T>(channels, 1e-5)).ToArray();
        _expandFirst = Linear(4 * channels);
        _reduceFirst = Linear(channels);
        _expandLast = Linear(4 * channels);
        _reduceLast = Linear(channels);
        _query = Linear(heads * _headDim, bias: false);
        _keyValue = Linear(2 * heads * _headDim, bias: false);
        _attentionOut = Linear(channels);
        _convolutionIn = Linear(4 * channels);
        _depthwise = new DepthwiseConv1DLayer<T>(2 * channels, kernelSize);
        _batchNorm = new BatchNormalizationLayer<T>(2 * channels, epsilon: 1e-5, momentum: 0.9) { Layout = BatchNormDataLayout.ChannelsFirst };
        _convolutionOut = Linear(channels);
        _dropout = Enumerable.Range(0, 5).Select(_ => new DropoutLayer<T>(dropoutRate)).ToArray();

        var random = RandomSeed.HasValue
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();
        var positions = new double[((2 * MaxDistance) + 1) * _headDim];
        AiDotNet.Helpers.SeededNoiseTensors.WriteStandardNormal<double>(positions, random);
        _positions = new Tensor<double>(positions, new[] { (2 * MaxDistance) + 1, _headDim }).Cast<T>();
        RegisterTrainableParameter(_positions, PersistentTensorRole.Weights);
    }

    internal IReadOnlyList<LayerNormalizationLayer<T>> Norms => _norms;
    /// <summary>In the order of the forward pass.</summary>
    internal IReadOnlyList<DenseLayer<T>> Linears =>
        [_expandFirst, _reduceFirst, _query, _keyValue, _attentionOut, _convolutionIn, _convolutionOut, _expandLast, _reduceLast];
    internal DepthwiseConv1DLayer<T> Depthwise => _depthwise;
    internal BatchNormalizationLayer<T> BatchNorm => _batchNorm;
    internal Tensor<T> Positions => _positions;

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
        if (input.Rank != 3 || input.Shape[2] != _channels)
            throw new ArgumentException($"Expected [batch, length, {_channels}], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        var x = Engine.TensorAdd(input, FeedForward(_norms[0].Forward(input), _expandFirst, _reduceFirst, 0));
        x = Engine.TensorAdd(x, _dropout[2].Forward(Attend(_norms[1].Forward(x))));
        x = Engine.TensorAdd(x, Convolve(_norms[2].Forward(x)));
        x = Engine.TensorAdd(x, FeedForward(_norms[3].Forward(x), _expandLast, _reduceLast, 3));
        return _norms[4].Forward(x);
    }

    private Tensor<T> Swish(Tensor<T> x) => Engine.TensorMultiply(x, Engine.Sigmoid(x));

    private Tensor<T> FeedForward(Tensor<T> x, DenseLayer<T> expand, DenseLayer<T> reduce, int dropout)
        => Engine.TensorMultiplyScalar(
            _dropout[dropout + 1].Forward(reduce.Forward(_dropout[dropout].Forward(Swish(expand.Forward(x))))), NumOps.FromDouble(0.5));

    private Tensor<T> Attend(Tensor<T> x)
    {
        int batch = x.Shape[0], length = x.Shape[1], width = _heads * _headDim, rows = batch * _heads;
        // Every pair of positions has a score for each head: a long recording's sequences go through a few at a time.
        int most = (int)Math.Max(1, MostScores / ((long)length * length * _heads));
        if (batch > most)
        {
            return Engine.TensorConcatenate(Enumerable.Range(0, (batch + most - 1) / most).Select(i => Attend(Engine.TensorSlice(
                x, new[] { i * most, 0, 0 }, new[] { Math.Min(most, batch - (i * most)), length, _channels }))).ToArray(), 0);
        }

        Tensor<T> Heads(Tensor<T> all) => Engine.Reshape(
            Engine.TensorPermute(Engine.Reshape(all, new[] { batch, length, _heads, _headDim }), new[] { 0, 2, 1, 3 }).Contiguous(),
            new[] { rows, length, _headDim });
        var both = _keyValue.Forward(x);
        Tensor<T> Half(int start) => Engine.TensorSlice(both, new[] { 0, 0, start }, new[] { batch, length, width });
        Tensor<T> queries = Heads(_query.Forward(x)), keys = Heads(Half(0)), values = Heads(Half(width));

        // How well each query fits the keys, and the distances to them.
        var scores = Engine.TensorBatchMatMul(queries, Engine.TensorPermute(keys, new[] { 0, 2, 1 }).Contiguous());
        var distances = new int[length * length];
        for (int i = 0; i < distances.Length; i++)
            distances[i] = Math.Max(-MaxDistance, Math.Min(MaxDistance, (i / length) - (i % length))) + MaxDistance;
        var embedded = Engine.Reshape(Engine.TensorIndexSelect(_positions, new Tensor<int>(new[] { distances.Length }, new Vector<int>(distances)), 0),
            new[] { length, length, _headDim });
        var fit = Engine.TensorBatchMatMul(Engine.TensorPermute(queries, new[] { 1, 0, 2 }).Contiguous(),
            Engine.TensorPermute(embedded, new[] { 0, 2, 1 }).Contiguous());   // [L, rows, L]
        scores = Engine.TensorAdd(scores, Engine.TensorPermute(fit, new[] { 1, 0, 2 }).Contiguous());
        var weights = Engine.Softmax(Engine.TensorMultiplyScalar(scores, NumOps.FromDouble(1 / Math.Sqrt(_headDim))), -1);

        var attended = Engine.Reshape(Engine.TensorBatchMatMul(weights, values), new[] { batch, _heads, length, _headDim });
        return _attentionOut.Forward(Engine.Reshape(Engine.TensorPermute(attended, new[] { 0, 2, 1, 3 }).Contiguous(), new[] { batch, length, width }));
    }

    private Tensor<T> Convolve(Tensor<T> x)
    {
        var half = new[] { x.Shape[0], x.Shape[1], 2 * _channels };
        var h = _convolutionIn.Forward(x);
        h = Engine.TensorMultiply(Engine.TensorSlice(h, new[] { 0, 0, 0 }, half), Engine.Sigmoid(Engine.TensorSlice(h, new[] { 0, 0, half[2] }, half)));
        h = _batchNorm.Forward(_depthwise.Forward(Engine.TensorPermute(h, new[] { 0, 2, 1 }).Contiguous()));
        return _convolutionOut.Forward(Engine.TensorPermute(Swish(h), new[] { 0, 2, 1 }).Contiguous());
    }

    internal IEnumerable<LayerBase<T>> WeightedLayers()
        => ((IEnumerable<LayerBase<T>>)_norms).Concat(Linears).Append(_depthwise).Append(_batchNorm);

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        foreach (var layer in WeightedLayers().Concat(_dropout)) layer.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var layer in WeightedLayers().Concat(_dropout)) layer.ResetState();
    }

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var metadata = base.GetMetadata();
        metadata["Channels"] = _channels.ToString(culture);
        metadata["Heads"] = _heads.ToString(culture);
        metadata["KernelSize"] = _kernelSize.ToString(culture);
        metadata["DropoutRate"] = _dropoutRate.ToString("R", culture);
        return metadata;
    }
}
