using System.Collections.Concurrent;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.Foundations;

/// <summary>
/// Multi-head self-attention with Transformer-XL relative positions (Dai et al. 2019, section 3.3) over <c>[B, L, C]</c> or
/// <c>[L, C]</c>, as NeMo's <c>RelPositionMultiHeadAttention</c> and ESPnet's <c>RelPositionMultiHeadedAttention</c> compute it.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Scores are <c>((q + u) kᵀ + rel_shift((q + v) pᵀ)) / √d_k</c>: u and v are learned biases per head (one pair per layer,
/// starting at zero as in NeMo), and p is a bias-free projection of the sinusoidal encoding of the relative positions
/// L − 1 down to −(L − 1). Query i and key j meet at relative position i − j. Dropout applies to the attention weights.
/// </para>
/// <para>
/// A chunk size limits each position to its own chunk and a number of chunks before it (NeMo's <c>chunked_limited</c> context),
/// and causal attention to itself and the positions before it.
/// </para>
/// <para><b>For Beginners:</b> Attention lets every moment of a recording look at every other one. Here how strongly two moments
/// attract each other also depends on how far apart they are, whatever their place in the recording.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, BatchOptional = true, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, BatchOptional = true, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class RelativePositionAttentionLayer<T> : LayerBase<T>, IShapeContract
{
    // Per width, the encoding of the longest range of positions asked for so far; shorter ranges are its middle rows.
    private static readonly ConcurrentDictionary<int, T[]> Encodings = new();

    private readonly int _channels;
    private readonly int _heads;
    private readonly double _dropoutRate;
    private readonly int _chunkSize;
    private readonly int _leftChunks;
    private readonly bool _causal;
    private readonly int _headDim;

    [SubLayerInput("1, 1, _channels")]
    private readonly DenseLayer<T> _query;
    [SubLayerInput("1, 1, _channels")]
    private readonly DenseLayer<T> _key;
    [SubLayerInput("1, 1, _channels")]
    private readonly DenseLayer<T> _value;
    [SubLayerInput("1, 1, _channels")]
    private readonly DenseLayer<T> _output;
    [SubLayerInput("1, 1, _channels")]
    private readonly DenseLayer<T> _position;
    private readonly DropoutLayer<T> _dropout;

    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _contentBias;
    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _positionBias;

    /// <summary>Initializes the layer.</summary>
    /// <param name="channels">Channels in and out.</param>
    /// <param name="heads">Attention heads, which divide the channels.</param>
    /// <param name="dropoutRate">Dropout on the attention weights.</param>
    /// <param name="chunkSize">Positions per attention chunk; zero attends over the whole sequence.</param>
    /// <param name="leftChunks">Chunks before its own that a position also attends to.</param>
    /// <param name="causal">Whether a position attends only to itself and earlier ones.</param>
    public RelativePositionAttentionLayer([LayerState] int channels, [LayerState] int heads, [LayerState] double dropoutRate = 0.0,
        [LayerState] int chunkSize = 0, [LayerState] int leftChunks = 0, [LayerState] bool causal = false)
        : base(new[] { -1, channels }, new[] { -1, channels })
    {
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels));
        if (heads <= 0 || channels % heads != 0) throw new ArgumentException($"Heads ({heads}) must divide the channels ({channels}).", nameof(heads));
        if (chunkSize < 0) throw new ArgumentOutOfRangeException(nameof(chunkSize));
        if (leftChunks < 0) throw new ArgumentOutOfRangeException(nameof(leftChunks));
        _channels = channels;
        _heads = heads;
        _dropoutRate = dropoutRate;
        _chunkSize = chunkSize;
        _leftChunks = leftChunks;
        _causal = causal;
        _headDim = channels / heads;

        DenseLayer<T> Linear(BiasMode bias) => new(channels, new IdentityActivation<T>() as IActivationFunction<T>,
            new TorchDefaultInitializationStrategy<T>(), bias);
        _query = Linear(BiasMode.Always);
        _key = Linear(BiasMode.Always);
        _value = Linear(BiasMode.Always);
        _output = Linear(BiasMode.Always);
        _position = Linear(BiasMode.Never);
        _dropout = new DropoutLayer<T>(dropoutRate);
        _contentBias = new Tensor<T>(new[] { heads, _headDim });
        _positionBias = new Tensor<T>(new[] { heads, _headDim });
        RegisterTrainableParameter(_contentBias, PersistentTensorRole.Biases);
        RegisterTrainableParameter(_positionBias, PersistentTensorRole.Biases);
    }

    /// <summary>The query, key, value, output and position projections (NeMo's <c>linear_q</c>, <c>linear_k</c>,
    /// <c>linear_v</c>, <c>linear_out</c> and <c>linear_pos</c>).</summary>
    internal IReadOnlyList<DenseLayer<T>> Linears => [_query, _key, _value, _output, _position];

    /// <summary>NeMo's <c>pos_bias_u</c>.</summary>
    internal Tensor<T> ContentBias => _contentBias;

    /// <summary>NeMo's <c>pos_bias_v</c>.</summary>
    internal Tensor<T> PositionBias => _positionBias;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => inputRank switch
    {
        2 => [new(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)), new(TensorAxis.Features, AxisRelation.Same(TensorAxis.Features))],
        3 =>
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
            new(TensorAxis.Features, AxisRelation.Same(TensorAxis.Features)),
        ],
        _ => null,
    };

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank is not (2 or 3) || input.Shape[input.Rank - 1] != _channels)
            throw new ArgumentException($"Expected [length, {_channels}] or [batch, length, {_channels}], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        if (input.Rank == 2)
        {
            int steps = input.Shape[0];
            return Engine.Reshape(Attend(Engine.Reshape(input, new[] { 1, steps, _channels })), new[] { steps, _channels });
        }
        return Attend(input);
    }

    private Tensor<T> Attend(Tensor<T> x)
    {
        int batch = x.Shape[0], length = x.Shape[1], rows = _heads * batch, span = (2 * length) - 1;

        // [B, L, C] to [H, B, L, d], with a head's bias added when it has one.
        Tensor<T> Split(Tensor<T> all, Tensor<T>? bias)
        {
            var heads = Engine.Reshape(all, new[] { batch, length, _heads, _headDim });
            if (bias is not null) heads = Engine.TensorAdd(heads, Engine.Reshape(bias, new[] { 1, 1, _heads, _headDim }));
            return Engine.TensorPermute(heads, new[] { 2, 0, 1, 3 }).Contiguous();
        }
        var each = new[] { rows, length, _headDim };
        var query = _query.Forward(x);
        var keys = Engine.Reshape(Split(_key.Forward(x), null), each);
        var values = Engine.Reshape(Split(_value.Forward(x), null), each);

        // Content scores [H B, L, L].
        var scores = Engine.TensorBatchMatMul(Engine.Reshape(Split(query, _contentBias), each), Engine.TensorPermute(keys, new[] { 0, 2, 1 }).Contiguous());

        // Position scores: every query against every relative position, then rel_shift lines position i - j up with key j.
        var positions = Engine.Reshape(_position.Forward(Encoding(length)), new[] { span, _heads, _headDim });
        var fit = Engine.TensorBatchMatMul(Engine.Reshape(Split(query, _positionBias), new[] { _heads, batch * length, _headDim }),
            Engine.TensorPermute(positions, new[] { 1, 2, 0 }).Contiguous());
        scores = Engine.TensorAdd(scores, RelativeShift(Engine.Reshape(fit, new[] { rows, length, span }), rows, length));

        scores = Engine.TensorMultiplyScalar(scores, NumOps.FromDouble(1 / Math.Sqrt(_headDim)));
        if (_chunkSize > 0 || _causal) scores = Engine.TensorAdd(scores, Mask(length));
        var weights = _dropout.Forward(Engine.Softmax(scores, -1));
        var attended = Engine.Reshape(Engine.TensorBatchMatMul(weights, values), new[] { _heads, batch, length, _headDim });
        return _output.Forward(Engine.Reshape(Engine.TensorPermute(attended, new[] { 1, 2, 0, 3 }).Contiguous(), new[] { batch, length, _channels }));
    }

    // Transformer-XL's rel_shift: key j of query i is at length - 1 - i + j, one place further left in each row. Read from
    // length - 1 on in rows one shorter, every query's keys start at 0. Transformer-XL pads a column to the same end, which
    // cost more here than the rest of the attention.
    private Tensor<T> RelativeShift(Tensor<T> scores, int rows, int length)
    {
        if (length == 1) return scores;
        int span = (2 * length) - 1;
        var aligned = Engine.TensorSlice(Engine.Reshape(scores, new[] { rows, length * span }), new[] { 0, length - 1 }, new[] { rows, length * (span - 1) });
        return Engine.TensorSlice(Engine.Reshape(aligned.Contiguous(), new[] { rows, length, span - 1 }), new[] { 0, 0, 0 }, new[] { rows, length, length }).Contiguous();
    }

    // 0 where query i may attend to key j, negative infinity elsewhere: [1, L, L].
    private Tensor<T> Mask(int length)
    {
        var mask = new T[length * length];
        mask.AsSpan().Fill(NumOps.FromDouble(double.NegativeInfinity));
        for (int i = 0; i < length; i++)
        {
            int chunk = _chunkSize > 0 ? i / _chunkSize : 0;
            int start = _chunkSize > 0 ? Math.Max(0, chunk - _leftChunks) * _chunkSize : 0;
            int end = _causal ? i + 1 : Math.Min(length, (chunk + 1) * _chunkSize);
            mask.AsSpan((i * length) + start, end - start).Fill(NumOps.Zero);
        }
        return new Tensor<T>(mask, new[] { 1, length, length });
    }

    /// <summary>The sinusoidal encoding <c>[1, 2L - 1, C]</c> of the relative positions L - 1 down to -(L - 1): sines in the even
    /// channels and cosines in the odd ones.</summary>
    internal Tensor<T> Encoding(int length)
    {
        int size = ((2 * length) - 1) * _channels;
        if (!Encodings.TryGetValue(_channels, out var longest) || longest.Length < size)
        {
            longest = BuildEncoding(length, _channels);
            var built = longest;
            Encodings.AddOrUpdate(_channels, built, (_, current) => current.Length >= built.Length ? current : built);
        }
        var values = new T[size];
        Array.Copy(longest, (longest.Length - size) / 2, values, 0, size);
        return new Tensor<T>(values, new[] { 1, (2 * length) - 1, _channels });
    }

    private static T[] BuildEncoding(int length, int channels)
    {
        var table = new double[((2 * length) - 1) * channels];
        for (int k = 0; k < channels; k += 2)
        {
            double frequency = Math.Exp(k * -(Math.Log(10000.0) / channels));
            for (int row = 0; row < (2 * length) - 1; row++)
            {
                double angle = (length - 1 - row) * frequency;
                table[(row * channels) + k] = Math.Sin(angle);
                if (k + 1 < channels) table[(row * channels) + k + 1] = Math.Cos(angle);
            }
        }
        return ConversionsHelper.FromDoubles<T>(table);
    }

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        foreach (var linear in Linears) linear.SetTrainingMode(isTraining);
        _dropout.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var linear in Linears) linear.ResetState();
        _dropout.ResetState();
    }

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var metadata = base.GetMetadata();
        metadata["Channels"] = _channels.ToString(culture);
        metadata["Heads"] = _heads.ToString(culture);
        metadata["DropoutRate"] = _dropoutRate.ToString("R", culture);
        metadata["ChunkSize"] = _chunkSize.ToString(culture);
        metadata["LeftChunks"] = _leftChunks.ToString(culture);
        metadata["Causal"] = _causal.ToString(culture);
        return metadata;
    }
}
