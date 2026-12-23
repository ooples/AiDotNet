using AiDotNet.Attributes;
using AiDotNet.Interfaces;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// One GPT-Neo block: causal self-attention and a GELU feed-forward, each after a layer normalization and added to its input.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// As in the released model, attention scores aren't divided by the square root of the head width, and a local block lets a token
/// see only itself and the <c>window - 1</c> tokens before it.
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class GptNeoBlockLayer<T> : LayerBase<T>, IShapeContract
{
    private const double Epsilon = 1e-5;

    private readonly int _width;
    private readonly int _heads;
    private readonly int _feedForward;
    private readonly int _window;
    private readonly double _dropoutRate;

    [SubLayerInput("_width")]
    private readonly LayerNormalizationLayer<T> _attentionNorm;
    [SubLayerInput("_width")]
    private readonly DenseLayer<T> _query;
    [SubLayerInput("_width")]
    private readonly DenseLayer<T> _key;
    [SubLayerInput("_width")]
    private readonly DenseLayer<T> _value;
    [SubLayerInput("_width")]
    private readonly DenseLayer<T> _output;
    [SubLayerInput("_width")]
    private readonly LayerNormalizationLayer<T> _feedForwardNorm;
    [SubLayerInput("_width")]
    private readonly DenseLayer<T> _up;
    [SubLayerInput("_feedForward")]
    private readonly DenseLayer<T> _down;
    private readonly DropoutLayer<T>? _dropout;

    /// <summary>
    /// Creates the block.
    /// </summary>
    /// <param name="width">The width of the token states.</param>
    /// <param name="heads">The number of attention heads.</param>
    /// <param name="feedForward">The width of the feed-forward layer.</param>
    /// <param name="window">How many tokens attention sees, the token itself included; 0 for all before it.</param>
    /// <param name="dropoutRate">Dropout on both residual branches in training.</param>
    public GptNeoBlockLayer([LayerState] int width, [LayerState] int heads, [LayerState] int feedForward, [LayerState] int window, [LayerState] double dropoutRate = 0.0)
        : base(new[] { -1, width }, new[] { -1, width })
    {
        if (width <= 0) throw new ArgumentOutOfRangeException(nameof(width));
        if (heads <= 0 || width % heads != 0) throw new ArgumentOutOfRangeException(nameof(heads), heads, $"The heads must divide the width {width}.");
        if (feedForward <= 0) throw new ArgumentOutOfRangeException(nameof(feedForward));
        if (window < 0) throw new ArgumentOutOfRangeException(nameof(window));
        _width = width;
        _heads = heads;
        _feedForward = feedForward;
        _window = window;
        _dropoutRate = dropoutRate;
        _attentionNorm = new LayerNormalizationLayer<T>(width, Epsilon);
        _query = Linear(width, width, BiasMode.Never);
        _key = Linear(width, width, BiasMode.Never);
        _value = Linear(width, width, BiasMode.Never);
        _output = Linear(width, width, BiasMode.Always);
        _feedForwardNorm = new LayerNormalizationLayer<T>(width, Epsilon);
        _up = Linear(width, feedForward, BiasMode.Always, new GELUActivation<T>());
        _down = Linear(feedForward, width, BiasMode.Always);
        if (dropoutRate > 0) _dropout = new DropoutLayer<T>(dropoutRate);
        RegisterSubLayer(_attentionNorm);
        RegisterSubLayer(_query);
        RegisterSubLayer(_key);
        RegisterSubLayer(_value);
        RegisterSubLayer(_output);
        RegisterSubLayer(_feedForwardNorm);
        RegisterSubLayer(_up);
        RegisterSubLayer(_down);
        if (_dropout is not null) RegisterSubLayer(_dropout);
    }

    private static DenseLayer<T> Linear(int inputs, int outputs, BiasMode bias, IActivationFunction<T>? activation = null)
    {
        var layer = new DenseLayer<T>(outputs, activation, biasMode: bias);
        layer.ResolveFromShape(new[] { 1, inputs });
        return layer;
    }

    /// <summary>The bias tensors, which are all that BitFit trains.</summary>
    internal IEnumerable<Tensor<T>> Biases =>
        new[] { _attentionNorm.GetBetaTensor(), _output.GetBiases(), _feedForwardNorm.GetBetaTensor(), _up.GetBiases(), _down.GetBiases() };

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <inheritdoc/>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 3 ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
            new(TensorAxis.Features, AxisRelation.Same(TensorAxis.Features)),
        ];

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input) => Run(input, null);

    /// <summary><c>Forward(states)</c> or <c>Forward(states, mask)</c>, the mask <c>[batch, length]</c> being 1 for text and 0 for padding.</summary>
    protected override Tensor<T> ForwardTracedMany(params Tensor<T>[] inputs)
    {
        if (inputs is null || inputs.Length is < 1 or > 2)
            throw new ArgumentException("GptNeoBlockLayer takes the token states and an optional padding mask.", nameof(inputs));
        return Run(inputs[0], inputs.Length == 2 ? inputs[1] : null);
    }

    private Tensor<T> Run(Tensor<T> input, Tensor<T>? mask)
    {
        if (input.Rank != 3 || input.Shape[2] != _width)
            throw new ArgumentException($"Expected [batch, length, {_width}], got [{string.Join(", ", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        var states = Engine.TensorAdd(input, Drop(Attend(_attentionNorm.Forward(input), mask)));
        int rows = input.Shape[0] * input.Shape[1];
        var flat = Engine.Reshape(_feedForwardNorm.Forward(states), new[] { rows, _width });
        return Engine.TensorAdd(states, Drop(Engine.Reshape(_down.Forward(_up.Forward(flat)), input.Shape.ToArray())));
    }

    private Tensor<T> Drop(Tensor<T> values) => _dropout is null ? values : _dropout.Forward(values);

    private Tensor<T> Attend(Tensor<T> states, Tensor<T>? mask)
    {
        int batch = states.Shape[0], length = states.Shape[1], size = _width / _heads;
        var flat = Engine.Reshape(states, new[] { batch * length, _width });
        var query = Split(_query.Forward(flat), batch, length, size);
        var key = Split(_key.Forward(flat), batch, length, size);
        var value = Split(_value.Forward(flat), batch, length, size);

        var scores = Engine.BatchMatMul(query, Engine.TensorPermute(key, new[] { 0, 2, 1 }).Contiguous());
        var blocked = Tensor<T>.CreateDefault(scores.Shape.ToArray(), NumOps.FromDouble(-1e30));
        var visible = Engine.TensorBroadcastTo(Visible(length), new[] { batch, _heads, length, length });
        if (mask is not null)
        {
            // A token always sees itself, so that a padding row has something to attend to; nothing reads its result.
            var seen = Engine.TensorMax(
                Engine.TensorBroadcastTo(Engine.Reshape(mask, new[] { batch, 1, 1, length }), visible.Shape.ToArray()),
                Engine.TensorBroadcastTo(Diagonal(length), visible.Shape.ToArray()));
            visible = Engine.TensorMultiply(visible, seen);
        }

        var weights = Engine.Softmax(Engine.TensorWhere(Engine.Reshape(visible.Contiguous(), scores.Shape.ToArray()), scores, blocked), 2);
        var mixed = Engine.Reshape(Engine.BatchMatMul(weights, value), new[] { batch, _heads, length, size });
        var joined = Engine.Reshape(Engine.TensorPermute(mixed, new[] { 0, 2, 1, 3 }).Contiguous(), new[] { batch * length, _width });
        return Engine.Reshape(_output.Forward(joined), new[] { batch, length, _width });
    }

    /// <summary><c>[batch * length, width]</c> to <c>[batch * heads, length, size]</c>.</summary>
    private Tensor<T> Split(Tensor<T> values, int batch, int length, int size)
        => Engine.Reshape(Engine.TensorPermute(Engine.Reshape(values, new[] { batch, length, _heads, size }), new[] { 0, 2, 1, 3 }).Contiguous(),
            new[] { batch * _heads, length, size });

    private Tensor<T> Visible(int length)
    {
        var visible = new Tensor<T>(new[] { 1, 1, length, length });
        var cells = visible.Data.Span;
        for (int to = 0; to < length; to++)
        {
            int first = _window == 0 ? 0 : Math.Max(0, to - _window + 1);
            cells.Slice(to * length + first, to - first + 1).Fill(NumOps.One);
        }

        return visible;
    }

    private Tensor<T> Diagonal(int length)
    {
        var diagonal = new Tensor<T>(new[] { 1, 1, length, length });
        var cells = diagonal.Data.Span;
        for (int i = 0; i < length; i++)
            cells[i * length + i] = NumOps.One;
        return diagonal;
    }

    /// <summary>Loads the block from a Hugging Face GPT-Neo checkpoint.</summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source, string name)
    {
        TextToSpeech.CodecBased.TorchParameters.LayerNorm(Engine, _attentionNorm, source, $"{name}.ln_1.weight", $"{name}.ln_1.bias");
        TextToSpeech.CodecBased.TorchParameters.Linear(Engine, _query, _width, _width, source, $"{name}.attn.attention.q_proj.weight", null);
        TextToSpeech.CodecBased.TorchParameters.Linear(Engine, _key, _width, _width, source, $"{name}.attn.attention.k_proj.weight", null);
        TextToSpeech.CodecBased.TorchParameters.Linear(Engine, _value, _width, _width, source, $"{name}.attn.attention.v_proj.weight", null);
        TextToSpeech.CodecBased.TorchParameters.Linear(Engine, _output, _width, _width, source, $"{name}.attn.attention.out_proj.weight", $"{name}.attn.attention.out_proj.bias");
        TextToSpeech.CodecBased.TorchParameters.LayerNorm(Engine, _feedForwardNorm, source, $"{name}.ln_2.weight", $"{name}.ln_2.bias");
        TextToSpeech.CodecBased.TorchParameters.Linear(Engine, _up, _width, _feedForward, source, $"{name}.mlp.c_fc.weight", $"{name}.mlp.c_fc.bias");
        TextToSpeech.CodecBased.TorchParameters.Linear(Engine, _down, _feedForward, _width, source, $"{name}.mlp.c_proj.weight", $"{name}.mlp.c_proj.bias");
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
    }

    /// <inheritdoc/>
    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var metadata = base.GetMetadata();
        metadata["Width"] = _width.ToString(culture);
        metadata["Heads"] = _heads.ToString(culture);
        metadata["FeedForward"] = _feedForward.ToString(culture);
        metadata["Window"] = _window.ToString(culture);
        metadata["DropoutRate"] = _dropoutRate.ToString("R", culture);
        return metadata;
    }
}
