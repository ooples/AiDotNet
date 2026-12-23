using AiDotNet.ModelLoading;
using AiDotNet.Models.Parameters;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.ComputerVision.Detection.ObjectDetection.DETR;

/// <summary>
/// <c>nn.MultiheadAttention</c> with dropout on the attention weights. PyTorch keeps the three input projections in one
/// matrix, so their Xavier initialization counts all three outputs.
/// </summary>
internal sealed class DetrAttention<T> : CvParameterModule<T>
{
    private readonly int _heads;
    private readonly DropoutLayer<T>? _dropout;
    private readonly DetrLinear<T> _query, _key, _value, _output;

    internal DetrAttention(int width, int heads, double dropout)
    {
        _heads = heads;
        _dropout = dropout > 0 ? new DropoutLayer<T>(dropout) : null;
        _query = new DetrLinear<T>(width, width);
        _key = new DetrLinear<T>(width, width);
        _value = new DetrLinear<T>(width, width);
        _output = new DetrLinear<T>(width, width);
        foreach (var projection in new[] { _query, _key, _value }) projection.XavierUniformZeroBias(fanOut: 3 * width);
        _output.XavierUniformZeroBias();
    }

    internal IEnumerable<LayerBase<T>> Dropouts() { if (_dropout is not null) yield return _dropout; }

    internal Tensor<T> Forward(Tensor<T> query, Tensor<T> key, Tensor<T> value)
        => _output.Forward(CvTensorOps<T>.MultiHeadAttention(_query.Forward(query), _key.Forward(key), _value.Forward(value),
            _heads, 1.0 / Math.Sqrt(query.Shape[2] / _heads), weightTransform: _dropout is null ? null : _dropout.Forward));

    internal void LoadTorchWeights(TorchTensorSource source, string prefix)
        => LoadTorchWeights(source, prefix, _query, _key, _value, _output);

    /// <summary>Loads an <c>nn.MultiheadAttention</c>, whose three input projections share one matrix.</summary>
    internal static void LoadTorchWeights(TorchTensorSource source, string prefix,
        DetrLinear<T> query, DetrLinear<T> key, DetrLinear<T> value, DetrLinear<T> output)
    {
        int width = query.InFeatures;
        var weight = source.Read(prefix + ".in_proj_weight", new[] { 3 * width, width });
        var bias = source.Read(prefix + ".in_proj_bias", new[] { 3 * width });
        var projections = new[] { query, key, value };
        for (int p = 0; p < projections.Length; p++)
        {
            var part = TorchTensorSource.From((name, shape) => shape.Length == 1
                ? bias.Skip(p * width).Take(width).ToArray()
                : weight.Skip(p * width * width).Take(width * width).ToArray());
            projections[p].LoadTorchWeights(part, prefix);
        }
        output.LoadTorchWeights(source, prefix + ".out_proj");
    }

    protected override IEnumerable<IParameterSource<T>?> ParameterChildren() => new[] { _query, _key, _value, _output };
}

/// <summary>One encoder or decoder layer of DETR (<c>TransformerEncoderLayer</c>, <c>TransformerDecoderLayer</c>).</summary>
/// <remarks>
/// Positions are added to the queries and keys of every attention and never to its values. A decoder layer attends to the
/// object queries first and then to the encoded image.
/// </remarks>
internal sealed class DetrLayer<T> : CvParameterModule<T>
{
    private const double NormEpsilon = 1e-5;

    private readonly bool _preNorm;
    private readonly DetrAttention<T> _selfAttention;
    private readonly DetrAttention<T>? _crossAttention;
    private readonly DetrLinear<T> _linear1, _linear2;
    private readonly List<LayerNorm<T>> _norms = new();
    private readonly List<LayerBase<T>> _dropouts = new();

    internal DetrLayer(DetrSettings settings, bool decoder)
    {
        int width = settings.HiddenDimension;
        _preNorm = settings.PreNorm;
        _selfAttention = new DetrAttention<T>(width, settings.AttentionHeads, settings.Dropout);
        _crossAttention = decoder ? new DetrAttention<T>(width, settings.AttentionHeads, settings.Dropout) : null;
        _linear1 = new DetrLinear<T>(width, settings.FeedForwardDimension);
        _linear2 = new DetrLinear<T>(settings.FeedForwardDimension, width);
        _linear1.XavierUniformWeight();
        _linear2.XavierUniformWeight();
        int blocks = decoder ? 3 : 2;
        for (int i = 0; i < blocks; i++) _norms.Add(new LayerNorm<T>(width, NormEpsilon));
        // One after each block, then the one inside the feed-forward block.
        if (settings.Dropout > 0)
            for (int i = 0; i <= blocks; i++) _dropouts.Add(new DropoutLayer<T>(settings.Dropout));
    }

    internal IEnumerable<LayerBase<T>> Dropouts()
        => _dropouts.Concat(_selfAttention.Dropouts()).Concat(_crossAttention?.Dropouts() ?? Enumerable.Empty<LayerBase<T>>());

    /// <summary>Runs the layer.</summary>
    /// <param name="x">Image features (encoder) or object queries (decoder), <c>[batch, tokens, width]</c>.</param>
    /// <param name="position">The positions of <paramref name="x"/>.</param>
    /// <param name="memory">The encoded image, for a decoder layer.</param>
    /// <param name="memoryPosition">The positions of <paramref name="memory"/>.</param>
    internal Tensor<T> Forward(Tensor<T> x, Tensor<T> position, Tensor<T>? memory = null, Tensor<T>? memoryPosition = null)
    {
        var engine = AiDotNetEngine.Current;
        x = Block(x, 0, input =>
        {
            var located = engine.TensorAdd(input, position);
            return _selfAttention.Forward(located, located, input);
        });
        if (_crossAttention is { } cross)
        {
            if (memory is null || memoryPosition is null) throw new ArgumentNullException(nameof(memory), "A decoder layer needs the encoded image.");
            x = Block(x, 1, input => cross.Forward(engine.TensorAdd(input, position), engine.TensorAdd(memory, memoryPosition), memory));
        }
        return Block(x, _norms.Count - 1, input => _linear2.Forward(Drop(_norms.Count, engine.ReLU(_linear1.Forward(input)))));
    }

    private Tensor<T> Block(Tensor<T> x, int index, Func<Tensor<T>, Tensor<T>> body)
    {
        var added = AiDotNetEngine.Current.TensorAdd(x, Drop(index, body(_preNorm ? _norms[index].Forward(x) : x)));
        return _preNorm ? added : _norms[index].Forward(added);
    }

    private Tensor<T> Drop(int index, Tensor<T> x) => _dropouts.Count == 0 ? x : _dropouts[index].Forward(x);

    internal void LoadTorchWeights(TorchTensorSource source, string prefix)
    {
        _selfAttention.LoadTorchWeights(source, prefix + ".self_attn");
        _crossAttention?.LoadTorchWeights(source, prefix + ".multihead_attn");
        _linear1.LoadTorchWeights(source, prefix + ".linear1");
        _linear2.LoadTorchWeights(source, prefix + ".linear2");
        for (int i = 0; i < _norms.Count; i++) _norms[i].LoadTorchWeights(source, $"{prefix}.norm{i + 1}");
    }

    protected override IEnumerable<IParameterSource<T>?> ParameterChildren()
        => new IParameterSource<T>?[] { _selfAttention, _crossAttention, _linear1, _linear2 }.Concat(_norms);
}
