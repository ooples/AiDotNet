using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.Foundations;

/// <summary>
/// wav2vec 2.0's convolutional positional embedding (Baevski et al. 2020, §2; fairseq/transformers
/// <c>Wav2Vec2PositionalConvEmbedding</c>): a grouped 1-D convolution over time with weight normalization, padded to
/// keep the length (the extra frame of an even kernel removed), its output added to the features after GELU by the
/// caller.
/// </summary>
/// <remarks>
/// The weight is reparametrized as w = g·v/‖v‖ with one norm per kernel tap (PyTorch <c>weight_norm(dim=2)</c>: the
/// norm runs over the output and input channels), so g <c>[K]</c>, v <c>[C, C/G, K]</c> and the bias train, as in the
/// reference.
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class Wav2Vec2PositionalConvLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _channels;
    private readonly int _kernel;
    private readonly int _groups;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _direction;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _magnitude;

    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _bias;

    public Wav2Vec2PositionalConvLayer(int channels, int kernel, int groups)
        : base([channels], [channels])
    {
        if (channels <= 0 || kernel <= 0 || groups <= 0 || channels % groups != 0)
            throw new ArgumentException($"The channels ({channels}) must divide into {groups} groups; the kernel ({kernel}) must be positive.");
        _channels = channels;
        _kernel = kernel;
        _groups = groups;
        _direction = new Tensor<T>([channels, channels / groups, kernel]);
        _magnitude = new Tensor<T>([kernel]);
        Draw(Random);
        _bias = new Tensor<T>([channels]);
        RegisterTrainableParameter(_direction, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_magnitude, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_bias, PersistentTensorRole.Biases);
        NoteConstructorInitialization(_direction, _magnitude, _bias);
    }

    private void Draw(Random random)
    {
        int channels = _channels, kernel = _kernel, groups = _groups;
        // transformers initializes the positional convolution before applying weight_norm(dim=2).
        NormalTensor([channels, channels / groups, kernel], 2.0 / Math.Sqrt((double)kernel * channels), random).AsSpan().CopyTo(_direction.AsWritableSpan());
        var direction = ConversionsHelper.ToDoubles<T>(_direction.ToArray());
        int perGroup = channels / groups;
        var magnitudes = new double[kernel];
        for (int k = 0; k < kernel; k++)
        {
            double squares = 0;
            for (int output = 0; output < channels; output++)
                for (int input = 0; input < channels / groups; input++)
                {
                    double value = direction[(output * perGroup + input) * kernel + k];
                    squares += value * value;
                }
            magnitudes[k] = Math.Sqrt(squares);
        }
        ConversionsHelper.FromDoubles<T>(magnitudes, _magnitude.AsWritableSpan());
        Engine.InvalidatePersistentTensor(_direction);
        Engine.InvalidatePersistentTensor(_magnitude);
    }

    /// <inheritdoc />
    /// <remarks>A layer that a caller built before the model existed starts again from the model's seed.</remarks>
    protected override void OnRandomSeedAssigned()
    {
        // The base constructor can assign a seed before there is anything to draw.
        if (_bias is null) return;
        Tensor<T>[] drawn = [_direction, _magnitude, _bias];
        if (!TryBeginSeededReinitialization(drawn, out var random)) return;
        Draw(random);
        CompleteSeededReinitialization(drawn);
    }

    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank == 3
            ? [new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)), new(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
               new(TensorAxis.Features, AxisRelation.Fixed(_channels))]
            : null;

    public override bool SupportsTraining => true;

    /// <summary>v <c>[C, C/G, K]</c>, g <c>[K]</c> and the bias <c>[C]</c>.</summary>
    internal (Tensor<T> Direction, Tensor<T> Magnitude, Tensor<T> Bias) WeightNormParameters => (_direction, _magnitude, _bias);

    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 3 || input.Shape[2] != _channels)
            throw new ArgumentException($"Expected [batch, time, {_channels}], got [{string.Join(",", input.Shape)}].", nameof(input));
        int batch = input.Shape[0], length = input.Shape[1], perGroup = _channels / _groups;

        // w = g · v / ‖v‖, the norm per kernel tap over [C, C/G].
        var squares = Engine.ReduceSum(Engine.TensorMultiply(_direction, _direction), new[] { 0, 1 }, keepDims: true);   // [1, 1, K]
        var scale = Engine.TensorDivide(Engine.Reshape(_magnitude, new[] { 1, 1, _kernel }), Engine.TensorSqrt(squares));
        var weight = Engine.TensorMultiply(_direction, Engine.TensorTile(scale, new[] { _channels, perGroup, 1 }));   // [C, C/G, K]

        var joined = Convolve(input, weight, batch, length, perGroup);
        return Engine.TensorAdd(joined, Engine.TensorTile(Engine.Reshape(_bias, new[] { 1, 1, _channels }), new[] { batch, length, 1 }));
    }

    private Tensor<T> Convolve(Tensor<T> input, Tensor<T> weight, int batch, int length, int perGroup)
    {
        int pad = _kernel / 2;
        var channelsFirst = Engine.TensorPermute(input, new[] { 0, 2, 1 });
        if (perGroup == 1)
        {
            // The normalized [C, 1, K] weight already has the depthwise kernel layout.
            var output = Engine.DepthwiseConv1D(channelsFirst, weight, stride: 1, padding: pad);
            if (_kernel % 2 == 0)
                output = Engine.TensorSlice(output, new[] { 0, 0, 0 }, new[] { batch, _channels, length });
            return Engine.TensorPermute(output, new[] { 0, 2, 1 });
        }

        // Grouped 1D convolution via per-group Conv1D so inference graph capture avoids
        // TensorGather(Tensor<T>, Tensor<int>). Zero padding of K/2 on both sides, dropping
        // the trailing frame when K is even.
        var outputs = new Tensor<T>[_groups];
        for (int g = 0; g < _groups; g++)
        {
            var slice = Engine.TensorSlice(channelsFirst, new[] { 0, g * perGroup, 0 }, new[] { batch, perGroup, length });
            var w = Engine.TensorSlice(weight, new[] { g * perGroup, 0, 0 }, new[] { perGroup, perGroup, _kernel });
            var groupOut = Engine.Conv1D(slice, w, stride: 1, padding: pad);
            if (_kernel % 2 == 0)
                groupOut = Engine.TensorSlice(groupOut, new[] { 0, 0, 0 }, new[] { batch, perGroup, length });
            outputs[g] = groupOut;
        }
        var joined = _groups == 1 ? outputs[0] : Engine.TensorConcatenate(outputs, axis: 1);
        return Engine.TensorPermute(joined, new[] { 0, 2, 1 });
    }

    public override void UpdateParameters(T learningRate)
    {
        var gradients = GetParameterGradients();
        var parameters = GetParameters();
        if (gradients.Length != parameters.Length) return;
        // parameters - learningRate * gradients, element-wise (the same two roundings per element).
        var step = new T[parameters.Length];
        NumOps.MultiplyScalar(gradients.AsSpan(), learningRate, step);
        var values = parameters.AsWritableSpan();
        NumOps.Subtract(values, step, values);
        SetParameters(parameters);
    }

    public override void ResetState()
    {
    }

    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["Channels"] = _channels.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["Kernel"] = _kernel.ToString(System.Globalization.CultureInfo.InvariantCulture);
        metadata["Groups"] = _groups.ToString(System.Globalization.CultureInfo.InvariantCulture);
        return metadata;
    }
}
