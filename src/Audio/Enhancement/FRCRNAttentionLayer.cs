using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.Enhancement;

/// <summary>
/// FRCRN's complex squeeze-and-excitation (Zhao et al. 2022, Sec. 2.2) over <c>[B, 2 x C, F, T]</c>: a weight for every channel from
/// its mean, one for the real part and one for the imaginary part.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class FRCRNAttentionLayer<T> : LayerBase<T>, IShapeContract
{
    private const int Reduction = 8;
    private readonly int _channels;
    private readonly int _squeezed;

    [SubLayerInput("1, _channels")]
    private readonly DenseLayer<T> _realSqueeze;
    [SubLayerInput("1, _squeezed")]
    private readonly DenseLayer<T> _realExcite;
    [SubLayerInput("1, _channels")]
    private readonly DenseLayer<T> _imaginarySqueeze;
    [SubLayerInput("1, _squeezed")]
    private readonly DenseLayer<T> _imaginaryExcite;

    /// <summary>Initializes the layer.</summary>
    /// <param name="channels">Complex channels in and out.</param>
    public FRCRNAttentionLayer([LayerState] int channels)
        : base(new[] { 2 * channels, -1, -1 }, new[] { 2 * channels, -1, -1 })
    {
        if (channels <= 0) throw new ArgumentOutOfRangeException(nameof(channels));
        _channels = channels;
        _squeezed = Math.Max(1, channels / Reduction);
        DenseLayer<T> Linear(int outputs) => new(outputs, new IdentityActivation<T>() as IActivationFunction<T>, biasMode: BiasMode.Always);
        _realSqueeze = Linear(_squeezed);
        _realExcite = Linear(channels);
        _imaginarySqueeze = Linear(_squeezed);
        _imaginaryExcite = Linear(channels);
    }

    internal IReadOnlyList<DenseLayer<T>> Linears => [_realSqueeze, _realExcite, _imaginarySqueeze, _imaginaryExcite];

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 4 ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Channels, AxisRelation.Same(TensorAxis.Channels)),
            new(TensorAxis.Height, AxisRelation.Same(TensorAxis.Height)),
            new(TensorAxis.Width, AxisRelation.Same(TensorAxis.Width)),
        ];

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 4 || input.Shape[1] != 2 * _channels)
            throw new ArgumentException($"Expected [batch, {2 * _channels}, frequency, time], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        int batch = input.Shape[0];
        var half = new[] { batch, _channels };
        var means = Engine.ReduceMean(input, new[] { 2, 3 }, keepDims: false);
        Tensor<T> real = Engine.TensorSlice(means, new[] { 0, 0 }, half), imaginary = Engine.TensorSlice(means, new[] { 0, _channels }, half);
        Tensor<T> Real(Tensor<T> x) => Engine.Sigmoid(_realExcite.Forward(Engine.ReLU(_realSqueeze.Forward(x))));
        Tensor<T> Imaginary(Tensor<T> x) => Engine.Sigmoid(_imaginaryExcite.Forward(Engine.ReLU(_imaginarySqueeze.Forward(x))));
        var weights = Engine.TensorConcatenate(new[]
        {
            Engine.TensorSubtract(Real(real), Imaginary(imaginary)), Engine.TensorAdd(Real(imaginary), Imaginary(real)),
        }, 1);
        return Engine.TensorMultiply(input, Engine.TensorBroadcastTo(Engine.Reshape(weights, new[] { batch, 2 * _channels, 1, 1 }), input.Shape.ToArray()));
    }

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        foreach (var layer in Linears) layer.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        foreach (var layer in Linears) layer.ResetState();
    }

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["Channels"] = _channels.ToString(System.Globalization.CultureInfo.InvariantCulture);
        return metadata;
    }
}
