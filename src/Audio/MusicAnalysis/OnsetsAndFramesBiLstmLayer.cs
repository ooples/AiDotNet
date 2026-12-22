using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Audio.MusicAnalysis;

/// <summary>
/// Two LSTMs over the frames, one from each end, with their outputs side by side: <c>[batch, frames, 2 x units]</c>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> One LSTM reads the music forward and the other backward, so each moment is judged by what
/// came before it and by what comes after.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class OnsetsAndFramesBiLstmLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _inputSize;
    private readonly int _units;

    [SubLayerInput("1, 1, _inputSize")]
    private readonly LSTMLayer<T> _forward;
    [SubLayerInput("1, 1, _inputSize")]
    private readonly LSTMLayer<T> _backward;

    /// <summary>Initializes the pair.</summary>
    /// <param name="inputSize">Features per frame.</param>
    /// <param name="units">Units in each direction.</param>
    public OnsetsAndFramesBiLstmLayer([LayerState] int inputSize, [LayerState] int units)
        : base(new[] { -1, inputSize }, new[] { -1, 2 * units })
    {
        if (inputSize <= 0) throw new ArgumentOutOfRangeException(nameof(inputSize));
        if (units <= 0) throw new ArgumentOutOfRangeException(nameof(units));
        _inputSize = inputSize;
        _units = units;
        _forward = new LSTMLayer<T>(units, (IActivationFunction<T>?)null);
        _backward = new LSTMLayer<T>(units, (IActivationFunction<T>?)null);
    }

    internal LSTMLayer<T> Ahead => _forward;
    internal LSTMLayer<T> Behind => _backward;

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank != 3 ? null :
        [
            new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
            new(TensorAxis.Features, AxisRelation.Fixed(2 * _units)),
        ];

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 3 || input.Shape[2] != _inputSize)
            throw new ArgumentException($"Expected [batch, frames, {_inputSize}], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        EnsureInitializedFromInput(input);
        var time = new[] { 1 };
        var backward = Engine.TensorFlip(_backward.Forward(Engine.TensorFlip(input, time)), time);
        return Engine.TensorConcatenate(new[] { _forward.Forward(input), backward }, 2);
    }

    /// <inheritdoc />
    public override void UpdateParameters(T learningRate)
    {
        _forward.UpdateParameters(learningRate);
        _backward.UpdateParameters(learningRate);
    }

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        _forward.SetTrainingMode(isTraining);
        _backward.SetTrainingMode(isTraining);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        _forward.ResetState();
        _backward.ResetState();
    }

    /// <inheritdoc />
    internal override Dictionary<string, string> GetMetadata()
    {
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var metadata = base.GetMetadata();
        metadata["InputSize"] = _inputSize.ToString(culture);
        metadata["Units"] = _units.ToString(culture);
        return metadata;
    }
}
