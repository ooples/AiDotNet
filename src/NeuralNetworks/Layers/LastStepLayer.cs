using AiDotNet.Attributes;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Keeps the final state of a recurrent layer that returned its whole sequence: <c>[batch, time, features]</c> becomes
/// <c>[batch, features]</c>.
/// </summary>
/// <typeparam name="T">The numeric type of the values.</typeparam>
/// <remarks>
/// <para>
/// A bidirectional layer reads the sequence twice, and its backward half finishes at the first step. Its final state is
/// therefore the last step of the forward half next to the first step of the backward half, which is what <c>h_n</c> holds
/// in <c>torch.nn.LSTM</c> and <c>torch.nn.GRU</c>.
/// </para>
/// </remarks>
[LayerCategory(LayerCategory.Recurrent)]
[LayerTask(LayerTask.SequenceModeling)]
[LayerProperty(IsTrainable = false, ChangesShape = true, TestInputShape = "1, 4, 8", TestConstructorArgs = "true")]
[TensorLayout(TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class LastStepLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly bool _bidirectional;

    public LastStepLayer([LayerState] bool bidirectional = false)
        : base(new[] { -1, -1 }, new[] { -1 })
    {
        _bidirectional = bidirectional;
    }

    /// <summary>Whether the last step of the sequence is all this layer reads.</summary>
    internal bool ReadsLastStepOnly => !_bidirectional && IsShapeResolved && !RequiresForwardInputValidation;

    /// <inheritdoc />
    public override bool SupportsTraining => false;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        var features = new OutputAxisContract(TensorAxis.Features, AxisRelation.Same(TensorAxis.Features));
        return inputRank switch
        {
            2 => new[] { features },
            3 => new[] { new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)), features },
            _ => null,
        };
    }

    /// <inheritdoc />
    protected override void OnFirstForward(Tensor<T> input)
    {
        int features = input.Shape[input.Rank - 1];
        ResolveShapes(
            input.Rank == 1 ? new[] { features } : new[] { input.Shape[input.Rank - 2], features },
            new[] { features });
    }

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (!IsShapeResolved) OnFirstForward(input);
        // One step without a time axis is its own final state.
        if (input.Rank == 1) return input;

        int time = input.Rank - 2;
        int steps = input.Shape[time];
        if (steps <= 0) throw new ArgumentException("The sequence has no steps.", nameof(input));

        var last = Engine.TensorSliceAxis(input, axis: time, index: steps - 1);
        if (!_bidirectional) return last;

        int half = input.Shape[input.Rank - 1] / 2;
        var first = Engine.TensorSliceAxis(input, axis: time, index: 0);
        return Engine.TensorConcatenate(new[]
        {
            Engine.TensorNarrow(last, time, 0, half),
            Engine.TensorNarrow(first, time, half, half),
        }, time);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
    }
}
