using AiDotNet.Attributes;
using AiDotNet.Interfaces;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Turns GraFPrint's feature map <c>[B, C, bands, steps]</c> into a list of graph nodes <c>[B, C, bands * steps, 1]</c>, all steps of the lowest
/// band first.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>The published network has no map after this point: its downsampling joins nodes that follow each other in the list and halves their number.</para>
/// <para><b>For Beginners:</b> A graph is a set of points. This layer lines up the points of the spectrogram.</para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width, Direction = TensorLayoutDirection.Output)]
internal sealed partial class GraFPrintNodesLayer<T> : LayerBase<T>, IShapeContract
{
    /// <summary>Initializes the layer.</summary>
    public GraFPrintNodesLayer()
        : base(new[] { -1, -1, -1 }, new[] { -1, -1, 1 })
    {
    }

    /// <inheritdoc />
    public override bool SupportsTraining => true;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        var channels = new OutputAxisContract(TensorAxis.Channels, AxisRelation.Same(TensorAxis.Channels));
        var nodes = new OutputAxisContract(TensorAxis.Height, AxisRelation.Product(TensorAxis.Height, TensorAxis.Width));
        var width = new OutputAxisContract(TensorAxis.Width, AxisRelation.Fixed(1));
        return inputRank switch
        {
            3 => [channels, nodes, width],
            4 => [new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)), channels, nodes, width],
            _ => null
        };
    }

    /// <inheritdoc />
    protected override void OnFirstForward(Tensor<T> input)
    {
        // The encoder downsamples a line of nodes, not the original time-frequency grid.
        // Shape-only resolution must see that line before it materializes the graph blocks.
        var (channels, bands, steps) = Dimensions(input);
        ResolveShapes([channels, bands, steps], [channels, checked(bands * steps), 1]);
    }

    private static (int Channels, int Bands, int Steps) Dimensions(Tensor<T> input)
    {
        if (input.Rank is not (3 or 4)) throw new ArgumentException($"Expected [batch, channels, bands, steps], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        int first = input.Rank - 3;
        return (input.Shape[first], input.Shape[first + 1], input.Shape[first + 2]);
    }

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        var (channels, bands, steps) = Dimensions(input);
        int nodes = checked(bands * steps);
        return Engine.Reshape(input, input.Rank == 3 ? new[] { channels, nodes, 1 } : new[] { input.Shape[0], channels, nodes, 1 });
    }

    /// <inheritdoc />
    public override void ResetState()
    {
    }
}
