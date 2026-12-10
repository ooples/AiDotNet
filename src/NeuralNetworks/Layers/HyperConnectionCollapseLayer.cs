using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Merges <c>N</c> hyper-connection streams back into one residual stream by averaging them: <c>[..., N, C]</c>
/// becomes <c>[..., C]</c>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Place this after a stack of <see cref="ManifoldHyperConnectionLayer{T}"/> layers. Averaging keeps the scale of the
/// result equal to the scale of one stream, so a stack opened by <see cref="HyperConnectionExpandLayer{T}"/> and closed
/// here is the identity when the layers in between do nothing.
/// </para>
/// <para><b>For Beginners:</b> This turns the several parallel lanes back into a single hidden vector by taking their
/// average, so the rest of the network sees the usual shape again.</para>
/// </remarks>
[LayerCategory(LayerCategory.Structural)]
[LayerTask(LayerTask.FeatureFusion)]
[LayerProperty(IsTrainable = false, ChangesShape = true, TestInputShape = "2, 4, 8", TestConstructorArgs = "4")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Other, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Other, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class HyperConnectionCollapseLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _numStreams;

    /// <summary>Gets the number of streams the layer expects on the second-to-last axis.</summary>
    public int NumStreams => _numStreams;

    /// <inheritdoc />
    public override bool SupportsTraining => false;

    /// <summary>The stream axis (<see cref="TensorAxis.Other"/>) before the features is averaged away.</summary>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => inputRank switch
    {
        3 => new[]
        {
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Same(TensorAxis.Features)),
        },
        4 => new[]
        {
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Same(TensorAxis.Features)),
        },
        _ => null,
    };

    /// <summary>
    /// Initializes a new instance of the <see cref="HyperConnectionCollapseLayer{T}"/> class.
    /// </summary>
    /// <param name="numStreams">The number of streams to merge (at least 2; default 4).</param>
    public HyperConnectionCollapseLayer([LayerState] int numStreams = 4)
        : base(new[] { -1 }, new[] { -1 })
    {
        if (numStreams < 2)
            throw new ArgumentOutOfRangeException(nameof(numStreams), numStreams, "numStreams must be at least 2.");
        _numStreams = numStreams;
    }

    private void Validate(Tensor<T> input)
    {
        if (input.Rank < 2 || input.Shape[input.Rank - 2] != _numStreams)
            throw new ArgumentException(
                $"Expected streams shaped [..., {_numStreams}, C]; got [{string.Join(", ", input.Shape.ToArray())}].",
                nameof(input));
    }

    /// <inheritdoc />
    protected override void OnFirstForward(Tensor<T> input)
    {
        var shape = input.Shape.ToArray();
        if (shape.Length < 2) return;
        var output = new int[shape.Length - 1];
        Array.Copy(shape, output, shape.Length - 2);
        output[output.Length - 1] = shape[shape.Length - 1];
        ResolveShapes(shape, output);
    }

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input is null)
            throw new ArgumentNullException(nameof(input));
        Validate(input);
        EnsureInitializedFromInput(input);
        return Engine.ReduceMean(input, new[] { input.Rank - 2 }, keepDims: false);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        // Stateless.
    }
}
