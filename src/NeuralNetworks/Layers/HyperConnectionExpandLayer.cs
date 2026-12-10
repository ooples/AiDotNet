using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Widens a residual stream into <c>N</c> identical hyper-connection streams: <c>[..., C]</c> becomes
/// <c>[..., N, C]</c>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Place this before a stack of <see cref="ManifoldHyperConnectionLayer{T}"/> layers. Every stream starts as a copy of
/// the input; the stacked layers then let the copies diverge. <see cref="HyperConnectionCollapseLayer{T}"/> merges them
/// back at the end of the stack.
/// </para>
/// <para><b>For Beginners:</b> This makes <c>N</c> copies of each hidden vector and puts them side by side on a new
/// axis, so the hyper-connection layers that follow have several lanes to work with.</para>
/// </remarks>
[LayerCategory(LayerCategory.Structural)]
[LayerTask(LayerTask.FeatureFusion)]
[LayerProperty(IsTrainable = false, ChangesShape = true, TestInputShape = "2, 8", TestConstructorArgs = "4")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Other, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Other, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class HyperConnectionExpandLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _numStreams;

    /// <summary>Gets the number of streams the input is widened into.</summary>
    public int NumStreams => _numStreams;

    /// <inheritdoc />
    public override bool SupportsTraining => false;

    /// <summary>The stream axis (<see cref="TensorAxis.Other"/>, size <see cref="NumStreams"/>) is inserted before the features.</summary>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => inputRank switch
    {
        2 => new[]
        {
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Other, AxisRelation.Fixed(_numStreams)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Same(TensorAxis.Features)),
        },
        3 => new[]
        {
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
            new OutputAxisContract(TensorAxis.Other, AxisRelation.Fixed(_numStreams)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Same(TensorAxis.Features)),
        },
        _ => null,
    };

    /// <summary>
    /// Initializes a new instance of the <see cref="HyperConnectionExpandLayer{T}"/> class.
    /// </summary>
    /// <param name="numStreams">The number of streams to create (at least 2; default 4).</param>
    public HyperConnectionExpandLayer([LayerState] int numStreams = 4)
        : base(new[] { -1 }, new[] { -1 })
    {
        if (numStreams < 2)
            throw new ArgumentOutOfRangeException(nameof(numStreams), numStreams, "numStreams must be at least 2.");
        _numStreams = numStreams;
    }

    private int[] StreamShape(int[] inputShape)
    {
        var output = new int[inputShape.Length + 1];
        Array.Copy(inputShape, output, inputShape.Length - 1);
        output[inputShape.Length - 1] = _numStreams;
        output[inputShape.Length] = inputShape[inputShape.Length - 1];
        return output;
    }

    /// <inheritdoc />
    protected override void OnFirstForward(Tensor<T> input)
    {
        var shape = input.Shape.ToArray();
        if (shape.Length == 0) return;
        ResolveShapes(shape, StreamShape(shape));
    }

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input is null)
            throw new ArgumentNullException(nameof(input));
        if (input.Rank == 0)
            throw new ArgumentException("The input must have a feature axis.", nameof(input));

        EnsureInitializedFromInput(input);
        var shape = input.Shape.ToArray();
        var withAxis = (int[])shape.Clone();
        Array.Resize(ref withAxis, shape.Length + 1);
        withAxis[shape.Length] = shape[shape.Length - 1];
        withAxis[shape.Length - 1] = 1;
        return Engine.TensorBroadcastTo(Engine.Reshape(input, withAxis), StreamShape(shape));
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        // Stateless.
    }
}
