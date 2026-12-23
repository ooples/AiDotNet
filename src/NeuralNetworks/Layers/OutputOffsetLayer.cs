using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Adds a trained constant to each output, such as the average of the target.
/// </summary>
/// <remarks>
/// <para>The constants start uniform between 0 and 1, as <c>T0</c> of pytorch_tabular's networks.</para>
/// <para>
/// <b>For Beginners:</b> When the values to predict lie around 1000, a network that starts near 0 first has to learn that
/// 1000. This layer holds it, so the rest of the network can learn the differences.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[LayerCategory(LayerCategory.Other)]
[LayerTask(LayerTask.Projection)]
[LayerProperty(IsTrainable = true, TestInputShape = "1, 4", TestConstructorArgs = "4")]
[ElementWiseShape(Note = "Adds one constant per output; the shape is unchanged.")]
[AutoParameters]
public partial class OutputOffsetLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _outputCount;

    [TrainableParameter]
    private readonly Tensor<T> _offset;

    /// <summary>Creates the layer.</summary>
    /// <param name="outputCount">The number of outputs.</param>
    public OutputOffsetLayer([LayerState] int outputCount)
        : base(new[] { outputCount }, new[] { outputCount })
    {
        if (outputCount <= 0) throw new ArgumentOutOfRangeException(nameof(outputCount));
        _outputCount = outputCount;
        _offset = new Tensor<T>(new[] { outputCount });
        var random = RandomSeed.HasValue ? RandomHelper.CreateSeededRandom(RandomSeed.Value) : RandomHelper.CreateSecureRandom();
        Engine.TensorUniformInPlace(_offset, 0.0, 1.0, random.Next());
        RegisterTrainableParameter(_offset, PersistentTensorRole.Biases);
    }

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <summary>Sets the constants to the average of <paramref name="targets"/> over the rows.</summary>
    internal void SetToMean(Tensor<T> targets)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var rows = Engine.Reshape(targets, new[] { targets.Length / _outputCount, _outputCount });
        SetParameters(Engine.ReduceMean(rows, new[] { 0 }, keepDims: false).ToVector());
    }

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
        => Engine.TensorAdd(input, input.Rank == 1 ? _offset : Engine.Reshape(_offset, new[] { 1, _outputCount }));

    /// <inheritdoc/>
    public override void ResetState()
    {
    }
}
