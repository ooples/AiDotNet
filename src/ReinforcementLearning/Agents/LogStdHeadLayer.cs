using AiDotNet.Attributes;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.ReinforcementLearning.Agents;

/// <summary>
/// Puts a learned log standard deviation that does not depend on the state beside the means of a Gaussian policy.
/// </summary>
[LayerCategory(LayerCategory.Dense)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, ChangesShape = true, TestInputShape = "1, 3", TestConstructorArgs = "3")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class LogStdHeadLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _actionSize;

    [TrainableParameter]
    private Tensor<T> _logStd;

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <summary>Initializes the layer with every log standard deviation at zero.</summary>
    public LogStdHeadLayer(int actionSize) : base(new[] { actionSize }, new[] { 2 * actionSize })
    {
        if (actionSize <= 0) throw new ArgumentOutOfRangeException(nameof(actionSize));
        _actionSize = actionSize;
        _logStd = new Tensor<T>([1, actionSize]);
    }

    /// <summary>The number of action dimensions.</summary>
    public int ActionSize => _actionSize;

    /// <inheritdoc/>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank == 2
            ? new[]
            {
                new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(2 * _actionSize)),
            }
            : null;

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
        => Engine.TensorConcatenate(new[] { input, Engine.TensorTile(_logStd, new[] { input.Shape[0], 1 }) }, 1);

    /// <inheritdoc/>
    public override void ResetState()
    {
    }
}
