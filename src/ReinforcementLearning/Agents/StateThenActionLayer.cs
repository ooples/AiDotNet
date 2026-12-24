using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.ReinforcementLearning.Agents.DDPG;

/// <summary>
/// The first layer of the DDPG critic: a ReLU layer over the state only, with the action passed on beside its output, so
/// that the action enters at the second hidden layer (Lillicrap et al., 2016, section 7).
/// </summary>
[LayerCategory(LayerCategory.Dense)]
[LayerTask(LayerTask.FeatureExtraction)]
[LayerProperty(IsTrainable = true, ChangesShape = true, TestInputShape = "1, 5", TestConstructorArgs = "3, 2, 4")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class StateThenActionLayer<T> : LayerBase<T>, IShapeContract
{
    private readonly int _stateSize, _actionSize, _hidden;
    // Only the state feeds this projection. Declare its width so counting and restoring
    // the critic before the first forward pass include these weights and biases.
    [SubLayerInput("_stateSize")]
    private readonly DenseLayer<T> _state;

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <summary>Initializes the layer.</summary>
    public StateThenActionLayer(
        int stateSize, int actionSize, int hidden, IInitializationStrategy<T>? initializationStrategy = null)
        : base(new[] { stateSize + actionSize }, new[] { hidden + actionSize })
    {
        if (stateSize <= 0) throw new ArgumentOutOfRangeException(nameof(stateSize));
        if (actionSize <= 0) throw new ArgumentOutOfRangeException(nameof(actionSize));
        if (hidden <= 0) throw new ArgumentOutOfRangeException(nameof(hidden));
        _stateSize = stateSize;
        _actionSize = actionSize;
        _hidden = hidden;
        InitializationStrategy = initializationStrategy;
        _state = new DenseLayer<T>(hidden, (IActivationFunction<T>)new ReLUActivation<T>(), initializationStrategy);
        RegisterSubLayer(_state);
    }

    /// <summary>The number of state values.</summary>
    public int StateSize => _stateSize;

    /// <summary>The number of action values.</summary>
    public int ActionSize => _actionSize;

    /// <summary>The width of the layer over the state.</summary>
    public int Hidden => _hidden;

    /// <inheritdoc/>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank == 2
            ? new[]
            {
                new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_hidden + _actionSize)),
            }
            : null;

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 2 || input.Shape[1] != _stateSize + _actionSize)
            throw new ArgumentException(
                $"Expected [batch, {_stateSize} state + {_actionSize} action], got [{string.Join(", ", input.Shape.ToArray())}].",
                nameof(input));
        int batch = input.Shape[0];
        var features = _state.Forward(Engine.TensorSlice(input, new[] { 0, 0 }, new[] { batch, _stateSize }));
        return Engine.TensorConcatenate(
            new[] { features, Engine.TensorSlice(input, new[] { 0, _stateSize }, new[] { batch, _actionSize }) }, 1);
    }

    /// <inheritdoc/>
    public override void UpdateParameters(T learningRate) => _state.UpdateParameters(learningRate);

    /// <inheritdoc/>
    public override void ResetState() => _state.ResetState();
}
