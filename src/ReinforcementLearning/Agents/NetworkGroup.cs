using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.ReinforcementLearning.Agents;

/// <summary>
/// Several chains of layers with one set of parameters: the functions of an agent that one optimizer trains together on
/// one loss, such as MuZero's representation, dynamics and prediction functions.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
// Part of an agent, not a model of its own: the agent carries the model metadata.
[ModelMetadataExempt]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
internal sealed partial class NetworkGroup<T> : NeuralNetworkBase<T>
{
    [Scratch]
    private readonly IReadOnlyList<(int InputSize, IReadOnlyList<ILayer<T>> Layers)> _parts;

    [Scratch]
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    /// <summary>Initializes the group.</summary>
    /// <param name="parts">The input width and the layers of every chain.</param>
    /// <param name="seed">The seed of the layers' initial weights.</param>
    /// <param name="optimizer">Trains every chain.</param>
    /// <param name="maxTensorGradientNorm">The largest gradient norm of each weight tensor by itself; 0 means no limit.</param>
    public NetworkGroup(
        IReadOnlyList<(int InputSize, IReadOnlyList<ILayer<T>> Layers)> parts, int? seed,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer, double maxTensorGradientNorm = 0.0)
        : base(
            new NeuralNetworkArchitecture<T>(
                inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
                inputSize: parts[0].InputSize, outputSize: 1)
            { RandomSeed = seed },
            new MeanSquaredErrorLoss<T>(), maxGradNorm: maxTensorGradientNorm)
    {
        _parts = parts;
        _optimizer = optimizer;
        foreach (var (_, layers) in parts)
            foreach (var layer in layers) Layers.Add(layer);
    }

    /// <inheritdoc/>
    protected internal override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer => _optimizer;

    /// <inheritdoc/>
    protected override IReadOnlyList<IReadOnlyList<Tensor<T>>> GradientClippingGroups(IReadOnlyList<Tensor<T>> trainableParameters)
        => trainableParameters.Select(tensor => (IReadOnlyList<Tensor<T>>)[tensor]).ToList();

    /// <summary>The output of chain <paramref name="part"/> for the rows of <paramref name="input"/>.</summary>
    internal Tensor<T> Run(int part, Tensor<T> input)
        => _parts[part].Layers.Aggregate(input, (value, layer) => layer.Forward(value));

    /// <summary>As <see cref="Run"/>, without recording anything for a gradient.</summary>
    internal Tensor<T> Evaluate(int part, Tensor<T> input)
    {
        using (new NoGradScope<T>())
            return Run(part, input);
    }

    /// <summary>One optimizer step on a scalar <paramref name="loss"/> of <paramref name="data"/>; returns the loss.</summary>
    internal T TrainOn(Tensor<T> data, Func<Tensor<T>, Tensor<T>> loss)
        => TrainCustomTapeStep(data, data, loss, static (value, _) => value);

    /// <summary>The constructor adds the layers: the base calls this before they are known.</summary>
    protected override void InitializeLayers()
    {
    }

    /// <inheritdoc/>
    /// <remarks><see cref="NeuralNetworkBase{T}.Layers"/> is not one chain, so every part is sized on its own.</remarks>
    protected override void ResolveLazyLayerShapes()
    {
        for (int part = 0; part < _parts.Count; part++) Evaluate(part, new Tensor<T>([1, _parts[part].InputSize]));
    }

    /// <summary>The output of the first chain.</summary>
    protected override Tensor<T> PredictCore(Tensor<T> input) => Run(0, input);

    /// <summary>The output of the first chain, recorded for a gradient.</summary>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Run(0, input);

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata() => new() { Name = "NetworkGroup" };
}
