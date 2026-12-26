using System.Collections.Generic;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;

namespace AiDotNet.NeuralNetworks.SyntheticData;

/// <summary>
/// Shared caller-facing shape contract for neural synthetic-tabular generators.
/// </summary>
/// <remarks>
/// These models consume one feature vector or a batch of feature vectors and emit the configured
/// table width. Their internal generators differ, but that public geometry is common and is derived
/// from the architecture rather than copied into every implementation.
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input, BatchOptional = true)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output, BatchOptional = true)]
public abstract class NeuralSyntheticTabularGeneratorBase<T> : NeuralNetworkBase<T>, IShapeContract
{
    /// <summary>Initializes the shared neural generator base.</summary>
    protected NeuralSyntheticTabularGeneratorBase(
        NeuralNetworkArchitecture<T> architecture,
        ILossFunction<T> lossFunction,
        double maxGradNorm)
        : base(architecture, lossFunction, maxGradNorm)
    {
    }

    /// <summary>Gives layers that run one after another the input widths they will see, without drawing weights.</summary>
    /// <returns>The width the last layer answers with; 0 when a layer does not say it.</returns>
    private protected static int ResolveChain(IEnumerable<ILayer<T>> layers, int width)
    {
        foreach (var layer in layers)
        {
            if (width <= 0) return 0;
            if (layer is not Layers.LayerBase<T> known) return 0;
            known.ResolveShapesOnly(new[] { 1, width });
            if (known is Layers.DropoutLayer<T>) continue;
            var output = known.GetOutputShape();
            width = output.Length == 0 ? 0 : output[output.Length - 1];
        }

        return width;
    }

    /// <summary>
    /// Whether a generator that was not fitted must build its layers again for rows of <paramref name="width"/> features.
    /// </summary>
    /// <param name="builtWidth">The number of features the layers are for.</param>
    /// <param name="width">The number of features of the input.</param>
    /// <exception cref="Exceptions.TensorShapeMismatchException">
    /// The layers are for another width and their weights are in use: building again would replace them with random ones.
    /// </exception>
    private protected bool MustBuildForWidth(int builtWidth, int width)
    {
        if (width <= 0 || width == builtWidth) return false;
        // The first width replaces no layer the caller supplied, so one already in use elsewhere does not stand in its way.
        var kept = builtWidth == 0 ? Architecture.Layers : null;
        if (!Layers.Any(layer => layer is Layers.LayerBase<T> { WeightsInUse: true } && kept?.Contains(layer) != true)) return true;
        // Weights given before the first input are for the layers the constructor made, which are the architecture's width.
        if (builtWidth == 0 && width == Architecture.CalculatedInputSize && width == Architecture.OutputSize) return false;
        throw new Exceptions.TensorShapeMismatchException(
            new[] { builtWidth }, new[] { width }, GetType().Name, "input features of a generator whose weights are in use");
    }

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank switch
        {
            1 =>
            [
                new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(Architecture.OutputSize)),
            ],
            2 =>
            [
                new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(Architecture.OutputSize)),
            ],
            _ => null,
        };
}
