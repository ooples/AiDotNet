using System.Collections.Generic;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Tabular;

/// <summary>Shared public shape law for architecture-driven tabular neural networks.</summary>
[TensorLayout(TensorAxis.Batch, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input, BatchOptional = true)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output, BatchOptional = true)]
public abstract class TabularNeuralNetworkBase<T> : NeuralNetworkBase<T>, IShapeContract
{
    /// <summary>Initializes the common tabular network base.</summary>
    protected TabularNeuralNetworkBase(
        NeuralNetworkArchitecture<T> architecture,
        ILossFunction<T> lossFunction,
        double maxGradNorm)
        : base(architecture, lossFunction, maxGradNorm)
    {
    }

    /// <summary>Initializes a network that clips gradients as its options say.</summary>
    /// <param name="architecture">The number of columns and outputs, and the task.</param>
    /// <param name="lossFunction">The training loss.</param>
    /// <param name="options">The settings.</param>
    private protected TabularNeuralNetworkBase(
        NeuralNetworkArchitecture<T> architecture,
        ILossFunction<T> lossFunction,
        TabularNetworkOptions options)
        : this(architecture, lossFunction, options.MaxGradNorm)
    {
        // These options don't clip by default, so a norm in them, 1 included, is one that was chosen. Assigning it says so;
        // the constructor alone can't tell 1 from the library's default.
        MaxGradNorm = NumOps.FromDouble(options.MaxGradNorm);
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

    /// <summary>
    /// Whether the restored layers are those an earlier version of this network built by default. Such a file loads without
    /// an error into layers that no longer match the network's options, so it is refused.
    /// </summary>
    private protected virtual bool HasOutdatedLayers => false;

    /// <inheritdoc/>
    /// <exception cref="InvalidDataException">The file was saved by an earlier version with other default layers.</exception>
    protected override void DeserializeNetworkSpecificData(BinaryReader reader)
    {
        base.DeserializeNetworkSpecificData(reader);
        if (Architecture.Layers is not { Count: > 0 } && HasOutdatedLayers)
            throw new InvalidDataException(
                $"This {GetType().Name.Split('`')[0]} was saved by an earlier version of AiDotNet, whose layers differ from the "
                + "published model the network now follows. Its weights can't be used; train the network again.");
    }
}
