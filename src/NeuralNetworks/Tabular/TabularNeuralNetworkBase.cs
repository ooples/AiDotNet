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

    /// <summary>
    /// Whether <see cref="NeuralNetworkBase{T}.OnTrainingStepStarting"/> also runs, on all rows together, before a step whose
    /// gradient is computed in parts.
    /// </summary>
    private protected virtual bool PreparesWholeBatch => false;

    /// <inheritdoc/>
    private protected override void OnSplitTrainingStepStarting(IReadOnlyList<(Tensor<T> Input, Tensor<T> Target)> parts)
    {
        if (!PreparesWholeBatch) return;
        var filled = parts.Where(part => part.Input is { Length: > 0 } && part.Target is { Length: > 0 })
            .Select(part => part.Input.Rank > 1 ? part : (Input: OneRow(part.Input), Target: OneRow(part.Target))).ToArray();
        if (filled.Length == 0) return;
        OnTrainingStepStarting(Joined(filled.Select(part => part.Input).ToArray()), Joined(filled.Select(part => part.Target).ToArray()));

        Tensor<T> OneRow(Tensor<T> row) => Engine.Reshape(row, new[] { 1, row.Length });
        Tensor<T> Joined(Tensor<T>[] tables) => tables.Length == 1 ? tables[0] : Engine.TensorConcatenate(tables, axis: 0);
    }

    /// <summary>Gets the output of the first layer, the encoder, as one flat vector per row, without dropout and gradients.</summary>
    /// <param name="rows">The table, <c>[rows, columns]</c>.</param>
    private protected Tensor<T> EncodeRows(Tensor<T> rows)
    {
        bool training = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            using var noGradient = new Tensors.Engines.Autodiff.NoGradScope<T>();
            var encoded = Layers[0].Forward(rows).Contiguous();
            return encoded.Reshape(new[] { rows.Shape[0], encoded.Length / rows.Shape[0] });
        }
        finally
        {
            SetTrainingMode(training);
        }
    }

    /// <summary>Trains weights on rows without answers and returns the average loss of each epoch.</summary>
    /// <param name="rows">The table.</param>
    /// <param name="epochs">How often to go through the rows.</param>
    /// <param name="optimizer">The optimizer of this training alone.</param>
    /// <param name="batches">Makes the batches of one epoch. The first tensor of a batch has its rows.</param>
    /// <param name="loss">The average loss of a batch.</param>
    /// <param name="parameters">The weights to train.</param>
    private protected IReadOnlyList<double> PretrainOn(Tensor<T> rows, int epochs,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer, Func<Tensor<T>, IEnumerable<IReadOnlyList<Tensor<T>>>> batches,
        Func<IReadOnlyList<Tensor<T>>, Tensor<T>> loss, IReadOnlyList<Tensor<T>> parameters)
    {
        if (rows.Rank != 2 || rows.Shape[0] == 0)
            throw new ArgumentException("Pre-training needs a table of [rows, columns] with at least one row.", nameof(rows));
        var losses = new double[epochs];
        bool training = IsTrainingMode;
        SetTrainingMode(true);
        try
        {
            for (int epoch = 0; epoch < losses.Length; epoch++)
            {
                losses[epoch] = TrainEpoch();
            }
        }
        finally
        {
            SetTrainingMode(training);
            InvalidateWeightCachesAfterSuccessfulWeightUpdate();
        }
        return losses;

        // The mean loss per row.
        double TrainEpoch()
        {
            double total = 0;
            int seen = 0;
            foreach (var batch in batches(rows))
            {
                var average = TrainDeclaredObjective(new Training.TrainingObjective<T>(batch, loss)
                {
                    Optimizer = optimizer,
                    Parameters = () => parameters,
                });
                int count = batch[0].Shape[0];
                total += NumOps.ToDouble(average) * count;
                seen += count;
            }
            return total / seen;
        }
    }

    /// <inheritdoc/>
    /// <exception cref="InvalidDataException">The file was saved by an earlier version with other default layers.</exception>
    protected override void DeserializeNetworkSpecificData(BinaryReader reader)
    {
        base.DeserializeNetworkSpecificData(reader);
        if (Architecture.Layers is not { Count: > 0 } && HasOutdatedLayers)
            throw OutdatedFile();
    }

    /// <summary>The error for a file of an earlier version whose layers were different.</summary>
    private protected InvalidDataException OutdatedFile() => new(
        $"This {GetType().Name.Split('`')[0]} was saved by an earlier version of AiDotNet, whose layers differ from the "
        + "published model the network now follows. Its weights can't be used; train the network again.");
}
