using System.Collections.Generic;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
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
public abstract class NeuralSyntheticTabularGeneratorBase<T> : NeuralNetworkBase<T>, IShapeContract, IModelWithoutScores
{
    /// <summary>Initializes the shared neural generator base.</summary>
    protected NeuralSyntheticTabularGeneratorBase(
        NeuralNetworkArchitecture<T> architecture,
        ILossFunction<T> lossFunction,
        double maxGradNorm)
        : base(architecture, lossFunction, maxGradNorm)
    {
    }

    /// <summary>Invented rows have no row of the data to be compared with.</summary>
    string IModelWithoutScores.NoScoreReason =>
        "A generator invents new rows, so no prediction belongs to a row of the data. Make rows with GenerateSamples and " +
        "compare their distribution with the data.";

    // Who is told about the finished epochs of a fit, and may end it. Only set while a fit runs.
    [Scratch]
    private Func<int, int, bool>? _fitEpochEnded;

    [Scratch]
    private bool _fitStopped;

    [Scratch]
    private int _fitEpochsBegun;

    [Scratch]
    private int _fitEpochs;

    /// <summary>
    /// Runs <paramref name="fit"/> and reports each finished epoch (its index and the planned number) to
    /// <paramref name="epochEnded"/>, which ends the fit by returning false. The generator then keeps what it has learned.
    /// </summary>
    internal void FitWithProgress(Action fit, Func<int, int, bool>? epochEnded)
    {
        _fitEpochEnded = epochEnded;
        _fitStopped = false;
        _fitEpochsBegun = 0;
        _fitEpochs = 0;
        try
        {
            fit();
            if (!_fitStopped && _fitEpochsBegun > 0) epochEnded?.Invoke(_fitEpochsBegun - 1, _fitEpochs);
        }
        finally
        {
            _fitEpochEnded = null;
            _fitStopped = false;
        }
    }

    /// <summary>
    /// Called at the start of every epoch of a fit: reports the epoch before it, and is false when the fit must end here.
    /// </summary>
    /// <param name="epoch">The epoch that is about to start, counted from 0 over all phases of the fit.</param>
    /// <param name="epochs">The planned number of epochs of all phases.</param>
    /// <exception cref="OperationCanceledException">The token given to <c>FitAsync</c> was cancelled.</exception>
    private protected bool BeginFitEpoch(int epoch, int epochs)
    {
        BuildCancellation.ThrowIfRequested();
        if (_fitStopped) return false;
        if (epoch > 0 && _fitEpochEnded is { } ended && !ended(epoch - 1, epochs))
        {
            _fitStopped = true;
            return false;
        }

        _fitEpochsBegun = epoch + 1;
        _fitEpochs = epochs;
        return true;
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
