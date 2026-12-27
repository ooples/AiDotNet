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
    private Func<TrainingProgress<T>, bool>? _fitEpochEnded;

    [Scratch]
    private bool _fitStopped;

    [Scratch]
    private int _fitEpoch;

    [Scratch]
    private int _fitEpochs;

    [Scratch]
    private bool _rowMakerTrained;

    // The mean loss of the epoch that runs, and the weight of the steps in it.
    [Scratch]
    private T _fitEpochLoss = MathHelper.GetNumericOperations<T>().Zero;

    [Scratch]
    private int _fitEpochLossRows;

    // Whether a fit has trained these weights, even one that was cancelled or failed. A copy or a saved model keeps it.
    // RegisterState declares it, since nothing is generated for this class.
    private bool _fitHasTrained;

    // The generators save it as their IsFitted.
    private bool _canMakeRows;

    /// <inheritdoc />
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        const string fitHasTrained = "NeuralSyntheticTabularGeneratorBase._fitHasTrained";
        state.DeclareBoolean(fitHasTrained, () => _fitHasTrained, value => _fitHasTrained = value);
        state.ResetWhenAbsent(fitHasTrained, () => _fitHasTrained = false);
    }

    /// <summary>
    /// Whether the generator can make rows: the value behind every generator's <c>IsFitted</c>. The first epoch of a fit
    /// clears it, so a fit that is cancelled or fails leaves no half-trained network that passes for a fitted one. A fit
    /// that was stopped sets it only when the networks that make the rows had an epoch.
    /// </summary>
    private protected bool CanMakeRows
    {
        get => _canMakeRows;
        set => _canMakeRows = value && (!_fitStopped || _rowMakerTrained);
    }

    /// <summary>
    /// Whether the next fit has to build its networks again. The weights of a cancelled fit do not count as fitted, but the
    /// next fit must not go on from them either.
    /// </summary>
    private protected bool NextFitStartsOver => _canMakeRows || _fitHasTrained;

    /// <summary>
    /// Runs <paramref name="fit"/> and reports each finished epoch (its index, the planned number and its mean loss) to
    /// <paramref name="epochEnded"/>, which ends the fit by returning false. The generator then keeps what it has learned.
    /// An epoch whose training recorded no loss says so in <see cref="TrainingProgress{T}.NoLossReason"/>.
    /// </summary>
    internal void FitWithProgress(Action fit, Func<TrainingProgress<T>, bool>? epochEnded)
    {
        _fitEpochEnded = epochEnded;
        _fitStopped = false;
        try
        {
            fit();
        }
        finally
        {
            _fitEpochEnded = null;
            _fitStopped = false;
        }
    }

    /// <summary>
    /// Refuses a plan that never trains the networks that make the rows, before the fit changes anything. Such a fit used to
    /// complete, and the generator then made rows from random weights.
    /// </summary>
    /// <param name="epochs">The planned epochs of those networks.</param>
    /// <param name="remedy">What the caller can change.</param>
    /// <exception cref="ArgumentException">No epoch is planned for them.</exception>
    private protected void RequireRowMakerEpochs(int epochs, string remedy)
    {
        if (epochs < 1)
            throw new ArgumentException($"{GetType().Name} would not train the network that makes the rows, which would then be random. {remedy}");
    }

    /// <summary>Called at the start of every epoch of a fit. False when the fit must end here.</summary>
    /// <param name="epoch">The epoch that is about to start, counted from 0 over all phases of the fit.</param>
    /// <param name="epochs">The planned number of epochs of all phases.</param>
    /// <exception cref="OperationCanceledException">The token given to <c>FitAsync</c> was cancelled.</exception>
    private protected bool BeginFitEpoch(int epoch, int epochs)
    {
        if (epoch == 0) _canMakeRows = _rowMakerTrained = false;
        BuildCancellation.ThrowIfRequested();
        (_fitEpoch, _fitEpochs) = (epoch, epochs);
        (_fitEpochLoss, _fitEpochLossRows) = (NumOps.Zero, 0);
        if (_fitStopped) return false;
        _fitHasTrained = true;
        return true;
    }

    /// <summary>
    /// Adds the loss of one training step to the mean of the running epoch. Only for generators that train on one
    /// objective: the losses of networks that compete, or of phases with other objectives, have no meaningful mean.
    /// </summary>
    /// <param name="loss">The loss the step trained on, as its objective defines it.</param>
    /// <param name="rows">The weight of the step in the mean: its rows when the loss is their average.</param>
    private protected void RecordFitLoss(T loss, int rows = 1)
    {
        _fitEpochLossRows += rows;
        // A running mean, since a sum could overflow a small number type. It keeps a loss that is not finite visible.
        T share = NumOps.FromDouble((double)rows / _fitEpochLossRows);
        _fitEpochLoss = NumOps.Add(_fitEpochLoss, NumOps.Multiply(NumOps.Subtract(loss, _fitEpochLoss), share));
    }

    /// <summary>Called when the epoch that <see cref="BeginFitEpoch"/> started is complete, to report it.</summary>
    /// <param name="trainsRowMaker">
    /// Whether the epoch trained the networks that make the rows. False in a phase that only prepares for them, such as the
    /// training of an autoencoder before the network that makes its codes.
    /// </param>
    private protected void EndFitEpoch(bool trainsRowMaker = true)
    {
        _rowMakerTrained |= trainsRowMaker;
        if (_fitEpochEnded is not { } epochEnded) return;
        var progress = new TrainingProgress<T>(_fitEpoch, _fitEpochs, _fitEpochLoss, metrics: null, TimeSpan.Zero)
        {
            NoLossReason = _fitEpochLossRows > 0 ? null : "This generator of rows reports no single loss for this epoch.",
        };
        // After the last epoch there is nothing left to stop.
        if (!epochEnded(progress) && _fitEpoch + 1 < _fitEpochs) _fitStopped = true;
    }

    /// <summary>
    /// The rows of <paramref name="table"/> in a new random order, for one epoch. Each epoch goes through all of them in
    /// batches, the last one smaller when they do not divide evenly.
    /// </summary>
    /// <remarks>
    /// The data loaders of the reference code do the same: TabDDPM's FastTensorDataLoader (yandex-research/tab-ddpm,
    /// lib/data.py) takes <c>torch.randperm</c> each pass and adds a batch for the remainder, and TabSyn's training scripts
    /// (amazon-science/tabsyn, tabsyn/main.py and tabsyn/vae/main.py) use <c>DataLoader(shuffle = True)</c>, whose
    /// <c>drop_last</c> is false. Leaving out the rows after the last full batch kept them from ever being learned.
    /// </remarks>
    private protected static Matrix<T> MixRows(Matrix<T> table, Random random) => TakeRows(table, MixedOrder(table.Rows, random));

    /// <summary>The given rows of <paramref name="table"/>, in the given order.</summary>
    private protected static Matrix<T> TakeRows(Matrix<T> table, int[] rows)
    {
        // A table without columns of this kind stays as it is.
        if (table.Columns == 0) return table;
        var taken = new Matrix<T>(rows.Length, table.Columns);
        for (int i = 0; i < rows.Length; i++) taken.SetRow(i, table.GetRow(rows[i]));
        return taken;
    }

    /// <summary>The numbers 0 to <paramref name="count"/> - 1 in a random order (Fisher-Yates).</summary>
    private protected static int[] MixedOrder(int count, Random random)
    {
        var order = new int[count];
        for (int i = 0; i < count; i++) order[i] = i;
        for (int i = count - 1; i > 0; i--)
        {
            int j = random.Next(i + 1);
            (order[i], order[j]) = (order[j], order[i]);
        }

        return order;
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
    /// Whether a generator must build its layers again, which one that was fitted never does, for rows of <paramref name="width"/> features.
    /// </summary>
    /// <param name="builtWidth">The number of features the layers are for.</param>
    /// <param name="width">The number of features of the input.</param>
    /// <exception cref="Exceptions.TensorShapeMismatchException">
    /// The layers are for another width and their weights are in use: building again would replace them with random ones.
    /// </exception>
    private protected bool MustBuildForWidth(int builtWidth, int width)
    {
        if (width <= 0 || width == builtWidth) return false;
        // A fitted generator reads its columns encoded. Rows of the table itself resized its trained layers.
        if (CanMakeRows)
        {
            if (builtWidth <= 0) return false;
            throw new Exceptions.TensorShapeMismatchException(
                new[] { builtWidth }, new[] { width }, GetType().Name, "input features of a fitted generator, which reads encoded columns");
        }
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
