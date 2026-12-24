using System.Collections.Generic;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.SyntheticData;

/// <summary>
/// Shared base of the neural generators for tables: it takes the caller's table apart before a generator trains on it and
/// puts the generated rows together again.
/// </summary>
/// <remarks>
/// <para>
/// A generator implements <see cref="FitInternal"/> and <see cref="GenerateInternal"/>. Both work on category numbers (0, 1,
/// 2, ...), whatever values the caller's categories have.
/// </para>
/// <para>
/// <b>For Beginners:</b> A generator studies a whole table and then writes new rows that look like it. Give it the table with
/// <see cref="Fit"/>, or let the model builder do it: <c>new AiModelBuilder(...).ConfigureModel(generator).Build(table)</c>.
/// The builder gives the generator every row; it holds none back for validation or testing.
/// </para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input, BatchOptional = true)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output, BatchOptional = true)]
public abstract partial class NeuralSyntheticTabularGeneratorBase<T> : NeuralNetworkBase<T>, IShapeContract,
    ISyntheticTabularGenerator<T>, IFitsTable<T>
{
    // Version 0: every generator kept its own columns, and a category's value could be stored as another one's number.
    private const int TableLayoutVersion = 1;

    private List<ColumnMetadata> _columns = new();

    [Scratch]
    private bool _isFitting;

    /// <summary>Initializes the shared neural generator base.</summary>
    protected NeuralSyntheticTabularGeneratorBase(
        NeuralNetworkArchitecture<T> architecture,
        ILossFunction<T> lossFunction,
        double maxGradNorm)
        : base(architecture, lossFunction, maxGradNorm)
    {
    }

    /// <summary>
    /// The columns the generator was fitted on, with the types it used: those of the caller, or the detected ones when the
    /// caller gave none. Empty before a fit.
    /// </summary>
    public IReadOnlyList<ColumnMetadata> Columns => _columns.AsReadOnly();

    /// <inheritdoc />
    public bool IsFitted { get; private set; }

    /// <summary>The number of epochs of a fit that names none, or 0 when the options count training steps instead.</summary>
    protected abstract int DefaultEpochs { get; }

    /// <summary>The generator's own options.</summary>
    protected abstract SyntheticDataGeneratorOptions<T> GeneratorOptions { get; }

    /// <summary>The smallest number of epochs the generator accepts.</summary>
    protected virtual int MinimumEpochs => 1;

    /// <summary>Whether the generator can write rows with a given category.</summary>
    protected virtual bool SupportsConditions => false;

    /// <summary>Whether the generator learns from tables with missing (NaN) cells.</summary>
    protected virtual bool SupportsMissingValues => false;

    /// <inheritdoc />
    public override ModelOptions GetOptions() => GeneratorOptions;

    /// <inheritdoc />
    protected override string? TrainingUnavailableReason => _isFitting
        ? base.TrainingUnavailableReason
        : $"{GetType().Name.Split('`')[0]} learns from a whole table, not from an input and a target. Call Fit(table, columns), "
            + "or give the table to AiModelBuilder: ConfigureModel(generator).Build(table). A target is just another column of "
            + "the table.";

    /// <inheritdoc />
    public void Fit(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns, int? epochs = null)
        => FitCore(data, columns, epochs, CancellationToken.None);

    /// <inheritdoc />
    public Task FitAsync(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns, int? epochs = null, CancellationToken ct = default)
        => Task.Run(() => FitCore(data, columns, epochs, ct), ct);

    void IFitsTable<T>.FitTable(Matrix<T> table, CancellationToken cancellationToken)
        => FitCore(table, GeneratorOptions.Columns ?? GeneratorTable<T>.DetectColumns(table), null, cancellationToken);

    bool IFitsTable<T>.ReadsStreams => ReadsStreams;

    void IFitsTable<T>.FitStream(StreamedTable<T> table, CancellationToken cancellationToken)
    {
        if (!ReadsStreams)
            throw new NotSupportedException($"{GetType().Name.Split('`')[0]} needs the whole table in memory.");
        cancellationToken.ThrowIfCancellationRequested();
        var given = GeneratorOptions.Columns;
        if (given is not null) GeneratorTable<T>.Validate(new Matrix<T>(1, table.Columns), given, 1, 1);

        IsFitted = false;
        _columns = new List<ColumnMetadata>();
        _isFitting = true;
        var prepared = new List<ColumnMetadata>(table.Columns);
        try
        {
            foreach (var (first, cells) in table.ColumnGroups())
            {
                cancellationToken.ThrowIfCancellationRequested();
                var group = PrepareColumns(cells, given is null
                    ? GeneratorTable<T>.DetectColumns(cells)
                    : given.Skip(first).Take(cells.Columns).ToList());
                var encoded = GeneratorTable<T>.Encode(cells, group, allowMissing: false);
                foreach (var column in group)
                {
                    column.ColumnIndex += first;
                    if (given is null) column.Name = $"column_{column.ColumnIndex}";
                }

                prepared.AddRange(group);
                LearnColumns(first, encoded, group);
            }

            _columns = prepared;
            FitStreamInternal(table, cancellationToken);
            IsFitted = true;
        }
        finally
        {
            _isFitting = false;
            if (!IsFitted) _columns = new List<ColumnMetadata>();
        }
    }

    /// <summary>Whether the generator can learn from a table that doesn't fit in memory.</summary>
    private protected virtual bool ReadsStreams => false;

    /// <summary>Takes what the generator needs to know of some columns before it trains on a stream.</summary>
    /// <param name="first">The number of the first of them. The groups come in order, starting with column 0.</param>
    /// <param name="cells">All rows of these columns, with category numbers in the categorical ones.</param>
    /// <param name="columns">The prepared descriptions of these columns.</param>
    private protected virtual void LearnColumns(int first, Matrix<T> cells, IReadOnlyList<ColumnMetadata> columns)
    {
    }

    /// <summary>Trains on a stream, after <see cref="LearnColumns"/> has seen every column.</summary>
    /// <param name="table">The caller's table; its blocks need <see cref="GeneratorTable{T}.Encode"/>.</param>
    /// <param name="cancellationToken">Stops the training between two steps.</param>
    private protected virtual void FitStreamInternal(StreamedTable<T> table, CancellationToken cancellationToken)
        => throw new NotSupportedException($"{GetType().Name.Split('`')[0]} needs the whole table in memory.");

    /// <inheritdoc />
    public Matrix<T> Generate(int numSamples, Vector<T>? conditionColumn = null, Vector<T>? conditionValue = null)
    {
        if (!IsFitted)
            throw new InvalidOperationException("The generator is not fitted. It must be fitted to a table before it can generate rows.");
        if (numSamples <= 0)
            throw new ArgumentOutOfRangeException(nameof(numSamples), "Number of samples must be positive.");
        GeneratorTable<T>.CheckConditions(numSamples, conditionColumn, conditionValue, _columns, SupportsConditions,
            GetType().Name.Split('`')[0]);
        return GeneratorTable<T>.Decode(GenerateInternal(numSamples, conditionColumn, conditionValue), _columns);
    }

    /// <summary>Checks what only this generator requires, before the last fit is given up.</summary>
    /// <param name="data">The caller's table.</param>
    /// <param name="columns">The caller's column descriptions.</param>
    /// <param name="epochs">Number of training epochs.</param>
    protected virtual void CheckFit(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns, int epochs)
    {
    }

    /// <summary>Numbers the columns, computes their statistics and lists the categories of those given without any.</summary>
    /// <param name="data">The caller's table.</param>
    /// <param name="columns">The caller's column descriptions, which stay as they are.</param>
    /// <returns>New descriptions, the ones <see cref="Columns"/> shows after the fit.</returns>
    protected virtual List<ColumnMetadata> PrepareColumns(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns)
        => GeneratorTable<T>.Prepare(data, columns);

    /// <summary>Trains the generator.</summary>
    /// <param name="data">The table, with category numbers in the categorical columns.</param>
    /// <param name="columns">The prepared column descriptions, the same as <see cref="Columns"/>.</param>
    /// <param name="epochs">Number of training epochs, or 0 for the number of training steps in the options.</param>
    /// <param name="cancellationToken">Stops the training between two epochs.</param>
    protected abstract void FitInternal(
        Matrix<T> data, IReadOnlyList<ColumnMetadata> columns, int epochs, CancellationToken cancellationToken);

    /// <summary>Writes new rows, with category numbers in the categorical columns.</summary>
    /// <param name="numSamples">Number of rows, at least 1.</param>
    /// <param name="conditionColumn">For each row the categorical column to fix, counted among the categorical columns, or null.</param>
    /// <param name="conditionValue">For each row the number of the category that column must have, or null.</param>
    protected abstract Matrix<T> GenerateInternal(int numSamples, Vector<T>? conditionColumn, Vector<T>? conditionValue);

    /// <inheritdoc />
    /// <exception cref="NotSupportedException">Always: a generator predicts no target.</exception>
    public override Dictionary<string, T> GetFeatureImportance()
        => throw new NotSupportedException(
            $"{GetType().Name.Split('`')[0]} predicts no target, so no column is more important than another for it. For feature "
            + "importances, train a prediction model on the real or the generated rows.");

    /// <inheritdoc />
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.DeclareLayoutVersion("NeuralSyntheticTabularGeneratorBase.$table", TableLayoutVersion, saved =>
        {
            if (saved < TableLayoutVersion)
                throw new InvalidDataException(
                    $"This {GetType().Name.Split('`')[0]} was saved by an earlier version of AiDotNet, which stored categories "
                    + "differently. Fit the generator again.");
        });
    }

    private void FitCore(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns, int? epochs, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        int epochCount = epochs ?? DefaultEpochs;
        GeneratorTable<T>.Validate(data, columns, epochs ?? Math.Max(epochCount, MinimumEpochs), MinimumEpochs);
        CheckFit(data, columns, epochCount);
        var prepared = PrepareColumns(data, columns);
        var table = GeneratorTable<T>.Encode(data, prepared, SupportsMissingValues);

        IsFitted = false;
        _columns = prepared;
        _isFitting = true;
        try
        {
            FitInternal(table, _columns, epochCount, cancellationToken);
            IsFitted = true;
        }
        finally
        {
            _isFitting = false;
            if (!IsFitted) _columns = new List<ColumnMetadata>();
        }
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
