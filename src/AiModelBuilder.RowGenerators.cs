using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.SyntheticData;

namespace AiDotNet;

public partial class AiModelBuilder<T, TInput, TOutput>
{
    /// <summary>
    /// Fits a generator of rows on the whole table by its own rule and for the epochs of its own options: there is no split,
    /// no score and no optimizer from outside.
    /// </summary>
    private async Task FitRowGenerator(
        ISyntheticTabularGenerator<T> generator, TInput rows, EpochProgressBridge? epochBridge, CancellationToken cancellationToken)
    {
        var table = rows switch
        {
            Matrix<T> matrix => matrix,
            Tensor<T> { Rank: 2 } tensor => tensor.ToMatrix(),
            _ => throw new NotSupportedException(
                $"{ModelName(generator)} learns from a table: give one row per record and one column per value.")
        };

        ReportUnusedGeneratorSettings(generator);
        var columns = GeneratorColumns(generator, table.Columns);
        if (generator is not NeuralSyntheticTabularGeneratorBase<T> network)
        {
            await generator.FitAsync(table, columns, epochs: null, cancellationToken).ConfigureAwait(false);
            return;
        }

        // A cancelled build returns the model trained so far, so the token only ends the fit between two epochs, through
        // the bridge, instead of throwing inside it.
        using var untilTheEpochEnds = BuildCancellation.Enter(CancellationToken.None);
        network.FitWithProgress(
            () => generator.Fit(table, columns),
            epochBridge is null
                ? null
                : (epoch, epochs) => epochBridge.OnEpochWithoutLoss(epoch, epochs, "A generator of rows reports no loss."));
        if (!generator.IsFitted)
        {
            _trainingNotices.Add(
                $"The training of {ModelName(generator)} was stopped before the networks that make its rows had learned "
                + "anything, so it makes no rows. Let it train longer.");
        }
    }

    /// <summary>What the generator's options say the columns hold. A wrong guess would make half categories.</summary>
    private static IReadOnlyList<ColumnMetadata> GeneratorColumns(ISyntheticTabularGenerator<T> generator, int count)
    {
        var options = (generator as IConfigurableModel<T>)?.GetOptions() as SyntheticDataGeneratorOptions<T>;
        if (options?.Columns is not { } columns)
        {
            throw new InvalidOperationException(
                $"{ModelName(generator)} was not told what the {count} columns of the data hold. Set Columns on its options "
                + "to one ColumnMetadata per column, in the order of the columns: Continuous, Discrete or Categorical.");
        }

        if (columns.Count != count)
        {
            throw new InvalidOperationException(
                $"The options of {ModelName(generator)} describe {columns.Count} columns, but the data has {count}. "
                + "Set Columns to one ColumnMetadata per column, in the order of the columns.");
        }

        return columns;
    }

    private void ReportUnusedGeneratorSettings(ISyntheticTabularGenerator<T> generator)
    {
        if (_optimizer is not null && !_trainsWithModelOptimizer)
            _trainingNotices.Add($"The configured optimizer was not used: {ModelName(generator)} trains with optimizers of its own.");
        if (_preprocessingPipeline is not null)
            _trainingNotices.Add(
                $"The configured preprocessing was not used: {ModelName(generator)} scales the columns itself, so that the made " +
                "rows have the units of the data.");
    }
}
