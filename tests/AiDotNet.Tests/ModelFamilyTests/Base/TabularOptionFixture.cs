using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Tabular;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// Trains a network for tables on several rows where one row can't show an option: rows that are normalized together need a
/// batch to split, thresholds start at percentiles of the rows, neighbours are other rows, and pre-training has settings of its own.
/// </summary>
internal static class TabularOptionFixture
{
    private const int Rows = 16;

    /// <summary>Sizes the options so that a table of 16 rows shows <paramref name="option"/>.</summary>
    internal static void Prepare(TabularNetworkOptions options, string option, Action<string, object?> set)
    {
        // The table falls into four groups.
        if (option == "VirtualBatchSize") set(option, 4);
        // One entry for each of the ten columns; the two categories share a group.
        if (option == "ColumnGroups") set(option, new[] { 0, 0, 1, 2, 3, 4, 5, 6, 7, 8 });
        if (option == "NumNeighbors") set(option, 4);
        if (option == "BinaryColumns") set(option, new[] { 9 });
        if (IsAveraging(option))
        {
            set("CheckpointInterval", 2);
            set("AveragedCheckpoints", 2);
        }
        if (option.StartsWith("Pretraining", StringComparison.Ordinal))
        {
            set("PretrainingEpochs", 2);
            set("PretrainingBatchSize", 8);
        }
    }

    /// <summary>Trains in the way that uses <paramref name="option"/>, or returns false if ordinary training does.</summary>
    internal static bool TryTrain<T>(TabularNeuralNetworkBase<T> network, int columns, string option)
    {
        if (option.StartsWith("Pretraining", StringComparison.Ordinal) && network is IPretrainsOnRows<T> learner)
        {
            learner.Pretrain(Table<T>(columns), epochs: null, batchSize: null);
            return true;
        }
        if (network is NODENetwork<T> node && IsAveraging(option))
        {
            for (int step = 0; step < 6; step++) TrainOnRows();
            node.AverageCheckpoints();
            return true;
        }
        if (!NeedsRows(option)) return false;
        TrainOnRows();
        return true;

        void TrainOnRows() => network.Train(Table<T>(columns), Numbers<T>(Rows, network.Architecture.OutputSize, seed: 7));
    }

    private static bool NeedsRows(string option) => option is "VirtualBatchSize" or "BatchNormalizationMomentum"
        or "ThresholdInitBeta" or "ThresholdInitCutoff"
        or "NumNeighbors" or "ContextDropoutRate" or "RetrievalTemperature";

    private static bool IsAveraging(string option) => option is "CheckpointInterval" or "AveragedCheckpoints";

    // The first two columns are the categories that PrepareTable declares, with 3 and 4 values.
    private static Tensor<T> Table<T>(int columns)
    {
        var random = new Random(3);
        var values = new double[Rows * columns];
        for (int i = 0; i < values.Length; i++)
            values[i] = (i % columns) switch
            {
                0 => random.Next(3),
                1 => random.Next(4),
                _ => 2 * random.NextDouble() - 1,
            };
        return new Tensor<double>(values, new[] { Rows, columns }).Cast<T>();
    }

    private static Tensor<T> Numbers<T>(int rows, int columns, int seed)
    {
        var random = new Random(seed);
        return new Tensor<double>(Enumerable.Range(0, rows * columns).Select(_ => random.NextDouble()).ToArray(), new[] { rows, columns }).Cast<T>();
    }
}
