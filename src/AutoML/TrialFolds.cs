using System.Reflection;
using AiDotNet.Attributes;
using AiDotNet.CrossValidators;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.AutoML;

/// <summary>The rows each fold of a cross-validated trial trains on and is scored on.</summary>
internal static class TrialFolds
{
    /// <summary>Metrics that have no value on a single row.</summary>
    private static readonly HashSet<MetricType> NeedSeveralRows = new()
    {
        MetricType.R2, MetricType.AdjustedR2, MetricType.ExplainedVarianceScore, MetricType.PearsonCorrelation,
        MetricType.SpearmanCorrelation, MetricType.KendallTau, MetricType.AUCROC, MetricType.ROCAUCScore, MetricType.AUCPR,
        MetricType.AveragePrecision, MetricType.CohenKappa, MetricType.GMean,
    };

    public static bool IsTimeSeriesModel(Type modelType)
    {
        var definition = modelType.IsGenericType ? modelType.GetGenericTypeDefinition() : modelType;
        return definition.GetCustomAttributes<ModelCategoryAttribute>(inherit: true)
            .Any(attribute => attribute.Category == ModelCategory.TimeSeriesModel);
    }

    public static bool IsTimeSeriesTask(AutoMLTaskFamily? task)
        => task is AutoMLTaskFamily.TimeSeriesForecasting or AutoMLTaskFamily.TimeSeriesAnomalyDetection;

    /// <summary>Throws when a search cannot be cross-validated this way.</summary>
    /// <param name="options">The configured cross-validation.</param>
    /// <param name="timeSeries">Whether the rows are a time series.</param>
    /// <param name="metric">The metric the search optimizes.</param>
    public static void Check(CrossValidationOptions options, bool timeSeries, MetricType metric)
    {
        switch (options.ValidationType)
        {
            case CrossValidationType.GroupKFold:
                throw new NotSupportedException(
                    "AutoML cannot use GroupKFold: it is not given the group of each row. Choose another ValidationType, or " +
                    "cross-validate one model with ConfigureCrossValidation(new GroupKFoldCrossValidator(groups)).");
            case CrossValidationType.Nested:
                throw new NotSupportedException(
                    "AutoML cannot use Nested cross-validation: it does not repeat the search inside each fold. Choose " +
                    "another ValidationType.");
            case CrossValidationType.LeaveOneOut when NeedSeveralRows.Contains(metric):
                throw new NotSupportedException(
                    $"{metric} has no value on a single row, so a search cannot optimize it with LeaveOneOut. Choose another " +
                    "metric, such as RMSE or Accuracy, or another ValidationType.");
        }

        if (timeSeries && options.ValidationType is not (CrossValidationType.KFold or CrossValidationType.Standard
            or CrossValidationType.TimeSeries))
        {
            throw new NotSupportedException(
                $"{options.ValidationType} trains on rows that come after the ones it is scored on, which a time series does " +
                "not allow. Use CrossValidationType.TimeSeries.");
        }

        if (options.ValidationType != CrossValidationType.LeaveOneOut
            && options.NumberOfFolds < (options.ValidationType is CrossValidationType.MonteCarlo ? 1 : 2))
        {
            throw new ArgumentOutOfRangeException(
                nameof(options), options.NumberOfFolds, "NumberOfFolds must be at least 2, or 1 for MonteCarlo.");
        }
    }

    /// <summary>Splits rows into folds.</summary>
    /// <param name="options">The configured cross-validation.</param>
    /// <param name="rows">The rows to split, in their original order for a time series.</param>
    /// <param name="timeSeries">Whether the rows are a time series: folds then never train on rows after the scored ones.</param>
    /// <param name="random">Shuffles the rows.</param>
    /// <param name="labelOf">The class label of a row; asked for stratified folds only.</param>
    public static IReadOnlyList<(int[] Training, int[] HeldOut)> Create(
        CrossValidationOptions options, int[] rows, bool timeSeries, Random random, Func<int, object?> labelOf)
    {
        var type = timeSeries ? CrossValidationType.TimeSeries : options.ValidationType;
        int folds = type == CrossValidationType.LeaveOneOut ? rows.Length : options.NumberOfFolds;
        if (type == CrossValidationType.MonteCarlo) return MonteCarlo(options, rows, random);

        int needed = type == CrossValidationType.TimeSeries ? folds + 1 : Math.Max(2, folds);
        if (needed > rows.Length)
        {
            throw new ArgumentException(
                $"{type} cross-validation with {folds} folds needs at least {needed} training rows; there are {rows.Length}.",
                nameof(options));
        }

        if (type == CrossValidationType.TimeSeries) return Expanding(rows, folds);
        if (type == CrossValidationType.StratifiedKFold) return Stratified(options, rows, random, labelOf);

        if (options.ShuffleData && type != CrossValidationType.LeaveOneOut)
        {
            rows = rows.ToArray();
            FoldPartition.Shuffle(rows, random);
        }

        return FoldPartition.Contiguous(rows, folds).ToList();
    }

    // scikit-learn's TimeSeriesSplit: the last rows in equal parts, each scored by a model of everything before it.
    private static List<(int[], int[])> Expanding(int[] rows, int folds)
    {
        int size = rows.Length / (folds + 1);
        return Enumerable.Range(0, folds)
            .Select(fold => rows.Length - ((folds - fold) * size))
            .Select(start => (rows.Take(start).ToArray(), rows.Skip(start).Take(size).ToArray()))
            .ToList();
    }

    private static List<(int[], int[])> Stratified(
        CrossValidationOptions options, int[] rows, Random random, Func<int, object?> labelOf)
    {
        var classes = Enumerable.Range(0, rows.Length)
            .GroupBy(position => labelOf(rows[position]))
            .Select(members => members.ToList())
            .ToList();
        if (classes.All(members => members.Count < options.NumberOfFolds))
        {
            throw new ArgumentException(
                $"No class has {options.NumberOfFolds} rows, so StratifiedKFold cannot spread the classes over the folds. Use " +
                "fewer folds, or KFold for a numeric target.", nameof(options));
        }

        if (options.ShuffleData)
        {
            foreach (var members in classes) FoldPartition.Shuffle(members, random);
        }

        return FoldPartition.Stratified(classes, rows.Length, options.NumberOfFolds)
            .Select(fold => (Array.ConvertAll(fold.trainIndices, position => rows[position]),
                Array.ConvertAll(fold.testIndices, position => rows[position])))
            .ToList();
    }

    // scikit-learn's ShuffleSplit: independent random splits.
    private static List<(int[], int[])> MonteCarlo(CrossValidationOptions options, int[] rows, Random random)
    {
        double share = (options as MonteCarloValidationOptions ?? new MonteCarloValidationOptions()).ValidationSize;
        int heldOut = (int)Math.Ceiling(rows.Length * share);
        if (!(share > 0) || heldOut >= rows.Length)
        {
            throw new ArgumentException(
                $"A ValidationSize of {share} leaves no rows to train on or to score, out of {rows.Length}.", nameof(options));
        }

        var folds = new List<(int[], int[])>();
        for (int fold = 0; fold < options.NumberOfFolds; fold++)
        {
            var shuffled = rows.ToArray();
            FoldPartition.Shuffle(shuffled, random);
            folds.Add((shuffled.Skip(heldOut).ToArray(), shuffled.Take(heldOut).ToArray()));
        }

        return folds;
    }
}
