using AiDotNet.Interfaces;
using AiDotNet.Models.Inputs;

namespace AiDotNet.Helpers;

/// <summary>
/// A model that learns from a 0/1 value per row besides the features and the targets: who was treated, or whose event
/// was observed.
/// </summary>
internal interface IRowIndicatorModel
{
    /// <summary>
    /// The values waiting for the next Train, which uses and clears them, or null. Without them Train reads them from the
    /// features.
    /// </summary>
    Vector<int>? GetWaitingIndicators();

    /// <summary>Sets or clears the values for the next Train.</summary>
    void SetWaitingIndicators(Vector<int>? indicators);
}

/// <summary>
/// A model whose predictions cannot be compared with the targets it was trained on, so that an error, R² or accuracy
/// would mean nothing.
/// </summary>
internal interface IModelWithoutScores
{
    /// <summary>Why there is no score, and what to use instead.</summary>
    string NoScoreReason { get; }
}

/// <summary>
/// Thrown by <see cref="MissingScores.Read{TValue}"/> when a requested score cannot be computed for the model's
/// prediction/target layout (e.g. class-index targets against class-score logits).
/// </summary>
internal sealed class UnavailableScoreException : InvalidOperationException
{
    internal UnavailableScoreException(string message) : base(message) { }
}

/// <summary>
/// Scores that don't exist: reading one throws an error with the reason instead of returning a number without meaning.
/// </summary>
internal static class MissingScores
{
    /// <summary>Why the model has no scores, or <c>null</c> when it has them.</summary>
    internal static string? ReasonFor(object? model) => (model as IModelWithoutScores)?.NoScoreReason;

    /// <summary>The value, or an error with the reason why there is none.</summary>
    /// <exception cref="UnavailableScoreException">There is a reason.</exception>
    internal static TValue Read<TValue>(TValue value, string? reason, string name)
        => reason is null ? value : throw new UnavailableScoreException($"{name} is not available. {reason}");

    /// <summary>Stops a search that would have to rank models by a score that doesn't exist.</summary>
    /// <exception cref="NotSupportedException">The model has no score.</exception>
    internal static void RefuseRanking(object? model, string search)
    {
        if (ReasonFor(model) is { } reason)
        {
            throw new NotSupportedException(
                $"{search} compares models by their score, and {NameOf(model?.GetType())} has none. {reason}");
        }
    }

    /// <summary>Stops a search over model types when one of them has no score.</summary>
    /// <exception cref="NotSupportedException">A type has no score.</exception>
    internal static void RefuseRanking(IEnumerable<Type> modelTypes, string search)
    {
        var without = modelTypes.Where(typeof(IModelWithoutScores).IsAssignableFrom).Select(NameOf).Distinct().ToList();
        if (without.Count > 0)
        {
            throw new NotSupportedException(
                $"{search} compares models by their score, and these have none: {string.Join(", ", without)}. Their " +
                "predictions are effects or chances of treatment, which cannot be compared with the targets.");
        }
    }

    // "TLearner" rather than "TLearner`1".
    private static string NameOf(Type? type) => type?.Name.Split('`')[0] ?? "the model";
}

/// <summary>
/// The rules for <see cref="TrainingRowData{T, TInput, TOutput}"/>, shared by the builder and cross-validation: what
/// is valid, how it follows its rows, and how it reaches a model.
/// </summary>
internal static class TrainingRows
{
    /// <summary>Checks that every per-row setting has one entry per row and that the settings are complete.</summary>
    public static void Validate<T, TInput, TOutput>(TrainingRowData<T, TInput, TOutput> data, int rows)
    {
        RequireLength(data.SampleWeights?.Length, rows, nameof(data.SampleWeights));
        RequireLength(data.InitialScores?.Rows, rows, nameof(data.InitialScores));
        RequireLength(data.QueryGroups?.Length, rows, nameof(data.QueryGroups));
        RequireLength(data.LabelLowerBounds?.Length, rows, nameof(data.LabelLowerBounds));
        RequireLength(data.LabelUpperBounds?.Length, rows, nameof(data.LabelUpperBounds));
        RequireLength(data.Indicators?.Length, rows, IndicatorsName);

        if ((data.ValidationFeatures is null) != (data.ValidationLabels is null))
        {
            throw new ArgumentException("ValidationFeatures and ValidationLabels must be given together.");
        }

        if (data.ValidationFeatures is { } features && data.ValidationLabels is { } labels)
        {
            int validationRows = ConversionsHelper.GetSampleCount<T, TInput>(features);
            int validationTargets = ConversionsHelper.GetSampleCount<T, TOutput>(labels);
            if (validationRows != validationTargets)
            {
                throw new ArgumentException(
                    $"ValidationFeatures has {validationRows} rows but ValidationLabels has {validationTargets}.");
            }
        }

        if (data.ValidationRowData is not { } validation) return;
        if (data.ValidationLabels is not { } validationLabels)
        {
            throw new ArgumentException("ValidationRowData needs ValidationFeatures and ValidationLabels.");
        }

        if (HasValidationSet(validation))
        {
            throw new ArgumentException("ValidationRowData describes a validation set and cannot have one of its own.");
        }

        Validate(validation, ConversionsHelper.GetSampleCount<T, TOutput>(validationLabels));
    }

    /// <summary>A copy that can be changed without touching the caller's object. The settings are shared.</summary>
    public static TrainingRowData<T, TInput, TOutput> Copy<T, TInput, TOutput>(TrainingRowData<T, TInput, TOutput> data)
        => new()
        {
            SampleWeights = data.SampleWeights,
            InitialScores = data.InitialScores,
            QueryGroups = data.QueryGroups,
            LabelLowerBounds = data.LabelLowerBounds,
            LabelUpperBounds = data.LabelUpperBounds,
            Indicators = data.Indicators,
            ValidationFeatures = data.ValidationFeatures,
            ValidationLabels = data.ValidationLabels,
            ValidationRowData = data.ValidationRowData,
        };

    /// <summary>The settings of the given rows. The validation set is kept as it is.</summary>
    public static TrainingRowData<T, TInput, TOutput>? Select<T, TInput, TOutput>(
        TrainingRowData<T, TInput, TOutput>? data, int[] rows)
        => data is null ? null : new TrainingRowData<T, TInput, TOutput>
        {
            SampleWeights = data.SampleWeights is null ? null : Data.BatchGather.Elements(data.SampleWeights, rows),
            InitialScores = data.InitialScores is null ? null : Data.BatchGather.Rows(data.InitialScores, rows),
            QueryGroups = data.QueryGroups is null ? null : rows.Select(r => data.QueryGroups[r]).ToArray(),
            LabelLowerBounds = data.LabelLowerBounds is null ? null : Data.BatchGather.Elements(data.LabelLowerBounds, rows),
            LabelUpperBounds = data.LabelUpperBounds is null ? null : Data.BatchGather.Elements(data.LabelUpperBounds, rows),
            Indicators = data.Indicators is null ? null : Data.BatchGather.Elements(data.Indicators, rows),
            ValidationFeatures = data.ValidationFeatures,
            ValidationLabels = data.ValidationLabels,
            ValidationRowData = data.ValidationRowData,
        };

    /// <summary>Throws when a ranking group has rows on both sides of a split.</summary>
    public static void RequireWholeGroups(int[]? groups, int[] trainingRows, int[] heldOutRows)
    {
        if (groups is null) return;
        var training = new HashSet<int>(trainingRows.Select(r => groups[r]));
        foreach (int row in heldOutRows)
        {
            if (training.Contains(groups[row]))
            {
                throw new ArgumentException(
                    $"The split puts rows of query group {groups[row]} in both training and evaluation. Use a splitter " +
                    "that keeps groups whole, such as group k-fold.");
            }
        }
    }

    /// <summary>The rows of each group, groups in order of first appearance.</summary>
    public static int[][] RowsByGroup(int[] groups)
        => Enumerable.Range(0, groups.Length).GroupBy(row => groups[row]).Select(g => g.ToArray()).ToArray();

    /// <summary>
    /// Splits whole groups in the order they appear: the first train and the last test. Each part takes groups while
    /// it stays within its share of the rows, and gets at least one.
    /// </summary>
    public static (int[] Train, int[] Validation, int[] Test) SplitGroups(
        int[] queryGroups, double trainShare, double validationShare, bool ownValidation)
    {
        int[][] groups = RowsByGroup(queryGroups);
        int parts = ownValidation ? 3 : 2;
        if (groups.Length < parts)
        {
            throw new ArgumentException(
                $"The split needs at least {parts} query groups, one for each part, and the data has {groups.Length}.");
        }

        double heldOutStart = trainShare + validationShare;
        int trainEnd = GroupsWithin(groups, queryGroups.Length * (ownValidation ? trainShare : heldOutStart));
        trainEnd = Math.Min(Math.Max(trainEnd, 1), groups.Length - parts + 1);
        int validationEnd = trainEnd;
        if (ownValidation)
        {
            validationEnd = GroupsWithin(groups, queryGroups.Length * heldOutStart);
            validationEnd = Math.Min(Math.Max(validationEnd, trainEnd + 1), groups.Length - 1);
        }

        return (Rows(0, trainEnd), Rows(trainEnd, validationEnd), Rows(validationEnd, groups.Length));

        int[] Rows(int start, int end) => groups.Skip(start).Take(end - start).SelectMany(g => g).ToArray();
    }

    /// <summary>
    /// Splits whole groups in random order into parts of about the given numbers of rows. Every part that is to have
    /// rows gets at least one group.
    /// </summary>
    public static (int[] Train, int[] Validation, int[] Test) ShuffleGroups(
        int[] queryGroups, int trainRows, int validationRows, int testRows, Random random)
    {
        int[][] groups = RowsByGroup(queryGroups).OrderBy(_ => random.Next()).ToArray();
        int validationMinimum = validationRows > 0 ? 1 : 0;
        int testMinimum = testRows > 0 ? 1 : 0;
        int parts = (trainRows > 0 ? 1 : 0) + validationMinimum + testMinimum;
        if (groups.Length < parts)
        {
            throw new ArgumentException(
                $"The split needs at least {parts} query groups, one for each part, and the data has {groups.Length}.");
        }

        int trainEnd = End(0, trainRows, trainRows, validationMinimum + testMinimum);
        int validationEnd = End(trainEnd, validationRows, trainRows + validationRows, testMinimum);
        return (Rows(0, trainEnd), Rows(trainEnd, validationEnd), Rows(validationEnd, groups.Length));

        int End(int start, int own, int rowsSoFar, int groupsAfter)
        {
            if (own == 0) return start;
            return groupsAfter == 0
                ? groups.Length
                : Math.Min(Math.Max(GroupsWithin(groups, rowsSoFar), start + 1), groups.Length - groupsAfter);
        }

        int[] Rows(int start, int end) => groups.Skip(start).Take(end - start).SelectMany(g => g).ToArray();
    }

    private static int GroupsWithin(int[][] groups, double rows)
    {
        int taken = 0;
        int count = 0;
        while (count < groups.Length && taken + groups[count].Length <= rows + 1e-9) taken += groups[count++].Length;
        return count;
    }

    /// <summary>Throws unless query groups are the only setting, which is all a neural network can use.</summary>
    public static void RequireOnlyGroups<T, TInput, TOutput>(object model, TrainingRowData<T, TInput, TOutput> data)
    {
        if (data.SampleWeights is not null) throw TrainingWeights.NotSupported(model);
        string? other = SettingsBesidesWeights(data).FirstOrDefault(s => s != nameof(data.QueryGroups));
        if (other is not null)
        {
            throw new NotSupportedException($"{TrainingWeights.NameOf(model)} does not support {other}. Remove it.");
        }
    }

    /// <summary>Throws when <paramref name="model"/> has no way to receive the settings.</summary>
    public static void RequireSupport<T, TInput, TOutput>(object model, TrainingRowData<T, TInput, TOutput> data)
    {
        if (data.Indicators is not null && model is not IRowIndicatorModel)
        {
            throw new NotSupportedException($"{TrainingWeights.NameOf(model)} does not support {IndicatorsName}.");
        }

        if (model is IRowDataModel<T, TInput, TOutput>) return;
        string? other = SettingsBesidesWeights(data).FirstOrDefault();
        if (other is not null)
        {
            throw new NotSupportedException($"{TrainingWeights.NameOf(model)} does not support {other}. Remove it.");
        }

        if (data.SampleWeights is not null
            && model is not ISampleWeightedModel<T, TInput, TOutput> { SupportsSampleWeights: true })
        {
            throw TrainingWeights.NotSupported(model);
        }
    }

    /// <summary>Trains a model that fits in its own Train, with the row data if there is any.</summary>
    public static void Train<T, TInput, TOutput>(
        IFullModel<T, TInput, TOutput> model, TInput x, TOutput y, TrainingRowData<T, TInput, TOutput>? data)
    {
        if (data is null || IsEmpty(data))
        {
            model.Train(x, y);
            return;
        }

        RequireSupport(model, data);
        if (data.Indicators is { } indicators && model is IRowIndicatorModel receiver)
        {
            receiver.SetWaitingIndicators(indicators);
            try
            {
                var others = Copy(data);
                others.Indicators = null;
                Train(model, x, y, others);
            }
            finally
            {
                receiver.SetWaitingIndicators(null);
            }

            return;
        }

        if (data.SampleWeights is { } weights && !SettingsBesidesWeights(data).Any()
            && model is ISampleWeightedModel<T, TInput, TOutput> { SupportsSampleWeights: true } weighted)
        {
            weighted.Train(x, y, weights);
        }
        else if (model is IRowDataModel<T, TInput, TOutput> rowDataModel)
        {
            rowDataModel.Train(x, y, data);
        }
    }

    public static bool IsEmpty<T, TInput, TOutput>(TrainingRowData<T, TInput, TOutput> data)
        => data.SampleWeights is null && data.Indicators is null && !SettingsBesidesWeights(data).Any();

    private static bool HasValidationSet<T, TInput, TOutput>(TrainingRowData<T, TInput, TOutput> data)
        => data.ValidationFeatures is not null || data.ValidationLabels is not null || data.ValidationRowData is not null;

    private static IEnumerable<string> SettingsBesidesWeights<T, TInput, TOutput>(TrainingRowData<T, TInput, TOutput> data)
    {
        if (data.InitialScores is not null) yield return nameof(data.InitialScores);
        if (data.QueryGroups is not null) yield return nameof(data.QueryGroups);
        if (data.LabelLowerBounds is not null) yield return nameof(data.LabelLowerBounds);
        if (data.LabelUpperBounds is not null) yield return nameof(data.LabelUpperBounds);
        if (HasValidationSet(data)) yield return nameof(data.ValidationFeatures);
    }

    private const string IndicatorsName = "the treatment or event of each row";

    private static void RequireLength(int? length, int rows, string name)
    {
        if (length is { } given && given != rows)
        {
            throw new ArgumentException($"{name} has {given} entries for {rows} rows; give one per row.");
        }
    }
}
