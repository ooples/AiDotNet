using AiDotNet.Interfaces;
using AiDotNet.Models.Inputs;

namespace AiDotNet.Helpers;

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

        if ((data.ValidationFeatures is null) != (data.ValidationLabels is null))
        {
            throw new ArgumentException("ValidationFeatures and ValidationLabels must be given together.");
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

    /// <summary>Throws when <paramref name="model"/> has no way to receive the settings.</summary>
    public static void RequireSupport<T, TInput, TOutput>(object model, TrainingRowData<T, TInput, TOutput> data)
    {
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
        => data.SampleWeights is null && !SettingsBesidesWeights(data).Any();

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

    private static void RequireLength(int? length, int rows, string name)
    {
        if (length is { } given && given != rows)
        {
            throw new ArgumentException($"{name} has {given} entries for {rows} rows; give one per row.");
        }
    }
}
