namespace AiDotNet.Helpers;

/// <summary>
/// What every regression model needs of the rows it learns from and answers for, checked before anything changes.
/// scikit-learn refuses the same rows in <c>check_X_y</c>, <c>check_is_fitted</c> and <c>validate_data</c>: no rows, a
/// target count that differs from the row count, missing or infinite targets or features, an unfitted model, and another
/// number of columns than in training. Trees that send missing values to a side of a split accept them as features.
/// </summary>
internal static class RegressionTrainingRows
{
    /// <param name="x">The rows to learn from.</param>
    /// <param name="y">One target per row.</param>
    /// <param name="missingFeaturesAllowed">Whether the model has a place for missing features.</param>
    /// <param name="noFeaturesAllowed">Whether rows without features leave the model something to fit.</param>
    public static void Validate<T>(Matrix<T> x, Vector<T> y, bool missingFeaturesAllowed = false, bool noFeaturesAllowed = false)
    {
        if (x is null) throw new ArgumentNullException(nameof(x));
        if (y is null) throw new ArgumentNullException(nameof(y));
        if (x.Rows != y.Length)
        {
            throw new ArgumentException($"There are {y.Length} targets for {x.Rows} rows; give one per row.", nameof(y));
        }

        if (x.Rows == 0 || (x.Columns == 0 && !noFeaturesAllowed))
        {
            throw new ArgumentException($"Training needs at least one row and one feature; got {x.Rows} rows and {x.Columns} features.", nameof(x));
        }

        int bad = ConversionsHelper.IndexOfNonFinite<T>(y.AsSpan());
        if (bad >= 0)
        {
            throw new ArgumentException($"The target of row {bad} is missing or infinite. Remove the row or fill in its target.", nameof(y));
        }

        if (!missingFeaturesAllowed) RequireFiniteFeatures(x, nameof(x));
    }

    /// <param name="input">The rows to answer for.</param>
    /// <param name="fitted">Whether the model has been trained or loaded.</param>
    /// <param name="featureCount">The number of columns in training; 0 when the model does not know it.</param>
    /// <param name="missingFeaturesAllowed">Whether the model has a place for missing features.</param>
    public static void ValidateQuery<T>(Matrix<T> input, bool fitted, int featureCount, bool missingFeaturesAllowed = false)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (!fitted) throw new InvalidOperationException("The model must be trained before it can predict. Call Train first.");
        if (featureCount > 0 && input.Columns != featureCount)
        {
            throw new ArgumentException($"The model was trained on {featureCount} features; the rows have {input.Columns}.", nameof(input));
        }

        if (!missingFeaturesAllowed) RequireFiniteFeatures(input, nameof(input));
    }

    private static void RequireFiniteFeatures<T>(Matrix<T> x, string name)
    {
        int bad = ConversionsHelper.IndexOfNonFinite<T>(x.AsSpan());
        if (bad >= 0)
        {
            throw new ArgumentException(
                $"Feature {bad % x.Columns} of row {bad / x.Columns} is missing or infinite. Fill it in or remove the row.", name);
        }
    }
}
