namespace AiDotNet.Helpers;

/// <summary>
/// What every regression model needs of its training rows, checked before a fit changes anything. scikit-learn refuses the
/// same rows in <c>check_X_y</c>: no rows, a target count that differs from the row count, and missing or infinite targets.
/// Features are left to the models, because trees accept missing ones.
/// </summary>
internal static class RegressionTrainingRows
{
    public static void Validate<T>(Matrix<T> x, Vector<T> y)
    {
        if (x is null) throw new ArgumentNullException(nameof(x));
        if (y is null) throw new ArgumentNullException(nameof(y));
        if (x.Rows != y.Length)
        {
            throw new ArgumentException($"There are {y.Length} targets for {x.Rows} rows; give one per row.", nameof(y));
        }

        if (x.Rows == 0 || x.Columns == 0)
        {
            throw new ArgumentException($"Training needs at least one row and one feature; got {x.Rows} rows and {x.Columns} features.", nameof(x));
        }

        int bad = ConversionsHelper.IndexOfNonFinite<T>(y.AsSpan());
        if (bad >= 0)
        {
            throw new ArgumentException($"The target of row {bad} is missing or infinite. Remove the row or fill in its target.", nameof(y));
        }
    }
}
