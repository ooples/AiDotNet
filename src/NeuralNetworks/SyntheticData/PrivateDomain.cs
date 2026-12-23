namespace AiDotNet.NeuralNetworks.SyntheticData;

/// <summary>
/// Checks that a differentially private generator is told its column domains instead of reading them from the data.
/// </summary>
/// <remarks>
/// Every differential-privacy proof of AIM, PrivBayes and PATE-GAN takes the domain (the range of a numeric column, the
/// category list of a categorical one) as public. A minimum, maximum or category list computed from the private rows is
/// released without noise, so one person's extreme value or rare category shows up in the output and no epsilon holds.
/// </remarks>
internal static class PrivateDomain
{
    /// <summary>True when every numeric column has declared bounds and every categorical column declared categories.</summary>
    public static bool IsDeclared<T>(IReadOnlyList<ColumnMetadata> columns, Vector<T>? lowerBounds, Vector<T>? upperBounds)
        => FirstUndeclared(columns, lowerBounds, upperBounds) is null;

    /// <summary>Refuses to fit when a domain would be read from the data and the caller has not accepted that.</summary>
    /// <exception cref="InvalidOperationException">A column's domain is not declared.</exception>
    public static void Require<T>(string model, IReadOnlyList<ColumnMetadata> columns, Vector<T>? lowerBounds,
        Vector<T>? upperBounds, bool allowNonPrivateTraining)
    {
        if (allowNonPrivateTraining) return;

        var column = FirstUndeclared(columns, lowerBounds, upperBounds);
        if (column is null) return;

        string missing = column.IsCategorical
            ? "declares no categories, so they would be read from the private data. Pass its categories to ColumnMetadata"
            : "has no declared range, so its minimum and maximum would be read from the private data. "
                + "Set DomainLowerBounds and DomainUpperBounds";
        throw new InvalidOperationException(
            $"{model}: the output would not be differentially private. Column '{column.Name}' {missing}, or set "
            + "AllowNonPrivateTraining to train without a privacy guarantee.");
    }

    /// <summary>Finds a declared range with a bound that is infinite or not a number, or with a width that overflows.</summary>
    /// <param name="lower">The lower bound of each column.</param>
    /// <param name="upper">The upper bound of each column.</param>
    /// <param name="categorical">Whether each column is categorical. The bounds of such a column have no meaning.</param>
    /// <returns>The position of the first such range, or -1.</returns>
    public static int FirstNonFiniteRange<T>(Tensor<T> lower, Tensor<T> upper, bool[] categorical)
    {
        var engine = AiDotNetEngine.Current;
        // A bound that is infinite or NaN makes the width so too, and a comparison with NaN is false.
        var width = engine.TensorAbs(engine.TensorSubtract(upper, lower).Cast<double>());
        var finite = engine.TensorLessThan(width, double.MaxValue).ToArray();
        return Enumerable.Range(0, categorical.Length).Where(i => !categorical[i] && finite[i] == 0).DefaultIfEmpty(-1).First();
    }

    private static ColumnMetadata? FirstUndeclared<T>(IReadOnlyList<ColumnMetadata> columns, Vector<T>? lowerBounds,
        Vector<T>? upperBounds)
        => columns.FirstOrDefault(c => c.IsCategorical
            ? c.NumCategories == 0 || c.CategoriesInferredFromData
            : lowerBounds is null || upperBounds is null);
}
