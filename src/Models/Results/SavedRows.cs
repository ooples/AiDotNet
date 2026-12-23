namespace AiDotNet.Models.Results;

/// <summary>
/// A value with one entry per data row (features, targets, predictions, residuals) in a result that can be saved.
/// </summary>
/// <typeparam name="TValue">The type of the value.</typeparam>
/// <remarks>
/// A saved result leaves these values out unless
/// <see cref="AiDotNet.Models.Options.ModelSaveOptions.IncludeTrainingData"/> asks for them. A loaded result has to
/// tell "left out of the file" from "there were no rows": reading a value that was left out throws an error that
/// names the setting, instead of returning an empty value that looks like a result.
/// </remarks>
internal readonly struct SavedRows<TValue>
{
    private SavedRows(TValue stored, bool isLeftOut)
    {
        Stored = stored;
        IsLeftOut = isLeftOut;
    }

    /// <summary>What a file holds for this value: the value itself, or an empty one when it was left out.</summary>
    internal TValue Stored { get; }

    /// <summary>Whether the value was left out when the result was saved.</summary>
    internal bool IsLeftOut { get; }

    /// <summary>A value that is available.</summary>
    internal static SavedRows<TValue> Of(TValue value) => new(value, isLeftOut: false);

    /// <summary>A value that was left out, with the empty value a file holds in its place.</summary>
    internal static SavedRows<TValue> LeftOut(TValue empty) => new(empty, isLeftOut: true);

    /// <summary>
    /// This value without its rows. A value that never had any stays available and empty: nothing was left out.
    /// </summary>
    /// <typeparam name="T">The numeric type of the data.</typeparam>
    internal SavedRows<TValue> WithoutRows<T>(TValue empty)
        => IsLeftOut || SavedRows.HasEntries<T>(Stored) ? LeftOut(empty) : this;

    /// <summary>The value, or an error that names the setting when it was left out.</summary>
    /// <param name="name">What the caller asked for, for the error message.</param>
    /// <exception cref="InvalidOperationException">The value was left out when the result was saved.</exception>
    internal TValue Read(string name) => IsLeftOut ? throw SavedRows.LeftOutError(name) : Stored;
}

/// <summary>
/// Helpers for <see cref="SavedRows{TValue}"/>.
/// </summary>
internal static class SavedRows
{
    internal static InvalidOperationException LeftOutError(string name) => new(
        $"{name} is not available: this result was loaded from a file that was saved without the training data. " +
        "Saved files leave out the training, validation and test rows and everything with one value per row by " +
        "default. To keep them, save with new ModelSaveOptions { IncludeTrainingData = true }; anyone who can read " +
        "such a file can read those rows.");

    /// <summary>
    /// Whether a value holds at least one entry. An unknown type counts as holding data, so that it is left out
    /// rather than written by mistake.
    /// </summary>
    /// <typeparam name="T">The numeric type of the data.</typeparam>
    internal static bool HasEntries<T>(object? value) => value switch
    {
        null => false,
        Vector<T> vector => vector.Length > 0,
        Matrix<T> matrix => matrix.Rows > 0,
        Tensor<T> tensor => tensor.Length > 0,
        System.Collections.ICollection collection => collection.Count > 0,
        _ => true
    };
}
