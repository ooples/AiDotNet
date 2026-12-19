namespace AiDotNet.Validation;

/// <summary>
/// Provides validation methods for regression operations.
/// </summary>
public static class RegressionValidator
{
    /// <summary>
    /// Validates that the input matrix has the expected number of feature columns.
    /// </summary>
    /// <typeparam name="T">The numeric type used for calculations.</typeparam>
    /// <param name="x">The input feature matrix to validate.</param>
    /// <param name="expectedColumns">The expected number of columns.</param>
    /// <param name="component">Optional. The component performing the validation.</param>
    /// <param name="operation">Optional. The operation being performed.</param>
    /// <exception cref="InvalidInputDimensionException">
    /// Thrown when the input matrix doesn't have the expected number of columns.
    /// </exception>
    public static void ValidateFeatureCount<T>(Matrix<T> x, int expectedColumns, string component = "", string operation = "")
    {
        var (resolvedComponent, resolvedOperation) = ValidationHelper<T>.ResolveCallerInfo(component, operation);

        if (x.Columns != expectedColumns)
        {
            throw new InvalidInputDimensionException(
                $"{resolvedComponent} expects exactly {expectedColumns} feature column(s). " +
                $"Input matrix has {x.Columns} columns.",
                resolvedComponent,
                resolvedOperation);
        }
    }

    /// <summary>
    /// Validates that the input and output data have compatible dimensions for regression.
    /// </summary>
    /// <typeparam name="T">The numeric type used for calculations.</typeparam>
    /// <param name="x">The input feature matrix.</param>
    /// <param name="y">The target values vector.</param>
    /// <param name="component">Optional. The component performing the validation.</param>
    /// <param name="operation">Optional. The operation being performed.</param>
    /// <exception cref="InvalidInputDimensionException">
    /// Thrown when the number of rows in the input matrix doesn't match the length of the target vector.
    /// </exception>
    public static void ValidateInputOutputDimensions<T>(Matrix<T> x, Vector<T> y, string component = "", string operation = "")
    {
        var (resolvedComponent, resolvedOperation) = ValidationHelper<T>.ResolveCallerInfo(component, operation);

        if (x.Rows != y.Length)
        {
            throw new InvalidInputDimensionException(
                $"The number of samples in the input matrix ({x.Rows}) " +
                $"must match the number of target values ({y.Length}).",
                resolvedComponent,
                resolvedOperation);
        }
    }

    /// <summary>
    /// Validates that the input data doesn't contain any NaN or infinity values.
    /// </summary>
    /// <typeparam name="T">The numeric type used for calculations.</typeparam>
    /// <param name="x">The input feature matrix.</param>
    /// <param name="y">The target values vector.</param>
    /// <param name="component">Optional. The component performing the validation.</param>
    /// <param name="operation">Optional. The operation being performed.</param>
    /// <exception cref="InvalidDataException">
    /// Thrown when the input data contains NaN or infinity values.
    /// </exception>
    public static void ValidateDataValues<T>(Matrix<T> x, Vector<T> y, string component = "", string operation = "")
    {
        var (resolvedComponent, resolvedOperation) = ValidationHelper<T>.ResolveCallerInfo(component, operation);

        // Check for NaN or infinity in x (row-major storage). float/double scan directly; other types (complex,
        // decimal) keep their own IsNaN/IsInfinity, since a complex value has no double image.
        int badX = ConversionsHelper.IndexOfNonFinite<T>(x.AsSpan());
        if (badX >= 0)
        {
            throw new InvalidDataValueException(
                $"Input matrix contains NaN or infinity at position ({badX / x.Columns}, {badX % x.Columns}).",
                resolvedComponent,
                resolvedOperation);
        }

        // Check for NaN or infinity in y
        int badY = ConversionsHelper.IndexOfNonFinite<T>(y.AsSpan());
        if (badY >= 0)
        {
            throw new InvalidDataValueException(
                $"Target vector contains NaN or infinity at position {badY}.",
                resolvedComponent,
                resolvedOperation);
        }
    }
}
