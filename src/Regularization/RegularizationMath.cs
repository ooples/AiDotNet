namespace AiDotNet.Regularization;

/// <summary>
/// Whole-vector forms of the proximal steps the regularizers apply to every coefficient.
/// </summary>
internal static class RegularizationMath
{
    /// <summary>
    /// Soft thresholding sign(x) · max(|x| − t, 0), computed as x − clamp(x, −t, t). For a non-negative t the two
    /// forms give the same value for every finite x: x − t (or x + t) beyond the threshold and exactly zero inside it.
    /// </summary>
    internal static Vector<T> SoftThreshold<T>(Vector<T> values, T threshold)
    {
        if (values.Length == 0)
        {
            return new Vector<T>(0);
        }

        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        return engine.Subtract(values, engine.Clamp(values, ops.Negate(threshold), threshold));
    }

    /// <summary>Soft thresholding of every entry of a matrix, followed by an optional scale.</summary>
    internal static Matrix<T> SoftThreshold<T>(Matrix<T> values, T threshold, T scale)
    {
        var result = new Matrix<T>(values.Rows, values.Columns);
        if (values.Rows * values.Columns == 0)
        {
            return result;
        }

        var flat = new Vector<T>(values.AsSpan().ToArray());
        var shrunk = AiDotNetEngine.Current.Multiply(SoftThreshold(flat, threshold), scale);
        shrunk.AsSpan().CopyTo(result.AsWritableSpan());
        return result;
    }
}
