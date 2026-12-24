namespace AiDotNet.TreeBoosting;

/// <summary>
/// What the two explainable boosting models share: the checks of their penalties, the L1 step, and the smoothing of a
/// fitted curve.
/// </summary>
internal static class AdditiveShapes
{
    /// <summary>Throws when a penalty or the smoothing strength is negative, NaN or infinite.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The value cannot be used.</exception>
    internal static double RequireStrength(double value, string option)
    {
        if (!(value >= 0) || double.IsInfinity(value))
        {
            throw new ArgumentOutOfRangeException(option, value, $"{option} must be finite and at least 0.");
        }

        return value;
    }

    /// <summary>
    /// The curve with every bin averaged with its two neighbours: <c>(own + s * left + s * right) / (1 + 2 s)</c>, where
    /// an end bin stands in for its missing neighbour. A strength of 0, or fewer than three bins, changes nothing.
    /// </summary>
    internal static double[] Smooth(double[] shape, double strength)
    {
        if (strength == 0 || shape.Length < 3)
        {
            return shape;
        }

        int last = shape.Length - 1;
        // Scale the denominator first so even two very large neighbour weights cannot overflow.
        double scale = Math.Max(1, strength);
        double total = 1 / scale + 2 * (strength / scale);
        double own = (1 / scale) / total;
        double neighbour = (strength / scale) / total;
        var smoothed = new double[shape.Length];
        for (int b = 0; b <= last; b++)
        {
            double left = shape[Math.Max(0, b - 1)];
            double right = shape[Math.Min(last, b + 1)];
            smoothed[b] = own * shape[b] + neighbour * left + neighbour * right;
        }

        return smoothed;
    }
}
