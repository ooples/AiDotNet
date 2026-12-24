namespace AiDotNet.Kernels;

/// <summary>
/// Checks for the parameters of kernels.
/// </summary>
internal static class KernelArguments
{
    /// <summary>Returns the value, or throws when it isn't a finite number above 0.</summary>
    internal static double Positive(double value, string name)
        => value > 0.0 && !double.IsInfinity(value)
            ? value
            : throw new ArgumentOutOfRangeException(name, value, "The value must be a finite number above 0.");

    /// <summary>Returns the value, or throws when it is negative, infinite or not a number.</summary>
    internal static double NotNegative(double value, string name)
        => value >= 0.0 && !double.IsInfinity(value)
            ? value
            : throw new ArgumentOutOfRangeException(name, value, "The value must be a finite number of at least 0.");

    /// <summary>Returns the value, or throws when it is infinite or not a number.</summary>
    internal static double Finite(double value, string name)
        => !double.IsNaN(value) && !double.IsInfinity(value)
            ? value
            : throw new ArgumentOutOfRangeException(name, value, "The value must be a finite number.");
}
