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

    /// <summary>A parameter that training may change, within the bounds 1e-5 and 1e5 of scikit-learn or up to its value.</summary>
    internal static KernelParameter Learned(string name, double value) => new(name, value, Math.Min(1e-5, value), Math.Max(1e5, value));

    /// <summary>A parameter that stays as given, for example a factor of the whole kernel, which a ScaleKernel learns.</summary>
    internal static KernelParameter Fixed(string name, double value)
        => new(name, value, Math.Min(1e-5, value), Math.Max(1e5, value), isTrainable: false);

    /// <summary>Checks the number of new parameter values.</summary>
    internal static void RequireValues(IReadOnlyList<double> values, int count)
    {
        if (values is null) throw new ArgumentNullException(nameof(values));
        if (values.Count != count) throw new ArgumentException($"The kernel has {count} parameters, not {values.Count}.", nameof(values));
    }

    /// <summary>Checks the arguments of a derivative.</summary>
    internal static void RequirePair<T>(Vector<T> x1, Vector<T> x2, double[] gradients, int count)
    {
        if (x1.Length != x2.Length) throw new ArgumentException("Vectors must have the same length.");
        if (gradients.Length != count)
            throw new ArgumentException($"The kernel has {count} parameters, but there is room for {gradients.Length} derivatives.", nameof(gradients));
    }

    /// <summary>The squared Euclidean distance of two vectors.</summary>
    internal static double SquaredDistance<T>(Vector<T> x1, Vector<T> x2)
    {
        var engine = AiDotNetEngine.Current;
        var difference = engine.Subtract(x1, x2);
        return MathHelper.GetNumericOperations<T>().ToDouble(engine.DotProduct(difference, difference));
    }

    /// <summary>The differences of the entries of two vectors.</summary>
    internal static double[] Differences<T>(Vector<T> x1, Vector<T> x2)
        => Doubles(AiDotNetEngine.Current.Subtract(x1, x2));

    /// <summary>The entries of a vector.</summary>
    internal static double[] Doubles<T>(Vector<T> values)
        => Array.ConvertAll(values.ToArray(), MathHelper.GetNumericOperations<T>().ToDouble);

    /// <summary>For each factor the product of all others, without a division, because a factor may be 0.</summary>
    internal static double[] ProductsOfOthers(double[] factors)
    {
        var products = new double[factors.Length];
        double before = 1.0, after = 1.0;
        for (int i = 0; i < factors.Length; i++)
        {
            products[i] = before;
            before *= factors[i];
        }

        for (int i = factors.Length - 1; i >= 0; i--)
        {
            products[i] *= after;
            after *= factors[i];
        }

        return products;
    }
}
