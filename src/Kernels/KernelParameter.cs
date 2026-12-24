namespace AiDotNet.Kernels;

/// <summary>
/// A parameter of a kernel, with the range in which it may be learned.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> For example the length scale of a <see cref="GaussianKernel{T}"/>: its name, its present value, and the
/// smallest and largest value that training may give it.
/// </para>
/// </remarks>
public readonly struct KernelParameter
{
    private readonly string? _name;

    /// <summary>
    /// Initializes a new kernel parameter.
    /// </summary>
    /// <param name="name">The name.</param>
    /// <param name="value">The present value.</param>
    /// <param name="lowerBound">The smallest value that training may choose, above 0. Default is 1e-5.</param>
    /// <param name="upperBound">The largest value that training may choose. Default is 1e5.</param>
    /// <param name="isTrainable">Whether training may change the value. Default is true.</param>
    /// <exception cref="ArgumentException">There is no name.</exception>
    /// <exception cref="ArgumentOutOfRangeException">The lower bound isn't above 0 and below the upper bound, or the value isn't
    /// between them.</exception>
    public KernelParameter(string name, double value, double lowerBound = 1e-5, double upperBound = 1e5, bool isTrainable = true)
    {
        if (string.IsNullOrWhiteSpace(name)) throw new ArgumentException("A parameter needs a name.", nameof(name));
        KernelArguments.Positive(lowerBound, nameof(lowerBound));
        KernelArguments.Positive(upperBound, nameof(upperBound));
        if (lowerBound >= upperBound)
            throw new ArgumentOutOfRangeException(nameof(lowerBound), lowerBound, $"The lower bound must be below the upper bound, {upperBound}.");
        if (!(value >= lowerBound && value <= upperBound))
            throw new ArgumentOutOfRangeException(nameof(value), value, $"The value of {name} must be from {lowerBound} to {upperBound}.");

        _name = name;
        Value = value;
        LowerBound = lowerBound;
        UpperBound = upperBound;
        IsTrainable = isTrainable;
    }

    /// <summary>The name.</summary>
    public string Name => _name ?? string.Empty;

    /// <summary>The present value.</summary>
    public double Value { get; }

    /// <summary>The smallest value that training may choose.</summary>
    public double LowerBound { get; }

    /// <summary>The largest value that training may choose.</summary>
    public double UpperBound { get; }

    /// <summary>Whether training may change the value.</summary>
    public bool IsTrainable { get; }
}
