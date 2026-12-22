using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.CausalDiscovery;

/// <summary>The check of RCD and CAM-UV whether two sets of values are independent, as their options set it.</summary>
internal sealed class ResidualIndependenceTest
{
    private readonly ResidualIndependenceMeasure _measure;
    private readonly KernelWidthRule _width;
    private readonly double _bound;

    /// <param name="measure">What is compared with the bound.</param>
    /// <param name="bound">The significance level of the HSIC test, or the limit of the F-correlation.</param>
    /// <param name="width">The kernel width of the HSIC test.</param>
    public ResidualIndependenceTest(ResidualIndependenceMeasure measure, double bound,
        KernelWidthRule width = KernelWidthRule.MedianDistance)
    {
        _measure = measure;
        _bound = bound;
        _width = width;
    }

    /// <summary>The test that the options ask for: HSIC at level 0.01 when they say nothing.</summary>
    /// <exception cref="ArgumentException">An option has an impossible value, or no effect on the chosen measure.</exception>
    public static ResidualIndependenceTest From(CausalDiscoveryOptions? options)
    {
        var measure = options?.ResidualIndependence ?? ResidualIndependenceMeasure.Hsic;
        var width = options?.KernelWidth ?? KernelWidthRule.MedianDistance;
        if (!Enum.IsDefined(typeof(ResidualIndependenceMeasure), measure))
            throw new ArgumentException($"There is no ResidualIndependenceMeasure {measure}.", nameof(options));
        if (!Enum.IsDefined(typeof(KernelWidthRule), width))
            throw new ArgumentException($"There is no KernelWidthRule {width}.", nameof(options));

        if (measure == ResidualIndependenceMeasure.Hsic)
        {
            if (options?.FCorrelationLimit is not null)
                throw new ArgumentException("FCorrelationLimit needs ResidualIndependence = FCorrelation.", nameof(options));
            return new ResidualIndependenceTest(measure, Level(options?.SignificanceLevel, "SignificanceLevel"), width);
        }

        if (options?.SignificanceLevel is not null || options?.KernelWidth is not null)
        {
            throw new ArgumentException(
                "SignificanceLevel and KernelWidth belong to the HSIC test. The F-correlation has FCorrelationLimit.",
                nameof(options));
        }

        double limit = options?.FCorrelationLimit ?? 0.5;
        if (!(limit > 0 && limit <= 1))
            throw new ArgumentException("FCorrelationLimit must be above 0 and at most 1.", nameof(options));
        return new ResidualIndependenceTest(measure, limit);
    }

    /// <summary>A significance level, 0.01 when it is not set.</summary>
    public static double Level(double? value, string option)
    {
        double level = value ?? 0.01;
        if (!(level > 0 && level < 1)) throw new ArgumentException($"{option} must be between 0 and 1.");
        return level;
    }

    /// <summary>The value that no result for dependent variables exceeds in independence.</summary>
    public double LeastIndependent => _measure == ResidualIndependenceMeasure.Hsic ? 0 : 1;

    /// <summary>The p-value of independence, or the F-correlation.</summary>
    public double Value(Sample first, Sample second)
        => first.Hsic is { } a && second.Hsic is { } b ? HsicTest.PValue(a, b)
            : first.Smooth is { } c && second.Smooth is { } d ? FCorrelation.Value(c, d)
            : throw new InvalidOperationException("The samples were prepared for different measures.");

    public bool IsMoreIndependent(double value, double than)
        => _measure == ResidualIndependenceMeasure.Hsic ? value > than : value < than;

    public bool AcceptsValue(double value) => IsMoreIndependent(value, _bound);

    public bool AreIndependent(Sample first, Sample second) => AcceptsValue(Value(first, second));

    /// <summary>What the measure needs to know about one variable, or about several together.</summary>
    public Sample Prepare(params double[][] columns) => new(this, columns);

    internal sealed class Sample
    {
        public Sample(ResidualIndependenceTest test, double[][] columns)
        {
            if (test._measure == ResidualIndependenceMeasure.Hsic) Hsic = new HsicTest.Kernel(test._width, columns);
            else Smooth = new FCorrelation.Kernel(columns);
        }

        public HsicTest.Kernel? Hsic { get; }

        public FCorrelation.Kernel? Smooth { get; }
    }
}
