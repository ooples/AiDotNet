namespace AiDotNet.Kernels;

/// <summary>
/// Implements the ANOVA (Analysis of Variance) kernel function for measuring similarity between data points.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The ANOVA kernel is a specialized kernel function that is particularly useful for problems involving
/// analysis of variance. It combines aspects of the RBF (Radial Basis Function) kernel with a polynomial approach.
/// </para>
/// <para>
/// The kernel is k(x, y) = (sum over i of exp(-sigma (x_i - y_i)^2))^degree, where each term
/// represents the similarity between corresponding dimensions of the input vectors.
/// </para>
/// <para>
/// <b>For Beginners:</b> A kernel function is a mathematical tool that measures how similar two data points are to each other.
/// Think of it like a special measuring tape that works in complex data spaces. The ANOVA kernel is particularly
/// useful when you want to analyze how different factors (variables) contribute to the overall variation in your data.
/// </para>
/// <para>
/// The name "ANOVA" comes from "Analysis of Variance," which is a statistical technique used to determine if there
/// are significant differences between the means of different groups. This kernel helps machine learning algorithms
/// capture these kinds of relationships in the data.
/// </para>
/// </remarks>
public class ANOVAKernel<T> : ITrainableKernel<T>
{
    /// <summary>
    /// The width parameter that controls the influence of distance between points.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> Think of sigma as a "zoom level" for the similarity measurement. A larger sigma means
    /// the kernel is more sensitive to small differences between data points, while a smaller sigma makes
    /// the kernel more tolerant of differences.
    /// </remarks>
    private readonly T _sigma;

    /// <summary>
    /// The polynomial degree parameter that controls the complexity of the kernel.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> The degree determines how "complex" the patterns the kernel can capture are.
    /// Higher degrees can capture more complex relationships but might also lead to overfitting
    /// (where the model learns noise in the data rather than the true pattern).
    /// </remarks>
    private readonly int _degree;

    /// <summary>
    /// Operations for performing numeric calculations with type T.
    /// </summary>
    private readonly INumericOperations<T> _numOps;

    /// <summary>
    /// Initializes a new instance of the ANOVA kernel with optional parameters.
    /// </summary>
    /// <param name="sigma">The width parameter that controls the influence of distance between points. Default is 1.0.</param>
    /// <param name="degree">The polynomial degree parameter that controls the complexity of the kernel. Default is 1.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This constructor sets up the ANOVA kernel with your chosen settings. If you don't
    /// specify any settings, it will use default values that work reasonably well for many problems.
    /// </para>
    /// <para>
    /// The sigma parameter controls how quickly the similarity decreases as points get farther apart.
    /// A larger sigma means only very close points are considered similar.
    /// </para>
    /// <para>
    /// The degree parameter controls the complexity of the patterns the kernel can detect. Higher values
    /// can capture more complex relationships but might make your model more prone to overfitting
    /// (learning the noise in your data rather than the true pattern).
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">A parameter is out of range.</exception>
    public ANOVAKernel(double sigma = 1.0, int degree = 1)
    {
        _numOps = MathHelper.GetNumericOperations<T>();
        _sigma = _numOps.FromDouble(KernelArguments.Positive(sigma, nameof(sigma)));
        if (degree < 1) throw new ArgumentOutOfRangeException(nameof(degree), degree, "The degree must be at least 1.");
        _degree = degree;
    }

    /// <summary>
    /// Calculates the ANOVA kernel value between two vectors.
    /// </summary>
    /// <param name="x1">The first vector.</param>
    /// <param name="x2">The second vector.</param>
    /// <returns>The kernel value representing the similarity between the two vectors.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method takes two data points (represented as vectors) and calculates
    /// how similar they are to each other using the ANOVA kernel formula.
    /// </para>
    /// <para>
    /// The calculation works by:
    /// 1. Squaring the difference in each dimension, multiplying it by -sigma and taking the exponential
    /// 2. Adding up the results of all dimensions
    /// 3. Raising the sum to the power specified by the degree parameter
    /// </para>
    /// <para>
    /// Higher output values indicate greater similarity between the vectors. This is useful in
    /// machine learning algorithms like Support Vector Machines (SVMs) that need to compare data points.
    /// </para>
    /// <para>
    /// The ANOVA kernel is particularly good at identifying which dimensions (features) in your data
    /// contribute most to the differences between data points, similar to how ANOVA statistical tests
    /// identify which factors contribute most to variation in experimental results.
    /// </para>
    /// </remarks>
    public T Calculate(Vector<T> x1, Vector<T> x2)
    {
        var engine = AiDotNetEngine.Current;
        var diff = engine.Subtract(x1, x2);
        var terms = engine.Exp(engine.Multiply(engine.Multiply(diff, diff), _numOps.Negate(_sigma)));
        return _numOps.Power(engine.Sum(terms), _numOps.FromDouble(_degree));
    }

    /// <inheritdoc/>
    public IReadOnlyList<KernelParameter> Parameters => new[] { KernelArguments.Learned("Sigma", _numOps.ToDouble(_sigma)) };

    /// <inheritdoc/>
    public ITrainableKernel<T> WithParameters(IReadOnlyList<double> values)
    {
        KernelArguments.RequireValues(values, 1);
        return new ANOVAKernel<T>(values[0], _degree);
    }

    /// <inheritdoc/>
    public void AddGradients(Vector<T> x1, Vector<T> x2, T weight, double[] gradients)
    {
        KernelArguments.RequirePair(x1, x2, gradients, 1);
        double sigma = _numOps.ToDouble(_sigma), sum = 0.0, slope = 0.0;
        foreach (double difference in KernelArguments.Differences(x1, x2))
        {
            double squared = difference * difference, term = Math.Exp(-sigma * squared);
            sum += term;
            slope -= squared * term;
        }

        gradients[0] += _numOps.ToDouble(weight) * _degree * Math.Pow(sum, _degree - 1) * slope;
    }
}
