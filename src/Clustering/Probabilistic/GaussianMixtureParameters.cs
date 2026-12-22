using AiDotNet.Clustering.Options;

namespace AiDotNet.Clustering.Probabilistic;

/// <summary>
/// The parameters of a Gaussian mixture in double, with the expectation and maximization steps, as in scikit-learn's
/// <c>GaussianMixture</c>. Covariances are kept in the shape of their type: [k, d, d] full, [d, d] tied, [k, d] diagonal
/// and [k] spherical, all row-major.
/// </summary>
internal class GaussianMixtureParameters
{
    private const string IllDefined =
        "A component's covariance is not positive definite, for instance because it holds a single row or copies of one row. " +
        "Use fewer components, raise RegularizationCovariance, or scale the data; with float data, double may also help.";

    private readonly CovarianceType _type;

    // Factors P with P P^T = the precision matrix (its square roots for the diagonal types), and log det P per component.
    private readonly double[] _factors;
    private readonly double[] _logDeterminants;

    public GaussianMixtureParameters(CovarianceType type, double[] weights, double[] means, double[] covariances)
        : this(type, weights, means, covariances, FactorsOfInverse(type, covariances, means.Length / weights.Length))
    {
    }

    private GaussianMixtureParameters(
        CovarianceType type, double[] weights, double[] means, double[] covariances, double[] factors)
    {
        _type = type;
        Components = weights.Length;
        Features = means.Length / weights.Length;
        Weights = weights;
        Means = means;
        Covariances = covariances;
        _factors = factors;
        _logDeterminants = new double[Components];
        for (int c = 0; c < Components; c++) _logDeterminants[c] = LogDeterminant(c);
    }

    /// <summary>The number of components.</summary>
    protected int Components { get; }

    /// <summary>The number of features.</summary>
    protected int Features { get; }

    public double[] Weights { get; }

    public double[] Means { get; }

    public double[] Covariances { get; }

    /// <summary>The number of values a covariance or precision of this type has.</summary>
    public static int[] ShapeOf(CovarianceType type, int k, int d) => type switch
    {
        CovarianceType.Full => new[] { k, d, d },
        CovarianceType.Tied => new[] { d, d },
        CovarianceType.Diagonal => new[] { k, d },
        CovarianceType.Spherical => new[] { k },
        _ => throw new ArgumentOutOfRangeException(nameof(type), type, "Unknown covariance type.")
    };

    /// <summary>Parameters given by their precisions (inverse covariances) instead of covariances.</summary>
    public static GaussianMixtureParameters FromPrecisions(
        CovarianceType type, double[] weights, double[] means, double[] precisions)
        => new(type, weights, means, Inverse(type, precisions, means.Length / weights.Length));

    /// <summary>The inverses of covariances or precisions of the given type.</summary>
    public static double[] Inverse(CovarianceType type, double[] matrices, int d)
    {
        var factors = FactorsOfInverse(type, matrices, d);
        if (type is CovarianceType.Diagonal or CovarianceType.Spherical) return Array.ConvertAll(factors, f => f * f);

        // The inverse is P P^T, with P upper triangular.
        var inverse = new double[factors.Length];
        for (int offset = 0; offset < factors.Length; offset += d * d)
        {
            for (int i = 0; i < d; i++)
            {
                for (int j = 0; j <= i; j++)
                {
                    double sum = 0.0;
                    for (int m = i; m < d; m++) sum += factors[offset + i * d + m] * factors[offset + j * d + m];
                    inverse[offset + i * d + j] = sum;
                    inverse[offset + j * d + i] = sum;
                }
            }
        }

        return inverse;
    }

    /// <summary>
    /// The E step: log responsibilities [n, k] in <paramref name="logResponsibilities"/>, and the log density of each row.
    /// </summary>
    public double[] Expect(double[] x, double[] logResponsibilities)
    {
        int n = x.Length / Features;
        var logDensities = new double[n];
        if (n == 0) return logDensities;
        double constant = -0.5 * Features * Math.Log(2.0 * Math.PI);
        SquaredDistances(x, n, logResponsibilities);
        var offsets = new double[Components];
        for (int c = 0; c < Components; c++) offsets[c] = constant + _logDeterminants[c] + LogWeight(c);
        for (int i = 0; i < n; i++)
        {
            int row = i * Components;
            double highest = double.NegativeInfinity;
            for (int c = 0; c < Components; c++)
            {
                double value = offsets[c] - 0.5 * logResponsibilities[row + c];
                logResponsibilities[row + c] = value;
                if (value > highest) highest = value;
            }

            double sum = 0.0;
            for (int c = 0; c < Components; c++) sum += Math.Exp(logResponsibilities[row + c] - highest);
            double logDensity = highest + Math.Log(sum);
            logDensities[i] = logDensity;
            for (int c = 0; c < Components; c++) logResponsibilities[row + c] -= logDensity;
        }

        return logDensities;
    }

    /// <summary>What a component adds to its log density in <see cref="Expect"/>: the logarithm of its weight.</summary>
    protected virtual double LogWeight(int component) => Math.Log(Weights[component]);

    /// <summary>The logarithm of the determinant of P for a component; see <see cref="FactorsOfInverse"/>.</summary>
    protected double LogDeterminantOfFactor(int component) => _logDeterminants[component];

    /// <summary>
    /// The M step from the responsibilities [n, k]. The weights are the summed responsibilities, not yet divided by their
    /// total: the caller does that.
    /// </summary>
    public static GaussianMixtureParameters Maximize(
        double[] x, double[] responsibilities, int k, CovarianceType type, double regularization, Func<double[], double[]> toWeights)
    {
        var (totals, means, covariances) = Estimate(x, responsibilities, k, type, regularization);
        return new GaussianMixtureParameters(type, toWeights(totals), means, covariances);
    }

    /// <summary>The summed responsibilities, weighted means and weighted covariances of the components.</summary>
    public static (double[] Totals, double[] Means, double[] Covariances) Estimate(
        double[] x, double[] responsibilities, int k, CovarianceType type, double regularization)
    {
        int n = responsibilities.Length / k;
        int d = x.Length / n;
        var engine = AiDotNetEngine.Current;
        var totals = new double[k];
        for (int i = 0; i < responsibilities.Length; i++) totals[i % k] += responsibilities[i];
        for (int c = 0; c < k; c++) totals[c] += 10 * 2.220446049250313e-16;

        var transposed = new double[responsibilities.Length];
        for (int i = 0; i < n; i++)
        {
            for (int c = 0; c < k; c++) transposed[c * n + i] = responsibilities[i * k + c];
        }

        var memberships = new Tensor<double>(transposed, new[] { k, n });
        var means = engine.TensorMatMul(memberships, new Tensor<double>(x, new[] { n, d })).ToArray();
        for (int i = 0; i < means.Length; i++) means[i] /= totals[i / d];

        double[] covariances;
        switch (type)
        {
            case CovarianceType.Full:
                covariances = new double[k * d * d];
                for (int c = 0; c < k; c++)
                {
                    var scatter = Scatter(x, n, d, means, c, transposed);
                    for (int i = 0; i < scatter.Length; i++) covariances[c * d * d + i] = scatter[i] / totals[c];
                }

                break;
            case CovarianceType.Tied:
                covariances = TiedScatter(x, n, d, means, totals);
                double all = totals.Sum();
                for (int i = 0; i < covariances.Length; i++) covariances[i] /= all;
                break;
            default:
                var variances = new double[k * d];
                for (int c = 0; c < k; c++)
                {
                    for (int i = 0; i < n; i++)
                    {
                        double share = transposed[c * n + i];
                        if (share == 0.0) continue;
                        for (int j = 0; j < d; j++)
                        {
                            double difference = x[i * d + j] - means[c * d + j];
                            variances[c * d + j] += share * difference * difference;
                        }
                    }

                    for (int j = 0; j < d; j++) variances[c * d + j] /= totals[c];
                }

                covariances = type == CovarianceType.Diagonal
                    ? variances
                    : Enumerable.Range(0, k).Select(c => variances.Skip(c * d).Take(d).Average()).ToArray();
                for (int i = 0; i < covariances.Length; i++) covariances[i] += regularization;
                break;
        }

        if (type is CovarianceType.Full or CovarianceType.Tied)
        {
            for (int offset = 0; offset < covariances.Length; offset += d * d)
            {
                for (int j = 0; j < d; j++) covariances[offset + j * d + j] += regularization;
            }
        }

        return (totals, means, covariances);
    }

    /// <summary>The mean of each column.</summary>
    public static double[] Mean(double[] x, int d)
    {
        var mean = new double[d];
        for (int i = 0; i < x.Length; i++) mean[i % d] += x[i];
        for (int j = 0; j < d; j++) mean[j] /= x.Length / d;
        return mean;
    }

    /// <summary>The unbiased covariance of the data, in the shape one component has.</summary>
    public static double[] Covariance(CovarianceType type, double[] x, int d)
    {
        int n = x.Length / d;
        var matrix = Array.ConvertAll(Scatter(x, n, d, Mean(x, d), 0, null), value => value / (n - 1));
        if (type is CovarianceType.Full or CovarianceType.Tied) return matrix;
        var variances = Enumerable.Range(0, d).Select(j => matrix[j * d + j]).ToArray();
        return type == CovarianceType.Diagonal ? variances : new[] { variances.Average() };
    }

    /// <summary>Whether each [d, d] block has a Cholesky factor.</summary>
    public static bool ArePositiveDefinite(double[] matrices, int d) => TryCholesky(matrices, d, out _);

    /// <summary>
    /// Fills <paramref name="samples"/> [count, d], which holds standard normal draws, with draws from the components
    /// given by <paramref name="components"/>.
    /// </summary>
    public void Shape(double[] samples, int[] components)
    {
        var roots = _type is CovarianceType.Full or CovarianceType.Tied ? Cholesky(Covariances, Features) : Array.Empty<double>();
        var drawn = new double[Features];
        for (int i = 0; i < components.Length; i++)
        {
            int c = components[i];
            Array.Copy(samples, i * Features, drawn, 0, Features);
            for (int j = 0; j < Features; j++)
            {
                double value;
                if (_type == CovarianceType.Diagonal) value = Math.Sqrt(Covariances[c * Features + j]) * drawn[j];
                else if (_type == CovarianceType.Spherical) value = Math.Sqrt(Covariances[c]) * drawn[j];
                else
                {
                    value = 0.0;
                    int root = (_type == CovarianceType.Full ? c * Features * Features : 0) + j * Features;
                    for (int m = 0; m <= j; m++) value += roots[root + m] * drawn[m];
                }

                samples[i * Features + j] = Means[c * Features + j] + value;
            }
        }
    }

    /// <summary>
    /// For diagonal covariances, the squared distance to the mean over the variance [rows, components, features].
    /// </summary>
    protected double[] StandardizedSquares(double[] x)
    {
        int n = x.Length / Features;
        var squares = new double[n * Means.Length];
        for (int i = 0; i < n; i++)
        {
            for (int m = 0; m < Means.Length; m++)
            {
                double standardized = (x[i * Features + m % Features] - Means[m]) * _factors[m];
                squares[i * Means.Length + m] = standardized * standardized;
            }
        }

        return squares;
    }

    /// <summary>Squared Mahalanobis distances [n, k] of the rows to the components.</summary>
    protected void SquaredDistances(double[] x, int n, double[] distances)
    {
        if (_type is CovarianceType.Diagonal or CovarianceType.Spherical)
        {
            for (int i = 0; i < n; i++)
            {
                for (int c = 0; c < Components; c++)
                {
                    double sum = 0.0;
                    for (int j = 0; j < Features; j++)
                    {
                        double difference = (x[i * Features + j] - Means[c * Features + j])
                            * _factors[_type == CovarianceType.Diagonal ? c * Features + j : c];
                        sum += difference * difference;
                    }

                    distances[i * Components + c] = sum;
                }
            }

            return;
        }

        var engine = AiDotNetEngine.Current;
        for (int c = 0; c < Components; c++)
        {
            var centered = new double[x.Length];
            for (int i = 0; i < centered.Length; i++) centered[i] = x[i] - Means[c * Features + i % Features];
            var factor = new double[Features * Features];
            Array.Copy(_factors, _type == CovarianceType.Full ? c * Features * Features : 0, factor, 0, factor.Length);
            var whitened = engine.TensorMatMul(
                new Tensor<double>(centered, new[] { n, Features }), new Tensor<double>(factor, new[] { Features, Features })).ToArray();
            for (int i = 0; i < n; i++)
            {
                double sum = 0.0;
                for (int j = 0; j < Features; j++) sum += whitened[i * Features + j] * whitened[i * Features + j];
                distances[i * Components + c] = sum;
            }
        }
    }

    /// <summary>
    /// X^T X minus the sum of total_c mean_c mean_c^T, which is the scatter within the components when every row's
    /// responsibilities sum to one. It is evaluated around the column means, so that a large offset of the data does not
    /// cancel its spread; the terms with <c>shift</c> make it the same value.
    /// </summary>
    private static double[] TiedScatter(double[] x, int n, int d, double[] means, double[] totals)
    {
        var shift = new double[d];
        for (int i = 0; i < x.Length; i++) shift[i % d] += x[i];
        for (int j = 0; j < d; j++) shift[j] /= n;
        var scatter = Scatter(x, n, d, shift, 0, null);
        var pull = new double[d];
        for (int c = 0; c < totals.Length; c++)
        {
            for (int j = 0; j < d; j++) pull[j] += totals[c] * (means[c * d + j] - shift[j]);
        }

        double surplus = n - totals.Sum();
        for (int a = 0; a < d; a++)
        {
            for (int b = 0; b < d; b++)
            {
                double between = 0.0;
                for (int c = 0; c < totals.Length; c++)
                {
                    between += totals[c] * (means[c * d + a] - shift[a]) * (means[c * d + b] - shift[b]);
                }

                scatter[a * d + b] += surplus * shift[a] * shift[b] - shift[a] * pull[b] - pull[a] * shift[b] - between;
            }
        }

        return scatter;
    }

    /// <summary>For component c, or for its mean with equal shares, the sum of r_ic (x_i - mean_c)(x_i - mean_c)^T.</summary>
    private static double[] Scatter(double[] x, int n, int d, double[] means, int c, double[]? transposed)
    {
        var centered = new double[x.Length];
        var weighted = new double[x.Length];
        for (int i = 0; i < n; i++)
        {
            double share = transposed is null ? 1.0 : transposed[c * n + i];
            for (int j = 0; j < d; j++)
            {
                double value = x[i * d + j] - means[c * d + j];
                centered[i * d + j] = value;
                weighted[j * n + i] = share * value;
            }
        }

        return AiDotNetEngine.Current.TensorMatMul(
            new Tensor<double>(weighted, new[] { d, n }), new Tensor<double>(centered, new[] { n, d })).ToArray();
    }

    private double LogDeterminant(int c)
    {
        double sum = 0.0;
        for (int j = 0; j < Features; j++)
        {
            sum += Math.Log(_type switch
            {
                CovarianceType.Full => _factors[c * Features * Features + j * Features + j],
                CovarianceType.Tied => _factors[j * Features + j],
                CovarianceType.Diagonal => _factors[c * Features + j],
                _ => _factors[c]
            });
        }

        return sum;
    }

    /// <summary>P with P P^T = the inverse of each matrix: upper triangular, or the reciprocal square roots.</summary>
    private static double[] FactorsOfInverse(CovarianceType type, double[] matrices, int d)
    {
        if (type is CovarianceType.Diagonal or CovarianceType.Spherical)
        {
            return Array.ConvertAll(matrices, value =>
                value > 0.0 && !double.IsInfinity(value) ? 1.0 / Math.Sqrt(value) : throw new InvalidOperationException(IllDefined));
        }

        var lower = Cholesky(matrices, d);
        var factors = new double[lower.Length];
        for (int offset = 0; offset < lower.Length; offset += d * d)
        {
            // Column c of L^-1 by forward substitution, stored as row c: the transpose of L^-1.
            for (int c = 0; c < d; c++)
            {
                for (int i = c; i < d; i++)
                {
                    double value = i == c ? 1.0 : 0.0;
                    for (int m = c; m < i; m++) value -= lower[offset + i * d + m] * factors[offset + c * d + m];
                    factors[offset + c * d + i] = value / lower[offset + i * d + i];
                }
            }
        }

        return factors;
    }

    /// <summary>The lower Cholesky factor of each [d, d] block.</summary>
    private static double[] Cholesky(double[] matrices, int d)
        => TryCholesky(matrices, d, out var lower) ? lower : throw new InvalidOperationException(IllDefined);

    private static bool TryCholesky(double[] matrices, int d, out double[] lower)
    {
        lower = new double[matrices.Length];
        for (int offset = 0; offset < matrices.Length; offset += d * d)
        {
            for (int i = 0; i < d; i++)
            {
                for (int j = 0; j <= i; j++)
                {
                    double value = matrices[offset + i * d + j];
                    for (int m = 0; m < j; m++) value -= lower[offset + i * d + m] * lower[offset + j * d + m];
                    if (i != j)
                    {
                        lower[offset + i * d + j] = value / lower[offset + j * d + j];
                        continue;
                    }

                    if (!(value > 0.0) || double.IsInfinity(value)) return false;
                    lower[offset + i * d + i] = Math.Sqrt(value);
                }
            }
        }

        return true;
    }
}
