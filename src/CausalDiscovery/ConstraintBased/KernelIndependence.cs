using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.CausalDiscovery.ConstraintBased;

/// <summary>
/// The kernel conditional independence test of Zhang, Peters, Janzing and Schoelkopf (2011), "Kernel-based Conditional
/// Independence Test and Application in Causal Discovery", with Gaussian kernels, the authors' kernel widths and the
/// gamma approximation of the null distribution: the defaults of causal-learn's <c>kci</c>.
/// </summary>
/// <remarks>
/// The mean and the variance of the null distribution are traces, computed here from the entries of the kernel matrices.
/// causal-learn computes them from eigenvectors and drops those with eigenvalues below 1e-5 of the largest, which changes
/// a p-value by about 1e-5.
/// </remarks>
internal sealed class KernelIndependence : IIndependenceTest
{
    /// <summary>The ridge of the regression on the given variables.</summary>
    private const double Ridge = 1e-3;

    private readonly double[][] _columns;
    private readonly int _samples;
    private readonly Dictionary<string, double> _known = new();

    /// <param name="values">Row-major [samples x variables].</param>
    public KernelIndependence(double[] values, int samples, int variables)
    {
        _samples = samples;
        Variables = variables;
        _columns = new double[variables][];
        for (int j = 0; j < variables; j++)
        {
            double mean = 0, squares = 0, largest = 0;
            for (int i = 0; i < samples; i++) mean += values[(i * variables) + j] / samples;
            var column = new double[samples];
            for (int i = 0; i < samples; i++)
            {
                column[i] = values[(i * variables) + j] - mean;
                largest = Math.Max(largest, Math.Abs(column[i]));
            }

            // The mean of a constant column is only accurate to rounding.
            if (largest <= 1e-13 * Math.Abs(mean)) largest = 0;
            for (int i = 0; i < samples; i++)
            {
                column[i] = largest == 0 ? 0 : column[i] / largest;
                squares += column[i] * column[i];
            }

            double deviation = Math.Sqrt(squares / Math.Max(1, samples - 1));
            for (int i = 0; i < samples && deviation > 0; i++) column[i] /= deviation;
            _columns[j] = column;
        }
    }

    public int Variables { get; }

    /// <summary>The p-value; 1 when nothing is left of one of the two variables, such as for a constant column.</summary>
    public double PValue(int i, int j, int[] given, int count)
    {
        // The test treats the first variable differently from the second, so the smaller index always comes first.
        int x = Math.Min(i, j), y = Math.Max(i, j);
        if (IsConstant(x) || IsConstant(y)) return 1;
        var conditions = given.Take(count).OrderBy(v => v).ToArray();
        string key = $"{x},{y}|{string.Join(",", conditions)}";
        if (!_known.TryGetValue(key, out double p))
            _known[key] = p = conditions.Length == 0 ? Unconditional(x, y) : Conditional(x, y, conditions);
        return p;
    }

    /// <summary>The columns are standardized, so only a constant one is 0 everywhere.</summary>
    private bool IsConstant(int variable) => _columns[variable].All(v => v == 0);

    private double Unconditional(int x, int y)
    {
        double width = _samples < 200 ? 0.8 : _samples < 1200 ? 0.5 : 0.3;
        var first = CenteredKernel(new[] { (_columns[x], 1.0) }, 1 / (width * width));
        var second = CenteredKernel(new[] { (_columns[y], 1.0) }, 1 / (width * width));
        double statistic = 0, firstSquares = 0, secondSquares = 0, firstTrace = 0, secondTrace = 0;
        for (int k = 0; k < first.Length; k++)
        {
            statistic += first[k] * second[k];
            firstSquares += first[k] * first[k];
            secondSquares += second[k] * second[k];
        }

        for (int i = 0; i < _samples; i++)
        {
            firstTrace += first[(i * _samples) + i];
            secondTrace += second[(i * _samples) + i];
        }

        double n = _samples;
        return GammaSurvival(statistic, firstTrace * secondTrace / n, 2 * firstSquares * secondSquares / (n * n));
    }

    private double Conditional(int x, int y, int[] given)
    {
        double width = _samples < 200 ? 1.2 : _samples < 1200 ? 0.7 : 0.4;
        double scale = 1 / (width * width * given.Length);
        var conditions = given.Select(g => (_columns[g], 1.0)).ToArray();
        var withX = new[] { (_columns[x], 1.0) }.Concat(given.Select(g => (_columns[g], 0.5))).ToArray();

        // What the kernel ridge regression on the given variables leaves over.
        var residual = ResidualMatrix(CenteredKernel(conditions, scale));
        var first = Sandwich(residual, CenteredKernel(withX, scale));
        var second = Sandwich(residual, CenteredKernel(new[] { (_columns[y], 1.0) }, scale));

        double statistic = 0, mean = 0, squares = 0;
        for (int k = 0; k < first.Length; k++)
        {
            double product = first[k] * second[k];
            statistic += product;
            squares += product * product;
        }

        for (int i = 0; i < _samples; i++) mean += first[(i * _samples) + i] * second[(i * _samples) + i];
        return GammaSurvival(statistic, mean, 2 * squares);
    }

    /// <summary>The probability that a gamma variable with this mean and variance exceeds the statistic.</summary>
    private static double GammaSurvival(double statistic, double mean, double variance)
        => !(variance > 0) || !(mean > 0)
            ? 1
            : StatisticalSpecialFunctions.RegularizedGammaQ(mean * mean / variance, Math.Max(0, statistic) * mean / variance);

    /// <summary>exp(-scale/2 |u - v|^2) for every pair of samples, with rows and columns centred.</summary>
    private double[] CenteredKernel((double[] Values, double Factor)[] columns, double scale)
    {
        int n = _samples;
        var kernel = new double[n * n];
        var means = new double[n];
        for (int a = 0; a < n; a++)
        {
            kernel[(a * n) + a] = 1;
            means[a] += 1;
            for (int b = 0; b < a; b++)
            {
                double distance = 0;
                foreach (var (values, factor) in columns)
                {
                    double difference = factor * (values[a] - values[b]);
                    distance += difference * difference;
                }

                double value = Math.Exp(-0.5 * scale * distance);
                kernel[(a * n) + b] = value;
                kernel[(b * n) + a] = value;
                means[a] += value;
                means[b] += value;
            }
        }

        double mean = 0;
        for (int a = 0; a < n; a++)
        {
            means[a] /= n;
            mean += means[a] / n;
        }

        for (int a = 0; a < n; a++)
            for (int b = 0; b < n; b++)
                kernel[(a * n) + b] += mean - means[a] - means[b];
        return kernel;
    }

    /// <summary>Ridge (K + Ridge I)^-1, by Cholesky factorization.</summary>
    private double[] ResidualMatrix(double[] kernel)
    {
        int n = _samples;
        var factor = new double[n * n];
        for (int r = 0; r < n; r++)
        {
            for (int c = 0; c <= r; c++)
            {
                double sum = kernel[(r * n) + c] + (r == c ? Ridge : 0);
                for (int m = 0; m < c; m++) sum -= factor[(r * n) + m] * factor[(c * n) + m];

                // A centred kernel has no negative eigenvalue, so a pivot below the ridge is rounding.
                factor[(r * n) + c] = r == c ? Math.Sqrt(Math.Max(sum, 0.5 * Ridge)) : sum / factor[(c * n) + c];
            }
        }

        // The rows of the inverse of the lower triangle.
        var inverse = new double[n * n];
        for (int r = 0; r < n; r++)
        {
            for (int m = 0; m < r; m++)
            {
                double value = factor[(r * n) + m];
                for (int c = 0; c <= m; c++) inverse[(r * n) + c] -= value * inverse[(m * n) + c];
            }

            inverse[(r * n) + r] = 1;
            for (int c = 0; c <= r; c++) inverse[(r * n) + c] /= factor[(r * n) + r];
        }

        var engine = AiDotNetEngine.Current;
        var lower = new Tensor<double>(inverse, new[] { n, n });
        return engine.TensorMultiplyScalar(engine.TensorMatMul(engine.TensorTranspose(lower), lower), Ridge).ToArray();
    }

    private double[] Sandwich(double[] outer, double[] inner)
    {
        var engine = AiDotNetEngine.Current;
        var shape = new[] { _samples, _samples };
        var side = new Tensor<double>(outer, shape);
        return engine.TensorMatMul(engine.TensorMatMul(side, new Tensor<double>(inner, shape)), side).ToArray();
    }
}
