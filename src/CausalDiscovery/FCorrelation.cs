using AiDotNet.CausalDiscovery.Functional;

namespace AiDotNet.CausalDiscovery;

/// <summary>
/// The F-correlation of Bach and Jordan (2002) as in <c>lingam.utils.f_correlation</c>: the largest regularized
/// correlation between smooth functions of two variables, from low-rank Gaussian kernels.
/// </summary>
internal static class FCorrelation
{
    /// <summary>The F-correlation, between 0 and 1; 0 when a variable is constant.</summary>
    public static double Value(Kernel first, Kernel second)
    {
        int p = first.Vectors.Length, q = second.Vectors.Length;
        if (p == 0 || q == 0) return 0;
        var product = new double[p][];
        for (int a = 0; a < p; a++)
        {
            product[a] = new double[q];
            for (int b = 0; b < q; b++)
                product[a][b] = first.Shrunk[a] * Dot(first.Vectors[a], second.Vectors[b]) * second.Shrunk[b];
        }

        var gram = new double[p, p];
        for (int a = 0; a < p; a++)
            for (int b = a; b < p; b++) gram[a, b] = gram[b, a] = Dot(product[a], product[b]);
        return Math.Sqrt(Math.Max(0, LingamSolver.Eigen(gram).Values.Max()));
    }

    private static double Dot(double[] x, double[] y)
    {
        double sum = 0;
        for (int i = 0; i < x.Length; i++) sum += x[i] * y[i];
        return sum;
    }

    /// <summary>The centred low-rank kernel of one variable, or of several variables together.</summary>
    internal sealed class Kernel
    {
        public Kernel(params double[][] columns)
        {
            int n = columns[0].Length;
            var varying = columns.Where(c => c.Max() > c.Min()).Select(Standardized).ToArray();
            if (varying.Length == 0) return;

            var (kappa, sigma) = n > 1000 ? (2e-3, 0.5) : (2e-2, 1.0);
            var factor = IncompleteCholesky(varying, n, sigma, n * kappa * 1e-2);
            foreach (var column in factor)
            {
                double mean = column.Average();
                for (int i = 0; i < n; i++) column[i] -= mean;
            }

            var gram = new double[factor.Count, factor.Count];
            for (int a = 0; a < factor.Count; a++)
                for (int b = a; b < factor.Count; b++) gram[a, b] = gram[b, a] = Dot(factor[a], factor[b]);
            var (values, rotation) = LingamSolver.Eigen(gram);
            var kept = Enumerable.Range(0, values.Length).Where(k => values[k] >= n * kappa * 1e-2).ToArray();
            Shrunk = kept.Select(k => values[k] / ((n * kappa / 2) + values[k])).ToArray();
            Vectors = kept.Select(k =>
            {
                var vector = new double[n];
                for (int a = 0; a < factor.Count; a++)
                {
                    double weight = rotation[a, k] / Math.Sqrt(values[k]);
                    for (int i = 0; i < n; i++) vector[i] += weight * factor[a][i];
                }

                return vector;
            }).ToArray();
        }

        public double[][] Vectors { get; } = Array.Empty<double[]>();

        public double[] Shrunk { get; } = Array.Empty<double>();

        private static double[] Standardized(double[] values)
        {
            double mean = values.Average();
            double deviation = Math.Sqrt(values.Sum(v => (v - mean) * (v - mean)) / values.Length);
            return values.Select(v => (v - mean) / deviation).ToArray();
        }

        /// <summary>Columns G with G G' close to the kernel matrix; it stops when the diagonal still lacks this much.</summary>
        private static List<double[]> IncompleteCholesky(double[][] x, int n, double sigma, double tolerance)
        {
            var remainder = Enumerable.Repeat(1.0, n).ToArray();
            var rows = Enumerable.Range(0, n).ToArray();
            var factor = new List<double[]>();
            for (int step = 0; step < n; step++)
            {
                double left = 0;
                int position = step;
                for (int k = step; k < n; k++)
                {
                    left += remainder[rows[k]];
                    if (remainder[rows[k]] > remainder[rows[position]]) position = k;
                }

                if (!(left > tolerance)) break;
                (rows[step], rows[position]) = (rows[position], rows[step]);
                int pivot = rows[step];
                double root = Math.Sqrt(remainder[pivot]);
                var column = new double[n];
                column[pivot] = root;
                for (int k = step + 1; k < n; k++)
                {
                    int i = rows[k];
                    double distance = 0;
                    foreach (var values in x) distance += (values[i] - values[pivot]) * (values[i] - values[pivot]);
                    double value = Math.Exp(-distance / (2 * sigma * sigma));
                    foreach (var earlier in factor) value -= earlier[i] * earlier[pivot];
                    column[i] = value / root;
                    remainder[i] -= column[i] * column[i];
                }

                factor.Add(column);
            }

            return factor;
        }
    }
}
