namespace AiDotNet.CausalDiscovery.Functional;

/// <summary>
/// The additive model that <c>pygam.LinearGAM()</c> fits by default: an intercept and, for every predictor, 20 cubic
/// B-splines on equal intervals with a penalty of 0.6 on their second differences.
/// </summary>
internal static class AdditiveSplineModel
{
    private const int Order = 3;
    private const int Splines = 20;
    private const double Smoothing = 0.6;

    /// <summary>pygam adds the square root of the machine epsilon to the diagonal, which makes the solution unique.</summary>
    private const double Ridge = 1.4901161193847656e-08;

    private static readonly double[] Knots = CreateKnots();

    /// <summary>What the additive model of the predictors leaves over of the target.</summary>
    public static double[] Residual(double[] target, IReadOnlyList<double[]> predictors)
    {
        if (predictors.Count == 0) return target;
        int n = target.Length, size = (predictors.Count * Splines) + 1, nonZero = (predictors.Count * (Order + 1)) + 1;

        // Of every predictor's splines at most four are not zero at a sample, so each row keeps its positions and values.
        var positions = new int[n * nonZero];
        var values = new double[n * nonZero];
        for (int k = 0; k < predictors.Count; k++) AddBasis(predictors[k], k, nonZero, positions, values);
        for (int i = 0; i < n; i++)
        {
            positions[(i * nonZero) + nonZero - 1] = size - 1;
            values[(i * nonZero) + nonZero - 1] = 1;
        }

        var gram = new double[size, size];
        for (int i = 0; i < n; i++)
            for (int a = i * nonZero; a < (i + 1) * nonZero; a++)
                for (int b = i * nonZero; b <= a; b++) gram[positions[a], positions[b]] += values[a] * values[b];
        for (int k = 0; k < predictors.Count; k++) AddPenalty(gram, k * Splines);
        for (int a = 0; a < size; a++)
        {
            gram[a, a] += Ridge;
            for (int b = 0; b < a; b++) gram[b, a] = gram[a, b];
        }

        var coefficients = new double[size];
        var residual = (double[])target.Clone();
        Func<double[], double[]> solve;
        if (n >= size)
        {
            var factor = Factor(gram);
            solve = gradient => Solve(factor, gradient);
        }
        else
        {
            // With fewer samples than coefficients pygam keeps only the n largest eigenvalues.
            var (eigenvalues, vectors) = LingamSolver.Eigen(gram);
            var kept = Enumerable.Range(0, size).OrderByDescending(k => eigenvalues[k]).Take(n).ToArray();
            solve = gradient => SolveInDirections(eigenvalues, vectors, kept, gradient);
        }

        for (int pass = 0; pass < 3; pass++)
        {
            // Later passes solve for the rounding error of the earlier ones: the matrix is badly conditioned.
            var gradient = new double[size];
            for (int i = 0; i < n; i++)
                for (int a = i * nonZero; a < (i + 1) * nonZero; a++) gradient[positions[a]] += values[a] * residual[i];
            if (pass > 0) SubtractPenaltyGradient(gradient, coefficients, predictors.Count);
            var step = solve(gradient);
            for (int a = 0; a < size; a++) coefficients[a] += step[a];
            for (int i = 0; i < n; i++)
                for (int a = i * nonZero; a < (i + 1) * nonZero; a++) residual[i] -= values[a] * step[positions[a]];
        }

        return residual;
    }

    private static double[] CreateKnots()
    {
        int intervals = Splines - Order;
        var knots = new double[intervals + 1 + (2 * Order)];
        for (int k = 0; k < knots.Length; k++) knots[k] = (k - Order) / (double)intervals;
        knots[knots.Length - 1] += 1e-9;
        return knots;
    }

    private static void AddBasis(double[] x, int predictor, int nonZero, int[] positions, double[] values)
    {
        double low = x.Min(), scale = x.Max() - low;
        if (scale == 0) scale = 1;
        var basis = new double[Order + 2];
        for (int i = 0; i < x.Length; i++)
        {
            double u = (x[i] - low) / scale;
            int interval = Order;
            while (u >= Knots[interval + 1]) interval++;

            // Splines interval - degree ... interval are the ones that are not zero.
            Array.Clear(basis, 0, basis.Length);
            basis[Order] = 1;
            for (int degree = 1; degree <= Order; degree++)
            {
                for (int k = Order - degree; k <= Order; k++)
                {
                    int spline = interval - Order + k;
                    double value = 0;
                    if (basis[k] != 0) value += (u - Knots[spline]) / (Knots[spline + degree] - Knots[spline]) * basis[k];
                    if (basis[k + 1] != 0)
                    {
                        value += (Knots[spline + degree + 1] - u) / (Knots[spline + degree + 1] - Knots[spline + 1])
                            * basis[k + 1];
                    }

                    basis[k] = value;
                }
            }

            for (int k = 0; k <= Order; k++)
            {
                // At the largest value the last spline starts at zero and lies outside the model.
                int spline = interval - Order + k, at = (i * nonZero) + (predictor * (Order + 1)) + k;
                positions[at] = (predictor * Splines) + Math.Min(spline, Splines - 1);
                values[at] = spline < Splines ? basis[k] : 0;
            }
        }
    }

    private static readonly double[] Difference = { 1, -2, 1 };

    private static void AddPenalty(double[,] gram, int start)
    {
        for (int row = 0; row < Splines - 2; row++)
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++)
                    gram[start + row + a, start + row + b] += Smoothing * Difference[a] * Difference[b];
    }

    private static void SubtractPenaltyGradient(double[] gradient, double[] coefficients, int predictors)
    {
        for (int a = 0; a < gradient.Length; a++) gradient[a] -= Ridge * coefficients[a];
        for (int start = 0; start < predictors * Splines; start += Splines)
        {
            for (int row = start; row < start + Splines - 2; row++)
            {
                double second = coefficients[row] - (2 * coefficients[row + 1]) + coefficients[row + 2];
                for (int a = 0; a < 3; a++) gradient[row + a] -= Smoothing * Difference[a] * second;
            }
        }
    }

    private static double[,] Factor(double[,] matrix)
    {
        int p = matrix.GetLength(0);
        var factor = new double[p, p];
        for (int i = 0; i < p; i++)
        {
            for (int j = 0; j <= i; j++)
            {
                double value = matrix[i, j];
                for (int k = 0; k < j; k++) value -= factor[i, k] * factor[j, k];
                factor[i, j] = j < i ? value / factor[j, j] : Math.Sqrt(Math.Max(value, Ridge));
            }
        }

        return factor;
    }

    private static double[] SolveInDirections(double[] eigenvalues, double[,] vectors, int[] kept, double[] rhs)
    {
        var x = new double[rhs.Length];
        foreach (int k in kept)
        {
            double projection = 0;
            for (int a = 0; a < rhs.Length; a++) projection += vectors[a, k] * rhs[a];
            for (int a = 0; a < rhs.Length; a++) x[a] += vectors[a, k] * projection / eigenvalues[k];
        }

        return x;
    }

    private static double[] Solve(double[,] factor, double[] rhs)
    {
        int p = rhs.Length;
        var x = (double[])rhs.Clone();
        for (int i = 0; i < p; i++)
        {
            for (int k = 0; k < i; k++) x[i] -= factor[i, k] * x[k];
            x[i] /= factor[i, i];
        }

        for (int i = p - 1; i >= 0; i--)
        {
            for (int k = i + 1; k < p; k++) x[i] -= factor[k, i] * x[k];
            x[i] /= factor[i, i];
        }

        return x;
    }
}
