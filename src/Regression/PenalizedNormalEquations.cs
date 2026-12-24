namespace AiDotNet.Regression;

/// <summary>
/// Solves the weighted least-squares step shared by the likelihood regressions that iterate it, with an L1 and an L2
/// penalty: it minimizes <c>1/2 b'Ab - b'c + l1 sum|b_j| + l2/2 sum b_j^2</c>, where A = X'WX and c = X'Wz hold the
/// intercept first and the intercept is never penalized.
/// </summary>
internal static class PenalizedNormalEquations
{
    private const int MaxPasses = 10000;

    /// <summary>
    /// The minimizing coefficients, intercept first. Without an L1 penalty this is one linear solve by
    /// <paramref name="solve"/>; with one it is coordinate descent, which returns exact zeros.
    /// </summary>
    public static Vector<T> Solve<T>(
        Matrix<T> gram, Vector<T> moments, double l1, double l2, Func<Matrix<T>, Vector<T>, Vector<T>> solve)
    {
        int size = moments.Length;
        if (l1 <= 0)
        {
            if (l2 > 0)
            {
                var ridge = new double[size];
                for (int j = 1; j < size; j++) ridge[j] = l2;
                gram = RegressionEngineOps2.AddDiagonal(gram, new Vector<T>(ConversionsHelper.FromDoubles<T>(ridge)));
            }

            return solve(gram, moments);
        }

        double[] a = Tensor<T>.FromMatrix(gram).Cast<double>().ToArray();
        double[] c = moments.AsTensor().Cast<double>().ToArray();
        return new Vector<T>(ConversionsHelper.FromDoubles<T>(CoordinateDescent(a, c, l1, l2)));
    }

    private static double[] CoordinateDescent(double[] a, double[] c, double l1, double l2)
    {
        int size = c.Length;
        var b = new double[size];
        var residual = (double[])c.Clone();
        for (int pass = 0; pass < MaxPasses; pass++)
        {
            double change = 0, largest = 0;
            for (int j = 0; j < size; j++)
            {
                double diagonal = a[j * size + j];
                double curvature = j == 0 ? diagonal : diagonal + l2;
                double next = 0;
                if (curvature > 0)
                {
                    double target = residual[j] + diagonal * b[j];
                    next = j == 0
                        ? target / curvature
                        : Math.Sign(target) * Math.Max(Math.Abs(target) - l1, 0) / curvature;
                }

                double step = next - b[j];
                if (step != 0)
                {
                    for (int k = 0; k < size; k++) residual[k] -= step * a[j * size + k];
                    b[j] = next;
                }

                change = Math.Max(change, Math.Abs(step));
                largest = Math.Max(largest, Math.Abs(next));
            }

            if (change <= 1e-14 * largest) return b;
        }

        throw new InvalidOperationException(
            $"Coordinate descent did not converge after {MaxPasses} passes. Check for collinear features or increase the L2 penalty.");
    }
}
