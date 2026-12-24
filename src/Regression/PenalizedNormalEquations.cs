namespace AiDotNet.Regression;

/// <summary>
/// Solves the weighted least-squares step shared by the likelihood regressions that iterate it, with an L1 and an L2
/// penalty: it minimizes <c>1/2 b'Ab - b'c + l1 sum|b_j| + l2/2 sum b_j^2</c>, where A = X'WX and c = X'Wz hold the
/// intercept first and the intercept is never penalized.
/// </summary>
internal static class PenalizedNormalEquations
{
    private const int MaxPasses = 10000;

    // Passes between two attempts to finish with one linear solve.
    private const int PassesPerSolve = 50;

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
            if (pass % PassesPerSolve == PassesPerSolve - 1 && SolveWithSigns(a, c, b, l1, l2) is { } exact) return exact;
        }

        throw new InvalidOperationException($"Coordinate descent failed to converge after {MaxPasses} passes.");
    }

    /// <summary>
    /// The minimizer, if its zeros and signs are those of <paramref name="b"/>: one linear solve over the other
    /// coefficients, kept only when it meets the optimality conditions. Coordinate descent finds the signs soon, but
    /// creeps towards the values when columns are nearly the same. Null when the signs are not right yet.
    /// </summary>
    private static double[]? SolveWithSigns(double[] a, double[] c, double[] b, double l1, double l2)
    {
        int size = c.Length;
        int[] active = Enumerable.Range(0, size).Where(j => j == 0 || b[j] != 0).ToArray();
        int count = active.Length;
        var rows = new double[count][];
        for (int i = 0; i < count; i++)
        {
            int j = active[i];
            rows[i] = new double[count + 1];
            for (int k = 0; k < count; k++) rows[i][k] = a[j * size + active[k]];
            if (j != 0) rows[i][i] += l2;
            rows[i][count] = c[j] - (j == 0 ? 0 : l1 * Math.Sign(b[j]));
        }

        // Gauss-Jordan elimination with row pivoting.
        for (int i = 0; i < count; i++)
        {
            int pivot = i;
            for (int r = i + 1; r < count; r++)
            {
                if (Math.Abs(rows[r][i]) > Math.Abs(rows[pivot][i])) pivot = r;
            }

            (rows[i], rows[pivot]) = (rows[pivot], rows[i]);
            if (rows[i][i] == 0) return null;
            for (int r = 0; r < count; r++)
            {
                if (r == i) continue;
                double factor = rows[r][i] / rows[i][i];
                for (int k = i; k <= count; k++) rows[r][k] -= factor * rows[i][k];
            }
        }

        var solution = new double[size];
        for (int i = 0; i < count; i++)
        {
            int j = active[i];
            solution[j] = rows[i][count] / rows[i][i];
            if (double.IsNaN(solution[j]) || double.IsInfinity(solution[j])) return null;
            if (j != 0 && Math.Sign(solution[j]) != Math.Sign(b[j])) return null;
        }

        // The slope of the smooth part: l1 against the sign of a used coefficient, at most l1 for a zero one.
        for (int j = 0; j < size; j++)
        {
            double slope = c[j], scale = Math.Abs(c[j]) + l1;
            for (int k = 0; k < size; k++)
            {
                double term = a[j * size + k] * solution[k];
                slope -= term;
                scale += Math.Abs(term);
            }

            if (j != 0) slope -= l2 * solution[j];
            double excess = j == 0 ? Math.Abs(slope)
                : solution[j] != 0 ? Math.Abs(slope - l1 * Math.Sign(solution[j]))
                : Math.Abs(slope) - l1;
            if (excess > 1e-12 * scale) return null;
        }

        return solution;
    }
}
