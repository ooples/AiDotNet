namespace AiDotNet.Regression;

/// <summary>The result of <see cref="PenalizedLeastSquares.Fit{T}"/>.</summary>
internal sealed class PenalizedLeastSquaresResult
{
    public PenalizedLeastSquaresResult(double[] coefficients, double intercept, int iterations, bool converged)
    {
        Coefficients = coefficients;
        Intercept = intercept;
        Iterations = iterations;
        Converged = converged;
    }

    public double[] Coefficients { get; }

    public double Intercept { get; }

    /// <summary>Coordinate-descent passes used; 0 when the solution came from a direct solver.</summary>
    public int Iterations { get; }

    /// <summary>False only when coordinate descent stopped at its iteration limit.</summary>
    public bool Converged { get; }
}

/// <summary>
/// The one least-squares solver behind the linear regression models. It minimizes
/// <c>1/2 sum_i w_i (y_i - b0 - x_i b)^2 + l1 ||b||_1 + l2/2 ||b||^2</c>, with the intercept <c>b0</c> never penalized.
/// </summary>
/// <remarks>
/// <para>
/// The sum is not divided by the number of rows. In scikit-learn's terms <c>Ridge(alpha)</c> is <c>l2 = alpha</c>,
/// and <c>ElasticNet(alpha, l1_ratio)</c> on n rows is <c>l1 = n * alpha * l1_ratio</c>,
/// <c>l2 = n * alpha * (1 - l1_ratio)</c>.
/// </para>
/// <para>
/// Features and target are centred first, in double precision whatever <c>T</c> is. That removes the intercept from
/// the system, so it cannot be penalized, slow coordinate descent down or absorb part of a constant feature.
/// </para>
/// </remarks>
internal static class PenalizedLeastSquares
{
    private const double MachineEpsilon = 2.220446049250313e-16;

    /// <summary>Widest design for which coordinate descent keeps X'X (32 MB at this width).</summary>
    private const int MaxGramColumns = 2000;

    /// <param name="x">The features, one row per sample.</param>
    /// <param name="y">The targets.</param>
    /// <param name="fitIntercept">Whether to fit an intercept.</param>
    /// <param name="l1">The weight of the L1 penalty.</param>
    /// <param name="l2">The weight of the squared L2 penalty.</param>
    /// <param name="weights">Non-negative row weights, or null for 1 each.</param>
    /// <param name="maxIterations">Coordinate-descent pass limit (L1 only).</param>
    /// <param name="tolerance">Coordinate descent stops at a duality gap of tolerance * ||y||^2 (L1 only).</param>
    /// <param name="start">Coefficients coordinate descent starts from, or null for zeros.</param>
    /// <param name="ridgeSolver">Solves the ridge system (X'X + l2 I) b = X'y; null uses Cholesky.</param>
    public static PenalizedLeastSquaresResult Fit<T>(
        Matrix<T> x,
        Vector<T> y,
        bool fitIntercept,
        double l1 = 0.0,
        double l2 = 0.0,
        Vector<T>? weights = null,
        int maxIterations = 1000,
        double tolerance = 1e-4,
        double[]? start = null,
        Func<Matrix<double>, Vector<double>, Vector<double>>? ridgeSolver = null)
    {
        RequirePenalty(l1, nameof(l1));
        RequirePenalty(l2, nameof(l2));
        var (design, target, means, targetMean, _) = Prepare(x, y, fitIntercept, weights);
        int rows = x.Rows;
        int columns = x.Columns;

        double[] coefficients;
        int iterations = 0;
        bool converged = true;
        if (columns == 0)
        {
            coefficients = Array.Empty<double>();
        }
        else if (l1 > 0.0)
        {
            coefficients = CoordinateDescent(
                design, target, rows, columns, l1, l2, maxIterations, tolerance, start, out iterations, out converged);
        }
        else if (l2 > 0.0)
        {
            coefficients = Ridge(design, target, rows, columns, l2, ridgeSolver);
        }
        else
        {
            coefficients = MinimumNorm(design, target, rows, columns);
        }

        double intercept = targetMean;
        for (int j = 0; j < columns; j++) intercept -= means[j] * coefficients[j];
        return new PenalizedLeastSquaresResult(coefficients, fitIntercept ? intercept : 0.0, iterations, converged);
    }

    /// <summary>
    /// Checks the data and returns copies in double precision (row by row), centred when there is an intercept and with every
    /// row multiplied by the square root of its weight, so that an unweighted fit of them is the weighted fit of the data.
    /// </summary>
    internal static (double[] Design, double[] Target, double[] Means, double TargetMean, double[]? Weights) Prepare<T>(
        Matrix<T> x, Vector<T> y, bool fitIntercept, Vector<T>? weights)
    {
        int rows = x.Rows;
        int columns = x.Columns;
        if (rows != y.Length)
        {
            throw new ArgumentException($"x has {rows} rows but y has {y.Length} values.", nameof(y));
        }

        if (rows == 0)
        {
            throw new ArgumentException("At least one training row is required.", nameof(x));
        }

        if (weights is not null && weights.Length != rows)
        {
            throw new ArgumentException($"x has {rows} rows but there are {weights.Length} weights.", nameof(weights));
        }

        double[] design = columns == 0 ? Array.Empty<double>() : DoubleArrays.From(x);
        double[] target = DoubleArrays.From(y);
        double[]? rowWeights = weights is null ? null : DoubleArrays.From(weights);
        RequireFinite(design, nameof(x));
        RequireFinite(target, nameof(y));
        if (rowWeights is not null)
        {
            RequireFinite(rowWeights, nameof(weights));
            if (rowWeights.Any(w => w < 0.0) || rowWeights.All(w => w == 0.0))
            {
                throw new ArgumentException("Weights must not be negative, and at least one must be positive.", nameof(weights));
            }
        }

        var means = new double[columns];
        double targetMean = 0.0;
        if (fitIntercept)
        {
            means = CentreColumns(design, rows, columns, rowWeights);
            targetMean = CentreColumns(target, rows, 1, rowWeights)[0];
        }

        if (rowWeights is not null)
        {
            for (int i = 0; i < rows; i++)
            {
                double root = Math.Sqrt(rowWeights[i]);
                target[i] *= root;
                for (int j = 0; j < columns; j++) design[i * columns + j] *= root;
            }
        }

        return (design, target, means, targetMean, rowWeights);
    }

    internal static void RequirePenalty(double value, string name)
    {
        if (double.IsNaN(value) || double.IsInfinity(value) || value < 0.0)
        {
            throw new ArgumentOutOfRangeException(name, value, "A penalty must be finite and not negative.");
        }
    }

    private static void RequireFinite(double[] values, string name)
    {
        foreach (double value in values)
        {
            if (double.IsNaN(value) || double.IsInfinity(value))
            {
                throw new ArgumentException("Input contains NaN or infinity.", name);
            }
        }
    }

    /// <summary>Subtracts each column's weighted mean in place and returns the means.</summary>
    private static double[] CentreColumns(double[] values, int rows, int columns, double[]? weights)
    {
        var means = new double[columns];
        double total = 0.0;
        int first = -1;
        for (int i = 0; i < rows; i++)
        {
            double weight = weights is null ? 1.0 : weights[i];
            if (weight == 0.0) continue;
            if (first < 0) first = i;
            total += weight;
            for (int j = 0; j < columns; j++) means[j] += weight * values[i * columns + j];
        }

        // A constant column has to become exactly zero: rounding left in it would look like a feature.
        var constant = new bool[columns];
        for (int j = 0; j < columns; j++)
        {
            means[j] /= total;
            constant[j] = true;
        }

        for (int i = first; i < rows; i++)
        {
            if (weights is not null && weights[i] == 0.0) continue;
            for (int j = 0; j < columns; j++)
            {
                if (values[i * columns + j] != values[first * columns + j]) constant[j] = false;
            }
        }

        for (int j = 0; j < columns; j++)
        {
            if (constant[j]) means[j] = values[first * columns + j];
        }

        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < columns; j++) values[i * columns + j] -= means[j];
        }

        return means;
    }

    private static double[] Ridge(
        double[] design, double[] target, int rows, int columns, double l2,
        Func<Matrix<double>, Vector<double>, Vector<double>>? ridgeSolver)
    {
        if (ridgeSolver is null)
        {
            // With more features than rows the n x n dual system is the smaller one: b = X' (X X' + l2 I)^-1 y.
            bool dual = columns > rows;
            int g = dual ? rows : columns;
            var gram = new double[g * g];
            var right = new double[g];

            if (dual)
            {
                for (int i = 0; i < rows; i++)
                {
                    int rowI = i * columns;
                    right[i] = target[i];
                    for (int k = i; k < rows; k++)
                    {
                        int rowK = k * columns;
                        double sum = 0.0;
                        for (int j = 0; j < columns; j++) sum += design[rowI + j] * design[rowK + j];
                        gram[i * rows + k] = sum;
                        gram[k * rows + i] = sum;
                    }
                    gram[i * rows + i] += l2;
                }
            }
            else
            {
                for (int i = 0; i < rows; i++)
                {
                    int rowOffset = i * columns;
                    double yi = target[i];
                    for (int j = 0; j < columns; j++)
                    {
                        double xij = design[rowOffset + j];
                        right[j] += xij * yi;
                        int gramRow = j * columns;
                        for (int k = j; k < columns; k++)
                        {
                            gram[gramRow + k] += xij * design[rowOffset + k];
                        }
                    }
                }

                for (int j = 0; j < columns; j++)
                {
                    gram[j * columns + j] += l2;
                    for (int k = j + 1; k < columns; k++)
                    {
                        gram[k * columns + j] = gram[j * columns + k];
                    }
                }
            }

            double[]? fastSolution = SolveCholeskyFlat(gram, right, g);
            if (fastSolution is not null && AllFinite(fastSolution))
            {
                if (!dual) return fastSolution;
                var coeffs = new double[columns];
                for (int i = 0; i < rows; i++)
                {
                    double si = fastSolution[i];
                    int rowOffset = i * columns;
                    for (int j = 0; j < columns; j++) coeffs[j] += design[rowOffset + j] * si;
                }
                return coeffs;
            }
        }
        else
        {
            var matrix = RegressionEngineOps2.FromRowMajor(new Vector<double>(design), rows, columns);
            var transposed = matrix.Transpose();
            var targetVector = new Vector<double>(target);
            var gram = transposed.Multiply(matrix);
            var gramSpan = gram.AsWritableSpan();
            int gramCols = gram.Columns;
            for (int i = 0; i < gram.Rows; i++) gramSpan[i * gramCols + i] += l2;
            var right = transposed.Multiply(targetVector);

            double[] solution = ridgeSolver(gram, right).ToArray();
            if (AllFinite(solution))
            {
                return solution;
            }
        }

        // The penalty is too small next to X'X for it to stay positive definite. The same problem as plain least
        // squares on [X; sqrt(l2) I] and [y; 0] never forms X'X.
        var augmented = new double[(rows + columns) * columns];
        Array.Copy(design, augmented, design.Length);
        double root = Math.Sqrt(l2);
        for (int j = 0; j < columns; j++) augmented[(rows + j) * columns + j] = root;
        var augmentedTarget = new double[rows + columns];
        Array.Copy(target, augmentedTarget, rows);
        return MinimumNorm(augmented, augmentedTarget, rows + columns, columns);
    }

    private static bool AllFinite(double[] values)
    {
        for (int i = 0; i < values.Length; i++)
        {
            double v = values[i];
            if (double.IsNaN(v) || double.IsInfinity(v)) return false;
        }
        return true;
    }

    /// <summary>
    /// In-place Cholesky factorization and solve on a symmetric positive definite flat row-major matrix.
    /// Returns null if the matrix is numerically not positive definite.
    /// </summary>
    private static double[]? SolveCholeskyFlat(double[] a, double[] b, int n)
    {
        var l = new double[n * n];
        for (int i = 0; i < n; i++)
        {
            int rowI = i * n;
            for (int j = 0; j < i; j++)
            {
                int rowJ = j * n;
                double sum = a[rowI + j];
                for (int k = 0; k < j; k++) sum -= l[rowI + k] * l[rowJ + k];
                l[rowI + j] = sum / l[rowJ + j];
            }

            double diag = a[rowI + i];
            for (int k = 0; k < i; k++)
            {
                double lik = l[rowI + k];
                diag -= lik * lik;
            }

            if (!(diag > n * MachineEpsilon * a[rowI + i])) return null;
            l[rowI + i] = Math.Sqrt(diag);
        }

        // Forward substitution: L y = b
        var x = new double[n];
        for (int i = 0; i < n; i++)
        {
            int rowI = i * n;
            double sum = b[i];
            for (int k = 0; k < i; k++) sum -= l[rowI + k] * x[k];
            x[i] = sum / l[rowI + i];
        }

        // Back substitution: L^T x = y
        for (int i = n - 1; i >= 0; i--)
        {
            double sum = x[i];
            for (int k = i + 1; k < n; k++) sum -= l[k * n + i] * x[k];
            x[i] = sum / l[i * n + i];
        }

        return x;
    }

    /// <summary>
    /// Whether some column is, to rounding, a combination of the others and the intercept, as the dummy columns of a
    /// category are. Of the row weights only zeros matter: they take a row out.
    /// </summary>
    internal static bool HasDependentColumns(double[] design, int rows, int columns, bool fitIntercept, double[]? weights)
    {
        if (columns == 0) return false;
        int width = fitIntercept ? columns + 1 : columns;
        if (width > rows) return true;
        var values = new double[rows * width];
        for (int i = 0; i < rows; i++)
        {
            if (weights is not null && weights[i] == 0.0) continue;
            Array.Copy(design, i * columns, values, i * width, columns);
            if (fitIntercept) values[i * width + columns] = 1.0;
        }

        var matrix = RegressionEngineOps2.FromRowMajor(new Vector<double>(values), rows, width);
        return SolveCholesky(matrix.Transpose().Multiply(matrix), new Vector<double>(width)) is null;
    }

    /// <summary>The solution of a symmetric positive definite system, or null when it is numerically not one.</summary>
    private static double[]? SolveCholesky(Matrix<double> a, Vector<double> b)
    {
        var system = Tensor<double>.FromMatrix(a);
        var (factor, info) = LinalgDispatch<double>.CholeskyEx(system, upper: false);
        if (AiDotNetEngine.Current.TensorCountNonzero(info) > 0) return null;

        // A pivot that is rounding noise next to its diagonal entry makes the system numerically singular.
        int n = a.Rows;
        var aSpan = a.AsSpan();
        var factorSpan = factor.AsSpan();
        for (int i = 0; i < n; i++)
        {
            double root = factorSpan[i * n + i];
            if (!(root * root > n * MachineEpsilon * aSpan[i * n + i])) return null;
        }

        return LinalgDispatch<double>.CholeskySolve(b.AsTensor().Reshape(new[] { n, 1 }), factor).ToArray();
    }

    /// <summary>
    /// The least-squares solution, and the one of smallest norm when several exist (collinear features, or more
    /// features than rows), as LAPACK's gelsd and scikit-learn's LinearRegression return.
    /// </summary>
    private static double[] MinimumNorm(double[] design, double[] target, int rows, int columns)
    {
        double cutoff = Math.Max(rows, columns) * MachineEpsilon;
        if (rows <= columns)
        {
            // X' = W V', with the columns of W orthogonal, gives X+ y = sum_k W_k (V_k . y) / |W_k|^2.
            double unit = SafeUnit(design.Max(v => Math.Abs(v)));
            var samples = new double[rows][];
            for (int i = 0; i < rows; i++)
            {
                samples[i] = new double[columns];
                for (int j = 0; j < columns; j++) samples[i][j] = design[i * columns + j] / unit;
            }

            var rotation = Orthogonalize(samples);
            return DivideAll(CombineByInverseSquare(samples, rotation, samples, target, cutoff, columns), unit);
        }

        // Columns of unit length, so that a feature's units cannot make it look negligible in the rank test.
        var largest = new double[columns];
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < columns; j++) largest[j] = Math.Max(largest[j], Math.Abs(design[i * columns + j]));
        }

        var units = largest.Select(SafeUnit).ToArray();
        var norms = new double[columns];
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < columns; j++)
            {
                double value = design[i * columns + j] / units[j];
                norms[j] += value * value;
            }
        }

        for (int j = 0; j < columns; j++) norms[j] = norms[j] > 0.0 ? Math.Sqrt(norms[j]) * units[j] : 1.0;
        var scaled = new double[design.Length];
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < columns; j++) scaled[i * columns + j] = design[i * columns + j] / norms[j];
        }

        var (r, projected) = RegressionEngineOps2.ThinHouseholderQr(scaled, rows, columns, target);
        if (TrySolveUpper(r, projected, columns, cutoff) is { } fullRank)
        {
            for (int j = 0; j < columns; j++) fullRank[j] /= norms[j];
            return fullRank;
        }

        // Rank deficient: the smallest-norm solution depends on the units, so it is taken in the caller's.
        double common = SafeUnit(largest.Max());
        var factor = new double[columns][];
        for (int j = 0; j < columns; j++)
        {
            factor[j] = new double[columns];
            for (int i = 0; i <= j; i++) factor[j][i] = r[i * columns + j] * (norms[j] / common);
        }

        var right = Orthogonalize(factor);
        return DivideAll(CombineByInverseSquare(factor, factor, right, projected, cutoff, columns), common);
    }

    /// <summary>
    /// What to divide values up to <paramref name="largest"/> by so that sums of their squares neither overflow nor
    /// vanish: 1 for ordinary values, else a power of two, which leaves the digits as they are.
    /// </summary>
    private static double SafeUnit(double largest)
        => largest == 0.0 || (largest > 1e-100 && largest < 1e100)
            ? 1.0
            : Math.Pow(2.0, Math.Floor(Math.Log(largest, 2.0)));

    private static double[] DivideAll(double[] values, double divisor)
    {
        if (divisor != 1.0)
        {
            for (int i = 0; i < values.Length; i++) values[i] /= divisor;
        }

        return values;
    }

    /// <summary>
    /// Solves R b = rhs by back substitution, or returns null when R (columns of unit length) is numerically
    /// singular, judged by its 1-norm condition number.
    /// </summary>
    private static double[]? TrySolveUpper(double[] r, double[] rhs, int n, double cutoff)
    {
        for (int k = 0; k < n; k++)
        {
            if (Math.Abs(r[k * n + k]) <= cutoff) return null;
        }

        double norm = 0.0;
        double inverseNorm = 0.0;
        var column = new double[n];
        for (int j = 0; j < n; j++)
        {
            double sum = 0.0;
            for (int i = 0; i <= j; i++) sum += Math.Abs(r[i * n + j]);
            norm = Math.Max(norm, sum);

            // Column j of the inverse.
            Array.Clear(column, 0, n);
            column[j] = 1.0;
            double inverseSum = BackSubstitute(r, column, n, j);
            inverseNorm = Math.Max(inverseNorm, inverseSum);
        }

        // Written so that an overflow to infinity or NaN counts as singular.
        if (!(norm * inverseNorm * cutoff < 1.0)) return null;
        var solution = new double[n];
        Array.Copy(rhs, solution, n);
        BackSubstitute(r, solution, n, n - 1);
        return solution;
    }

    /// <summary>Overwrites <paramref name="b"/>, zero after index <paramref name="last"/>, with the solution; returns its 1-norm.</summary>
    private static double BackSubstitute(double[] r, double[] b, int n, int last)
    {
        double sum = 0.0;
        for (int i = last; i >= 0; i--)
        {
            double value = b[i];
            for (int k = i + 1; k <= last; k++) value -= r[i * n + k] * b[k];
            b[i] = value / r[i * n + i];
            sum += Math.Abs(b[i]);
        }

        return sum;
    }

    /// <summary>
    /// One-sided Jacobi: rotates <paramref name="vectors"/> (columns) in place until they are orthogonal, and returns
    /// the rotation's columns. The lengths left are the singular values.
    /// </summary>
    private static double[][] Orthogonalize(double[][] vectors)
    {
        int count = vectors.Length;
        var rotation = new double[count][];
        double largest = 0.0;
        for (int k = 0; k < count; k++)
        {
            rotation[k] = new double[count];
            rotation[k][k] = 1.0;
            largest = Math.Max(largest, Dot(vectors[k], vectors[k]));
        }

        // Vectors this short are rounding noise, far below any rank cutoff.
        double negligible = largest * MachineEpsilon * MachineEpsilon * 0.01;
        const int MaxSweeps = 60;
        for (int sweep = 0; sweep < MaxSweeps; sweep++)
        {
            bool rotated = false;
            for (int p = 0; p < count - 1; p++)
            {
                for (int q = p + 1; q < count; q++)
                {
                    double pp = Dot(vectors[p], vectors[p]);
                    double qq = Dot(vectors[q], vectors[q]);
                    double pq = Dot(vectors[p], vectors[q]);
                    if (pp <= negligible || qq <= negligible
                        || Math.Abs(pq) <= 1e-15 * Math.Sqrt(pp) * Math.Sqrt(qq))
                    {
                        continue;
                    }

                    rotated = true;
                    double zeta = (qq - pp) / (2.0 * pq);
                    double t = (zeta >= 0.0 ? 1.0 : -1.0) / (Math.Abs(zeta) + Math.Sqrt(1.0 + zeta * zeta));
                    double c = 1.0 / Math.Sqrt(1.0 + t * t);
                    Rotate(vectors[p], vectors[q], c, c * t);
                    Rotate(rotation[p], rotation[q], c, c * t);
                }
            }

            if (!rotated) break;
        }

        return rotation;
    }

    private static void Rotate(double[] a, double[] b, double c, double s)
    {
        for (int i = 0; i < a.Length; i++)
        {
            double left = a[i];
            double right = b[i];
            a[i] = c * left - s * right;
            b[i] = s * left + c * right;
        }
    }

    /// <summary>
    /// sum_k output_k (projector_k . rhs) / |orthogonal_k|^2 over the directions longer than the rank cutoff.
    /// </summary>
    private static double[] CombineByInverseSquare(
        double[][] orthogonal, double[][] projector, double[][] output, double[] rhs, double cutoff, int length)
    {
        var squares = orthogonal.Select(v => Dot(v, v)).ToArray();
        double threshold = cutoff * Math.Sqrt(squares.Max());
        var solution = new double[length];
        for (int k = 0; k < orthogonal.Length; k++)
        {
            if (Math.Sqrt(squares[k]) <= threshold) continue;
            double weight = Dot(projector[k], rhs) / squares[k];
            for (int j = 0; j < length; j++) solution[j] += weight * output[k][j];
        }

        return solution;
    }

    /// <summary>
    /// Cyclic coordinate descent (Friedman, Hastie and Tibshirani 2010) with scikit-learn's stopping rule: once a pass
    /// moves no coefficient by more than tolerance relative to the largest, the duality gap decides.
    /// </summary>
    private static double[] CoordinateDescent(
        double[] design, double[] target, int rows, int columns, double l1, double l2,
        int maxIterations, double tolerance, double[]? start, out int iterations, out bool converged)
    {
        var features = new double[columns][];
        for (int j = 0; j < columns; j++)
        {
            features[j] = new double[rows];
            for (int i = 0; i < rows; i++) features[j][i] = design[i * columns + j];
        }

        var w = new double[columns];
        if (start is not null) Array.Copy(start, w, columns);

        // gradient[j] = X_j . residual. With more rows than features it is kept up to date through X'X, which makes a
        // step O(columns); otherwise the residual itself is kept.
        double[]? gram = null;
        if (rows > columns && columns <= MaxGramColumns)
        {
            gram = new double[columns * columns];
            for (int j = 0; j < columns; j++)
            {
                double[] fj = features[j];
                gram[j * columns + j] = Dot(fj, fj);
                for (int k = j + 1; k < columns; k++)
                {
                    double d = Dot(fj, features[k]);
                    gram[j * columns + k] = d;
                    gram[k * columns + j] = d;
                }
            }
        }

        var squares = features.Select(f => Dot(f, f)).ToArray();
        var residual = new double[rows];
        var gradient = new double[columns];
        Refresh(features, target, w, residual, gradient);

        double gapLimit = tolerance * Dot(target, target);
        converged = false;
        for (iterations = 0; iterations < maxIterations && !converged;)
        {
            iterations++;
            double largestStep = 0.0;
            double largestValue = 0.0;
            for (int j = 0; j < columns; j++)
            {
                if (squares[j] == 0.0)
                {
                    w[j] = 0.0;
                    continue;
                }

                double old = w[j];
                double correlation = (gram is null ? Dot(features[j], residual) : gradient[j]) + squares[j] * old;
                double shrunk = Math.Abs(correlation) - l1;
                double updated = shrunk > 0.0 ? Math.Sign(correlation) * shrunk / (squares[j] + l2) : 0.0;
                double step = updated - old;
                if (step != 0.0)
                {
                    w[j] = updated;
                    if (gram is null)
                    {
                        var feature = features[j];
                        for (int i = 0; i < rows; i++) residual[i] -= step * feature[i];
                    }
                    else
                    {
                        int offset = j * columns;
                        for (int k = 0; k < columns; k++) gradient[k] -= step * gram[offset + k];
                    }
                }

                largestStep = Math.Max(largestStep, Math.Abs(step));
                largestValue = Math.Max(largestValue, Math.Abs(updated));
            }

            if (largestValue == 0.0 || largestStep <= tolerance * largestValue || iterations == maxIterations)
            {
                // From the data again, which also removes the rounding the updates gathered.
                Refresh(features, target, w, residual, gradient);
                converged = DualityGap(target, w, residual, gradient, l1, l2) <= gapLimit;
            }
        }

        return w;
    }

    private static void Refresh(double[][] features, double[] target, double[] w, double[] residual, double[] gradient)
    {
        Array.Copy(target, residual, target.Length);
        for (int j = 0; j < features.Length; j++)
        {
            if (w[j] == 0.0) continue;
            for (int i = 0; i < residual.Length; i++) residual[i] -= w[j] * features[j][i];
        }

        for (int j = 0; j < features.Length; j++) gradient[j] = Dot(features[j], residual);
    }

    private static double DualityGap(
        double[] target, double[] w, double[] residual, double[] gradient, double l1, double l2)
    {
        double dualNorm = 0.0;
        double absolute = 0.0;
        for (int j = 0; j < w.Length; j++)
        {
            dualNorm = Math.Max(dualNorm, Math.Abs(gradient[j] - l2 * w[j]));
            absolute += Math.Abs(w[j]);
        }

        double scale = dualNorm > l1 ? l1 / dualNorm : 1.0;
        double residualSquare = Dot(residual, residual);
        return 0.5 * residualSquare * (1.0 + scale * scale)
            + l1 * absolute
            - scale * Dot(residual, target)
            + 0.5 * l2 * (1.0 + scale * scale) * Dot(w, w);
    }

    private static double Dot(double[] a, double[] b)
    {
        int width = System.Numerics.Vector<double>.Count;
        int i = 0;
        double sum = 0.0;
        if (a.Length >= width)
        {
            var total = System.Numerics.Vector<double>.Zero;
            for (; i <= a.Length - width; i += width)
            {
                total += new System.Numerics.Vector<double>(a, i) * new System.Numerics.Vector<double>(b, i);
            }

            sum = System.Numerics.Vector.Dot(total, System.Numerics.Vector<double>.One);
        }

        for (; i < a.Length; i++) sum += a[i] * b[i];
        return sum;
    }
}
