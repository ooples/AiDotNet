using AiDotNet.Regression;
using Lane = System.Numerics.Vector<double>;

namespace AiDotNet.Helpers;

/// <summary>
/// Solves ridge regression for several targets at once: the B that minimizes ||Y - X B||² + alpha ||B||².
/// </summary>
/// <remarks>
/// With fewer rows than columns it solves one equation per row instead of one per column, B = X' (X X' + alpha I)⁻¹ Y, which is
/// the same solution (Saunders, Gammerman and Vovk 1998). All targets share one factorization.
/// </remarks>
internal sealed class RidgeSystem
{
    private const double MachineEpsilon = 2.220446049250313e-16;
    private const int BlockSize = 64;

    /// <summary>One row of coefficients per target.</summary>
    internal double[] Coefficients { get; private set; } = Array.Empty<double>();

    internal double[] Intercepts { get; private set; } = Array.Empty<double>();

    /// <summary>The largest number of steps for a target, or null for a direct solution.</summary>
    internal int? Steps { get; private set; }

    /// <summary>Whether every target reached the tolerance, or null for a direct solution.</summary>
    internal bool? Converged { get; private set; }

    /// <summary>The ways to solve the system.</summary>
    internal enum Method
    {
        Cholesky,
        SingularValues,
        ConjugateGradient,
        Positive,
    }

    /// <param name="values">The rows, one after another. They are not changed.</param>
    /// <param name="columns">The number of columns.</param>
    /// <param name="targets">One row of target values per target, one after another. They are not changed.</param>
    /// <param name="targetCount">The number of targets.</param>
    /// <param name="weights">A weight per row that is not negative, or null.</param>
    /// <param name="alpha">The penalty.</param>
    /// <param name="fitIntercept">Whether to fit an intercept, which has no penalty.</param>
    /// <param name="method">How to solve the system.</param>
    /// <param name="maxSteps">The most steps per target for the two methods that take steps.</param>
    /// <param name="tolerance">The remaining error at which they stop, relative to that at zero.</param>
    internal static RidgeSystem Solve(
        double[] values, int columns, double[] targets, int targetCount, double[]? weights, double alpha, bool fitIntercept,
        Method method = Method.Cholesky, int? maxSteps = null, double tolerance = 1e-4)
    {
        int rows = targets.Length / targetCount;
        double[] x = (double[])values.Clone(), y = (double[])targets.Clone();
        double[] means = new double[columns], targetMeans = new double[targetCount];
        if (fitIntercept) (means, targetMeans) = Centre(x, y, rows, columns, targetCount, weights);
        if (weights is not null) ScaleRows(x, y, rows, columns, targetCount, weights);

        var result = new RidgeSystem();
        double[] coefficients;
        if (columns == 0)
        {
            coefficients = Array.Empty<double>();
        }
        else if (method == Method.ConjugateGradient || method == Method.Positive)
        {
            coefficients = new double[targetCount * columns];
            int steps = 0;
            bool converged = true;
            for (int t = 0; t < targetCount; t++)
            {
                double[] target = new double[rows];
                Array.Copy(y, t * rows, target, 0, rows);
                var (solution, taken, reached) = method == Method.Positive
                    ? NotNegative(x, rows, columns, target, alpha, maxSteps ?? 10000, tolerance)
                    : ConjugateGradient(x, rows, columns, target, alpha, maxSteps, tolerance);
                Array.Copy(solution, 0, coefficients, t * columns, columns);
                steps = Math.Max(steps, taken);
                converged &= reached;
            }

            (result.Steps, result.Converged) = (steps, converged);
        }
        else
        {
            coefficients = (method == Method.Cholesky ? ByCholesky(x, rows, columns, y, targetCount, alpha) : null)
                ?? BySingularValues(x, rows, columns, y, targetCount, alpha);
        }

        var intercepts = new double[targetCount];
        for (int t = 0; t < targetCount && fitIntercept; t++)
        {
            intercepts[t] = targetMeans[t] - Dot(coefficients, t * columns, means, 0, columns);
        }

        (result.Coefficients, result.Intercepts) = (coefficients, intercepts);
        return result;
    }

    private static (double[] Means, double[] TargetMeans) Centre(
        double[] x, double[] y, int rows, int columns, int targetCount, double[]? weights)
    {
        var means = new double[columns];
        double total = 0.0;
        for (int i = 0; i < rows; i++)
        {
            double weight = weights is null ? 1.0 : weights[i];
            total += weight;
            AddScaled(means, 0, x, i * columns, weight, columns);
        }

        for (int j = 0; j < columns; j++) means[j] /= total;
        for (int i = 0; i < rows; i++) AddScaled(x, i * columns, means, 0, -1.0, columns);

        // A column that is constant leaves only rounding errors, which would look like a feature without a penalty.
        var largest = new double[columns];
        for (int i = 0; i < rows; i++)
        {
            if (weights is not null && weights[i] == 0.0) continue;
            for (int j = 0; j < columns; j++) largest[j] = Math.Max(largest[j], Math.Abs(x[i * columns + j]));
        }

        for (int j = 0; j < columns; j++)
        {
            if (largest[j] == 0.0 || largest[j] > 8.0 * MachineEpsilon * Math.Abs(means[j])) continue;
            for (int i = 0; i < rows; i++) x[i * columns + j] = 0.0;
        }

        var targetMeans = new double[targetCount];
        for (int t = 0; t < targetCount; t++)
        {
            double sum = 0.0;
            for (int i = 0; i < rows; i++) sum += (weights is null ? 1.0 : weights[i]) * y[t * rows + i];
            targetMeans[t] = sum / total;
            for (int i = 0; i < rows; i++) y[t * rows + i] -= targetMeans[t];
        }

        return (means, targetMeans);
    }

    private static void ScaleRows(double[] x, double[] y, int rows, int columns, int targetCount, double[] weights)
    {
        for (int i = 0; i < rows; i++)
        {
            double root = Math.Sqrt(weights[i]);
            for (int j = 0; j < columns; j++) x[i * columns + j] *= root;
            for (int t = 0; t < targetCount; t++) y[t * rows + i] *= root;
        }
    }

    private static double[]? ByCholesky(double[] x, int rows, int columns, double[] y, int targetCount, double alpha)
    {
        bool byRows = rows < columns;
        int n = byRows ? rows : columns, length = byRows ? columns : rows;
        double[] lines = byRows ? x : Transpose(x, rows, columns);
        double[] lower = Products(lines, n, length);
        for (int i = 0; i < n; i++) lower[i * n + i] += alpha;
        if (!Factorize(lower, n)) return null;

        var coefficients = new double[targetCount * columns];
        for (int t = 0; t < targetCount; t++)
        {
            var solution = new double[n];
            if (byRows) Array.Copy(y, t * rows, solution, 0, rows);
            else for (int j = 0; j < n; j++) solution[j] = Dot(lines, j * length, y, t * rows, length);

            for (int i = 0; i < n; i++) solution[i] = (solution[i] - Dot(lower, i * n, solution, 0, i)) / lower[i * n + i];
            for (int i = n - 1; i >= 0; i--)
            {
                solution[i] /= lower[i * n + i];
                AddScaled(solution, 0, lower, i * n, -solution[i], i);
            }

            foreach (double value in solution)
            {
                if (double.IsNaN(value) || double.IsInfinity(value)) return null;
            }

            if (byRows) for (int i = 0; i < rows; i++) AddScaled(coefficients, t * columns, x, i * columns, solution[i], columns);
            else Array.Copy(solution, 0, coefficients, t * columns, columns);
        }

        return coefficients;
    }

    private static double[] Transpose(double[] x, int rows, int columns)
    {
        var result = new double[x.Length];
        const int Tile = 32;
        for (int top = 0; top < rows; top += Tile)
        {
            for (int left = 0; left < columns; left += Tile)
            {
                int bottom = Math.Min(rows, top + Tile), right = Math.Min(columns, left + Tile);
                for (int i = top; i < bottom; i++)
                {
                    for (int j = left; j < right; j++) result[j * rows + i] = x[i * columns + j];
                }
            }
        }

        return result;
    }

    // The lower half of the products of all pairs of lines. Works through pieces of the lines that fit in the cache.
    private static double[] Products(double[] lines, int n, int length)
    {
        const int Piece = 1024;
        var products = new double[n * n];
        void Row(int i)
        {
            for (int start = 0; start < length; start += Piece)
            {
                int count = Math.Min(Piece, length - start);
                for (int j = 0; j <= i; j++) products[i * n + j] += Dot(lines, i * length + start, lines, j * length + start, count);
            }
        }

        InParallel(0, n, (long)n * n * length / 2, Row);
        return products;
    }

    // Overwrites the lower half of a symmetric matrix with its Cholesky factor; false when it is numerically singular.
    private static bool Factorize(double[] a, int n)
    {
        for (int first = 0; first < n; first += BlockSize)
        {
            int end = Math.Min(n, first + BlockSize);
            for (int i = first; i < end; i++)
            {
                Eliminate(a, n, i, first, i);
                double diagonal = a[i * n + i], pivot = diagonal - Dot(a, i * n, a, i * n, i);
                if (!(pivot > n * MachineEpsilon * diagonal)) return false;
                a[i * n + i] = Math.Sqrt(pivot);
            }

            int from = first;
            InParallel(end, n, (long)(n - end) * BlockSize * end, i => Eliminate(a, n, i, from, end));
        }

        return true;
    }

    private static void Eliminate(double[] a, int n, int row, int first, int end)
    {
        for (int j = first; j < end; j++) a[row * n + j] = (a[row * n + j] - Dot(a, row * n, a, j * n, j)) / a[j * n + j];
    }

    private static void InParallel(int from, int to, long work, Action<int> action)
    {
        if (work < 1 << 20)
        {
            for (int i = from; i < to; i++) action(i);
            return;
        }

        Parallel.For(from, to, action);
    }

    /// <summary>
    /// The covariance Z'Z + ridge I of centred and scaled rows, its inverse, or null when it is not positive definite, and the
    /// logarithm of its determinant.
    /// </summary>
    /// <remarks>
    /// With fewer rows than columns the inverse comes from the small matrix Z Z' + ridge I (Woodbury), unless the ridge is so
    /// small beside the rows that the subtraction would lose too many digits.
    /// </remarks>
    internal static (double[] Covariance, double[]? Inverse, double LogDeterminant) Covariance(double[] rows, int count, int columns, double ridge)
    {
        double[] lines = Transpose(rows, count, columns);
        double[] covariance = Mirrored(Products(lines, columns, count), columns);
        double largest = 0.0;
        for (int j = 0; j < columns; j++)
        {
            largest = Math.Max(largest, covariance[j * columns + j]);
            covariance[j * columns + j] += ridge;
        }

        bool byRows = count < columns && ridge > 1e-9 * largest;
        int n = byRows ? count : columns;
        double[] lower = byRows ? Products(rows, count, columns) : (double[])covariance.Clone();
        for (int i = 0; i < n && byRows; i++) lower[i * n + i] += ridge;
        if (!Factorize(lower, n)) return (covariance, null, double.NaN);

        double logDeterminant = byRows ? (columns - count) * Math.Log(ridge) : 0.0;
        for (int i = 0; i < n; i++) logDeterminant += 2.0 * Math.Log(lower[i * n + i]);

        // solved = L⁻¹ Z by rows, else L⁻¹. The inverse is (I - solved' solved) / ridge, else solved' solved.
        double[] solved = byRows ? (double[])rows.Clone() : new double[n * n];
        for (int i = 0; i < n; i++)
        {
            if (!byRows) solved[i * n + i] = 1.0;
            for (int j = 0; j < i; j++) AddScaled(solved, i * columns, solved, j * columns, -lower[i * n + j], byRows ? columns : j + 1);
            double scale = 1.0 / lower[i * n + i];
            for (int j = 0; j < columns; j++) solved[i * columns + j] *= scale;
        }

        double[] inverse = Products(Transpose(solved, n, columns), columns, n);
        if (byRows)
        {
            for (int k = 0; k < inverse.Length; k++) inverse[k] = -inverse[k] / ridge;
            for (int j = 0; j < columns; j++) inverse[j * columns + j] += 1.0 / ridge;
        }

        return (covariance, Mirrored(inverse, columns), logDeterminant);
    }

    private static double[] Mirrored(double[] lower, int n)
    {
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < i; j++) lower[j * n + i] = lower[i * n + j];
        }

        return lower;
    }

    /// <summary>
    /// Inverts a square matrix in place by Gauss-Jordan elimination with partial pivoting. A pivot smaller than
    /// <paramref name="smallest"/> in magnitude is raised to it, keeping its sign.
    /// </summary>
    /// <returns>The inverse and the logarithm of the absolute product of the pivots.</returns>
    internal static (double[] Inverse, double LogDeterminant) Invert(double[] a, int n, double smallest)
    {
        var from = new int[n];
        double logDeterminant = 0.0;
        void Swap(int first, int second)
        {
            for (int j = 0; j < n; j++) (a[first * n + j], a[second * n + j]) = (a[second * n + j], a[first * n + j]);
        }

        for (int k = 0; k < n; k++)
        {
            int best = k;
            for (int i = k + 1; i < n; i++)
            {
                if (Math.Abs(a[i * n + k]) > Math.Abs(a[best * n + k])) best = i;
            }

            from[k] = best;
            if (best != k) Swap(best, k);
            double pivot = a[k * n + k];
            if (Math.Abs(pivot) < smallest) pivot = pivot < 0.0 ? -smallest : smallest;
            logDeterminant += Math.Log(Math.Abs(pivot));
            a[k * n + k] = 1.0;
            for (int j = 0; j < n; j++) a[k * n + j] /= pivot;
            int column = k;
            InParallel(0, n, (long)n * n, i =>
            {
                if (i == column) return;
                double factor = a[i * n + column];
                a[i * n + column] = 0.0;
                if (factor != 0.0) AddScaled(a, i * n, a, column * n, -factor, n);
            });
        }

        // Swapping rows of the matrix swaps the columns of its inverse.
        for (int k = n - 1; k >= 0; k--)
        {
            if (from[k] == k) continue;
            for (int i = 0; i < n; i++) (a[i * n + k], a[i * n + from[k]]) = (a[i * n + from[k]], a[i * n + k]);
        }

        return (a, logDeterminant);
    }

    private static double[] BySingularValues(double[] x, int rows, int columns, double[] y, int targetCount, double alpha)
    {
        // One-sided Jacobi on the smaller side: the lines become orthogonal, and their lengths are the singular values.
        bool byRows = rows < columns;
        int n = byRows ? rows : columns, length = byRows ? columns : rows;
        double[] source = byRows ? x : Transpose(x, rows, columns);
        var lines = new double[n][];
        for (int k = 0; k < n; k++)
        {
            lines[k] = new double[length];
            Array.Copy(source, k * length, lines[k], 0, length);
        }

        double[][] rotation = PenalizedLeastSquares.Orthogonalize(lines);
        double[] squares = Array.ConvertAll(lines, line => Dot(line, 0, line, 0, length));
        double cutoff = Math.Max(rows, columns) * MachineEpsilon, smallest = squares.Max() * cutoff * cutoff;
        var coefficients = new double[targetCount * columns];
        for (int t = 0; t < targetCount; t++)
        {
            for (int k = 0; k < n; k++)
            {
                if (squares[k] <= smallest) continue;
                if (byRows)
                {
                    double part = Dot(rotation[k], 0, y, t * rows, rows) / (squares[k] + alpha);
                    AddScaled(coefficients, t * columns, lines[k], 0, part, columns);
                }
                else
                {
                    double part = Dot(lines[k], 0, y, t * rows, rows) / (squares[k] + alpha);
                    AddScaled(coefficients, t * columns, rotation[k], 0, part, columns);
                }
            }
        }

        return coefficients;
    }

    private static double[] Times(double[] x, int rows, int columns, double[] vector)
    {
        var result = new double[rows];
        InParallel(0, rows, x.Length, i => result[i] = Dot(x, i * columns, vector, 0, columns));
        return result;
    }

    private static double[] TransposedTimes(double[] x, int rows, int columns, double[] vector)
    {
        var result = new double[columns];
        for (int i = 0; i < rows; i++) AddScaled(result, 0, x, i * columns, vector[i], columns);
        return result;
    }

    // Conjugate gradients (Hestenes and Stiefel 1952) on the smaller of the two systems, starting from zero.
    private static (double[] Solution, int Steps, bool Converged) ConjugateGradient(
        double[] x, int rows, int columns, double[] y, double alpha, int? maxSteps, double tolerance)
    {
        bool byRows = rows < columns;
        double[] Apply(double[] v)
        {
            double[] product = byRows
                ? Times(x, rows, columns, TransposedTimes(x, rows, columns, v))
                : TransposedTimes(x, rows, columns, Times(x, rows, columns, v));
            AddScaled(product, 0, v, 0, alpha, v.Length);
            return product;
        }

        double[] residual = byRows ? y : TransposedTimes(x, rows, columns, y);
        int n = residual.Length, limit = maxSteps ?? 10 * n, steps = 0;
        var solution = new double[n];
        double[] direction = (double[])residual.Clone();
        double squares = Dot(residual, 0, residual, 0, n), goal = tolerance * tolerance * squares;
        while (squares > goal && steps < limit)
        {
            double[] product = Apply(direction);
            double step = squares / Dot(direction, 0, product, 0, n);
            if (double.IsNaN(step) || double.IsInfinity(step)) break;
            AddScaled(solution, 0, direction, 0, step, n);
            AddScaled(residual, 0, product, 0, -step, n);
            double next = Dot(residual, 0, residual, 0, n), share = next / squares;
            for (int i = 0; i < n; i++) direction[i] = residual[i] + share * direction[i];
            squares = next;
            steps++;
        }

        return (byRows ? TransposedTimes(x, rows, columns, solution) : solution, steps, squares <= goal);
    }

    // Coordinate descent for coefficients that must not be negative: each one in turn takes its best value, or zero.
    private static (double[] Solution, int Steps, bool Converged) NotNegative(
        double[] x, int rows, int columns, double[] y, double alpha, int maxSteps, double tolerance)
    {
        double[] lines = Transpose(x, rows, columns), residual = (double[])y.Clone();
        var solution = new double[columns];
        var curvature = new double[columns];
        double largest = 0.0;
        for (int j = 0; j < columns; j++)
        {
            curvature[j] = Dot(lines, j * rows, lines, j * rows, rows) + alpha;
            largest = Math.Max(largest, Math.Abs(Dot(lines, j * rows, y, 0, rows)));
        }

        for (int pass = 1; pass <= maxSteps; pass++)
        {
            for (int j = 0; j < columns; j++)
            {
                if (curvature[j] == 0.0) continue;
                double slope = Dot(lines, j * rows, residual, 0, rows) - alpha * solution[j];
                double next = Math.Max(0.0, solution[j] + slope / curvature[j]), change = next - solution[j];
                if (change == 0.0) continue;
                solution[j] = next;
                AddScaled(residual, 0, lines, j * rows, -change, rows);
            }

            // Done when no coefficient could still improve the fit: the slope is zero, or points below zero at zero.
            double worst = 0.0;
            for (int j = 0; j < columns; j++)
            {
                double slope = Dot(lines, j * rows, residual, 0, rows) - alpha * solution[j];
                worst = Math.Max(worst, solution[j] > 0.0 ? Math.Abs(slope) : slope);
            }

            if (worst <= tolerance * largest) return (solution, pass, true);
        }

        return (solution, maxSteps, false);
    }

    private static double Dot(double[] a, int atA, double[] b, int atB, int length)
    {
        int width = Lane.Count, j = 0;
        Lane first = Lane.Zero, second = Lane.Zero;
        for (; j <= length - 2 * width; j += 2 * width)
        {
            first += new Lane(a, atA + j) * new Lane(b, atB + j);
            second += new Lane(a, atA + j + width) * new Lane(b, atB + j + width);
        }

        double sum = System.Numerics.Vector.Dot(first + second, Lane.One);
        for (; j < length; j++) sum += a[atA + j] * b[atB + j];
        return sum;
    }

    // to += factor * from
    private static void AddScaled(double[] to, int atTo, double[] from, int atFrom, double factor, int length)
    {
        int width = Lane.Count, j = 0;
        var scale = new Lane(factor);
        for (; j <= length - width; j += width) (new Lane(to, atTo + j) + new Lane(from, atFrom + j) * scale).CopyTo(to, atTo + j);
        for (; j < length; j++) to[atTo + j] += factor * from[atFrom + j];
    }
}
