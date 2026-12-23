using System.Threading.Tasks;
using AiDotNet.Helpers;

namespace AiDotNet.CausalDiscovery.TimeSeries;

/// <summary>
/// The partial-correlation independence test for lagged variables, with the exact two-sided p-value for
/// jointly normal data.
/// </summary>
/// <remarks>
/// <para>
/// The statistic is the sample partial correlation r of x and y given Z: the correlation of their residuals after
/// a regression on Z and an intercept. When the population value is zero, r·sqrt(ν / (1 - r²)) follows Student's
/// t distribution with ν = n - 2 - rank(Z) degrees of freedom (Fisher 1924; Anderson, An Introduction to
/// Multivariate Statistical Analysis, section 4.3). The rank is the number of conditions unless some are constant or linear
/// combinations of others; such a condition carries no information and costs no degree of freedom.
/// </para>
/// <para>
/// The correlations of all nodes are computed once. A test factors the correlations of (Z, x, y) by Cholesky,
/// whose last rows hold the residuals of x and y. Forming correlations squares the condition number, so
/// when a pivot shows that a variable is almost determined by the ones before it, the test is repeated by an
/// orthogonal (QR) factorization of the standardized samples themselves.
/// </para>
/// <para>Results for tests that the data cannot decide:
/// <list type="bullet">
/// <item>x or y never varies, or Z determines it exactly: (0, 1). Given Z it is a constant, and a constant is
/// independent of everything.</item>
/// <item>ν below 1: (0, 1). The residuals then fit any correlation, so nothing can be shown.</item>
/// <item>x and y determine each other given Z, but Z determines neither: (±1, 0).</item>
/// </list>
/// </para>
/// <para>
/// Nodes are put into a fixed order first, so the result is the same bit for bit when x and y are exchanged or
/// the conditions are reordered. The object doesn't change after construction and can be used by several threads.
/// </para>
/// </remarks>
internal sealed class LaggedPartialCorrelation : ILaggedIndependenceTest
{
    private const double MachineEpsilon = 2.220446049250313e-16;

    /// <summary>Residual variance, relative to the total, below which correlations are too inexact to use.</summary>
    private const double SmallestSafePivot = 1e-4;

    /// <summary>Residual norms up to this multiple of the rounding error count as zero.</summary>
    private const double RoundingSafety = 16.0;

    private static readonly INumericOperations<double> NumOps = MathHelper.GetNumericOperations<double>();

    private readonly int _count;

    /// <summary>Per node, the samples with mean zero and unit length (all zero for a constant node).</summary>
    private readonly double[][] _columns;

    /// <summary>Lower triangle of the correlation matrix; row i holds the correlations with nodes 0..i.</summary>
    private readonly double[][] _correlations;

    /// <summary>Per node, the length of the rounding error in its unit column.</summary>
    private readonly double[] _rounding;

    private readonly bool[] _constant;

    /// <summary>Standardizes the samples and computes all correlations.</summary>
    public LaggedPartialCorrelation(LaggedSamples samples)
    {
        Guard.NotNull(samples);
        Variables = samples.Variables;
        History = samples.History;
        _count = samples.Count;

        int nodes = checked(Variables * (History + 1));
        _columns = new double[nodes][];
        _correlations = new double[nodes][];
        _rounding = new double[nodes];
        _constant = new bool[nodes];

        Parallel.For(0, nodes, node =>
        {
            double[] column = samples.Column(node / (History + 1), node % (History + 1));
            (_constant[node], _rounding[node]) = Standardize(column);
            _columns[node] = column;
        });
        Parallel.For(0, nodes, i =>
        {
            var row = new double[i + 1];
            for (int j = 0; j < i; j++) row[j] = Dot(_columns[i], _columns[j]);
            row[i] = 1.0;
            _correlations[i] = row;
        });
    }

    /// <inheritdoc/>
    public int Variables { get; }

    /// <inheritdoc/>
    public int History { get; }

    /// <inheritdoc/>
    /// <exception cref="ArgumentException">When x, y and the conditions are not all different nodes.</exception>
    public (double Statistic, double PValue) Test((int Variable, int Lag) x, (int Variable, int Lag) y,
        IReadOnlyList<(int Variable, int Lag)> given)
    {
        Guard.NotNull(given);
        int first = NodeIndex(x), second = NodeIndex(y);
        if (first == second) throw new ArgumentException("x and y must be different nodes.", nameof(y));
        if (first > second) (first, second) = (second, first);

        var conditions = new int[given.Count];
        for (int i = 0; i < conditions.Length; i++)
        {
            conditions[i] = NodeIndex(given[i]);
            if (conditions[i] == first || conditions[i] == second)
                throw new ArgumentException("The conditions must not contain x or y.", nameof(given));
        }

        Array.Sort(conditions);
        for (int i = 1; i < conditions.Length; i++)
        {
            if (conditions[i] == conditions[i - 1])
                throw new ArgumentException("The conditions must not contain a node twice.", nameof(given));
        }

        if (_constant[first] || _constant[second]) return (0.0, 1.0);

        // The nodes in elimination order: the conditions that vary, then x and y.
        var order = new int[conditions.Length + 2];
        int size = 0;
        foreach (int condition in conditions)
            if (!_constant[condition]) order[size++] = condition;
        order[size++] = first;
        order[size++] = second;

        double rounding = 0.0;
        for (int i = 0; i < size; i++) rounding = Math.Max(rounding, _rounding[order[i]]);
        double tolerance = RoundingSafety * size * rounding;

        // The matrix is accurate enough when the residuals stand far above the rounding error of the data.
        if (_count - size >= 1 && tolerance * tolerance < SmallestSafePivot && TestByCholesky(order, size) is { } result)
            return result;
        return TestByQr(order, size, tolerance);
    }

    /// <summary>The test from the correlation matrix, or null when a pivot is too small to be accurate.</summary>
    private (double Statistic, double PValue)? TestByCholesky(int[] order, int size)
    {
        var factor = new double[size][];
        for (int r = 0; r < size; r++)
        {
            var row = new double[r + 1];
            double pivot = 1.0;
            for (int c = 0; c < r; c++)
            {
                double[] other = factor[c];
                double sum = Correlation(order[r], order[c]);
                for (int k = 0; k < c; k++) sum -= row[k] * other[k];
                row[c] = sum / other[c];
                pivot -= row[c] * row[c];
            }

            if (!(pivot >= SmallestSafePivot)) return null;
            row[r] = Math.Sqrt(pivot);
            factor[r] = row;
        }

        // The last row splits the residual of y into its part along the residual of x and the part orthogonal to it.
        double[] last = factor[size - 1];
        return Result(last[size - 2], last[size - 1], _count - size);
    }

    /// <summary>The test by Gram-Schmidt with reorthogonalization on the standardized samples.</summary>
    private (double Statistic, double PValue) TestByQr(int[] order, int size, double tolerance)
    {
        var basis = new List<double[]>(size);
        for (int i = 0; i < size - 2; i++)
        {
            // Once the basis spans every centred column, the test has no degrees of freedom left.
            if (_count - 2 - basis.Count < 1) return (0.0, 1.0);
            double[] residual = Residual(order[i], basis);
            if (Normalize(residual, tolerance)) basis.Add(residual);
        }

        int degreesOfFreedom = _count - 2 - basis.Count;
        if (degreesOfFreedom < 1) return (0.0, 1.0);

        double[] x = Residual(order[size - 2], basis);
        double[] y = Residual(order[size - 1], basis);
        if (!Normalize(x, tolerance) || !Normalize(y, tolerance)) return (0.0, 1.0);

        double along = Dot(x, y);
        Subtract(y, along, x);
        double across = Math.Sqrt(Dot(y, y));
        return across <= tolerance ? (Math.Sign(along), 0.0) : Result(along, across, degreesOfFreedom);
    }

    /// <summary>
    /// The correlation and p-value from the parts of one residual along and across the other; their ratio is the
    /// t statistic up to sqrt(ν), without the cancellation in 1 - r².
    /// </summary>
    private static (double Statistic, double PValue) Result(double along, double across, int degreesOfFreedom)
    {
        double correlation = along / Math.Sqrt(along * along + across * across);
        double t = Math.Abs(along) / across * Math.Sqrt(degreesOfFreedom);
        double pValue = 2.0 * StatisticalSpecialFunctions.StudentTSurvival(t, degreesOfFreedom);
        return (Math.Max(-1.0, Math.Min(1.0, correlation)), Math.Min(1.0, pValue));
    }

    private double[] Residual(int node, List<double[]> basis)
    {
        var residual = (double[])_columns[node].Clone();
        for (int pass = 0; pass < 2; pass++)
            foreach (double[] direction in basis)
                Subtract(residual, Dot(residual, direction), direction);
        return residual;
    }

    /// <summary>Scales a vector to unit length; false when its length is no more than the rounding error.</summary>
    private static bool Normalize(double[] vector, double tolerance)
    {
        double length = Math.Sqrt(Dot(vector, vector));
        if (length <= tolerance) return false;
        for (int i = 0; i < vector.Length; i++) vector[i] /= length;
        return true;
    }

    private static void Subtract(double[] target, double factor, double[] vector)
    {
        for (int i = 0; i < target.Length; i++) target[i] -= factor * vector[i];
    }

    /// <summary>
    /// Centres a column and scales it to unit length. A column whose variation is no more than rounding error is
    /// constant and becomes zero.
    /// </summary>
    private static (bool Constant, double Rounding) Standardize(double[] column)
    {
        double largest = 0.0, low = column[0], high = column[0];
        foreach (double value in column)
        {
            largest = Math.Max(largest, Math.Abs(value));
            low = Math.Min(low, value);
            high = Math.Max(high, value);
        }

        if (low == high)
        {
            Array.Clear(column, 0, column.Length);
            return (true, 0.0);
        }

        // Dividing by the largest magnitude keeps the sums below in range for any finite data.
        for (int i = 0; i < column.Length; i++) column[i] /= largest;
        for (int pass = 0; pass < 2; pass++)
        {
            double sum = 0.0;
            foreach (double value in column) sum += value;
            double mean = sum / column.Length;
            for (int i = 0; i < column.Length; i++) column[i] -= mean;
        }

        double length = Math.Sqrt(Dot(column, column));
        double error = Math.Sqrt(column.Length) * MachineEpsilon;
        if (length <= RoundingSafety * error)
        {
            Array.Clear(column, 0, column.Length);
            return (true, 0.0);
        }

        for (int i = 0; i < column.Length; i++) column[i] /= length;
        return (false, error / length);
    }

    private static double Dot(double[] a, double[] b)
        => NumOps.Dot(a, b);

    private double Correlation(int i, int j) => i >= j ? _correlations[i][j] : _correlations[j][i];

    private int NodeIndex((int Variable, int Lag) node)
    {
        if (node.Variable < 0 || node.Variable >= Variables)
            throw new ArgumentOutOfRangeException(nameof(node), $"The variable must be in [0, {Variables - 1}], got {node.Variable}.");
        if (node.Lag < 0 || node.Lag > History)
            throw new ArgumentOutOfRangeException(nameof(node), $"The lag must be in [0, {History}], got {node.Lag}.");
        return node.Variable * (History + 1) + node.Lag;
    }
}
