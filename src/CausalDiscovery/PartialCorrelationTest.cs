using System.Threading.Tasks;
using AiDotNet.Helpers;

namespace AiDotNet.CausalDiscovery;

/// <summary>
/// The partial-correlation test of conditional independence for the columns of one data set, with the exact
/// two-sided p-value for jointly normal data.
/// </summary>
/// <remarks>
/// <para>
/// The statistic is the sample partial correlation r of x and y given Z: the correlation of their residuals after
/// a regression on Z and an intercept. When the population value is zero, r·sqrt(ν / (1 - r²)) follows Student's
/// t distribution with ν = n - 2 - rank(Z) degrees of freedom (Fisher 1924; Anderson, An Introduction to
/// Multivariate Statistical Analysis, section 4.3). The rank is the number of conditions unless some are
/// constant or linear combinations of others; such a condition carries no information and costs no degree of
/// freedom.
/// </para>
/// <para>
/// The correlations of all columns are computed once. A test factors the correlations of (Z, x, y) by Cholesky,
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
/// Columns are put into a fixed order first, so the result is the same bit for bit when x and y are exchanged or
/// the conditions are reordered. The object doesn't change after construction and can be used by several threads.
/// </para>
/// </remarks>
internal sealed class PartialCorrelationTest
{
    private const double MachineEpsilon = 2.220446049250313e-16;

    /// <summary>Residual variance, relative to the total, below which correlations are too inexact to use.</summary>
    private const double SmallestSafePivot = 1e-4;

    /// <summary>Residual norms up to this multiple of the rounding error count as zero.</summary>
    private const double RoundingSafety = 16.0;

    private static readonly INumericOperations<double> NumOps = MathHelper.GetNumericOperations<double>();

    /// <summary>Per variable, the samples with mean zero and unit length (all zero for a constant one).</summary>
    private readonly double[][] _columns;

    /// <summary>Lower triangle of the correlation matrix; row i holds the correlations with variables 0..i.</summary>
    private readonly double[][] _correlations;

    /// <summary>Per variable, the length of the rounding error in its unit column.</summary>
    private readonly double[] _rounding;

    private readonly bool[] _constant;

    /// <summary>Standardizes the columns of a table and computes their correlations.</summary>
    /// <param name="values">The table row by row; one row per observation, one column per variable.</param>
    /// <param name="observations">The number of rows.</param>
    /// <param name="variables">The number of columns.</param>
    /// <param name="precision">
    /// The relative rounding error of the values: 2^-52 for data computed in double, 2^-23 for data computed in
    /// float. It decides which variations count as rounding error.
    /// </param>
    /// <exception cref="ArgumentException">When the sizes don't fit together or a value is not finite.</exception>
    public PartialCorrelationTest(double[] values, int observations, int variables, double precision = MachineEpsilon)
        : this(observations, variables, ColumnsOf(values, observations, variables), precision)
    {
    }

    /// <summary>Standardizes the given columns and computes their correlations.</summary>
    /// <param name="observations">The length of every column.</param>
    /// <param name="variables">The number of columns.</param>
    /// <param name="column">
    /// Gives a new array with the values of a variable. It is called once per variable, by several threads.
    /// </param>
    /// <param name="precision">
    /// The relative rounding error of the values: 2^-52 for data computed in double, 2^-23 for data computed in
    /// float. It decides which variations count as rounding error.
    /// </param>
    public PartialCorrelationTest(int observations, int variables, Func<int, double[]> column,
        double precision = MachineEpsilon)
    {
        Guard.NotNull(column);
        if (observations < 1) throw new ArgumentOutOfRangeException(nameof(observations), "At least one observation is needed.");
        if (variables < 1) throw new ArgumentOutOfRangeException(nameof(variables), "At least one variable is needed.");
        if (!(precision >= MachineEpsilon && precision < 1.0))
            throw new ArgumentOutOfRangeException(nameof(precision), "The precision must be from 2^-52 to below 1.");
        Observations = observations;
        Variables = variables;
        _columns = new double[variables][];
        _correlations = new double[variables][];
        _rounding = new double[variables];
        _constant = new bool[variables];

        Parallel.For(0, variables, i =>
        {
            double[] values = column(i);
            (_constant[i], _rounding[i]) = Standardize(values, precision);
            _columns[i] = values;
        });
        Parallel.For(0, variables, i =>
        {
            var row = new double[i + 1];
            for (int j = 0; j < i; j++) row[j] = Dot(_columns[i], _columns[j]);
            row[i] = 1.0;
            _correlations[i] = row;
        });
    }

    /// <summary>The number of observations.</summary>
    public int Observations { get; }

    /// <summary>The number of variables.</summary>
    public int Variables { get; }

    /// <summary>
    /// The two-sided p-value of a (partial) correlation with <paramref name="degreesOfFreedom"/> degrees of
    /// freedom: n - 2 minus the number of linearly independent conditions. It is 1 below one degree of freedom.
    /// </summary>
    public static double PValue(double correlation, int degreesOfFreedom)
    {
        if (!(Math.Abs(correlation) <= 1.0))
            throw new ArgumentOutOfRangeException(nameof(correlation), "A correlation must be in [-1, 1].");
        if (degreesOfFreedom < 1) return 1.0;
        double magnitude = Math.Abs(correlation);
        double across = Math.Sqrt((1.0 - magnitude) * (1.0 + magnitude));
        return across == 0.0 ? 0.0 : TwoSided(magnitude / across, degreesOfFreedom);
    }

    /// <summary>Tests whether variables x and y are independent given other variables.</summary>
    /// <returns>The partial correlation in [-1, 1] and its two-sided p-value.</returns>
    /// <exception cref="ArgumentException">When x, y and the conditions are not all different variables.</exception>
    public (double Statistic, double PValue) Test(int x, int y, IReadOnlyList<int> given)
    {
        Guard.NotNull(given);
        CheckVariable(x);
        CheckVariable(y);
        if (x == y) throw new ArgumentException("x and y must be different variables.", nameof(y));
        int first = Math.Min(x, y), second = Math.Max(x, y);

        var conditions = new int[given.Count];
        for (int i = 0; i < conditions.Length; i++)
        {
            conditions[i] = given[i];
            CheckVariable(conditions[i]);
            if (conditions[i] == first || conditions[i] == second)
                throw new ArgumentException("The conditions must not contain x or y.", nameof(given));
        }

        Array.Sort(conditions);
        for (int i = 1; i < conditions.Length; i++)
        {
            if (conditions[i] == conditions[i - 1])
                throw new ArgumentException("The conditions must not contain a variable twice.", nameof(given));
        }

        if (_constant[first] || _constant[second]) return (0.0, 1.0);

        // The variables in elimination order: the conditions that vary, then x and y.
        var order = new int[conditions.Length + 2];
        int size = 0;
        foreach (int condition in conditions)
            if (!_constant[condition]) order[size++] = condition;
        order[size++] = first;
        order[size++] = second;

        double rounding = 0.0;
        for (int i = 0; i < size; i++) rounding = Math.Max(rounding, _rounding[order[i]]);
        double largestError = RoundingSafety * size * rounding;

        // The matrix is accurate enough when the residuals stand far above the rounding error of the data.
        if (Observations - size >= 1 && largestError * largestError < SmallestSafePivot
            && TestByCholesky(order, size) is { } result)
        {
            return result;
        }

        return TestByQr(order, size);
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
        return Result(last[size - 2], last[size - 1], Observations - size);
    }

    /// <summary>The test by Gram-Schmidt with reorthogonalization on the standardized samples.</summary>
    /// <remarks>
    /// Each residual is compared with its own rounding error. One limit for all would let a single inexact
    /// condition, such as a nearly constant one, hide residuals that don't depend on it.
    /// </remarks>
    private (double Statistic, double PValue) TestByQr(int[] order, int size)
    {
        var basis = new List<Direction>(size);
        for (int i = 0; i < size - 2; i++)
        {
            // Once the basis spans every centred column, the test has no degrees of freedom left.
            if (Observations - 2 - basis.Count < 1) return (0.0, 1.0);
            if (ResidualDirection(order[i], basis) is { } direction) basis.Add(direction);
        }

        int degreesOfFreedom = Observations - 2 - basis.Count;
        if (degreesOfFreedom < 1) return (0.0, 1.0);

        if (ResidualDirection(order[size - 2], basis) is not { } x
            || ResidualDirection(order[size - 1], basis) is not { } y)
        {
            return (0.0, 1.0);
        }

        double along = Dot(x.Vector, y.Vector);
        Subtract(y.Vector, along, x.Vector);
        double across = Math.Sqrt(Dot(y.Vector, y.Vector));
        double rounding = y.Rounding + Math.Abs(along) * x.Rounding;
        return across <= RoundingSafety * rounding
            ? (Math.Sign(along), 0.0)
            : Result(along, across, degreesOfFreedom);
    }

    /// <summary>
    /// The correlation and p-value from the parts of one residual along and across the other; their ratio is the
    /// t statistic up to sqrt(ν), without the cancellation in 1 - r².
    /// </summary>
    private static (double Statistic, double PValue) Result(double along, double across, int degreesOfFreedom)
    {
        double correlation = along / Math.Sqrt(along * along + across * across);
        return (Math.Max(-1.0, Math.Min(1.0, correlation)), TwoSided(Math.Abs(along) / across, degreesOfFreedom));
    }

    private static double TwoSided(double ratio, int degreesOfFreedom)
        => Math.Min(1.0, 2.0 * StatisticalSpecialFunctions.StudentTSurvival(
            ratio * Math.Sqrt(degreesOfFreedom), degreesOfFreedom));

    /// <summary>
    /// The unit vector along the residual of a variable after projection on the basis, or null when the residual
    /// is no longer than its rounding error, i.e. the basis determines the variable.
    /// </summary>
    private Direction? ResidualDirection(int variable, List<Direction> basis)
    {
        var residual = (double[])_columns[variable].Clone();
        var coefficients = new double[basis.Count];
        for (int pass = 0; pass < 2; pass++)
        {
            for (int k = 0; k < coefficients.Length; k++)
            {
                double coefficient = Dot(residual, basis[k].Vector);
                Subtract(residual, coefficient, basis[k].Vector);
                coefficients[k] += coefficient;
            }
        }

        // The error of a basis vector enters in proportion to how much of the vector was subtracted.
        double rounding = _rounding[variable];
        for (int k = 0; k < coefficients.Length; k++) rounding += Math.Abs(coefficients[k]) * basis[k].Rounding;

        double length = Math.Sqrt(Dot(residual, residual));
        if (length <= RoundingSafety * rounding) return null;
        for (int i = 0; i < residual.Length; i++) residual[i] /= length;
        return new Direction(residual, rounding / length);
    }

    private static void Subtract(double[] target, double factor, double[] vector)
    {
        for (int i = 0; i < target.Length; i++) target[i] -= factor * vector[i];
    }

    /// <summary>
    /// Centres a column and scales it to unit length. A column whose variation is no more than rounding error is
    /// constant and becomes zero.
    /// </summary>
    private static (bool Constant, double Rounding) Standardize(double[] column, double precision)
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
        double error = Math.Sqrt(column.Length) * precision;
        if (length <= RoundingSafety * error)
        {
            Array.Clear(column, 0, column.Length);
            return (true, 0.0);
        }

        for (int i = 0; i < column.Length; i++) column[i] /= length;
        return (false, error / length);
    }

    private static double Dot(double[] a, double[] b) => NumOps.Dot(a, b);

    private double Correlation(int i, int j) => i >= j ? _correlations[i][j] : _correlations[j][i];

    private void CheckVariable(int variable)
    {
        if (variable < 0 || variable >= Variables)
            throw new ArgumentOutOfRangeException(nameof(variable), $"The variable must be in [0, {Variables - 1}], got {variable}.");
    }

    private static Func<int, double[]> ColumnsOf(double[] values, int observations, int variables)
    {
        Guard.NotNull(values);
        if (values.Length != (long)observations * variables)
            throw new ArgumentException($"Expected {observations} x {variables} values, got {values.Length}.", nameof(values));
        foreach (double value in values)
        {
            if (double.IsNaN(value) || double.IsInfinity(value))
                throw new ArgumentException("The values must be finite; remove incomplete rows first.", nameof(values));
        }

        return variable =>
        {
            var column = new double[observations];
            for (int row = 0; row < observations; row++) column[row] = values[row * variables + variable];
            return column;
        };
    }

    /// <summary>A unit vector with the length of its rounding error.</summary>
    private sealed class Direction
    {
        public Direction(double[] vector, double rounding)
        {
            Vector = vector;
            Rounding = rounding;
        }

        public double[] Vector { get; }

        public double Rounding { get; }
    }
}
