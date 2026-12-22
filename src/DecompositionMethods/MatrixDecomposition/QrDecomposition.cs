using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Exceptions;

namespace AiDotNet.DecompositionMethods.MatrixDecomposition;

/// <summary>
/// QR decomposition: a matrix is written as the product of a matrix Q with orthonormal columns and an upper
/// triangular matrix R.
/// </summary>
/// <typeparam name="T">The numeric type used in the matrix (e.g., double, float).</typeparam>
/// <remarks>
/// <para>
/// Householder reflections, as in LAPACK's geqrf and geqp3. The factors have the same signs as those of
/// NumPy's <c>numpy.linalg.qr</c> and SciPy's <c>scipy.linalg.qr</c>. The work is done in double precision
/// for every element type and rounded once at the end.
/// </para>
/// <para>
/// <b>For Beginners:</b> QR decomposition breaks down a matrix into two parts: Q, whose columns are
/// perpendicular to each other and have length 1, and R, which has zeros below its diagonal. Solving
/// equations with these two parts is easy and accurate, which is why QR is the usual choice for fitting a
/// line or a plane to data (least squares).
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.DimensionalityReduction)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("Matrix Computations", "https://doi.org/10.56021/9781421407944")]
public class QrDecomposition<T> : MatrixDecompositionBase<T>
{
    private readonly bool _fullMatrices;
    private readonly bool _pivoting;
    private readonly double? _relativeTolerance;
    private DenseQr? _factors;
    private DenseQr? _pivotedR;
    private Matrix<T>? _q;
    private Matrix<T>? _r;

    /// <summary>
    /// Gets the matrix Q, whose columns are orthonormal.
    /// </summary>
    /// <remarks>
    /// <para>
    /// For an m x n matrix it has min(m, n) columns, or m columns when the full matrices were asked for.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> The columns of Q are perpendicular to each other and each has length 1.
    /// </para>
    /// </remarks>
    public Matrix<T> Q => _q ??= ToMatrix(Factors.OrthogonalFactor(FactorRows), A.Rows, FactorRows);

    /// <summary>
    /// Gets the upper triangular matrix R.
    /// </summary>
    /// <remarks>
    /// <para>
    /// For an m x n matrix it has min(m, n) rows, or m rows when the full matrices were asked for.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> R has numbers on and above the diagonal, and zeros below it.
    /// </para>
    /// </remarks>
    public Matrix<T> R => _r ??= ToMatrix(Factors.UpperFactor(FactorRows), FactorRows, A.Columns);

    /// <summary>
    /// Gets the order in which the columns of the matrix were taken: column j of Q R is column
    /// <c>Permutation[j]</c> of the matrix.
    /// </summary>
    /// <remarks>
    /// Without pivoting this is 0, 1, 2, ... With pivoting it equals the <c>P</c> of
    /// <c>scipy.linalg.qr(a, pivoting=True)</c>.
    /// </remarks>
    public Vector<int> Permutation => new(Factors.Permutation);

    /// <summary>
    /// Gets the numerical rank: the number of columns that are independent of each other.
    /// </summary>
    /// <remarks>
    /// <para>
    /// It counts the diagonal entries of the pivoted R that are larger than the relative tolerance times the
    /// first one. The default tolerance is max(m, n) times the spacing of the numbers of type T.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> If one column can be computed from the others, it adds no information, and the
    /// rank is smaller than the number of columns.
    /// </para>
    /// </remarks>
    public int Rank => RankFor(TypeEpsilon);

    private DenseQr Factors
        => _factors ?? throw new InvalidOperationException("The matrix has not been decomposed.");

    private int FactorRows => _fullMatrices ? A.Rows : Math.Min(A.Rows, A.Columns);

    /// <summary>
    /// Decomposes a matrix.
    /// </summary>
    /// <param name="matrix">The matrix to decompose. It is not changed.</param>
    /// <param name="fullMatrices">
    /// False (the default, as in NumPy) for an m x min(m, n) matrix Q; true for a square Q.
    /// </param>
    /// <param name="pivoting">
    /// True to take the largest remaining column at every step, as <c>scipy.linalg.qr(a, pivoting=True)</c>
    /// does. <see cref="Solve"/> then also accepts matrices whose columns depend on each other, and
    /// matrices with more columns than rows.
    /// </param>
    /// <param name="relativeTolerance">
    /// Diagonal entries of the pivoted R up to this multiple of the largest one count as zero in
    /// <see cref="Rank"/> and <see cref="Solve"/>. By default it follows from the size of the matrix and the
    /// precision.
    /// </param>
    /// <exception cref="ArgumentException">Thrown when the matrix holds NaN or infinity.</exception>
    /// <exception cref="ArgumentOutOfRangeException">
    /// Thrown when the tolerance is negative or not a finite number.
    /// </exception>
    public QrDecomposition(
        Matrix<T> matrix, bool fullMatrices = false, bool pivoting = false, double? relativeTolerance = null)
        : base(matrix)
    {
        if (relativeTolerance is double tolerance && !(tolerance >= 0.0 && tolerance <= double.MaxValue))
        {
            throw new ArgumentOutOfRangeException(
                nameof(relativeTolerance), tolerance, "The relative tolerance must be zero or a positive finite number.");
        }

        _fullMatrices = fullMatrices;
        _pivoting = pivoting;
        _relativeTolerance = relativeTolerance;
        Decompose();
    }

    /// <summary>
    /// Performs the QR decomposition.
    /// </summary>
    protected override void Decompose()
    {
        RefuseIntegralElements("QR decomposition");
        double[] columns = A.Rows == 0 || A.Columns == 0
            ? Array.Empty<double>()
            : ToColumnMajor(Tensor<T>.FromMatrix(A));
        _factors = new DenseQr(columns, A.Rows, A.Columns, _pivoting);
        _pivotedR = null;
        _q = null;
        _r = null;
    }

    /// <summary>
    /// Solves A x = b, in the least-squares sense when A has more rows than columns.
    /// </summary>
    /// <param name="b">The right-hand side, with one entry per row of A.</param>
    /// <returns>The solution, with one entry per column of A.</returns>
    /// <remarks>
    /// <para>
    /// With pivoting, a matrix whose columns depend on each other (or that has more columns than rows) has
    /// many solutions, and the one with the smallest norm is returned, as <c>numpy.linalg.lstsq</c> does.
    /// Without pivoting such a matrix is refused.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This finds the values x that make A x equal to b. When there are more equations
    /// than unknowns, no x fits all of them, and the x with the smallest total squared error is returned.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown when b has the wrong length.</exception>
    /// <exception cref="MatrixFactorizationException">
    /// Thrown without pivoting when the solution is not unique.
    /// </exception>
    public override Vector<T> Solve(Vector<T> b)
    {
        Guard.NotNull(b);
        if (b.Length != A.Rows)
        {
            throw new ArgumentException(
                $"The right-hand side has {b.Length} entries; the matrix has {A.Rows} rows.", nameof(b));
        }

        int n = A.Columns;
        if (!_pivoting && A.Rows < n)
        {
            throw new MatrixFactorizationException(
                $"A {A.Rows}x{n} system has more unknowns than equations and no unique solution; " +
                "decompose it with pivoting: true for the solution with the smallest norm.");
        }

        // The factors are in double precision for every T, so only that precision limits the solution.
        int rank = RankFor(2.220446049250313e-16);
        if (!_pivoting && rank < n)
        {
            throw new MatrixFactorizationException(
                $"The matrix is rank deficient (rank {rank} of {n} columns) and Solve has no unique solution; " +
                "decompose it with pivoting: true for the solution with the smallest norm.");
        }

        var right = new double[A.Rows];
        Tensor<T>.FromVector(b).Cast<double>().AsSpan().CopyTo(right);
        Factors.ApplyTransposed(right);
        var solution = new double[n];
        if (rank == n)
        {
            Factors.SolveUpper(right, n);
            Array.Copy(right, solution, n);
        }
        else if (rank > 0)
        {
            // R[:rank] = L Z^T with L lower triangular; the solution of smallest norm is Z L^-1 (Q^T b).
            double[] rows = Factors.UpperFactor(Factors.Count);
            var transposed = new double[n * rank];
            for (int i = 0; i < rank; i++)
            {
                for (int j = i; j < n; j++)
                {
                    transposed[i * n + j] = rows[j * Factors.Count + i];
                }
            }

            var lower = new DenseQr(transposed, n, rank, pivoting: false);
            Array.Copy(right, solution, rank);
            lower.SolveUpperTransposed(solution, rank);
            lower.Apply(solution);
        }

        var x = new double[n];
        for (int j = 0; j < n; j++)
        {
            x[Factors.Permutation[j]] = solution[j];
        }

        return n == 0 ? new Vector<T>(0) : new Tensor<double>(x, new[] { n }).Cast<T>().ToVector();
    }

    private Matrix<T> ToMatrix(double[] values, int rows, int columns)
        => values.Length == 0
            ? new Matrix<T>(rows, columns)
            : FromColumnMajor(values, rows, columns).Cast<T>().ToMatrix();

    private int RankFor(double epsilon)
    {
        double tolerance = _relativeTolerance ?? Math.Max(A.Rows, A.Columns) * epsilon;
        if (_pivoting)
        {
            return Factors.CountPivots(tolerance);
        }

        // R has the same rank as A, and pivoting it reveals the rank.
        int rows = Factors.Count;
        _pivotedR ??= new DenseQr(Factors.UpperFactor(rows), rows, A.Columns, pivoting: true);
        return _pivotedR.CountPivots(tolerance);
    }
}
