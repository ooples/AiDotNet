global using AiDotNet.Enums.AlgorithmTypes;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Exceptions;

namespace AiDotNet.DecompositionMethods.MatrixDecomposition;

/// <summary>
/// Implements LU decomposition for matrices, which factorizes a matrix into a product of lower and upper triangular matrices.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (typically double or float).</typeparam>
/// <remarks>
/// <para>
/// LU decomposition factors a matrix A into the product of a lower triangular matrix L and an upper
/// triangular matrix U, often with row permutations represented by a permutation matrix P (P*A = L*U).
/// This decomposition is fundamental in numerical linear algebra and is used for solving linear systems,
/// computing determinants, and matrix inversion.
/// </para>
/// <para>
/// <b>For Beginners:</b> LU decomposition breaks a matrix into two simpler triangular matrices:
/// L (lower triangular, with values only on and below the diagonal) and U (upper triangular, with
/// values only on and above the diagonal). Think of it like factoring a number into simpler parts,
/// but for matrices. This makes solving equations much faster.
/// </para>
/// <para>
/// Real-world applications:
/// - Solving systems of linear equations efficiently
/// - Computing matrix determinants
/// - Finding matrix inverses in numerical algorithms
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.DimensionalityReduction)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("Matrix Computations", "https://doi.org/10.56021/9781421407944")]
public class LuDecomposition<T> : MatrixDecompositionBase<T>
{
    /// <summary>
    /// Gets the lower triangular matrix from the decomposition.
    /// </summary>
    public Matrix<T> L { get; private set; } = new Matrix<T>(0, 0);

    /// <summary>
    /// Gets the upper factor from the decomposition, with L U = P A.
    /// </summary>
    /// <remarks>
    /// For <see cref="LuAlgorithmType.CompletePivoting"/> this is U Q^T (the triangular factor of
    /// P A Q = L U with the column permutation undone), which is not triangular when columns were
    /// swapped; <see cref="Solve"/> uses the triangular factor and maps the result back.
    /// </remarks>
    public Matrix<T> U { get; private set; } = new Matrix<T>(0, 0);

    /// <summary>
    /// Gets the permutation vector that tracks row exchanges during pivoting.
    /// Each value represents the original row index for the current row position.
    /// </summary>
    public Vector<int> P { get; private set; } = new Vector<int>(0);

    /// <summary>
    /// The algorithm to use for LU decomposition.
    /// </summary>
    private readonly LuAlgorithmType _algorithm;

    /// <summary>
    /// Complete pivoting only: the upper-triangular factor of P A Q = L U before the column
    /// permutation is undone. <see cref="U"/> holds U Q^T so that L U = P A; Solve needs this
    /// triangular form.
    /// </summary>
    private Matrix<T> _pivotedU = new Matrix<T>(0, 0);

    /// <summary>
    /// Complete pivoting only: column order Q with (P A Q)[i, j] = A[P[i], Q[j]]; empty when no
    /// column pivoting was done.
    /// </summary>
    private Vector<int> _columnOrder = new Vector<int>(0);

    /// <summary>
    /// Initializes a new instance of the LuDecomposition class and performs the decomposition.
    /// </summary>
    /// <param name="matrix">The matrix to decompose.</param>
    /// <param name="luAlgorithm">The algorithm to use for LU decomposition. Defaults to partial pivoting.</param>
    /// <remarks>
    /// <para>
    /// LU decomposition factorizes a matrix A into the product of a lower triangular matrix L and an upper triangular matrix U,
    /// possibly with row permutations (P*A = L*U). This is useful for solving linear systems and calculating determinants.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This constructor takes your input matrix and immediately breaks it down into
    /// the L and U components using the specified algorithm. Different algorithms have different trade-offs
    /// in terms of speed and numerical stability.
    /// </para>
    /// </remarks>
    public LuDecomposition(Matrix<T> matrix, LuAlgorithmType luAlgorithm = LuAlgorithmType.PartialPivoting)
        : base(matrix)
    {
        _algorithm = luAlgorithm;

        Decompose();
    }

    /// <summary>
    /// Performs the LU decomposition.
    /// </summary>
    protected override void Decompose()
    {
        _pivotedU = new Matrix<T>(0, 0);
        _columnOrder = new Vector<int>(0);
        (L, U, P) = ComputeDecomposition(A, _algorithm);
    }

    /// <summary>
    /// Solves the linear system Ax = b using the LU decomposition.
    /// </summary>
    /// <param name="b">The right-hand side vector of the equation Ax = b.</param>
    /// <returns>The solution vector x.</returns>
    /// <remarks>
    /// This method solves the equation in two steps:
    /// 1. Forward substitution to solve Ly = Pb
    /// 2. Back substitution to solve Ux = y
    /// </remarks>
    public override Vector<T> Solve(Vector<T> b)
    {
        var pb = PermutateVector(b, P);
        var y = ForwardSubstitution(L, pb);
        if (_columnOrder.Length == 0)
        {
            return BackSubstitution(U, y);
        }

        // Complete pivoting: P A Q = L U, so U z = y gives z = Q^T x, i.e. x[Q[j]] = z[j].
        var z = BackSubstitution(_pivotedU, y);
        return Engine.TensorIndexCopy(
            new Tensor<T>(new[] { z.Length }),
            0,
            Tensor<int>.FromVector(_columnOrder),
            Tensor<T>.FromVector(z)).ToVector();
    }

    /// <summary>
    /// Performs the matrix decomposition using the specified algorithm.
    /// </summary>
    /// <param name="matrix">The matrix to decompose.</param>
    /// <param name="algorithm">The algorithm to use for decomposition.</param>
    /// <returns>A tuple containing the L matrix, U matrix, and permutation vector P.</returns>
    private (Matrix<T> L, Matrix<T> U, Vector<int> P) ComputeDecomposition(Matrix<T> matrix, LuAlgorithmType algorithm)
    {
        return algorithm switch
        {
            LuAlgorithmType.PartialPivoting => ComputeLuPartialPivoting(matrix),
            LuAlgorithmType.CompletePivoting => ComputeLuCompletePivoting(matrix),
            _ => throw new ArgumentException("Unsupported LU decomposition algorithm."),
        };
    }

    /// <summary>
    /// Computes LU decomposition with partial pivoting (Gaussian elimination with row pivoting).
    /// </summary>
    /// <param name="matrix">The matrix to decompose.</param>
    /// <returns>A tuple containing the L matrix, U matrix, and permutation vector P.</returns>
    /// <remarks>
    /// Partial pivoting selects the largest element in the current column as the pivot,
    /// which improves numerical stability by reducing round-off errors.
    /// </remarks>
    private (Matrix<T> L, Matrix<T> U, Vector<int> P) ComputeLuPartialPivoting(Matrix<T> matrix)
    {
        int n = matrix.Rows;
        if (n != matrix.Columns)
            throw new ArgumentException("Matrix must be square for LU decomposition.");

        if (n == 0)
        {
            return (new Matrix<T>(0, 0), new Matrix<T>(0, 0), new Vector<int>(0));
        }

        // PA = LU with partial (row) pivoting in one engine factorization.
        var (permutation, lower, upper) = LinalgDispatch<T>.LU(Tensor<T>.FromMatrix(matrix));

        // The k-th pivot is the largest |A[i,k]| in the remaining column, i.e. |U[k,k]|; report the
        // first zero or non-finite one as the elimination did.
        var unusable = UnusablePivotMask(Engine.TensorDiagonal(upper));
        if (Engine.TensorCountNonzero(unusable) > 0)
        {
            int index = Engine.TensorArgMax(unusable, 0)[0];
            throw new MatrixFactorizationException(
                $"LU factorization encountered a zero or non-finite pivot at index {index}.");
        }

        // Linalg.LU returns P with P A = L U (its documented contract: the identity with the getrf
        // row swaps applied in order). Row i of P has its one in column P[i], so (PA)[i] = A[P[i]]
        // and pb[i] = b[P[i]]: the row order is the argmax along axis 1.
        var rowOrder = Engine.TensorArgMax(permutation, 1);
        return (lower.ToMatrix(), upper.ToMatrix(), rowOrder.ToVector());
    }

    /// <summary>
    /// Performs LU decomposition with complete pivoting.
    /// </summary>
    /// <param name="matrix">The square matrix to decompose.</param>
    /// <returns>
    /// A tuple containing:
    /// - L: Lower triangular matrix with unit diagonal
    /// - U: Upper triangular matrix
    /// - P: Permutation vector for rows
    /// </returns>
    /// <remarks>
    /// Complete pivoting searches for the largest element in the entire remaining submatrix
    /// to use as a pivot. This improves numerical stability compared to partial pivoting.
    /// The method rearranges both rows and columns during the decomposition process.
    /// </remarks>
    private (Matrix<T> L, Matrix<T> U, Vector<int> P) ComputeLuCompletePivoting(Matrix<T> matrix)
    {
        int n = matrix.Rows;
        if (n != matrix.Columns)
            throw new ArgumentException("Matrix must be square for LU decomposition.");

        var (L, U, rowOrder, columnOrder) = EliminateRightLooking(matrix);
        if (n == 0)
        {
            return (L, U, rowOrder);
        }

        // Solve works on the triangular factor of P A Q = L U and scatters x[Q[j]] = z[j].
        _pivotedU = U;
        _columnOrder = columnOrder;

        // Undo the column pivoting for the public U (so L U = P A): column j of U belongs at
        // original column Q[j]. This U is not triangular when Q is not the identity.
        var adjustedU = Engine.TensorIndexCopy(
            new Tensor<T>(new[] { n, n }),
            1,
            Tensor<int>.FromVector(columnOrder),
            Tensor<T>.FromMatrix(U));

        return (L, adjustedU.ToMatrix(), rowOrder);
    }

    /// <summary>
    /// Gaussian elimination with complete pivoting, which brings the largest |A[i,j]| of the remaining block to the
    /// pivot position by a row and a column swap and rejects a zero or non-finite pivot. For each pivot k the
    /// multipliers A[k+1:, k] / A[k, k] form column k of L and the trailing block receives the
    /// rank-1 update l * A[k, k+1:].
    /// </summary>
    /// <param name="matrix">The square matrix (not modified).</param>
    /// <returns>Unit lower L, upper U, the row order P and the column order Q (PAQ = LU).</returns>
    private (Matrix<T> L, Matrix<T> U, Vector<int> rowOrder, Vector<int> columnOrder) EliminateRightLooking(Matrix<T> matrix)
    {
        int n = matrix.Rows;
        if (n == 0)
        {
            return (new Matrix<T>(0, 0), new Matrix<T>(0, 0), new Vector<int>(0), new Vector<int>(0));
        }

        var identityOrder = Engine.TensorArange<int>(0, n, 1).Reshape(new[] { n, 1 });

        Matrix<T> work = matrix.Clone();
        Matrix<T> multipliers = new(n, n);
        Matrix<int> rowOrder = identityOrder.ToMatrix();
        Matrix<int> columnOrder = identityOrder.ToMatrix();

        for (int k = 0; k < n - 1; k++)
        {
            int rest = n - k - 1;
            int size = n - k;
            var block = Engine.TensorAbs(Engine.TensorSlice(Tensor<T>.FromMatrix(work), new[] { k, k }, new[] { size, size }));
            int flat = Engine.TensorArgMax(block.Reshape(new[] { size * size }), 0).GetFlat(0);
            int pivotRow = k + flat / size;
            int pivotCol = k + flat % size;
            EnsureUsablePivot(Engine.TensorSlice(block, new[] { flat / size, flat % size }, new[] { 1, 1 }), k);

            if (pivotRow != k)
            {
                Engine.SwapRows(work, k, pivotRow);
                // Columns k.. of the multiplier rows are still zero, so a full-row swap only
                // exchanges the multipliers computed so far.
                Engine.SwapRows(multipliers, k, pivotRow);
                Engine.SwapRows(rowOrder, k, pivotRow);
            }

            if (pivotCol != k)
            {
                Engine.SwapColumns(work, k, pivotCol);
                Engine.SwapRows(columnOrder, k, pivotCol);
            }

            var current = Tensor<T>.FromMatrix(work);
            var inversePivot = Engine.TensorReciprocal(Engine.TensorSlice(current, new[] { k, k }, new[] { 1, 1 }));
            var column = Engine.TensorSlice(current, new[] { k + 1, k }, new[] { rest, 1 });
            var factors = Engine.TensorMultiplyScalar(column, Engine.TensorSum(inversePivot));
            var pivotRowTail = Engine.TensorSlice(current, new[] { k, k + 1 }, new[] { 1, rest });
            var trailing = Engine.TensorSlice(current, new[] { k + 1, k + 1 }, new[] { rest, rest });
            trailing = Engine.TensorSubtract(trailing, Engine.TensorMatMul(factors, pivotRowTail));

            work.SetSubMatrix(k + 1, k + 1, trailing.ToMatrix());
            multipliers.SetSubMatrix(k + 1, k, factors.ToMatrix());
        }

        var final = Tensor<T>.FromMatrix(work);
        EnsureUsablePivot(Engine.TensorSlice(final, new[] { n - 1, n - 1 }, new[] { 1, 1 }), n - 1);

        var lower = Engine.TensorAdd(Tensor<T>.FromMatrix(multipliers), Engine.TensorEye<T>(n));
        var upper = Engine.TensorTriu(final, 0);
        return (lower.ToMatrix(), upper.ToMatrix(), rowOrder.GetColumn(0), columnOrder.GetColumn(0));
    }

    /// <summary>
    /// Rearranges a vector according to the permutation vector P.
    /// </summary>
    /// <param name="b">The original vector to permutate.</param>
    /// <param name="P">The permutation vector that defines the new order.</param>
    /// <returns>The permutated vector.</returns>
    /// <remarks>
    /// <para>
    /// This method is used internally to apply row permutations to the right-hand side vector
    /// when solving linear systems.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> When we rearrange rows in our matrix during decomposition, we need to 
    /// make the same changes to our right-hand side vector. This method does that rearrangement.
    /// It's like if you reordered the questions in a test, you'd need to reorder the answers too!
    /// </para>
    /// </remarks>
    private Vector<T> PermutateVector(Vector<T> b, Vector<int> P)
    {
        if (b.Length == 0)
        {
            return new Vector<T>(0);
        }

        return Engine.TensorIndexSelect(Tensor<T>.FromVector(b), Tensor<int>.FromVector(P), 0).ToVector();
    }

    /// <summary>
    /// Performs forward substitution to solve the system Ly = b where L is lower triangular.
    /// </summary>
    /// <param name="L">The lower triangular matrix.</param>
    /// <param name="b">The right-hand side vector.</param>
    /// <returns>The solution vector y.</returns>
    /// <remarks>
    /// <para>
    /// Forward substitution is used to solve a system of equations where the coefficient matrix
    /// is lower triangular. It works by solving for one variable at a time, starting from the first.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Forward substitution is like solving a cascade of simple equations.
    /// Since L is lower triangular (has zeros above the diagonal), we can solve for the first 
    /// variable directly, then use that to solve for the second, and so on. It's like a domino 
    /// effect where each solution helps us find the next one.
    /// </para>
    /// </remarks>
    private Vector<T> ForwardSubstitution(Matrix<T> L, Vector<T> b)
    {
        if (L.Rows == 0)
        {
            return new Vector<T>(0);
        }

        if (Engine.TensorCountNonzero(UnusablePivotMask(Engine.TensorDiagonal(Tensor<T>.FromMatrix(L)))) > 0)
        {
            throw new MatrixFactorizationException("The lower triangular factor is singular.");
        }

        return SolveTriangularSystem(L, b, upper: false);
    }

    /// <summary>
    /// Performs back substitution to solve the system Ux = y where U is upper triangular.
    /// </summary>
    /// <param name="U">The upper triangular matrix.</param>
    /// <param name="y">The right-hand side vector.</param>
    /// <returns>The solution vector x.</returns>
    /// <remarks>
    /// <para>
    /// Back substitution is used to solve a system of equations where the coefficient matrix
    /// is upper triangular. It works by solving for one variable at a time, starting from the last.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Back substitution is like solving a waterfall of equations from bottom to top.
    /// Since U is upper triangular (has zeros below the diagonal), we can solve for the last 
    /// variable directly, then use that to solve for the second-to-last, and so on. It's the 
    /// reverse process of forward substitution, working backwards through our variables.
    /// </para>
    /// </remarks>
    private Vector<T> BackSubstitution(Matrix<T> U, Vector<T> y)
    {
        int n = U.Columns;
        if (n == 0)
        {
            return new Vector<T>(0);
        }

        // Back substitution meets the pivots bottom-up, so the last invalid one is reported.
        var unusable = UnusablePivotMask(Engine.TensorDiagonal(Tensor<T>.FromMatrix(U)));
        if (Engine.TensorCountNonzero(unusable) > 0)
        {
            int fromEnd = Engine.TensorArgMax(Engine.TensorFlip(unusable, new[] { 0 }), 0)[0];
            throw new MatrixFactorizationException(
                $"The upper triangular factor has an invalid pivot at index {n - 1 - fromEnd}.");
        }

        return SolveTriangularSystem(U, y, upper: true);
    }

    private void EnsureUsablePivot(Tensor<T> pivot, int index)
    {
        if (Engine.TensorCountNonzero(UnusablePivotMask(pivot)) > 0)
        {
            throw new MatrixFactorizationException(
                $"LU factorization encountered a zero or non-finite pivot at index {index}.");
        }
    }

    /// <summary>1 where a pivot is zero, NaN or infinite; 0 where it is usable.</summary>
    private Tensor<T> UnusablePivotMask(Tensor<T> pivots)
    {
        var usable = Engine.TensorWhere(
            Engine.TensorIsFinite(pivots),
            Engine.TensorNotEquals(pivots, NumOps.Zero),
            Engine.TensorFullLike(pivots, NumOps.Zero));
        return Engine.TensorSubtract(Engine.TensorOnesLike(usable), usable);
    }
}
