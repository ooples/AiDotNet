using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.DecompositionMethods.MatrixDecomposition;

/// <summary>
/// Implements the Takagi factorization for complex symmetric matrices.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> The Takagi decomposition is a special matrix factorization that works on symmetric matrices.
/// It breaks down a matrix into simpler components that make calculations easier. Think of it like
/// factoring a number into its prime components, but for matrices.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.DimensionalityReduction)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("Matrix Computations", "https://doi.org/10.56021/9781421407944")]
public class TakagiDecomposition<T> : MatrixDecompositionBase<T>
{
    /// <summary>
    /// Gets the diagonal matrix containing the singular values.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> Singular values represent the "strength" or "importance" of different dimensions in your data.
    /// Larger singular values indicate more important patterns in the data.
    /// </remarks>
    public Matrix<T> SigmaMatrix { get; private set; } = new Matrix<T>(0, 0);

    /// <summary>
    /// Gets the unitary matrix used in the decomposition.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> A unitary matrix preserves lengths and angles when multiplied with vectors.
    /// It's like rotating or reflecting data without changing its fundamental structure.
    /// </remarks>
    public Matrix<Complex<T>> UnitaryMatrix { get; private set; } = new Matrix<Complex<T>>(0, 0);

    /// <summary>
    /// Initializes a new instance of the TakagiDecomposition class.
    /// </summary>
    /// <param name="matrix">The matrix to decompose</param>
    /// <remarks>
    /// <b>For Beginners:</b> This constructor takes your input matrix and breaks it down.
    /// </remarks>
    public TakagiDecomposition(Matrix<T> matrix)
        : base(matrix)
    {

        Decompose();
    }

    /// <summary>
    /// Performs the Takagi decomposition.
    /// </summary>
    protected override void Decompose()
    {
        // For a real symmetric A = V diag(w) V^T, the Takagi factorization A = U S U^T has S = |w| and
        // u_j = v_j for w_j >= 0, u_j = i v_j for w_j < 0, because (i v)(i v)^T = -v v^T.
        RefuseIntegralElements("Takagi decomposition");
        ValidateMatrix(A, requireSquare: true);
        if (A.Rows == 0)
        {
            SigmaMatrix = new Matrix<T>(0, 0);
            UnitaryMatrix = new Matrix<Complex<T>>(0, 0);
            return;
        }

        var a = Tensor<T>.FromMatrix(A);
        ValidateSymmetric(a, "Takagi decomposition", "matrix");
        var (values, vectors) = LinalgDispatch<T>.Eigh(a);
        var (_, order) = Engine.TensorSort(Engine.TensorAbs(values), 0, descending: true);
        (SigmaMatrix, UnitaryMatrix) = TakagiFromEigen(
            Engine.TensorIndexSelect(values, order, 0), Engine.TensorIndexSelect(vectors, order, 1));
    }

    /// <summary>
    /// Builds the Takagi factors of a real symmetric A = V diag(λ) V^T: Σ = |λ| and
    /// u_j = v_j for λ_j &gt;= 0, u_j = i·v_j for λ_j &lt; 0, so that U Σ U^T = A.
    /// </summary>
    private (Matrix<T> S, Matrix<Complex<T>> U) TakagiFromEigen(Tensor<T> values, Tensor<T> vectors)
    {
        int n = values.Length;

        // Columns with a negative eigenvalue become purely imaginary.
        var nonNegative = Engine.TensorSubtract(Engine.TensorOnesLike(values), Engine.TensorLessThan(values, NumOps.Zero));
        var realMask = Engine.TensorBroadcastTo(nonNegative.Reshape(new[] { 1, n }), new[] { n, n });
        var realPart = Engine.TensorMultiply(vectors, realMask);
        var imaginaryPart = Engine.TensorSubtract(vectors, realPart);

        var sigma = Matrix<T>.CreateDiagonal(Engine.TensorAbs(values).ToVector());
        return (sigma, ComplexFromParts(realPart.ToMatrix(), imaginaryPart.ToMatrix()));
    }

    /// <summary>Builds re + i·im as a complex matrix with whole-matrix operations.</summary>
    private static Matrix<Complex<T>> ComplexFromParts(Matrix<T> real, Matrix<T> imaginary)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var imaginaryUnit = new Complex<T>(numOps.Zero, numOps.One);
        return real.ToComplexMatrix().Add(imaginary.ToComplexMatrix().Multiply(imaginaryUnit));
    }

    /// <summary>Splits a complex matrix into its real and imaginary parts with whole-matrix operations.</summary>
    private static (Matrix<T> Real, Matrix<T> Imaginary) SplitComplex(Matrix<Complex<T>> matrix)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        // Re(-i·(x + iy)) = y
        var negativeImaginaryUnit = new Complex<T>(numOps.Zero, numOps.Negate(numOps.One));
        return (matrix.ToRealMatrix(), matrix.Multiply(negativeImaginaryUnit).ToRealMatrix());
    }

    /// <summary>
    /// Inverts the matrix using the Takagi decomposition.
    /// </summary>
    /// <returns>The inverted matrix</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Matrix inversion is like finding the reciprocal of a number (e.g., 1/x).
    /// When you multiply a matrix by its inverse, you get the identity matrix (similar to how x * (1/x) = 1).
    /// This method uses the decomposition we've already calculated to find the inverse efficiently.
    /// </para>
    /// </remarks>
    public override Matrix<T> Invert()
    {
        // A^{-1} = Re( conj(U) Σ^{-1} U^H ). With U = R + iI:
        // conj(U) Σ^{-1} conj(U)^T has real part R Σ^{-1} R^T - I Σ^{-1} I^T.
        var invSigma = SigmaMatrix.InvertDiagonalMatrix();
        var (real, imaginary) = SplitComplex(UnitaryMatrix);
        var realTerm = real.Multiply(invSigma).Multiply(real.Transpose());
        var imaginaryTerm = imaginary.Multiply(invSigma).Multiply(imaginary.Transpose());
        return realTerm.Subtract(imaginaryTerm);
    }

    /// <summary>
    /// Solves a linear system of equations Ax = b, where A is the matrix represented by this decomposition.
    /// </summary>
    /// <param name="bVector">The right-hand side vector b in the equation Ax = b</param>
    /// <returns>The solution vector x</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method finds the values of x in the equation Ax = b.
    /// Think of it like solving for x in the equation 3x = 6 (where x = 2),
    /// but with matrices instead of simple numbers. Using the decomposition makes
    /// this process much more efficient than directly inverting the matrix.
    /// </para>
    /// <para>
    /// For Takagi decomposition A = U * S * U^T, solve x = conj(U) * S^(-1) * U^H * b
    /// where U^H is the conjugate transpose and conj(U) is element-wise conjugate.
    /// </para>
    /// </remarks>
    public override Vector<T> Solve(Vector<T> bVector)
    {
        Guard.NotNull(bVector);
        int n = bVector.Length;
        if (n != A.Rows)
        {
            throw new ArgumentException(
                $"The right-hand side has {n} entries; the matrix has {A.Rows} rows.", nameof(bVector));
        }

        if (n == 0)
        {
            return new Vector<T>(0);
        }

        // x = Re( conj(U) Σ^+ U^H b ) with U = R + iI and real b:
        // U^H b = R^T b - i I^T b; Σ^+ zeroes the σ at or below n * epsilon * σ_max; Re(conj(U) z) = R z_re + I z_im.
        var (real, imaginary) = SplitComplex(UnitaryMatrix);
        var r = Tensor<T>.FromMatrix(real);
        var im = Tensor<T>.FromMatrix(imaginary);
        var b = Tensor<T>.FromVector(bVector, new[] { n, 1 });

        var sigma = Engine.TensorDiagonal(Tensor<T>.FromMatrix(SigmaMatrix));
        var kept = Engine.TensorGreaterThan(
            sigma, NumOps.Multiply(NumOps.FromDouble(n * TypeEpsilon), Engine.TensorMaxValue(sigma)));
        var safeSigma = Engine.TensorWhere(kept, sigma, Engine.TensorOnesLike(sigma));
        var weights = Engine.TensorMultiply(kept, Engine.TensorReciprocal(safeSigma)).Reshape(new[] { n, 1 });

        var zReal = Engine.TensorMultiply(Engine.TensorMatMul(Engine.TensorTranspose(r), b), weights);
        var zImaginary = Engine.TensorNegate(Engine.TensorMultiply(Engine.TensorMatMul(Engine.TensorTranspose(im), b), weights));
        var x = Engine.TensorAdd(Engine.TensorMatMul(r, zReal), Engine.TensorMatMul(im, zImaginary));
        return x.Reshape(new[] { n }).ToVector();
    }
}
