using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.Helpers;

/// <summary>
/// Provides helper methods for matrix operations used in AI and machine learning algorithms.
/// </summary>
/// <typeparam name="T">The numeric type used for matrix elements.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> A matrix is a rectangular array of numbers arranged in rows and columns.
/// Matrices are fundamental in machine learning for representing data, transformations, and 
/// mathematical operations.
/// </para>
/// </remarks>
public static class MatrixHelper<T>
{
    /// <summary>
    /// Provides operations for the numeric type T.
    /// </summary>
    private static readonly INumericOperations<T> _numOps = MathHelper.GetNumericOperations<T>();

    private static bool CanUseDirectCpu()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float));

    /// <summary>
    /// Calculates the determinant of a matrix using a recursive algorithm.
    /// </summary>
    /// <param name="matrix">The matrix whose determinant is to be calculated.</param>
    /// <returns>The determinant value of the matrix.</returns>
    /// <exception cref="ArgumentException">Thrown when the matrix is not square.</exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The determinant is a special number calculated from a square matrix.
    /// It tells us important information about the matrix, such as whether it has an inverse.
    /// If the determinant is zero, the matrix doesn't have an inverse.
    /// </para>
    /// <para>
    /// This method uses a recursive approach, breaking down the calculation into smaller parts
    /// by creating submatrices.
    /// </para>
    /// </remarks>
    public static T CalculateDeterminantRecursive(Matrix<T> matrix)
    {
        var rows = matrix.Rows;

        if (rows != matrix.Columns)
        {
            throw new ArgumentException("Matrix must be square.");
        }

        if (rows == 1)
        {
            return matrix[0, 0];
        }

        if (rows == 0)
        {
            return _numOps.Zero;
        }

        if (CanUseDirectCpu())
        {
            return CalculateDeterminantDirectCpu(matrix);
        }

        // Laplace expansion along row 0: sum_i (-1)^i * a[0, i] * det(minor(0, i)).
        T plus = _numOps.One;
        T minus = _numOps.FromDouble(-1);
        var signs = new Vector<T>(Enumerable.Range(0, rows).Select(i => i % 2 == 0 ? plus : minus));
        var minors = new Vector<T>(Enumerable.Range(0, rows)
            .Select(i => CalculateDeterminantRecursive(CreateSubMatrix(matrix, 0, i))));

        var engine = AiDotNetEngine.Current;
        return engine.DotProduct(engine.Multiply(signs, matrix.GetRow(0)), minors);
    }

    /// <summary>
    /// Creates a submatrix by excluding a specified row and column from the original matrix.
    /// </summary>
    /// <param name="matrix">The original matrix.</param>
    /// <param name="excludeRowIndex">The index of the row to exclude.</param>
    /// <param name="excludeColumnIndex">The index of the column to exclude.</param>
    /// <returns>A new matrix with the specified row and column removed.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> A submatrix is created by removing a specific row and column from a matrix.
    /// This is commonly used in determinant calculations and other matrix operations.
    /// </para>
    /// </remarks>
    private static Matrix<T> CreateSubMatrix(Matrix<T> matrix, int excludeRowIndex, int excludeColumnIndex)
    {
        return matrix.RemoveRow(excludeRowIndex).RemoveColumn(excludeColumnIndex);
    }

    /// <summary>
    /// Reduces a matrix to Hessenberg form, which is useful for eigenvalue calculations.
    /// </summary>
    /// <param name="matrix">The matrix to reduce.</param>
    /// <returns>The matrix in Hessenberg form.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> A Hessenberg matrix is almost triangular - it has zeros below the first 
    /// subdiagonal. Converting a matrix to Hessenberg form is often a first step in calculating 
    /// eigenvalues, which are important values that help us understand the behavior of linear 
    /// transformations in machine learning algorithms.
    /// </para>
    /// <para>
    /// This method uses Householder transformations to efficiently reduce the matrix.
    /// </para>
    /// </remarks>
    public static Matrix<T> ReduceToHessenbergFormat(Matrix<T> matrix)
    {
        var rows = matrix.Rows;
        if (CanUseDirectCpu() && matrix.Columns >= rows)
        {
            if (rows > 2)
            {
                ReduceToHessenbergDirectCpu(matrix);
            }
            return matrix;
        }

        var result = Matrix<T>.CreateMatrix<T>(rows, rows);

        for (int k = 0; k < rows - 2; k++)
        {
            var xVector = matrix.GetColumnSegment(k, k + 1, rows - k - 1);

            var hVector = CreateHouseholderVector(xVector);
            matrix = ApplyHouseholderTransformation(matrix, hVector, k);
        }

        return matrix;
    }

    /// <summary>
    /// Extracts the diagonal elements of a matrix into a vector.
    /// </summary>
    /// <param name="matrix">The matrix from which to extract the diagonal.</param>
    /// <returns>A vector containing the diagonal elements of the matrix.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The diagonal of a matrix consists of the elements where the row index equals 
    /// the column index (top-left to bottom-right). In many AI algorithms, the diagonal elements 
    /// have special significance, such as representing variances in covariance matrices.
    /// </para>
    /// </remarks>
    public static Vector<T> ExtractDiagonal(Matrix<T> matrix)
    {
        int n = matrix.Rows;
        if (matrix.Columns < n)
        {
            throw new ArgumentOutOfRangeException(nameof(matrix),
                $"The diagonal of a {n}x{matrix.Columns} matrix has no entry ({n - 1}, {n - 1}).");
        }

        if (CanUseDirectCpu())
        {
            return ExtractDiagonalDirectCpu(matrix);
        }

        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return AiDotNetEngine.Current.TensorDiagonal(Tensor<T>.FromMatrix(matrix)).ToVector();
    }

    /// <summary>
    /// Computes the outer product of two vectors.
    /// </summary>
    /// <param name="v1">The first vector.</param>
    /// <param name="v2">The second vector.</param>
    /// <returns>A matrix representing the outer product of the two vectors.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The outer product of two vectors results in a matrix. If you have a vector 
    /// of size n and another of size m, their outer product is an n×m matrix where each element 
    /// is the product of the corresponding elements from each vector. This operation is used in 
    /// various machine learning algorithms, including neural networks for weight updates.
    /// </para>
    /// </remarks>
    public static Matrix<T> OuterProduct(Vector<T> v1, Vector<T> v2)
    {
        int n = v1.Length;
        if (n == 0)
        {
            return new Matrix<T>(0, 0);
        }

        if (CanUseDirectCpu() && v2.Length >= n)
        {
            return OuterProductDirectCpu(v1, v2, n, n);
        }

        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return AiDotNetEngine.Current.TensorOuter(Tensor<T>.FromVector(v1), Tensor<T>.FromVector(v2.GetSubVector(0, n)))
            .ToMatrix();
    }

    /// <summary>
    /// Calculates the hypotenuse of a right triangle given the lengths of the other two sides.
    /// </summary>
    /// <param name="x">The length of one side of the right triangle.</param>
    /// <param name="y">The length of the other side of the right triangle.</param>
    /// <returns>The length of the hypotenuse.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The hypotenuse is the longest side of a right triangle, opposite to the right angle.
    /// This method calculates it using a numerically stable algorithm that avoids overflow or underflow
    /// issues that can occur with a direct application of the Pythagorean theorem (a² + b² = c²).
    /// </para>
    /// <para>
    /// This function is useful in many AI algorithms, particularly when calculating distances or norms.
    /// </para>
    /// </remarks>
    public static T Hypotenuse(T x, T y)
    {
        T _xabs = _numOps.Abs(x), _yabs = _numOps.Abs(y), _min, _max;

        if (_numOps.LessThan(_xabs, _yabs))
        {
            _min = _xabs; _max = _yabs;
        }
        else
        {
            _min = _yabs; _max = _xabs;
        }

        if (_numOps.Equals(_min, _numOps.Zero))
        {
            return _max;
        }

        T _u = _numOps.Divide(_min, _max);

        return _numOps.Multiply(_max, _numOps.Sqrt(_numOps.Add(_numOps.One, _numOps.Multiply(_u, _u))));
    }

    /// <summary>
    /// Calculates the Euclidean norm (magnitude) of a vector of values.
    /// </summary>
    /// <param name="values">The values to calculate the norm for.</param>
    /// <returns>The Euclidean norm of the values.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The Euclidean norm is a way to measure the "length" or "magnitude" of a vector.
    /// It's calculated as the square root of the sum of the squares of all values. In a 2D space,
    /// this is equivalent to finding the hypotenuse of a right triangle using the Pythagorean theorem.
    /// </para>
    /// <para>
    /// In machine learning, norms are often used to measure the size of vectors, such as weight vectors
    /// in neural networks or for regularization techniques.
    /// </para>
    /// </remarks>
    public static T Hypotenuse(params T[] values)
    {
        if (CanUseDirectCpu() && values.Length > 0)
        {
            return HypotenuseArrayDirectCpu(values);
        }

        T _sum = _numOps.Zero;
        if (values.Length > 0)
        {
            var vector = Vector<T>.FromSpan(values);
            _sum = AiDotNetEngine.Current.DotProduct(vector, vector);
        }

        return _numOps.Sqrt(_sum);
    }

    /// <summary>
    /// Determines if a matrix is in upper Hessenberg form within a specified tolerance.
    /// </summary>
    /// <param name="matrix">The matrix to check.</param>
    /// <param name="tolerance">The numerical tolerance for considering a value as zero.</param>
    /// <returns>True if the matrix is in upper Hessenberg form, false otherwise.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> An upper Hessenberg matrix is almost triangular - it has zeros below the first 
    /// subdiagonal. This is an intermediate form used in many eigenvalue algorithms, making computations 
    /// more efficient than working with a full matrix.
    /// </para>
    /// </remarks>
    public static bool IsUpperHessenberg(Matrix<T> matrix, T tolerance)
    {
        if (matrix.Rows < 3)
        {
            return true;
        }

        if (CanUseDirectCpu())
        {
            return IsUpperHessenbergDirectCpu(matrix, tolerance);
        }

        // Entries below the first subdiagonal (column - row <= -2) must not exceed the tolerance.
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var engine = AiDotNetEngine.Current;
        var exceeds = engine.TensorGreaterThan(engine.TensorAbs(Tensor<T>.FromMatrix(matrix)), tolerance);
        return engine.TensorCountNonzero(engine.TensorTril(exceeds, -2)) == 0;
    }

    /// <summary>
    /// Orthogonalizes the columns of a matrix using the Gram-Schmidt process.
    /// </summary>
    /// <param name="matrix">The matrix whose columns will be orthogonalized.</param>
    /// <returns>A matrix with orthogonal columns.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Orthogonalization means making vectors perpendicular to each other. 
    /// The Gram-Schmidt process takes a set of vectors and creates a new set where each vector 
    /// is perpendicular (orthogonal) to all previous vectors. This is important in many machine 
    /// learning algorithms that need independent features or basis vectors.
    /// </para>
    /// </remarks>
    public static Matrix<T> OrthogonalizeColumns(Matrix<T> matrix)
    {
        if (CanUseDirectCpu())
        {
            return OrthogonalizeColumnsDirectCpu(matrix);
        }

        int m = matrix.Rows;
        int n = matrix.Columns;
        Matrix<T> Q = new(m, n);
        if (m == 0 || n == 0)
        {
            return Q;
        }

        var engine = AiDotNetEngine.Current;
        for (int j = 0; j < n; j++)
        {
            Vector<T> v = matrix.GetColumn(j);
            for (int i = 0; i < j; i++)
            {
                Vector<T> qi = Q.GetColumn(i);
                T r = _numOps.Divide(engine.DotProduct(v, qi), engine.DotProduct(qi, qi));
                v = engine.Subtract(v, engine.Multiply(qi, r));
            }
            T norm = _numOps.Sqrt(engine.DotProduct(v, v));
            if (!_numOps.Equals(norm, _numOps.Zero))
            {
                v = engine.Divide(v, norm);
            }
            Q.SetColumn(j, v);
        }

        return Q;
    }

    /// <summary>
    /// Computes the cosine and sine components of a Givens rotation.
    /// </summary>
    /// <param name="a">The first element used to compute the rotation.</param>
    /// <param name="b">The second element used to compute the rotation.</param>
    /// <returns>A tuple containing the cosine and sine values of the rotation.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> A Givens rotation is a way to zero out specific elements in a matrix.
    /// It's like rotating a 2D coordinate system to make one component become zero.
    /// This is useful in many numerical algorithms to simplify matrices step by step.
    /// </para>
    /// </remarks>
    public static (T c, T s) ComputeGivensRotation(T a, T b)
    {
        if (_numOps.Equals(b, _numOps.Zero))
        {
            return (_numOps.One, _numOps.Zero);
        }

        var t = _numOps.Divide(a, b);
        var u = _numOps.Sqrt(_numOps.Add(_numOps.One, _numOps.Multiply(t, t)));
        var c = _numOps.Divide(_numOps.One, u);
        var s = _numOps.Multiply(c, t);

        return (c, s);
    }

    /// <summary>
    /// Applies a Givens rotation to specific rows of a matrix.
    /// </summary>
    /// <param name="H">The matrix to which the rotation will be applied.</param>
    /// <param name="c">The cosine component of the Givens rotation.</param>
    /// <param name="s">The sine component of the Givens rotation.</param>
    /// <param name="i">The index of the first row to be rotated.</param>
    /// <param name="j">The index of the second row to be rotated.</param>
    /// <param name="kStart">The starting column index for the rotation.</param>
    /// <param name="kEnd">The ending column index for the rotation.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method applies a rotation to two rows of a matrix. It's like
    /// mixing two rows together in specific proportions (determined by c and s) to create
    /// new rows. This is commonly used to zero out specific elements in numerical algorithms.
    /// </para>
    /// </remarks>
    public static void ApplyGivensRotation(Matrix<T> H, T c, T s, int i, int j, int kStart, int kEnd)
    {
        int length = kEnd - kStart;
        if (length <= 0)
        {
            return;
        }

        if (CanUseDirectCpu())
        {
            ApplyGivensRotationDirectCpu(H, c, s, i, j, kStart, length);
            return;
        }

        // Rows i and j over columns [kStart, kEnd): (c*ri + s*rj, -s*ri + c*rj)
        var engine = AiDotNetEngine.Current;
        var rowI = H.GetRowSegment(i, kStart, length);
        var rowJ = H.GetRowSegment(j, kStart, length);
        var newI = engine.Add(engine.Multiply(rowI, c), engine.Multiply(rowJ, s));
        var newJ = engine.Add(engine.Multiply(rowI, _numOps.Negate(s)), engine.Multiply(rowJ, c));
        newI.AsSpan().CopyTo(H.GetRowSpan(i).Slice(kStart, length));
        newJ.AsSpan().CopyTo(H.GetRowSpan(j).Slice(kStart, length));
    }

    /// <summary>
    /// Applies a Householder transformation to a matrix.
    /// </summary>
    /// <param name="matrix">The matrix to transform.</param>
    /// <param name="vector">The Householder vector defining the reflection.</param>
    /// <param name="k">The starting row and column for the transformation.</param>
    /// <returns>The transformed matrix.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> A Householder transformation is a way to reflect vectors across a plane.
    /// In matrix operations, it's used to introduce zeros in specific parts of a matrix.
    /// This is a key step in many algorithms that decompose matrices into simpler forms.
    /// </para>
    /// </remarks>
    public static Matrix<T> ApplyHouseholderTransformation(Matrix<T> matrix, Vector<T> vector, int k)
    {
        var rows = matrix.Rows;
        int span = rows - k - 1;
        if (span <= 0 || k >= rows)
        {
            return matrix;
        }

        if (CanUseDirectCpu() && k >= 0 && matrix.Columns >= rows && vector.Length >= span)
        {
            ApplyHouseholderDirectCpu(matrix, vector, k);
            return matrix;
        }

        var engine = AiDotNetEngine.Current;
        var v = vector.GetSubVector(0, span);
        var twoV = engine.Multiply(v, _numOps.FromDouble(2));

        // Apply Householder reflector from the left: H * A
        // This modifies columns k to n-1 (must include column k to zero out elements below subdiagonal!)
        // Block B = A[k+1.., k..]: B -= (2v) (v^T B)
        var left = matrix.GetSubMatrix(k + 1, k, span, rows - k);
        var leftSums = engine.MatrixVectorMultiply(left.Transpose(), v);
        matrix.SetSubMatrix(k + 1, k, engine.MatrixSubtract(left, OuterProduct(twoV, leftSums, span, rows - k)));

        // Apply Householder reflector from the right: A * H
        // This modifies all rows to preserve similarity transformation
        // Block C = A[.., k+1..]: C -= (C v) (2v)^T
        var right = matrix.GetSubMatrix(0, k + 1, rows, span);
        var rightSums = engine.MatrixVectorMultiply(right, v);
        matrix.SetSubMatrix(0, k + 1, engine.MatrixSubtract(right, OuterProduct(rightSums, twoV, rows, span)));

        return matrix;
    }

    /// <summary>The [rows, columns] outer product a * b^T of two vectors.</summary>
    private static Matrix<T> OuterProduct(Vector<T> a, Vector<T> b, int rows, int columns)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return AiDotNetEngine.Current.TensorOuter(Tensor<T>.FromVector(a), Tensor<T>.FromVector(b))
            .Reshape(new[] { rows, columns }).ToMatrix();
    }

    /// <summary>
    /// Creates a Householder vector from a given vector.
    /// </summary>
    /// <param name="xVector">The input vector.</param>
    /// <returns>A Householder vector that can be used for reflection.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> A Householder vector defines a reflection plane that, when applied to the
    /// original vector, zeros out all but the first component. This is useful in many matrix
    /// decomposition algorithms to systematically simplify matrices.
    /// </para>
    /// </remarks>
    public static Vector<T> CreateHouseholderVector(Vector<T> xVector)
    {
        if (CanUseDirectCpu())
        {
            return CreateHouseholderVectorDirectCpu(xVector);
        }

        var engine = AiDotNetEngine.Current;
        T norm = xVector.Length == 0 ? _numOps.Zero : _numOps.Sqrt(engine.DotProduct(xVector, xVector));

        // If the input vector is near-zero, return a zero vector (identity transformation)
        // This works because: P = I - 2*v*v^T, and if v = 0, then P = I
        if (_numOps.LessThan(norm, _numOps.FromDouble(1e-14)))
        {
            return new Vector<T>(xVector.Length);
        }

        // Use OPPOSITE sign for numerical stability (avoid cancellation)
        T alpha = _numOps.LessThan(xVector[0], _numOps.Zero)
            ? norm
            : _numOps.Negate(norm);

        var result = xVector.Clone();
        result[0] = _numOps.Subtract(xVector[0], alpha);

        T vNorm = _numOps.Sqrt(engine.DotProduct(result, result));

        // Handle the case where vNorm is near-zero (return zero vector for identity)
        if (_numOps.LessThan(vNorm, _numOps.FromDouble(1e-14)))
        {
            return new Vector<T>(xVector.Length);
        }

        return engine.Divide(result, vNorm);
    }

    /// <summary>
    /// Implements the power iteration algorithm to find the dominant eigenvalue and eigenvector of a matrix.
    /// </summary>
    /// <param name="aMatrix">The input matrix for which to find the dominant eigenvalue and eigenvector.</param>
    /// <param name="maxIterations">The maximum number of iterations to perform.</param>
    /// <param name="tolerance">The convergence tolerance.</param>
    /// <returns>A tuple containing the dominant eigenvalue and its corresponding eigenvector.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> An eigenvalue and eigenvector are special values and vectors associated with a matrix.
    /// When you multiply a matrix by its eigenvector, you get the same vector scaled by the eigenvalue.
    /// The power iteration method repeatedly multiplies the matrix by a vector and normalizes it until
    /// it converges to the eigenvector with the largest eigenvalue (the dominant one). This is useful
    /// in many AI algorithms like PageRank, PCA, and recommendation systems.
    /// </para>
    /// </remarks>
    public static (T, Vector<T>) PowerIteration(Matrix<T> aMatrix, int maxIterations, T tolerance)
    {
        if (CanUseDirectCpu() && aMatrix.Rows > 0 && aMatrix.Columns == aMatrix.Rows && maxIterations > 0)
        {
            return PowerIterationDirectCpu(aMatrix, maxIterations, tolerance);
        }

        var rows = aMatrix.Rows;
        var bVector = new Vector<T>(rows);
        var b2Vector = new Vector<T>(rows);
        T eigenvalue = _numOps.Zero;

        // Initial guess for the eigenvector
        bVector.Fill(_numOps.One);
        var engine = AiDotNetEngine.Current;

        for (int iter = 0; iter < maxIterations; iter++)
        {
            // Multiply A by the vector b
            b2Vector = engine.MatrixVectorMultiply(aMatrix, bVector);

            // Estimate the eigenvalue using Rayleigh quotient: b^T * Ab / (b^T * b)
            // Since bVector is normalized (b^T * b = 1), this simplifies to b^T * Ab
            T newEigenvalue = engine.DotProduct(bVector, b2Vector);

            // Normalize the vector
            T norm = _numOps.Sqrt(engine.DotProduct(b2Vector, b2Vector));
            b2Vector = engine.Divide(b2Vector, norm);

            // Check for convergence
            if (_numOps.LessThan(_numOps.Abs(_numOps.Subtract(newEigenvalue, eigenvalue)), tolerance))
            {
                break;
            }
            eigenvalue = newEigenvalue;
            bVector = b2Vector;
        }

        return (eigenvalue, b2Vector);
    }

    /// <summary>
    /// Calculates the spectral norm of a matrix, which is the largest singular value.
    /// </summary>
    /// <param name="matrix">The matrix for which to calculate the spectral norm.</param>
    /// <returns>The spectral norm of the matrix.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The spectral norm measures the maximum "stretching" that a matrix can cause
    /// when applied to a vector. It's the largest singular value of the matrix, which indicates
    /// how much the matrix can amplify a vector in any direction. In machine learning, this helps
    /// understand the stability of algorithms and the conditioning of data.
    /// </para>
    /// </remarks>
    public static T SpectralNorm(Matrix<T> matrix)
    {
        if (CanUseDirectCpu() && matrix.Rows > 0 && matrix.Columns > 0)
        {
            return SpectralNormDirectCpu(matrix);
        }

        if (matrix.Rows == 0 || matrix.Columns == 0)
        {
            return _numOps.Zero;
        }

        // Use the power iteration method to estimate the spectral norm
        var engine = AiDotNetEngine.Current;
        int maxIterations = 100;
        T tolerance = _numOps.FromDouble(1e-10);

        Matrix<T> transpose = matrix.Transpose();
        Vector<T> v = Vector<T>.CreateRandom(matrix.Columns);
        v = engine.Divide(v, _numOps.Sqrt(engine.DotProduct(v, v)));

        for (int i = 0; i < maxIterations; i++)
        {
            Vector<T> w = engine.MatrixVectorMultiply(transpose, engine.MatrixVectorMultiply(matrix, v));
            T wNorm = _numOps.Sqrt(engine.DotProduct(w, w));
            Vector<T> vNew = engine.Divide(w, wNorm);

            Vector<T> diff = engine.Subtract(vNew, v);
            if (_numOps.LessThan(_numOps.Sqrt(engine.DotProduct(diff, diff)), tolerance))
            {
                break;
            }

            v = vNew;
        }

        return _numOps.Sqrt(engine.DotProduct(v, engine.MatrixVectorMultiply(transpose, engine.MatrixVectorMultiply(matrix, v))));
    }

    /// <summary>
    /// Determines if a matrix is invertible (non-singular).
    /// </summary>
    /// <param name="matrix">The matrix to check for invertibility.</param>
    /// <returns>True if the matrix is invertible, false otherwise.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> An invertible matrix is one that has an inverse - another matrix that, when
    /// multiplied with the original, gives the identity matrix. For a matrix to be invertible, it must
    /// be square (same number of rows and columns) and have a non-zero determinant. In machine learning,
    /// invertible matrices are important for solving linear systems and in algorithms like linear regression.
    /// </para>
    /// </remarks>
    public static bool IsInvertible(Matrix<T> matrix)
    {
        // Check if the matrix is square
        if (matrix.Rows != matrix.Columns)
        {
            return false;
        }

        // Check if the determinant is zero (or very close to zero)
        T determinant = matrix.Determinant();
        T tolerance = _numOps.FromDouble(1e-10);

        return _numOps.GreaterThan(_numOps.Abs(determinant), tolerance);
    }

    /// <summary>
    /// Inverts a matrix using a provided matrix decomposition.
    /// </summary>
    /// <param name="decomposition">The matrix decomposition to use for inversion.</param>
    /// <returns>The inverse of the matrix.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Matrix inversion is like finding the reciprocal of a number, but for matrices.
    /// This method uses a decomposition (a way of breaking down a matrix into simpler parts) to
    /// efficiently compute the inverse. Matrix inversion is used in many machine learning algorithms,
    /// especially in linear regression and when solving systems of linear equations.
    /// </para>
    /// </remarks>
    public static Matrix<T> InvertUsingDecomposition(IMatrixDecomposition<T> decomposition)
    {
        int n = decomposition.A.Rows;
        if (n == 0)
        {
            return new Matrix<T>(0, 0);
        }

        if (CanUseDirectCpu())
        {
            return InvertUsingDecompositionDirectCpu(decomposition, n);
        }

        // Column j of the inverse solves A x = e_j.
        return Matrix<T>.FromColumnVectors(Enumerable.Range(0, n)
            .Select(j => decomposition.Solve(Vector<T>.CreateStandardBasis(n, j)).GetSubVector(0, n)));
    }

    /// <summary>
    /// Solves a tridiagonal system of linear equations.
    /// </summary>
    /// <param name="vector1">The subdiagonal elements (below the main diagonal).</param>
    /// <param name="vector2">The main diagonal elements.</param>
    /// <param name="vector3">The superdiagonal elements (above the main diagonal).</param>
    /// <param name="solutionVector">The vector where the solution will be stored.</param>
    /// <param name="actualVector">The right-hand side vector of the system.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> A tridiagonal matrix is a special type of matrix where non-zero elements
    /// are only on the main diagonal and the diagonals directly above and below it. This method
    /// efficiently solves equations of the form Ax = b, where A is a tridiagonal matrix.
    /// Tridiagonal systems appear in many numerical methods for differential equations and
    /// spline interpolation used in machine learning.
    /// </para>
    /// </remarks>
    public static void TridiagonalSolve(Vector<T> vector1, Vector<T> vector2, Vector<T> vector3,
    Vector<T> solutionVector, Vector<T> actualVector)
    {
        var size = vector1.Length;
        if (size == 0)
        {
            return;
        }

        if (CanUseDirectCpu()
            && vector2.Length >= size && vector3.Length >= size - 1
            && solutionVector.Length >= size && actualVector.Length >= size)
        {
            TridiagonalSolveDirectCpu(vector1, vector2, vector3, solutionVector, actualVector, size);
            return;
        }

        var sub = ConversionsHelper.ToDoubles<T>(vector1.AsSpan().Slice(0, size));
        var diag = ConversionsHelper.ToDoubles<T>(vector2.AsSpan().Slice(0, size));
        var sup = size > 1 ? ConversionsHelper.ToDoubles<T>(vector3.AsSpan().Slice(0, size - 1)) : Array.Empty<double>();
        var rhs = ConversionsHelper.ToDoubles<T>(actualVector.AsSpan().Slice(0, size));
        var gam = new double[size];
        var sol = new double[size];

        double bet = diag[0];
        if (bet == 0.0)
        {
            throw new InvalidOperationException("Not a tridiagonal matrix!");
        }

        sol[0] = rhs[0] / bet;
        for (int i = 1; i < size; i++)
        {
            gam[i] = sup[i - 1] / bet;
            bet = diag[i] - sub[i] * gam[i];

            if (bet == 0.0)
            {
                throw new InvalidOperationException("Not a tridiagonal matrix!");
            }

            sol[i] = (rhs[i] - sub[i] * sol[i - 1]) / bet;
        }

        for (int i = size - 2; i >= 0; i--)
        {
            sol[i] -= gam[i + 1] * sol[i + 1];
        }

        ConversionsHelper.FromDoubles<T>(sol, solutionVector.AsWritableSpan().Slice(0, size));
    }

    /// <summary>
    /// Multiplies a band diagonal matrix by a vector.
    /// </summary>
    /// <param name="leftSide">The number of subdiagonals (bands below the main diagonal).</param>
    /// <param name="rightSide">The number of superdiagonals (bands above the main diagonal).</param>
    /// <param name="matrix">The band diagonal matrix stored in compact form.</param>
    /// <param name="solutionVector">The vector where the result will be stored.</param>
    /// <param name="actualVector">The vector to multiply with the matrix.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> A band diagonal matrix is a matrix where non-zero elements are concentrated
    /// around the main diagonal within a certain "band". This method efficiently multiplies such
    /// a matrix with a vector without processing all the zero elements outside the band.
    /// Band matrices often arise when discretizing differential equations and in image processing
    /// algorithms used in machine learning.
    /// </para>
    /// </remarks>
    public static void BandDiagonalMultiply(int leftSide, int rightSide, Matrix<T> matrix, Vector<T> solutionVector, Vector<T> actualVector)
    {
        var size = matrix.Rows;
        int bandWidth = leftSide + rightSide + 1;
        if (size == 0) return;
        if (bandWidth <= 0)
        {
            solutionVector.AsWritableSpan().Slice(0, size).Fill(_numOps.Zero);
            return;
        }

        if (CanUseDirectCpu() && leftSide >= 0 && rightSide >= 0
            && matrix.Columns >= bandWidth && actualVector.Length >= size && solutionVector.Length >= size)
        {
            // The kernel writes y[i] while later rows still read x, so when the caller passes the same
            // storage for both (an in-place multiply) it must read from a snapshot of the original input.
            var input = actualVector;
            if (((ReadOnlySpan<T>)solutionVector.AsWritableSpan()).Overlaps(actualVector.AsSpan()))
            {
                input = new Vector<T>(actualVector.AsSpan().Slice(0, size).ToArray());
            }

            BandDiagonalMultiplyDirectCpu(leftSide, bandWidth, matrix, solutionVector, input, size);
            return;
        }

        // Row i of the compact band matrix multiplies x[i - leftSide + j] for band column j; entries that
        // fall outside x are skipped, which is the same as reading zero padding on both sides of x.
        var engine = AiDotNetEngine.Current;
        var padded = Vector<T>.Concatenate(new Vector<T>(leftSide), actualVector.GetSubVector(0, size), new Vector<T>(rightSide));
        var windows = Matrix<T>.FromColumnVectors(Enumerable.Range(0, bandWidth).Select(j => padded.GetSubVector(j, size)));
        var band = matrix.GetSubMatrix(0, 0, size, bandWidth);

        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var shape = new[] { size, bandWidth };
        var row = engine.TensorArange<int>(0, size, 1).Reshape(new[] { size, 1 });
        var column = engine.TensorArange<int>(-leftSide, rightSide + 1, 1).Reshape(new[] { 1, bandWidth });
        var indices = engine.TensorAdd(engine.TensorBroadcastTo(row, shape), engine.TensorBroadcastTo(column, shape));
        var included = engine.TensorMultiply(engine.TensorGreaterThan(indices, -1), engine.TensorLessThan(indices, size)).Cast<T>();
        var coefficients = Tensor<T>.FromMatrix(band);
        coefficients = engine.TensorWhere(included, coefficients, engine.TensorZerosLike(coefficients));
        var products = engine.TensorMultiply(coefficients, Tensor<T>.FromMatrix(windows));
        engine.ReduceSum(products, new[] { 1 }, false).AsSpan().CopyTo(solutionVector.AsWritableSpan());
    }

    /// <summary>
    /// Calculates the Hat Matrix (also known as the projection matrix) used in regression analysis.
    /// </summary>
    /// <param name="features">The feature matrix (design matrix) containing the independent variables.</param>
    /// <returns>The Hat Matrix that projects the dependent variable onto the fitted values.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The Hat Matrix is an important concept in regression analysis. It "puts a hat" on 
    /// your data, transforming your actual observed values into predicted values. Mathematically, it's 
    /// calculated as H = X(X'X)^(-1)X', where X is your feature matrix, X' is its transpose, and ^(-1) 
    /// means matrix inverse.
    /// </para>
    /// <para>
    /// The Hat Matrix has several important properties:
    /// - It's used to calculate fitted values in regression: y = Hy
    /// - The diagonal elements (H_ii) tell you how much influence each data point has on the model
    /// - These diagonal values are used to identify outliers and high-leverage points
    /// - In machine learning, understanding the Hat Matrix helps with model diagnostics and improving prediction accuracy
    /// </para>
    /// </remarks>
    public static Matrix<T> CalculateHatMatrix(Matrix<T> features)
    {
        var transposeFeatures = features.Transpose();
        var inverseMatrix = transposeFeatures.Multiply(features).Inverse();

        return features.Multiply(inverseMatrix.Multiply(transposeFeatures));
    }

    private static T CalculateDeterminantDirectCpu(Matrix<T> matrix)
    {
        int n = matrix.Rows;
        int nn = n * n;
        double[] buf = ArrayPool<double>.Shared.Rent(nn);
        try
        {
            ref double a = ref MemoryMarshal.GetReference(buf.AsSpan());
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(matrix.AsSpan()));
                for (int i = 0; i < nn; i++) Unsafe.Add(ref a, i) = Unsafe.Add(ref src, i);
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(matrix.AsSpan()));
                for (int i = 0; i < nn; i++) Unsafe.Add(ref a, i) = Unsafe.Add(ref src, i);
            }

            // The determinant is accumulated as sign-carrying mantissa * 2^exponent so an intermediate
            // product of pivots cannot overflow or underflow before a later pivot brings it back into range.
            double mant = 1.0;
            long exp2 = 0;
            for (int col = 0; col < n; col++)
            {
                int pivotRow = col;
                double maxAbs = Math.Abs(Unsafe.Add(ref a, col * n + col));
                for (int row = col + 1; row < n; row++)
                {
                    double v = Math.Abs(Unsafe.Add(ref a, row * n + col));
                    if (v > maxAbs)
                    {
                        maxAbs = v;
                        pivotRow = row;
                    }
                }

                if (maxAbs == 0.0)
                {
                    mant = 0.0;
                    exp2 = 0;
                    break;
                }

                int colOff = col * n;
                if (pivotRow != col)
                {
                    int pivOff = pivotRow * n;
                    for (int j = col; j < n; j++)
                    {
                        double t = Unsafe.Add(ref a, colOff + j);
                        Unsafe.Add(ref a, colOff + j) = Unsafe.Add(ref a, pivOff + j);
                        Unsafe.Add(ref a, pivOff + j) = t;
                    }

                    mant = -mant;
                }

                double pivot = Unsafe.Add(ref a, colOff + col);
                MultiplyScaled(ref mant, ref exp2, pivot);
                for (int row = col + 1; row < n; row++)
                {
                    int rowOff = row * n;
                    // Divide rather than multiply by 1/pivot: the reciprocal of a subnormal pivot is infinite.
                    double factor = Unsafe.Add(ref a, rowOff + col) / pivot;
                    if (factor == 0.0) continue;
                    int rem = n - col - 1;
                    if (rem > 0)
                    {
                        SimdAxpyD(ref Unsafe.Add(ref a, rowOff + col + 1), -factor, ref Unsafe.Add(ref a, colOff + col + 1), rem);
                    }
                }
            }

            double det = ApplyScale(mant, exp2);
            if (typeof(T) == typeof(double)) return Unsafe.As<double, T>(ref det);
            float detF = (float)det;
            return Unsafe.As<float, T>(ref detF);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(buf);
        }
    }

    private const double ScaleUp = 3.2733906078961419e150;   // 2^500
    private const double ScaleDown = 3.0549363634996047e-151; // 2^-500

    private static bool IsFiniteDouble(double v) => !double.IsNaN(v) && !double.IsInfinity(v);

    // Multiplies mant * 2^exp2 by factor while keeping mant within [2^-500, 2^500]. Scaling by powers of two
    // is exact, so in-range products round exactly as a plain running product would.
    private static void MultiplyScaled(ref double mant, ref long exp2, double factor)
    {
        if (!IsFiniteDouble(factor) || !IsFiniteDouble(mant) || factor == 0.0 || mant == 0.0)
        {
            mant *= factor;
            return;
        }

        while (Math.Abs(factor) > ScaleUp) { factor *= ScaleDown; exp2 += 500; }
        while (Math.Abs(factor) < ScaleDown) { factor *= ScaleUp; exp2 -= 500; }
        mant *= factor;
        while (Math.Abs(mant) > ScaleUp) { mant *= ScaleDown; exp2 += 500; }
        while (Math.Abs(mant) < ScaleDown) { mant *= ScaleUp; exp2 -= 500; }
    }

    private static double ApplyScale(double mant, long exp2)
    {
        if (!IsFiniteDouble(mant) || mant == 0.0) return mant;
        while (exp2 > 0 && IsFiniteDouble(mant))
        {
            int step = (int)Math.Min(exp2, 500);
            mant *= Math.Pow(2.0, step);
            exp2 -= step;
        }

        while (exp2 < 0 && mant != 0.0)
        {
            int step = (int)Math.Min(-exp2, 500);
            mant *= Math.Pow(2.0, -step);
            exp2 += step;
        }

        return mant;
    }

    private static Vector<T> ExtractDiagonalDirectCpu(Matrix<T> matrix)
    {
        int n = matrix.Rows;
        int stride = matrix.Columns + 1;
        var result = new Vector<T>(n);
        if (typeof(T) == typeof(double))
        {
            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(matrix.AsSpan()));
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            for (int i = 0; i < n; i++) Unsafe.Add(ref dst, i) = Unsafe.Add(ref src, i * stride);
        }
        else
        {
            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(matrix.AsSpan()));
            ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            for (int i = 0; i < n; i++) Unsafe.Add(ref dst, i) = Unsafe.Add(ref src, i * stride);
        }

        return result;
    }

    private static Matrix<T> OuterProductDirectCpu(Vector<T> a, Vector<T> b, int rows, int cols)
    {
        var result = new Matrix<T>(rows, cols);
        if (typeof(T) == typeof(double))
        {
            ref double aRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(a.AsSpan()));
            ref double bRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(b.AsSpan()));
            ref double rRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            for (int i = 0; i < rows; i++)
            {
                SimdScaleCopyD(ref bRef, Unsafe.Add(ref aRef, i), ref Unsafe.Add(ref rRef, i * cols), cols);
            }
        }
        else
        {
            ref float aRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(a.AsSpan()));
            ref float bRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(b.AsSpan()));
            ref float rRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            for (int i = 0; i < rows; i++)
            {
                SimdScaleCopyF(ref bRef, Unsafe.Add(ref aRef, i), ref Unsafe.Add(ref rRef, i * cols), cols);
            }
        }

        return result;
    }

    private static T HypotenuseArrayDirectCpu(T[] values)
    {
        int len = values.Length;
        if (typeof(T) == typeof(double))
        {
            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
            double r = Math.Sqrt(SimdDotD(ref src, ref src, len));
            return Unsafe.As<double, T>(ref r);
        }
        else
        {
            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
            float r = (float)Math.Sqrt(SimdDotF(ref src, ref src, len));
            return Unsafe.As<float, T>(ref r);
        }
    }

    private static bool IsUpperHessenbergDirectCpu(Matrix<T> matrix, T tolerance)
    {
        int rows = matrix.Rows;
        int cols = matrix.Columns;
        if (typeof(T) == typeof(double))
        {
            double tol = Unsafe.As<T, double>(ref tolerance);
            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(matrix.AsSpan()));
            for (int r = 2; r < rows; r++)
            {
                int rowOff = r * cols;
                int limit = Math.Min(r - 1, cols);
                for (int c = 0; c < limit; c++)
                {
                    if (Math.Abs(Unsafe.Add(ref src, rowOff + c)) > tol) return false;
                }
            }
        }
        else
        {
            float tol = Unsafe.As<T, float>(ref tolerance);
            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(matrix.AsSpan()));
            for (int r = 2; r < rows; r++)
            {
                int rowOff = r * cols;
                int limit = Math.Min(r - 1, cols);
                for (int c = 0; c < limit; c++)
                {
                    if (Math.Abs(Unsafe.Add(ref src, rowOff + c)) > tol) return false;
                }
            }
        }

        return true;
    }

    private static Matrix<T> OrthogonalizeColumnsDirectCpu(Matrix<T> matrix)
    {
        int m = matrix.Rows;
        int n = matrix.Columns;
        var q = new Matrix<T>(m, n);
        if (m == 0 || n == 0) return q;

        if (typeof(T) == typeof(double))
        {
            ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(matrix.AsSpan()));
            ref double qRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(q.AsWritableSpan()));
            for (int j = 0; j < n; j++)
            {
                for (int r = 0; r < m; r++) Unsafe.Add(ref qRef, r * n + j) = Unsafe.Add(ref src, r * n + j);
                for (int i = 0; i < j; i++)
                {
                    double dot = 0.0;
                    double norm2 = 0.0;
                    for (int r = 0; r < m; r++)
                    {
                        int rOff = r * n;
                        double qi = Unsafe.Add(ref qRef, rOff + i);
                        dot += Unsafe.Add(ref qRef, rOff + j) * qi;
                        norm2 += qi * qi;
                    }

                    double coeff = dot / norm2;
                    for (int r = 0; r < m; r++)
                    {
                        int rOff = r * n;
                        Unsafe.Add(ref qRef, rOff + j) -= coeff * Unsafe.Add(ref qRef, rOff + i);
                    }
                }

                double vNorm2 = 0.0;
                for (int r = 0; r < m; r++)
                {
                    double vr = Unsafe.Add(ref qRef, r * n + j);
                    vNorm2 += vr * vr;
                }

                double norm = Math.Sqrt(vNorm2);
                if (norm != 0.0)
                {
                    double invNorm = 1.0 / norm;
                    for (int r = 0; r < m; r++) Unsafe.Add(ref qRef, r * n + j) *= invNorm;
                }
            }
        }
        else
        {
            ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(matrix.AsSpan()));
            ref float qRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(q.AsWritableSpan()));
            for (int j = 0; j < n; j++)
            {
                for (int r = 0; r < m; r++) Unsafe.Add(ref qRef, r * n + j) = Unsafe.Add(ref src, r * n + j);
                for (int i = 0; i < j; i++)
                {
                    float dot = 0.0f;
                    float norm2 = 0.0f;
                    for (int r = 0; r < m; r++)
                    {
                        int rOff = r * n;
                        float qi = Unsafe.Add(ref qRef, rOff + i);
                        dot += Unsafe.Add(ref qRef, rOff + j) * qi;
                        norm2 += qi * qi;
                    }

                    float coeff = dot / norm2;
                    for (int r = 0; r < m; r++)
                    {
                        int rOff = r * n;
                        Unsafe.Add(ref qRef, rOff + j) -= coeff * Unsafe.Add(ref qRef, rOff + i);
                    }
                }

                float vNorm2 = 0.0f;
                for (int r = 0; r < m; r++)
                {
                    float vr = Unsafe.Add(ref qRef, r * n + j);
                    vNorm2 += vr * vr;
                }

                float norm = (float)Math.Sqrt(vNorm2);
                if (norm != 0.0f)
                {
                    float invNorm = 1.0f / norm;
                    for (int r = 0; r < m; r++) Unsafe.Add(ref qRef, r * n + j) *= invNorm;
                }
            }
        }

        return q;
    }

    private static void ApplyGivensRotationDirectCpu(Matrix<T> H, T c, T s, int i, int j, int kStart, int length)
    {
        if (typeof(T) == typeof(double))
        {
            double cd = Unsafe.As<T, double>(ref c);
            double sd = Unsafe.As<T, double>(ref s);
            ref double ri = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(H.GetRowSpan(i).Slice(kStart, length)));
            ref double rj = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(H.GetRowSpan(j).Slice(kStart, length)));
            int k = 0;
            int vecLen = System.Numerics.Vector<double>.Count;
            if (System.Numerics.Vector.IsHardwareAccelerated && length >= vecLen)
            {
                var vc = new System.Numerics.Vector<double>(cd);
                var vs = new System.Numerics.Vector<double>(sd);
                int limit = length - vecLen + 1;
                for (; k < limit; k += vecLen)
                {
                    ref byte pi = ref Unsafe.As<double, byte>(ref Unsafe.Add(ref ri, k));
                    ref byte pj = ref Unsafe.As<double, byte>(ref Unsafe.Add(ref rj, k));
                    var va = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref pi);
                    var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref pj);
                    Unsafe.WriteUnaligned(ref pi, vc * va + vs * vb);
                    Unsafe.WriteUnaligned(ref pj, vc * vb - vs * va);
                }
            }

            for (; k < length; k++)
            {
                double a = Unsafe.Add(ref ri, k);
                double b = Unsafe.Add(ref rj, k);
                Unsafe.Add(ref ri, k) = cd * a + sd * b;
                Unsafe.Add(ref rj, k) = -sd * a + cd * b;
            }
        }
        else
        {
            float cf = Unsafe.As<T, float>(ref c);
            float sf = Unsafe.As<T, float>(ref s);
            ref float ri = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(H.GetRowSpan(i).Slice(kStart, length)));
            ref float rj = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(H.GetRowSpan(j).Slice(kStart, length)));
            int k = 0;
            int vecLen = System.Numerics.Vector<float>.Count;
            if (System.Numerics.Vector.IsHardwareAccelerated && length >= vecLen)
            {
                var vc = new System.Numerics.Vector<float>(cf);
                var vs = new System.Numerics.Vector<float>(sf);
                int limit = length - vecLen + 1;
                for (; k < limit; k += vecLen)
                {
                    ref byte pi = ref Unsafe.As<float, byte>(ref Unsafe.Add(ref ri, k));
                    ref byte pj = ref Unsafe.As<float, byte>(ref Unsafe.Add(ref rj, k));
                    var va = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref pi);
                    var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref pj);
                    Unsafe.WriteUnaligned(ref pi, vc * va + vs * vb);
                    Unsafe.WriteUnaligned(ref pj, vc * vb - vs * va);
                }
            }

            for (; k < length; k++)
            {
                float a = Unsafe.Add(ref ri, k);
                float b = Unsafe.Add(ref rj, k);
                Unsafe.Add(ref ri, k) = cf * a + sf * b;
                Unsafe.Add(ref rj, k) = -sf * a + cf * b;
            }
        }
    }

    private static Vector<T> CreateHouseholderVectorDirectCpu(Vector<T> xVector)
    {
        int len = xVector.Length;
        var result = new Vector<T>(len);
        if (len == 0) return result;

        if (typeof(T) == typeof(double))
        {
            ref double x = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(xVector.AsSpan()));
            ref double r = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            double sum = 0.0;
            for (int i = 0; i < len; i++)
            {
                double xi = Unsafe.Add(ref x, i);
                sum += xi * xi;
            }

            double norm = Math.Sqrt(sum);
            if (norm < 1e-14) return result;

            double x0 = Unsafe.Add(ref x, 0);
            double alpha = x0 < 0.0 ? norm : -norm;
            double v0 = x0 - alpha;
            double vNorm2 = v0 * v0 + (sum - x0 * x0);
            double vNorm = Math.Sqrt(vNorm2 < 0.0 ? 0.0 : vNorm2);
            if (vNorm < 1e-14) return result;

            double invVNorm = 1.0 / vNorm;
            Unsafe.Add(ref r, 0) = v0 * invVNorm;
            for (int i = 1; i < len; i++) Unsafe.Add(ref r, i) = Unsafe.Add(ref x, i) * invVNorm;
        }
        else
        {
            ref float x = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(xVector.AsSpan()));
            ref float r = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            float sum = 0.0f;
            for (int i = 0; i < len; i++)
            {
                float xi = Unsafe.Add(ref x, i);
                sum += xi * xi;
            }

            float norm = (float)Math.Sqrt(sum);
            if (norm < 1e-14f) return result;

            float x0 = Unsafe.Add(ref x, 0);
            float alpha = x0 < 0.0f ? norm : -norm;
            float v0 = x0 - alpha;
            float vNorm2 = v0 * v0 + (sum - x0 * x0);
            float vNorm = (float)Math.Sqrt(vNorm2 < 0.0f ? 0.0f : vNorm2);
            if (vNorm < 1e-14f) return result;

            float invVNorm = 1.0f / vNorm;
            Unsafe.Add(ref r, 0) = v0 * invVNorm;
            for (int i = 1; i < len; i++) Unsafe.Add(ref r, i) = Unsafe.Add(ref x, i) * invVNorm;
        }

        return result;
    }

    private static void ApplyHouseholderCoreD(ref double a, int rows, int cols, ref double v, int k, ref double scratch)
    {
        int span = rows - k - 1;
        int leftCols = rows - k;
        for (int c = 0; c < leftCols; c++) Unsafe.Add(ref scratch, c) = 0.0;
        for (int i = 0; i < span; i++)
        {
            double vi = Unsafe.Add(ref v, i);
            int aRow = (k + 1 + i) * cols + k;
            SimdAxpyD(ref scratch, vi, ref Unsafe.Add(ref a, aRow), leftCols);
        }

        for (int i = 0; i < span; i++)
        {
            double negTwoVi = -2.0 * Unsafe.Add(ref v, i);
            int aRow = (k + 1 + i) * cols + k;
            SimdAxpyD(ref Unsafe.Add(ref a, aRow), negTwoVi, ref scratch, leftCols);
        }

        int vecLen = System.Numerics.Vector<double>.Count;
        bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && span >= vecLen;
        var vTwo = new System.Numerics.Vector<double>(2.0);
        for (int r = 0; r < rows; r++)
        {
            int aRow = r * cols + k + 1;
            ref double rowRef = ref Unsafe.Add(ref a, aRow);
            double dot = SimdDotD(ref rowRef, ref v, span);
            // dot * (2 * v_i) rather than (2 * dot) * v_i: doubling the dot first can overflow when each
            // scaled correction still fits.
            int i = 0;
            if (useSimd)
            {
                var vDot = new System.Numerics.Vector<double>(dot);
                int limit = span - vecLen + 1;
                for (; i < limit; i += vecLen)
                {
                    ref byte pa = ref Unsafe.As<double, byte>(ref Unsafe.Add(ref rowRef, i));
                    var va = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref pa);
                    var vv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref v, i)));
                    Unsafe.WriteUnaligned(ref pa, va - vDot * (vTwo * vv));
                }
            }

            for (; i < span; i++) Unsafe.Add(ref rowRef, i) -= dot * (2.0 * Unsafe.Add(ref v, i));
        }
    }

    private static void ApplyHouseholderCoreF(ref float a, int rows, int cols, ref float v, int k, ref float scratch)
    {
        int span = rows - k - 1;
        int leftCols = rows - k;
        for (int c = 0; c < leftCols; c++) Unsafe.Add(ref scratch, c) = 0.0f;
        for (int i = 0; i < span; i++)
        {
            float vi = Unsafe.Add(ref v, i);
            int aRow = (k + 1 + i) * cols + k;
            SimdAxpyF(ref scratch, vi, ref Unsafe.Add(ref a, aRow), leftCols);
        }

        for (int i = 0; i < span; i++)
        {
            float negTwoVi = -2.0f * Unsafe.Add(ref v, i);
            int aRow = (k + 1 + i) * cols + k;
            SimdAxpyF(ref Unsafe.Add(ref a, aRow), negTwoVi, ref scratch, leftCols);
        }

        int vecLen = System.Numerics.Vector<float>.Count;
        bool useSimd = System.Numerics.Vector.IsHardwareAccelerated && span >= vecLen;
        var vTwo = new System.Numerics.Vector<float>(2.0f);
        for (int r = 0; r < rows; r++)
        {
            int aRow = r * cols + k + 1;
            ref float rowRef = ref Unsafe.Add(ref a, aRow);
            float dot = SimdDotF(ref rowRef, ref v, span);
            int i = 0;
            if (useSimd)
            {
                var vDot = new System.Numerics.Vector<float>(dot);
                int limit = span - vecLen + 1;
                for (; i < limit; i += vecLen)
                {
                    ref byte pa = ref Unsafe.As<float, byte>(ref Unsafe.Add(ref rowRef, i));
                    var va = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref pa);
                    var vv = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref v, i)));
                    Unsafe.WriteUnaligned(ref pa, va - vDot * (vTwo * vv));
                }
            }

            for (; i < span; i++) Unsafe.Add(ref rowRef, i) -= dot * (2.0f * Unsafe.Add(ref v, i));
        }
    }

    private static void ApplyHouseholderDirectCpu(Matrix<T> matrix, Vector<T> vector, int k)
    {
        int rows = matrix.Rows;
        int cols = matrix.Columns;
        if (typeof(T) == typeof(double))
        {
            double[] scratch = ArrayPool<double>.Shared.Rent(rows);
            try
            {
                ref double a = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(matrix.AsWritableSpan()));
                ref double v = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(vector.AsSpan()));
                ref double s = ref MemoryMarshal.GetReference(scratch.AsSpan());
                ApplyHouseholderCoreD(ref a, rows, cols, ref v, k, ref s);
            }
            finally
            {
                ArrayPool<double>.Shared.Return(scratch);
            }
        }
        else
        {
            float[] scratch = ArrayPool<float>.Shared.Rent(rows);
            try
            {
                ref float a = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(matrix.AsWritableSpan()));
                ref float v = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(vector.AsSpan()));
                ref float s = ref MemoryMarshal.GetReference(scratch.AsSpan());
                ApplyHouseholderCoreF(ref a, rows, cols, ref v, k, ref s);
            }
            finally
            {
                ArrayPool<float>.Shared.Return(scratch);
            }
        }
    }

    private static void ReduceToHessenbergDirectCpu(Matrix<T> matrix)
    {
        int rows = matrix.Rows;
        int cols = matrix.Columns;
        if (typeof(T) == typeof(double))
        {
            double[] vArr = ArrayPool<double>.Shared.Rent(rows);
            double[] sArr = ArrayPool<double>.Shared.Rent(rows);
            try
            {
                ref double a = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(matrix.AsWritableSpan()));
                ref double v = ref MemoryMarshal.GetReference(vArr.AsSpan());
                ref double s = ref MemoryMarshal.GetReference(sArr.AsSpan());
                for (int k = 0; k < rows - 2; k++)
                {
                    int span = rows - k - 1;
                    double sum = 0.0;
                    for (int i = 0; i < span; i++)
                    {
                        double xi = Unsafe.Add(ref a, (k + 1 + i) * cols + k);
                        Unsafe.Add(ref v, i) = xi;
                        sum += xi * xi;
                    }

                    double norm = Math.Sqrt(sum);
                    if (norm < 1e-14) continue;
                    double x0 = Unsafe.Add(ref v, 0);
                    double alpha = x0 < 0.0 ? norm : -norm;
                    double v0 = x0 - alpha;
                    double vNorm2 = v0 * v0 + (sum - x0 * x0);
                    double vNorm = Math.Sqrt(vNorm2 < 0.0 ? 0.0 : vNorm2);
                    if (vNorm < 1e-14) continue;
                    double invVNorm = 1.0 / vNorm;
                    Unsafe.Add(ref v, 0) = v0 * invVNorm;
                    for (int i = 1; i < span; i++) Unsafe.Add(ref v, i) *= invVNorm;
                    ApplyHouseholderCoreD(ref a, rows, cols, ref v, k, ref s);
                }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(vArr);
                ArrayPool<double>.Shared.Return(sArr);
            }
        }
        else
        {
            float[] vArr = ArrayPool<float>.Shared.Rent(rows);
            float[] sArr = ArrayPool<float>.Shared.Rent(rows);
            try
            {
                ref float a = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(matrix.AsWritableSpan()));
                ref float v = ref MemoryMarshal.GetReference(vArr.AsSpan());
                ref float s = ref MemoryMarshal.GetReference(sArr.AsSpan());
                for (int k = 0; k < rows - 2; k++)
                {
                    int span = rows - k - 1;
                    float sum = 0.0f;
                    for (int i = 0; i < span; i++)
                    {
                        float xi = Unsafe.Add(ref a, (k + 1 + i) * cols + k);
                        Unsafe.Add(ref v, i) = xi;
                        sum += xi * xi;
                    }

                    float norm = (float)Math.Sqrt(sum);
                    if (norm < 1e-14f) continue;
                    float x0 = Unsafe.Add(ref v, 0);
                    float alpha = x0 < 0.0f ? norm : -norm;
                    float v0 = x0 - alpha;
                    float vNorm2 = v0 * v0 + (sum - x0 * x0);
                    float vNorm = (float)Math.Sqrt(vNorm2 < 0.0f ? 0.0f : vNorm2);
                    if (vNorm < 1e-14f) continue;
                    float invVNorm = 1.0f / vNorm;
                    Unsafe.Add(ref v, 0) = v0 * invVNorm;
                    for (int i = 1; i < span; i++) Unsafe.Add(ref v, i) *= invVNorm;
                    ApplyHouseholderCoreF(ref a, rows, cols, ref v, k, ref s);
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(vArr);
                ArrayPool<float>.Shared.Return(sArr);
            }
        }
    }

    private static (T, Vector<T>) PowerIterationDirectCpu(Matrix<T> aMatrix, int maxIterations, T tolerance)
    {
        int n = aMatrix.Rows;
        var outVec = new Vector<T>(n);
        if (typeof(T) == typeof(double))
        {
            double tol = Unsafe.As<T, double>(ref tolerance);
            double[] bArr = ArrayPool<double>.Shared.Rent(n);
            try
            {
                ref double a = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(aMatrix.AsSpan()));
                ref double b = ref MemoryMarshal.GetReference(bArr.AsSpan());
                ref double b2 = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(outVec.AsWritableSpan()));
                for (int i = 0; i < n; i++) Unsafe.Add(ref b, i) = 1.0;

                double eigenvalue = 0.0;
                for (int iter = 0; iter < maxIterations; iter++)
                {
                    double newEig = 0.0;
                    double norm2 = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double sum = SimdDotD(ref Unsafe.Add(ref a, i * n), ref b, n);
                        Unsafe.Add(ref b2, i) = sum;
                        newEig += Unsafe.Add(ref b, i) * sum;
                        norm2 += sum * sum;
                    }

                    double norm = Math.Sqrt(norm2);
                    double invNorm = 1.0 / norm;
                    SimdScaleInPlaceD(ref b2, invNorm, n);
                    if (Math.Abs(newEig - eigenvalue) < tol) break;
                    eigenvalue = newEig;
                    for (int i = 0; i < n; i++) Unsafe.Add(ref b, i) = Unsafe.Add(ref b2, i);
                }

                return (Unsafe.As<double, T>(ref eigenvalue), outVec);
            }
            finally
            {
                ArrayPool<double>.Shared.Return(bArr);
            }
        }
        else
        {
            float tol = Unsafe.As<T, float>(ref tolerance);
            float[] bArr = ArrayPool<float>.Shared.Rent(n);
            try
            {
                ref float a = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(aMatrix.AsSpan()));
                ref float b = ref MemoryMarshal.GetReference(bArr.AsSpan());
                ref float b2 = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(outVec.AsWritableSpan()));
                for (int i = 0; i < n; i++) Unsafe.Add(ref b, i) = 1.0f;

                float eigenvalue = 0.0f;
                for (int iter = 0; iter < maxIterations; iter++)
                {
                    float newEig = 0.0f;
                    float norm2 = 0.0f;
                    for (int i = 0; i < n; i++)
                    {
                        float sum = SimdDotF(ref Unsafe.Add(ref a, i * n), ref b, n);
                        Unsafe.Add(ref b2, i) = sum;
                        newEig += Unsafe.Add(ref b, i) * sum;
                        norm2 += sum * sum;
                    }

                    float norm = (float)Math.Sqrt(norm2);
                    float invNorm = 1.0f / norm;
                    SimdScaleInPlaceF(ref b2, invNorm, n);
                    if (Math.Abs(newEig - eigenvalue) < tol) break;
                    eigenvalue = newEig;
                    for (int i = 0; i < n; i++) Unsafe.Add(ref b, i) = Unsafe.Add(ref b2, i);
                }

                return (Unsafe.As<float, T>(ref eigenvalue), outVec);
            }
            finally
            {
                ArrayPool<float>.Shared.Return(bArr);
            }
        }
    }

    private static T SpectralNormDirectCpu(Matrix<T> matrix)
    {
        int rows = matrix.Rows;
        int cols = matrix.Columns;
        var init = Vector<T>.CreateRandom(cols);
        double[] vArr = ArrayPool<double>.Shared.Rent(cols);
        double[] wArr = ArrayPool<double>.Shared.Rent(cols);
        try
        {
            ref double v = ref MemoryMarshal.GetReference(vArr.AsSpan());
            ref double w = ref MemoryMarshal.GetReference(wArr.AsSpan());
            double initNorm2 = 0.0;
            if (typeof(T) == typeof(double))
            {
                ref double s = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(init.AsSpan()));
                for (int j = 0; j < cols; j++)
                {
                    double x = Unsafe.Add(ref s, j);
                    Unsafe.Add(ref v, j) = x;
                    initNorm2 += x * x;
                }
            }
            else
            {
                ref float s = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(init.AsSpan()));
                for (int j = 0; j < cols; j++)
                {
                    double x = Unsafe.Add(ref s, j);
                    Unsafe.Add(ref v, j) = x;
                    initNorm2 += x * x;
                }
            }

            double invInit = 1.0 / Math.Sqrt(initNorm2);
            for (int j = 0; j < cols; j++) Unsafe.Add(ref v, j) *= invInit;

            const double tol2 = 1e-20;
            for (int iter = 0; iter < 100; iter++)
            {
                wArr.AsSpan(0, cols).Clear();
                if (typeof(T) == typeof(double))
                {
                    ref double a = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(matrix.AsSpan()));
                    for (int i = 0; i < rows; i++)
                    {
                        ref double aRow = ref Unsafe.Add(ref a, i * cols);
                        double sum = SimdDotD(ref aRow, ref v, cols);
                        SimdAxpyD(ref w, sum, ref aRow, cols);
                    }
                }
                else
                {
                    ref float a = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(matrix.AsSpan()));
                    for (int i = 0; i < rows; i++)
                    {
                        int aRow = i * cols;
                        double sum = 0.0;
                        for (int j = 0; j < cols; j++) sum += Unsafe.Add(ref a, aRow + j) * Unsafe.Add(ref v, j);
                        for (int j = 0; j < cols; j++) Unsafe.Add(ref w, j) += Unsafe.Add(ref a, aRow + j) * sum;
                    }
                }

                double wNorm2 = 0.0;
                for (int j = 0; j < cols; j++)
                {
                    double wj = Unsafe.Add(ref w, j);
                    wNorm2 += wj * wj;
                }

                double invWNorm = 1.0 / Math.Sqrt(wNorm2);
                double diff2 = 0.0;
                for (int j = 0; j < cols; j++)
                {
                    double vn = Unsafe.Add(ref w, j) * invWNorm;
                    double d = vn - Unsafe.Add(ref v, j);
                    diff2 += d * d;
                    Unsafe.Add(ref v, j) = vn;
                }

                if (diff2 < tol2) break;
            }

            double sigma2 = 0.0;
            if (typeof(T) == typeof(double))
            {
                ref double a = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(matrix.AsSpan()));
                for (int i = 0; i < rows; i++)
                {
                    double sum = SimdDotD(ref Unsafe.Add(ref a, i * cols), ref v, cols);
                    sigma2 += sum * sum;
                }
            }
            else
            {
                ref float a = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(matrix.AsSpan()));
                for (int i = 0; i < rows; i++)
                {
                    int aRow = i * cols;
                    double sum = 0.0;
                    for (int j = 0; j < cols; j++) sum += Unsafe.Add(ref a, aRow + j) * Unsafe.Add(ref v, j);
                    sigma2 += sum * sum;
                }
            }

            double sigma = Math.Sqrt(sigma2);
            if (typeof(T) == typeof(double)) return Unsafe.As<double, T>(ref sigma);
            float sigmaF = (float)sigma;
            return Unsafe.As<float, T>(ref sigmaF);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(vArr);
            ArrayPool<double>.Shared.Return(wArr);
        }
    }

    private static Matrix<T> InvertUsingDecompositionDirectCpu(IMatrixDecomposition<T> decomposition, int n)
    {
        var result = new Matrix<T>(n, n);
        var basis = new Vector<T>(n);
        T one = _numOps.One;
        T zero = _numOps.Zero;
        ref T bRef = ref MemoryMarshal.GetReference(basis.AsWritableSpan());
        ref T rRef = ref MemoryMarshal.GetReference(result.AsWritableSpan());
        for (int j = 0; j < n; j++)
        {
            if (j > 0) Unsafe.Add(ref bRef, j - 1) = zero;
            Unsafe.Add(ref bRef, j) = one;
            var col = decomposition.Solve(basis);
            ref T cRef = ref MemoryMarshal.GetReference(col.AsSpan());
            for (int i = 0; i < n; i++) Unsafe.Add(ref rRef, i * n + j) = Unsafe.Add(ref cRef, i);
        }

        return result;
    }

    private static void TridiagonalSolveDirectCpu(
        Vector<T> sub, Vector<T> diag, Vector<T> sup, Vector<T> sol, Vector<T> rhs, int size)
    {
        if (typeof(T) == typeof(double))
        {
            ref double a = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(sub.AsSpan()));
            ref double b = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(diag.AsSpan()));
            ref double c = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(sup.AsSpan()));
            ref double x = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(sol.AsWritableSpan()));
            ref double d = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(rhs.AsSpan()));
            double bet = Unsafe.Add(ref b, 0);
            if (bet == 0.0) throw new InvalidOperationException("Not a tridiagonal matrix!");

            double[] gamArr = ArrayPool<double>.Shared.Rent(size);
            try
            {
                ref double gam = ref MemoryMarshal.GetReference(gamArr.AsSpan());
                Unsafe.Add(ref x, 0) = Unsafe.Add(ref d, 0) / bet;
                for (int i = 1; i < size; i++)
                {
                    double gi = Unsafe.Add(ref c, i - 1) / bet;
                    Unsafe.Add(ref gam, i) = gi;
                    double ai = Unsafe.Add(ref a, i);
                    bet = Unsafe.Add(ref b, i) - ai * gi;
                    if (bet == 0.0) throw new InvalidOperationException("Not a tridiagonal matrix!");
                    Unsafe.Add(ref x, i) = (Unsafe.Add(ref d, i) - ai * Unsafe.Add(ref x, i - 1)) / bet;
                }

                for (int i = size - 2; i >= 0; i--)
                {
                    Unsafe.Add(ref x, i) -= Unsafe.Add(ref gam, i + 1) * Unsafe.Add(ref x, i + 1);
                }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(gamArr);
            }
        }
        else
        {
            ref float a = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(sub.AsSpan()));
            ref float b = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(diag.AsSpan()));
            ref float c = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(sup.AsSpan()));
            ref float x = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(sol.AsWritableSpan()));
            ref float d = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(rhs.AsSpan()));
            float bet = Unsafe.Add(ref b, 0);
            if (bet == 0.0f) throw new InvalidOperationException("Not a tridiagonal matrix!");

            float[] gamArr = ArrayPool<float>.Shared.Rent(size);
            try
            {
                ref float gam = ref MemoryMarshal.GetReference(gamArr.AsSpan());
                Unsafe.Add(ref x, 0) = Unsafe.Add(ref d, 0) / bet;
                for (int i = 1; i < size; i++)
                {
                    float gi = Unsafe.Add(ref c, i - 1) / bet;
                    Unsafe.Add(ref gam, i) = gi;
                    float ai = Unsafe.Add(ref a, i);
                    bet = Unsafe.Add(ref b, i) - ai * gi;
                    if (bet == 0.0f) throw new InvalidOperationException("Not a tridiagonal matrix!");
                    Unsafe.Add(ref x, i) = (Unsafe.Add(ref d, i) - ai * Unsafe.Add(ref x, i - 1)) / bet;
                }

                for (int i = size - 2; i >= 0; i--)
                {
                    Unsafe.Add(ref x, i) -= Unsafe.Add(ref gam, i + 1) * Unsafe.Add(ref x, i + 1);
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(gamArr);
            }
        }
    }

    private static void BandDiagonalMultiplyDirectCpu(
        int leftSide, int bandWidth, Matrix<T> matrix, Vector<T> solutionVector, Vector<T> actualVector, int size)
    {
        int cols = matrix.Columns;
        if (typeof(T) == typeof(double))
        {
            ref double m = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(matrix.AsSpan()));
            ref double x = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(actualVector.AsSpan()));
            ref double y = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(solutionVector.AsWritableSpan()));
            for (int i = 0; i < size; i++)
            {
                int rowOff = i * cols;
                int baseCol = i - leftSide;
                int jStart = baseCol < 0 ? -baseCol : 0;
                int jEnd = baseCol + bandWidth > size ? size - baseCol : bandWidth;
                int len = jEnd - jStart;
                Unsafe.Add(ref y, i) = len > 0 ? SimdDotD(ref Unsafe.Add(ref m, rowOff + jStart), ref Unsafe.Add(ref x, baseCol + jStart), len) : 0.0;
            }
        }
        else
        {
            ref float m = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(matrix.AsSpan()));
            ref float x = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(actualVector.AsSpan()));
            ref float y = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(solutionVector.AsWritableSpan()));
            for (int i = 0; i < size; i++)
            {
                int rowOff = i * cols;
                int baseCol = i - leftSide;
                int jStart = baseCol < 0 ? -baseCol : 0;
                int jEnd = baseCol + bandWidth > size ? size - baseCol : bandWidth;
                int len = jEnd - jStart;
                Unsafe.Add(ref y, i) = len > 0 ? SimdDotF(ref Unsafe.Add(ref m, rowOff + jStart), ref Unsafe.Add(ref x, baseCol + jStart), len) : 0.0f;
            }
        }
    }

    private static double SimdDotD(ref double a, ref double b, int n)
    {
        int i = 0;
        double sum = 0.0;
        int vecLen = System.Numerics.Vector<double>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && n >= vecLen)
        {
            var acc0 = System.Numerics.Vector<double>.Zero;
            var acc1 = System.Numerics.Vector<double>.Zero;
            int step2 = vecLen * 2;
            int limit2 = n - step2 + 1;
            for (; i < limit2; i += step2)
            {
                var va0 = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref a, i)));
                var vb0 = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref b, i)));
                var va1 = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref a, i + vecLen)));
                var vb1 = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref b, i + vecLen)));
                acc0 += va0 * vb0;
                acc1 += va1 * vb1;
            }

            acc0 += acc1;
            int limit = n - vecLen + 1;
            for (; i < limit; i += vecLen)
            {
                var va = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref a, i)));
                var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref b, i)));
                acc0 += va * vb;
            }

            sum = System.Numerics.Vector.Dot(acc0, System.Numerics.Vector<double>.One);
        }

        for (; i < n; i++) sum += Unsafe.Add(ref a, i) * Unsafe.Add(ref b, i);
        return sum;
    }

    private static float SimdDotF(ref float a, ref float b, int n)
    {
        int i = 0;
        float sum = 0.0f;
        int vecLen = System.Numerics.Vector<float>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && n >= vecLen)
        {
            var acc0 = System.Numerics.Vector<float>.Zero;
            var acc1 = System.Numerics.Vector<float>.Zero;
            int step2 = vecLen * 2;
            int limit2 = n - step2 + 1;
            for (; i < limit2; i += step2)
            {
                var va0 = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref a, i)));
                var vb0 = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref b, i)));
                var va1 = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref a, i + vecLen)));
                var vb1 = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref b, i + vecLen)));
                acc0 += va0 * vb0;
                acc1 += va1 * vb1;
            }

            acc0 += acc1;
            int limit = n - vecLen + 1;
            for (; i < limit; i += vecLen)
            {
                var va = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref a, i)));
                var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref b, i)));
                acc0 += va * vb;
            }

            sum = System.Numerics.Vector.Dot(acc0, System.Numerics.Vector<float>.One);
        }

        for (; i < n; i++) sum += Unsafe.Add(ref a, i) * Unsafe.Add(ref b, i);
        return sum;
    }

    private static void SimdAxpyD(ref double y, double alpha, ref double x, int n)
    {
        int i = 0;
        int vecLen = System.Numerics.Vector<double>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && n >= vecLen)
        {
            var va = new System.Numerics.Vector<double>(alpha);
            int limit = n - vecLen + 1;
            for (; i < limit; i += vecLen)
            {
                ref byte py = ref Unsafe.As<double, byte>(ref Unsafe.Add(ref y, i));
                var vy = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref py);
                var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref x, i)));
                Unsafe.WriteUnaligned(ref py, vy + va * vx);
            }
        }

        for (; i < n; i++) Unsafe.Add(ref y, i) += alpha * Unsafe.Add(ref x, i);
    }

    private static void SimdAxpyF(ref float y, float alpha, ref float x, int n)
    {
        int i = 0;
        int vecLen = System.Numerics.Vector<float>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && n >= vecLen)
        {
            var va = new System.Numerics.Vector<float>(alpha);
            int limit = n - vecLen + 1;
            for (; i < limit; i += vecLen)
            {
                ref byte py = ref Unsafe.As<float, byte>(ref Unsafe.Add(ref y, i));
                var vy = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref py);
                var vx = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref x, i)));
                Unsafe.WriteUnaligned(ref py, vy + va * vx);
            }
        }

        for (; i < n; i++) Unsafe.Add(ref y, i) += alpha * Unsafe.Add(ref x, i);
    }

    private static void SimdScaleCopyD(ref double src, double scale, ref double dst, int n)
    {
        int i = 0;
        int vecLen = System.Numerics.Vector<double>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && n >= vecLen)
        {
            var vs = new System.Numerics.Vector<double>(scale);
            int limit = n - vecLen + 1;
            for (; i < limit; i += vecLen)
            {
                var v = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, i)));
                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dst, i)), v * vs);
            }
        }

        for (; i < n; i++) Unsafe.Add(ref dst, i) = Unsafe.Add(ref src, i) * scale;
    }

    private static void SimdScaleCopyF(ref float src, float scale, ref float dst, int n)
    {
        int i = 0;
        int vecLen = System.Numerics.Vector<float>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && n >= vecLen)
        {
            var vs = new System.Numerics.Vector<float>(scale);
            int limit = n - vecLen + 1;
            for (; i < limit; i += vecLen)
            {
                var v = Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref src, i)));
                Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref dst, i)), v * vs);
            }
        }

        for (; i < n; i++) Unsafe.Add(ref dst, i) = Unsafe.Add(ref src, i) * scale;
    }

    private static void SimdScaleInPlaceD(ref double data, double scale, int n)
    {
        int i = 0;
        int vecLen = System.Numerics.Vector<double>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && n >= vecLen)
        {
            var vs = new System.Numerics.Vector<double>(scale);
            int limit = n - vecLen + 1;
            for (; i < limit; i += vecLen)
            {
                ref byte p = ref Unsafe.As<double, byte>(ref Unsafe.Add(ref data, i));
                Unsafe.WriteUnaligned(ref p, Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref p) * vs);
            }
        }

        for (; i < n; i++) Unsafe.Add(ref data, i) *= scale;
    }

    private static void SimdScaleInPlaceF(ref float data, float scale, int n)
    {
        int i = 0;
        int vecLen = System.Numerics.Vector<float>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && n >= vecLen)
        {
            var vs = new System.Numerics.Vector<float>(scale);
            int limit = n - vecLen + 1;
            for (; i < limit; i += vecLen)
            {
                ref byte p = ref Unsafe.As<float, byte>(ref Unsafe.Add(ref data, i));
                Unsafe.WriteUnaligned(ref p, Unsafe.ReadUnaligned<System.Numerics.Vector<float>>(ref p) * vs);
            }
        }

        for (; i < n; i++) Unsafe.Add(ref data, i) *= scale;
    }
}
