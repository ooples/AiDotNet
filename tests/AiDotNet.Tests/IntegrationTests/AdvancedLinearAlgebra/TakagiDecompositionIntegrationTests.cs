using AiDotNet.DecompositionMethods.MatrixDecomposition;
using AiDotNet.Enums.AlgorithmTypes;
using AiDotNet.LinearAlgebra;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.IntegrationTests.AdvancedLinearAlgebra;

/// <summary>
/// Integration tests for Takagi decomposition (Takagi factorization).
/// These tests verify: correct decomposition of symmetric matrices, various algorithms,
/// and proper Solve/Invert functionality.
/// </summary>
public class TakagiDecompositionIntegrationTests
{
    private const double Tolerance = 1e-10;
    private const double LooseTolerance = 1e-4;

    #region Helper Methods

    private static Matrix<double> CreateSymmetricMatrix(int size, int seed = 42)
    {
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var matrix = new Matrix<double>(size, size);

        for (int i = 0; i < size; i++)
        {
            for (int j = i; j < size; j++)
            {
                double value = random.NextDouble() * 10 - 5;
                matrix[i, j] = value;
                matrix[j, i] = value; // Make symmetric
            }
        }
        return matrix;
    }

    private static Matrix<double> CreatePositiveDefiniteMatrix(int size, int seed = 42)
    {
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var temp = new Matrix<double>(size, size);

        for (int i = 0; i < size; i++)
        {
            for (int j = 0; j < size; j++)
            {
                temp[i, j] = random.NextDouble() * 2 - 1;
            }
        }

        // A^T * A is positive definite
        return temp.Transpose().Multiply(temp);
    }

    private static double FrobeniusNorm(Matrix<double> m)
    {
        double sum = 0;
        for (int i = 0; i < m.Rows; i++)
        {
            for (int j = 0; j < m.Columns; j++)
            {
                sum += m[i, j] * m[i, j];
            }
        }
        return Math.Sqrt(sum);
    }

    private static double ComplexMagnitude(Complex<double> c)
    {
        return Math.Sqrt(c.Real * c.Real + c.Imaginary * c.Imaginary);
    }

    #endregion

    #region Basic Decomposition Tests

    [Theory]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    public void TakagiDecomposition_BasicDecomposition_ProducesValidMatrices(int size)
    {
        // Arrange
        var A = CreateSymmetricMatrix(size);

        // Act
        var takagi = new TakagiDecomposition<double>(A);

        // Assert - Check matrix dimensions
        Assert.Equal(size, takagi.SigmaMatrix.Rows);
        Assert.Equal(size, takagi.SigmaMatrix.Columns);
        Assert.Equal(size, takagi.UnitaryMatrix.Rows);
        Assert.Equal(size, takagi.UnitaryMatrix.Columns);
    }

    [Fact(Timeout = 120000)]
    public async Task TakagiDecomposition_SigmaMatrix_IsDiagonal()
    {
        // Arrange
        var A = CreateSymmetricMatrix(4);

        // Act
        var takagi = new TakagiDecomposition<double>(A);

        // Assert - Off-diagonal elements should be zero
        for (int i = 0; i < takagi.SigmaMatrix.Rows; i++)
        {
            for (int j = 0; j < takagi.SigmaMatrix.Columns; j++)
            {
                if (i != j)
                {
                    Assert.True(Math.Abs(takagi.SigmaMatrix[i, j]) < Tolerance,
                        $"SigmaMatrix[{i},{j}] should be zero");
                }
            }
        }
    }

    [Fact(Timeout = 120000)]
    public async Task TakagiDecomposition_SigmaMatrix_HasNonNegativeDiagonals()
    {
        // Arrange
        var A = CreatePositiveDefiniteMatrix(4);

        // Act
        var takagi = new TakagiDecomposition<double>(A);

        // Assert - Singular values should be non-negative
        for (int i = 0; i < takagi.SigmaMatrix.Rows; i++)
        {
            Assert.True(takagi.SigmaMatrix[i, i] >= -Tolerance,
                $"SigmaMatrix[{i},{i}] = {takagi.SigmaMatrix[i, i]} should be non-negative");
        }
    }

    [Theory]
    [InlineData(3)]
    [InlineData(4)]
    public void TakagiDecomposition_Reconstruction_Accurate(int size)
    {
        // Arrange
        var A = CreateSymmetricMatrix(size);

        // Act
        var takagi = new TakagiDecomposition<double>(A);

        // Reconstruct: A = U * S * U^T for Takagi decomposition
        // For complex U = Re(U) + i*Im(U), the real part of U*S*U^T is:
        // Real(U*S*U^T) = Re(U)*S*Re(U)^T - Im(U)*S*Im(U)^T
        var U = takagi.UnitaryMatrix;
        var S = takagi.SigmaMatrix;

        var URealPart = new Matrix<double>(size, size);
        var UImagPart = new Matrix<double>(size, size);
        for (int i = 0; i < size; i++)
        {
            for (int j = 0; j < size; j++)
            {
                URealPart[i, j] = U[i, j].Real;
                UImagPart[i, j] = U[i, j].Imaginary;
            }
        }

        // Real part = Re(U)*S*Re(U)^T - Im(U)*S*Im(U)^T
        var realPart = URealPart.Multiply(S).Multiply(URealPart.Transpose());
        var imagContribution = UImagPart.Multiply(S).Multiply(UImagPart.Transpose());

        var reconstructed = new Matrix<double>(size, size);
        for (int i = 0; i < size; i++)
        {
            for (int j = 0; j < size; j++)
            {
                reconstructed[i, j] = realPart[i, j] - imagContribution[i, j];
            }
        }

        // Assert - Reconstruction error should be small
        var diff = new Matrix<double>(size, size);
        for (int i = 0; i < size; i++)
        {
            for (int j = 0; j < size; j++)
            {
                diff[i, j] = A[i, j] - reconstructed[i, j];
            }
        }

        double reconstructionError = FrobeniusNorm(diff);
        Assert.True(reconstructionError < LooseTolerance,
            $"Reconstruction error {reconstructionError} should be small (< {LooseTolerance})");
    }

    #endregion

    #region Algorithm Variant Tests

    [Fact]
    public void TakagiDecomposition_ProduceValidDecomposition()
    {
        // Arrange
        var A = CreateSymmetricMatrix(3, seed: 123);

        // Act
        var takagi = new TakagiDecomposition<double>(A);

        // Assert - Check that matrices have valid dimensions
        Assert.Equal(3, takagi.SigmaMatrix.Rows);
        Assert.Equal(3, takagi.SigmaMatrix.Columns);
        Assert.Equal(3, takagi.UnitaryMatrix.Rows);
        Assert.Equal(3, takagi.UnitaryMatrix.Columns);
    }

    [Fact(Timeout = 120000)]
    public async Task TakagiDecomposition_ConvergesToDiagonal()
    {
        // Arrange
        var A = CreateSymmetricMatrix(4);

        // Act
        var takagi = new TakagiDecomposition<double>(A);

        // Assert - Off-diagonal elements of SigmaMatrix should be zero
        for (int i = 0; i < 4; i++)
        {
            for (int j = 0; j < 4; j++)
            {
                if (i != j)
                {
                    Assert.True(Math.Abs(takagi.SigmaMatrix[i, j]) < LooseTolerance,
                        $"SigmaMatrix[{i},{j}] should be zero");
                }
            }
        }
    }

    #endregion

    #region Solve Tests

    #endregion

    #region Invert Tests

    [Theory]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    public void TakagiDecomposition_Invert_ProducesCorrectInverse(int size)
    {
        // Arrange
        var A = CreatePositiveDefiniteMatrix(size);

        // Act
        var takagi = new TakagiDecomposition<double>(A);
        var AInv = takagi.Invert();

        // Assert - Verify A * A^-1 ≈ I
        Assert.Equal(size, AInv.Rows);
        Assert.Equal(size, AInv.Columns);

        var product = A.Multiply(AInv);
        for (int i = 0; i < size; i++)
        {
            for (int j = 0; j < size; j++)
            {
                double expected = (i == j) ? 1.0 : 0.0;
                Assert.True(Math.Abs(product[i, j] - expected) < LooseTolerance,
                    $"(A * A^-1)[{i},{j}] = {product[i, j]}, expected {expected}");
            }
        }
    }

    [Fact(Timeout = 120000)]
    public async Task TakagiDecomposition_Invert_IdentityMatrix_ReturnsIdentity()
    {
        // Arrange
        var I = Matrix<double>.CreateIdentityMatrix(3);

        // Act
        var takagi = new TakagiDecomposition<double>(I);
        var IInv = takagi.Invert();

        // Assert
        for (int i = 0; i < 3; i++)
        {
            for (int j = 0; j < 3; j++)
            {
                double expected = (i == j) ? 1.0 : 0.0;
                Assert.True(Math.Abs(IInv[i, j] - expected) < LooseTolerance,
                    $"Inverse of identity should be identity. [{i},{j}]");
            }
        }
    }

    #endregion

    #region Edge Cases

    [Fact(Timeout = 120000)]
    public async Task TakagiDecomposition_2x2Matrix_WorksCorrectly()
    {
        // Arrange
        var A = new Matrix<double>(2, 2);
        A[0, 0] = 4; A[0, 1] = 2;
        A[1, 0] = 2; A[1, 1] = 3;

        // Act
        var takagi = new TakagiDecomposition<double>(A);

        // Assert
        Assert.Equal(2, takagi.SigmaMatrix.Rows);
        Assert.Equal(2, takagi.UnitaryMatrix.Rows);
    }

    [Fact(Timeout = 120000)]
    public async Task TakagiDecomposition_DiagonalMatrix_WorksCorrectly()
    {
        // Arrange
        var A = new Matrix<double>(3, 3);
        A[0, 0] = 4; A[0, 1] = 0; A[0, 2] = 0;
        A[1, 0] = 0; A[1, 1] = 9; A[1, 2] = 0;
        A[2, 0] = 0; A[2, 1] = 0; A[2, 2] = 16;

        // Act
        var takagi = new TakagiDecomposition<double>(A);

        // Assert - Singular values should be the absolute values of eigenvalues
        // For a diagonal matrix, eigenvalues = diagonal elements = [4, 9, 16]
        // So singular values should be [4, 9, 16] (in some order)
        var singularValues = new List<double>();
        for (int i = 0; i < 3; i++)
        {
            singularValues.Add(takagi.SigmaMatrix[i, i]);
        }
        singularValues.Sort();

        Assert.True(Math.Abs(singularValues[0] - 4.0) < LooseTolerance,
            $"Expected 4.0, got {singularValues[0]}");
        Assert.True(Math.Abs(singularValues[1] - 9.0) < LooseTolerance,
            $"Expected 9.0, got {singularValues[1]}");
        Assert.True(Math.Abs(singularValues[2] - 16.0) < LooseTolerance,
            $"Expected 16.0, got {singularValues[2]}");
    }

    [Fact(Timeout = 120000)]
    public async Task TakagiDecomposition_IdentityMatrix_HasAllOnes()
    {
        // Arrange
        var I = Matrix<double>.CreateIdentityMatrix(3);

        // Act
        var takagi = new TakagiDecomposition<double>(I);

        // Assert - All singular values should be 1
        for (int i = 0; i < 3; i++)
        {
            Assert.True(Math.Abs(takagi.SigmaMatrix[i, i] - 1.0) < LooseTolerance,
                $"Singular value {i} should be 1.0");
        }
    }

    #endregion

    #region Numerical Properties Tests

    [Fact(Timeout = 120000)]
    public async Task TakagiDecomposition_NoNaNOrInfinity_InMatrices()
    {
        // Arrange
        var A = CreateSymmetricMatrix(4);

        // Act
        var takagi = new TakagiDecomposition<double>(A);

        // Assert - Check SigmaMatrix
        for (int i = 0; i < takagi.SigmaMatrix.Rows; i++)
        {
            for (int j = 0; j < takagi.SigmaMatrix.Columns; j++)
            {
                Assert.False(double.IsNaN(takagi.SigmaMatrix[i, j]),
                    $"SigmaMatrix[{i},{j}] should not be NaN");
                Assert.False(double.IsInfinity(takagi.SigmaMatrix[i, j]),
                    $"SigmaMatrix[{i},{j}] should not be infinity");
            }
        }

        // Check UnitaryMatrix
        for (int i = 0; i < takagi.UnitaryMatrix.Rows; i++)
        {
            for (int j = 0; j < takagi.UnitaryMatrix.Columns; j++)
            {
                Assert.False(double.IsNaN(takagi.UnitaryMatrix[i, j].Real),
                    $"UnitaryMatrix[{i},{j}].Real should not be NaN");
                Assert.False(double.IsNaN(takagi.UnitaryMatrix[i, j].Imaginary),
                    $"UnitaryMatrix[{i},{j}].Imaginary should not be NaN");
            }
        }
    }

    [Fact(Timeout = 120000)]
    public async Task TakagiDecomposition_UnitaryMatrix_HasUnitNormColumns()
    {
        // Arrange
        var A = CreatePositiveDefiniteMatrix(3);

        // Act
        var takagi = new TakagiDecomposition<double>(A);

        // Assert - Each column of unitary matrix should have unit norm
        for (int j = 0; j < takagi.UnitaryMatrix.Columns; j++)
        {
            double normSquared = 0;
            for (int i = 0; i < takagi.UnitaryMatrix.Rows; i++)
            {
                var c = takagi.UnitaryMatrix[i, j];
                normSquared += c.Real * c.Real + c.Imaginary * c.Imaginary;
            }
            double norm = Math.Sqrt(normSquared);

            Assert.True(Math.Abs(norm - 1.0) < LooseTolerance,
                $"Column {j} of UnitaryMatrix should have unit norm. Got {norm}");
        }
    }

    [Fact(Timeout = 120000)]
    public async Task TakagiDecomposition_UnitaryMatrix_ColumnsAreOrthogonal()
    {
        // Arrange
        var A = CreatePositiveDefiniteMatrix(3);

        // Act
        var takagi = new TakagiDecomposition<double>(A);

        // Assert - Different columns should be orthogonal
        for (int i = 0; i < takagi.UnitaryMatrix.Columns; i++)
        {
            for (int j = i + 1; j < takagi.UnitaryMatrix.Columns; j++)
            {
                double dotReal = 0, dotImag = 0;
                for (int k = 0; k < takagi.UnitaryMatrix.Rows; k++)
                {
                    var ci = takagi.UnitaryMatrix[k, i];
                    var cj = takagi.UnitaryMatrix[k, j];
                    // Complex dot product: sum of conjugate(ci) * cj
                    dotReal += ci.Real * cj.Real + ci.Imaginary * cj.Imaginary;
                    dotImag += ci.Real * cj.Imaginary - ci.Imaginary * cj.Real;
                }
                double dotMagnitude = Math.Sqrt(dotReal * dotReal + dotImag * dotImag);

                Assert.True(dotMagnitude < LooseTolerance,
                    $"Columns {i} and {j} should be orthogonal. Dot product magnitude: {dotMagnitude}");
            }
        }
    }

    #endregion

    #region Takagi Factor Reference Tests

    [Fact]
    public void TakagiDecomposition_SigmaIsAbsEigenvalue_InvertIsExact()
    {
        // A = diag(4, 9): Takagi gives Sigma = |lambda| = {4, 9}, so A^-1 = diag(1/4, 1/9).
        var A = new Matrix<double>(2, 2);
        A[0, 0] = 4; A[1, 1] = 9;

        var takagi = new TakagiDecomposition<double>(A);
        var inverse = takagi.Invert();

        Assert.Equal(0.25, inverse[0, 0], 1e-10);
        Assert.Equal(1.0 / 9.0, inverse[1, 1], 1e-10);
        Assert.Equal(0.0, inverse[0, 1], 1e-10);
        Assert.Equal(0.0, inverse[1, 0], 1e-10);
    }

    [Fact]
    public void TakagiDecomposition_NegativeEigenvalue_SolveIsExact()
    {
        // A = diag(2, -3): the column of the negative eigenvalue must be i*v so that U Sigma U^T = A;
        // A x = [2, 3] has x = [1, -1].
        var A = new Matrix<double>(2, 2);
        A[0, 0] = 2; A[1, 1] = -3;

        var takagi = new TakagiDecomposition<double>(A);
        var x = takagi.Solve(new Vector<double>(new[] { 2.0, 3.0 }));

        Assert.Equal(1.0, x[0], 1e-10);
        Assert.Equal(-1.0, x[1], 1e-10);
    }

    [Fact]
    public void TakagiDecomposition_NonSymmetricInput_Throws()
    {
        var A = new Matrix<double>(2, 2);
        A[0, 0] = 1; A[0, 1] = 2;
        A[1, 0] = 0; A[1, 1] = 1;

        Assert.Throws<ArgumentException>(() => new TakagiDecomposition<double>(A));
    }

    #endregion

    #region Consistency Tests

    #endregion
}
