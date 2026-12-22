using System;
using AiDotNet.DecompositionMethods.MatrixDecomposition;
using AiDotNet.Exceptions;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.DecompositionMethods;

/// <summary>
/// <c>Solve</c> must return x for b = A x, and a decomposition must not change its input.
/// </summary>
public class DecompositionSolveTests
{
    private static readonly double[] Expected = { 1.5, -2.0, 0.25, 3.0 };

    /// <summary>Symmetric, indefinite, with a zero first diagonal entry.</summary>
    private static Matrix<double> Symmetric() => new(new[,]
    {
        { 0.0, 2.0, -1.0, 0.5 },
        { 2.0, 1.0, 3.0, -2.0 },
        { -1.0, 3.0, -4.0, 1.0 },
        { 0.5, -2.0, 1.0, 5.0 },
    });

    private static Matrix<double> General() => new(new[,]
    {
        { 1.0, 2.0, -1.0, 0.5 },
        { 0.0, 1.0, 3.0, -2.0 },
        { -1.0, 4.0, -4.0, 1.0 },
        { 2.5, -2.0, 1.0, 5.0 },
    });

    [Fact]
    public void Tridiagonal_Solve_ReturnsTheSolution()
        => AssertSolves(new TridiagonalDecomposition<double>(Symmetric()));

    [Fact]
    public void Tridiagonal_Solve_ExchangesRowsForAZeroPivot()
    {
        var x = new TridiagonalDecomposition<double>(new Matrix<double>(new[,] { { 0.0, 1.0 }, { 1.0, 0.0 } }))
            .Solve(new Vector<double>(new[] { 3.0, 7.0 }));

        Assert.Equal(7.0, x[0], 14);
        Assert.Equal(3.0, x[1], 14);
    }

    [Fact]
    public void Tridiagonal_Solve_OfASingularMatrix_Throws()
    {
        var decomposition = new TridiagonalDecomposition<double>(new Matrix<double>(3, 3));

        Assert.Throws<MatrixFactorizationException>(() => decomposition.Solve(new Vector<double>(3)));
    }

    [Fact]
    public void Tridiagonal_Invert_GivesTheIdentity() => AssertInverse(new TridiagonalDecomposition<double>(Symmetric()));

    [Fact]
    public void Polar_Solve_ReturnsTheSolution() => AssertSolves(new PolarDecomposition<double>(General()));

    [Fact]
    public void Complex_Solve_KeepsTheImaginaryPart()
    {
        var a = General();
        var realPart = a.Multiply(new Vector<double>(Expected));
        var right = new Vector<Complex<double>>(4);
        for (int i = 0; i < 4; i++)
        {
            right[i] = new Complex<double>(realPart[i], -2.0 * realPart[i]);
        }

        var x = new ComplexMatrixDecomposition<double>(new LuDecomposition<double>(a)).Solve(right);

        for (int i = 0; i < 4; i++)
        {
            Assert.Equal(Expected[i], x[i].Real, 12);
            Assert.Equal(-2.0 * Expected[i], x[i].Imaginary, 12);
        }
    }

    [Fact]
    public void Cholesky_DoesNotChangeItsInput()
    {
        // The two off-diagonal entries differ by less than the accepted asymmetry.
        var a = new Matrix<double>(new[,] { { 4.0, 2.0 }, { 2.0001, 5.0 } });

        _ = new CholeskyDecomposition<double>(a);

        Assert.Equal(2.0, a[0, 1]);
        Assert.Equal(2.0001, a[1, 0]);
    }

    private static void AssertSolves(IMatrixDecomposition<double> decomposition)
    {
        var x = decomposition.Solve(decomposition.A.Multiply(new Vector<double>(Expected)));

        Assert.Equal(Expected.Length, x.Length);
        for (int i = 0; i < Expected.Length; i++)
        {
            Assert.Equal(Expected[i], x[i], 12);
        }
    }

    private static void AssertInverse(IMatrixDecomposition<double> decomposition)
    {
        var product = decomposition.A.Multiply(decomposition.Invert());
        for (int i = 0; i < product.Rows; i++)
        {
            for (int j = 0; j < product.Columns; j++)
            {
                Assert.Equal(i == j ? 1.0 : 0.0, product[i, j], 12);
            }
        }
    }
}
