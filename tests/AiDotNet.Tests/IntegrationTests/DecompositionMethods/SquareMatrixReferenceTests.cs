using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AiDotNet.DecompositionMethods.MatrixDecomposition;
using AiDotNet.Exceptions;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.DecompositionMethods;

/// <summary>
/// Compares the LDL, UDU, LQ, Hessenberg, tridiagonal, Schur and Takagi decompositions with SciPy on the matrices
/// written by <c>scripts/reference-fixtures/decompositions.py</c>.
/// </summary>
public class SquareMatrixReferenceTests
{
    private static readonly Lazy<JObject> Reference = new(() => JObject.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "IntegrationTests", "DecompositionMethods", "ReferenceData", "decompositions.json"))));

    private static readonly string[] SymmetricNames =
    {
        "exchange", "zero_diagonal", "indefinite", "indefinite_larger", "positive_definite", "small_first_pivot",
        "zero_line", "arrow", "zeros", "one_by_one", "tiny", "huge",
    };

    private static readonly string[] GeneralNames =
    {
        "rotation", "small", "larger", "cycle", "jordan_block", "jordan_block_transposed", "nilpotent", "triangular",
        "symmetric", "singular", "badly_scaled", "zeros", "identity", "one_by_one", "tiny", "huge",
    };

    public static IEnumerable<object[]> Symmetric() => SymmetricNames.Select(name => new object[] { name });

    public static IEnumerable<object[]> General() => GeneralNames.Select(name => new object[] { name });

    [Theory]
    [MemberData(nameof(Symmetric))]
    public void Ldl_MatchesSciPy(string name)
    {
        var data = Case("symmetric", name);
        var a = Read(data, "values", value => value);
        var ldl = new LdlDecomposition<double>(a);

        Assert.Equal(Numbers(data, "permutation").Select(value => (int)value), Enumerable.Range(0, a.Rows).Select(i => ldl.Permutation[i]));
        AssertClose(Read(data, "l", value => value), ldl.L, 1e-12);
        AssertClose(Read(data, "d", value => value), ldl.BlockDiagonal, 1e-12 * Largest(a));
        AssertClose(a, ldl.L.Multiply(ldl.BlockDiagonal).Multiply(ldl.L.Transpose()), 1e-13 * Largest(a));
        for (int i = 0; i < a.Rows; i++)
        {
            Assert.Equal(ldl.BlockDiagonal[i, i], ldl.D[i]);
        }

        var single = new LdlDecomposition<float>(Read(data, "values", value => (float)value));
        AssertClose(a, Widen(single.L).Multiply(Widen(single.BlockDiagonal)).Multiply(Widen(single.L).Transpose()), 1e-5 * Largest(a));
    }

    [Theory]
    [InlineData("exchange")]
    [InlineData("zero_diagonal")]
    [InlineData("indefinite")]
    [InlineData("indefinite_larger")]
    [InlineData("positive_definite")]
    [InlineData("small_first_pivot")]
    [InlineData("arrow")]
    [InlineData("one_by_one")]
    [InlineData("tiny")]
    [InlineData("huge")]
    public void SymmetricSolvers_GiveTheKnownSolution(string name)
    {
        var a = Read(Case("symmetric", name), "values", value => value);
        AssertSolves(a, new LdlDecomposition<double>(a));
        AssertSolves(a, new TridiagonalDecomposition<double>(a));
        AssertSolves(a, new LqDecomposition<double>(a));
        AssertSolves(a, new SchurDecomposition<double>(a));
        AssertSolves(a, new HessenbergDecomposition<double>(a));
    }

    [Theory]
    [InlineData("zeros")]
    [InlineData("zero_line")]
    public void SingularMatrix_LdlSolveThrows(string name)
    {
        var a = Read(Case("symmetric", name), "values", value => value);
        Assert.Throws<MatrixFactorizationException>(() => new LdlDecomposition<double>(a).Solve(Ones(a.Rows)));
    }

    [Fact]
    public void Udu_GivesTheMatrixAndSolves()
    {
        foreach (string name in new[] { "indefinite", "positive_definite", "one_by_one", "tiny", "huge" })
        {
            var a = Read(Case("symmetric", name), "values", value => value);
            var udu = new UduDecomposition<double>(a);
            AssertClose(a, udu.U.Multiply(Matrix<double>.CreateDiagonal(udu.D)).Multiply(udu.U.Transpose()), 1e-11 * Largest(a));
            for (int i = 0; i < a.Rows; i++)
            {
                Assert.Equal(1.0, udu.U[i, i]);
                for (int j = 0; j < i; j++)
                {
                    Assert.Equal(0.0, udu.U[i, j]);
                }
            }

            AssertSolves(a, udu);
        }
    }

    [Fact]
    public void Udu_WithAZeroPivot_ThrowsInsteadOfReturningNaN()
        => Assert.Throws<MatrixFactorizationException>(
            () => new UduDecomposition<double>(new Matrix<double>(new[,] { { 0.0, 1.0 }, { 1.0, 0.0 } })));

    [Theory]
    [InlineData(1.0)]
    [InlineData(1e-20)]
    public void NonSymmetricMatrix_IsRefusedAtEveryScale(double scale)
    {
        var a = new Matrix<double>(new[,] { { 2.0 * scale, scale }, { 0.0, 3.0 * scale } });
        Assert.Throws<ArgumentException>(() => new LdlDecomposition<double>(a));
        Assert.Throws<ArgumentException>(() => new UduDecomposition<double>(a));
        Assert.Throws<ArgumentException>(() => new TridiagonalDecomposition<double>(a));
        Assert.Throws<ArgumentException>(() => new TakagiDecomposition<double>(a));
        Assert.Throws<ArgumentException>(() => new CholeskyDecomposition<double>(a));
    }

    [Theory]
    [MemberData(nameof(General))]
    public void Hessenberg_MatchesSciPyIncludingSigns(string name)
    {
        var data = Case("general", name);
        var a = Read(data, "values", value => value);
        var hessenberg = new HessenbergDecomposition<double>(a);
        double scale = Largest(a);

        if (name != "singular")
        {
            // A matrix of low rank does not determine the last columns of Q, nor those of H.
            AssertClose(Read(data, "h", value => value), hessenberg.HessenbergMatrix, 1e-13 * scale);
            AssertClose(Read(data, "q", value => value), hessenberg.OrthogonalMatrix, 1e-12);
        }

        AssertSimilarity(a, hessenberg.OrthogonalMatrix, hessenberg.HessenbergMatrix, 1e-14);
    }

    [Theory]
    [MemberData(nameof(General))]
    public void Schur_IsInStandardFormWithSciPysEigenvalues(string name)
    {
        var data = Case("general", name);
        var a = Read(data, "values", value => value);
        var schur = new SchurDecomposition<double>(a);
        AssertSimilarity(a, schur.UnitaryMatrix, schur.SchurMatrix, 1e-14);
        AssertStandardForm(schur);

        if (Required(data, "eigenCondition").Type != JTokenType.Null)
        {
            double tolerance = 1e-14 * (double)Required(data, "eigenCondition") * (double)Required(data, "norm");
            var open = Numbers(data, "eigenReal").Zip(Numbers(data, "eigenImaginary"), (re, im) => (Re: re, Im: im)).ToList();
            for (int i = 0; i < a.Rows; i++)
            {
                double Distance((double Re, double Im) value) => Math.Sqrt(
                    Math.Pow((value.Re - schur.EigenValuesReal[i]) / Largest(a), 2)
                    + Math.Pow((value.Im - schur.EigenValuesImaginary[i]) / Largest(a), 2)) * Largest(a);
                var nearest = open.OrderBy(Distance).First();
                Assert.InRange(Distance(nearest), 0.0, tolerance);
                open.Remove(nearest);
            }
        }

        var single = new SchurDecomposition<float>(Read(data, "values", value => (float)value));
        AssertSimilarity(a, Widen(single.UnitaryMatrix), Widen(single.SchurMatrix), 1e-6);
    }

    /// <summary>Sizes at which a fixed limit of 100 iterations did not converge.</summary>
    [Theory]
    [InlineData(60)]
    [InlineData(120)]
    public void Schur_OfALargerMatrix_Converges(int n)
    {
        var random = new Random(n);
        var a = new Matrix<double>(n, n);
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
            {
                a[i, j] = random.NextDouble() - 0.5;
            }
        }

        var schur = new SchurDecomposition<double>(a);
        AssertSimilarity(a, schur.UnitaryMatrix, schur.SchurMatrix, 1e-14);
        AssertStandardForm(schur);
        AssertSolves(a, schur);
    }

    [Theory]
    [MemberData(nameof(General))]
    public void GeneralSolvers_GiveTheKnownSolutionOrThrow(string name)
    {
        var a = Read(Case("general", name), "values", value => value);
        if (name is "nilpotent" or "zeros")
        {
            Assert.Throws<MatrixFactorizationException>(() => new SchurDecomposition<double>(a).Solve(Ones(a.Rows)));
        }
        else if (name is not "singular" and not "badly_scaled")
        {
            AssertSolves(a, new SchurDecomposition<double>(a));
            AssertSolves(a, new HessenbergDecomposition<double>(a));
            AssertSolves(a, new LqDecomposition<double>(a));
        }
    }

    [Theory]
    [MemberData(nameof(Symmetric))]
    public void Tridiagonal_IsOrthogonallySimilar(string name)
    {
        var a = Read(Case("symmetric", name), "values", value => value);
        var tridiagonal = new TridiagonalDecomposition<double>(a);
        AssertSimilarity(a, tridiagonal.QMatrix, tridiagonal.TMatrix, 1e-14);
        for (int i = 0; i < a.Rows; i++)
        {
            for (int j = 0; j < a.Rows; j++)
            {
                Assert.Equal(tridiagonal.TMatrix[j, i], tridiagonal.TMatrix[i, j]);
                if (Math.Abs(i - j) > 1)
                {
                    Assert.Equal(0.0, tridiagonal.TMatrix[i, j]);
                }
            }
        }
    }

    [Theory]
    [InlineData("tall")]
    [InlineData("wide")]
    [InlineData("rank_two")]
    [InlineData("zeros")]
    [InlineData("tiny")]
    public void Lq_GivesTheMatrixAndNumPysLeastSquares(string name)
    {
        var data = Case("matrices", name);
        int rows = (int)Required(data, "rows");
        int columns = (int)Required(data, "columns");
        var a = Read(data, "values", value => value, rows, columns);
        var lq = new LqDecomposition<double>(a);
        AssertClose(a, lq.L.Multiply(lq.Q), 1e-14 * Largest(a) * columns);
        AssertClose(Matrix<double>.CreateIdentity(columns), lq.Q.Multiply(lq.Q.Transpose()), 1e-14);

        var expected = Numbers(data, "leastSquares");
        var solution = lq.Solve(new Vector<double>(Numbers(data, "rightHandSide")));
        double tolerance = 1e-12 * expected.Max(Math.Abs);
        Assert.Equal(expected.Length, solution.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.InRange(solution[i], expected[i] - tolerance, expected[i] + tolerance);
        }
    }

    [Fact]
    public void Takagi_IsSortedAndIgnoresNoTinyMatrix()
    {
        foreach (string name in new[] { "indefinite", "zero_diagonal", "positive_definite", "arrow" })
        {
            var a = Read(Case("symmetric", name), "values", value => value);
            var takagi = new TakagiDecomposition<double>(a);
            for (int i = 1; i < a.Rows; i++)
            {
                Assert.True(takagi.SigmaMatrix[i - 1, i - 1] >= takagi.SigmaMatrix[i, i]);
            }

            AssertSolves(a, takagi);
        }

        // A fixed cutoff of 1e-10 dropped every value of this matrix and returned zero.
        var small = new Matrix<double>(new[,] { { 2e-12, 0.0 }, { 0.0, -4e-12 } });
        var x = new TakagiDecomposition<double>(small).Solve(new Vector<double>(new[] { 2e-12, 4e-12 }));
        Assert.Equal(1.0, x[0], 12);
        Assert.Equal(-1.0, x[1], 12);
    }

    private static void AssertSolves(Matrix<double> a, IMatrixDecomposition<double> decomposition)
    {
        var expected = new Vector<double>(Enumerable.Range(0, a.Rows).Select(i => 1.0 + i % 3).ToArray());
        var solution = decomposition.Solve(a.Multiply(expected));
        for (int i = 0; i < a.Rows; i++)
        {
            Assert.InRange(solution[i], expected[i] - 1e-9, expected[i] + 1e-9);
        }

        var product = a.Multiply(decomposition.Invert());
        AssertClose(Matrix<double>.CreateIdentity(a.Rows), product, 1e-9);
        Assert.Throws<ArgumentException>(() => decomposition.Solve(new Vector<double>(a.Rows + 1)));
    }

    private static void AssertSimilarity(Matrix<double> a, Matrix<double> q, Matrix<double> middle, double precision)
    {
        double tolerance = precision * Math.Max(4, a.Rows);
        AssertClose(Matrix<double>.CreateIdentity(a.Rows), q.Transpose().Multiply(q), tolerance);
        AssertClose(a, q.Multiply(middle).Multiply(q.Transpose()), tolerance * Largest(a));
    }

    private static void AssertStandardForm(SchurDecomposition<double> schur)
    {
        var s = schur.SchurMatrix;
        for (int j = 0; j < s.Columns; j++)
        {
            for (int i = j + 1; i < s.Rows; i++)
            {
                if (i > j + 1 || s[i, j] == 0.0)
                {
                    Assert.Equal(0.0, s[i, j]);
                    continue;
                }

                // A 2x2 block holds a complex pair: equal diagonal entries, off-diagonal ones of opposite sign.
                Assert.Equal(s[j, j], s[i, i]);
                Assert.True(s[j, i] * s[i, j] < 0.0 || Largest(s) < 1e-100);
                Assert.True(schur.EigenValuesImaginary[j] > 0.0);
                Assert.Equal(-schur.EigenValuesImaginary[j], schur.EigenValuesImaginary[i]);
                Assert.True(i + 1 == s.Rows || s[i + 1, i] == 0.0);
            }

            Assert.Equal(s[j, j], schur.EigenValuesReal[j]);
        }
    }

    private static void AssertClose(Matrix<double> expected, Matrix<double> actual, double tolerance)
    {
        Assert.Equal((expected.Rows, expected.Columns), (actual.Rows, actual.Columns));
        for (int i = 0; i < expected.Rows; i++)
        {
            for (int j = 0; j < expected.Columns; j++)
            {
                Assert.InRange(actual[i, j], expected[i, j] - tolerance, expected[i, j] + tolerance);
            }
        }
    }

    private static double Largest(Matrix<double> a)
    {
        double largest = 0.0;
        for (int i = 0; i < a.Rows; i++)
        {
            for (int j = 0; j < a.Columns; j++)
            {
                largest = Math.Max(largest, Math.Abs(a[i, j]));
            }
        }

        return largest == 0.0 ? 1.0 : largest;
    }

    private static Vector<double> Ones(int length) => new(Enumerable.Repeat(1.0, length).ToArray());

    private static Matrix<double> Widen(Matrix<float> a)
    {
        var wide = new Matrix<double>(a.Rows, a.Columns);
        for (int i = 0; i < a.Rows; i++)
        {
            for (int j = 0; j < a.Columns; j++)
            {
                wide[i, j] = a[i, j];
            }
        }

        return wide;
    }

    private static Matrix<T> Read<T>(JObject data, string field, Func<double, T> convert)
    {
        int n = (int)Required(data, "order");
        return Read(data, field, convert, n, n);
    }

    private static Matrix<T> Read<T>(JObject data, string field, Func<double, T> convert, int rows, int columns)
    {
        var values = Numbers(data, field);
        var matrix = new Matrix<T>(rows, columns);
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < columns; j++)
            {
                matrix[i, j] = convert(values[i * columns + j]);
            }
        }

        return matrix;
    }

    private static JObject Case(string group, string name) => Part(Part(Reference.Value, group), name);

    private static JObject Part(JObject data, string field)
        => Required(data, field) as JObject ?? throw new InvalidDataException($"The fixture entry '{field}' is not an object.");

    private static JToken Required(JObject data, string field)
        => data[field] ?? throw new InvalidDataException($"The fixture has no '{field}'.");

    private static double[] Numbers(JObject data, string field)
        => Required(data, field).Select(value => (double)value).ToArray();
}
