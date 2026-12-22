using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AiDotNet.DecompositionMethods.MatrixDecomposition;
using AiDotNet.Exceptions;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.DecompositionMethods;

/// <summary>
/// Compares <see cref="QrDecomposition{T}"/> with NumPy and SciPy on the matrices written by
/// <c>scripts/reference-fixtures/decompositions.py</c>.
/// </summary>
public class QrReferenceTests
{
    private static readonly Lazy<JObject> Reference = new(() => JObject.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "IntegrationTests", "DecompositionMethods", "ReferenceData", "decompositions.json"))));

    private static readonly string[] Names =
    {
        "tall", "wide", "square", "zero_first_column", "zero_middle_column", "zero_last_column",
        "zero_first_row_and_column", "zero_on_bidiagonal", "strictly_upper", "shift", "rank_two",
        "rank_three_tall", "ones", "zeros", "one_by_one", "one_row", "one_column", "repeated_values",
        "badly_scaled", "tiny", "huge", "hilbert",
    };

    public static IEnumerable<object[]> Cases() => Names.Select(name => new object[] { name });

    public static IEnumerable<object[]> CasesWithOptions()
        => from name in Names
           from full in new[] { false, true }
           from pivoting in new[] { false, true }
           select new object[] { name, full, pivoting };

    [Theory]
    [MemberData(nameof(Cases))]
    public void Double_MatchesNumPyIncludingSigns(string name)
    {
        var data = Case(name);
        var qr = new QrDecomposition<double>(Read(data, value => value));
        var expected = Part(data, "qr");
        double scale = Scale(data);
        int count = Math.Min(qr.A.Rows, qr.A.Columns);

        AssertEntries(expected, "r", count, qr.A.Columns, qr.R, 1e-13 * scale);

        // Beyond the rank the columns of Q are not determined by the matrix.
        if ((int)Required(data, "rank") == count)
        {
            AssertEntries(expected, "q", qr.A.Rows, count, qr.Q, 1e-14 * Condition(data));
        }

        Assert.Equal(Enumerable.Range(0, qr.A.Columns), Enumerable.Range(0, qr.A.Columns).Select(j => qr.Permutation[j]));
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void Double_Pivoted_MatchesSciPy(string name)
    {
        var data = Case(name);
        var qr = new QrDecomposition<double>(Read(data, value => value), pivoting: true);
        var expected = Part(data, "qr");
        int count = Math.Min(qr.A.Rows, qr.A.Columns);

        if (name == "repeated_values")
        {
            // All columns have the same norm, so any order is a right one; the diagonal is 3 throughout.
            Assert.All(Enumerable.Range(0, count), i => Assert.InRange(Math.Abs(qr.R[i, i]), 3 - 1e-13, 3 + 1e-13));
            return;
        }

        Assert.Equal(Numbers(expected, "permutation").Select(value => (int)value), Enumerable.Range(0, qr.A.Columns).Select(j => qr.Permutation[j]));
        AssertEntries(expected, "pivotedR", count, qr.A.Columns, qr.R, 1e-13 * Scale(data));
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void Rank_MatchesSciPy(string name)
    {
        var data = Case(name);
        var expected = Part(data, "qr");
        foreach (bool pivoting in new[] { false, true })
        {
            Assert.Equal((int)Required(expected, "rank"), new QrDecomposition<double>(Read(data, value => value), pivoting: pivoting).Rank);
            Assert.Equal((int)Required(expected, "rankSingle"), new QrDecomposition<float>(Read(data, value => (float)value), pivoting: pivoting).Rank);
        }
    }

    [Theory]
    [MemberData(nameof(CasesWithOptions))]
    public void Factors_AreOrthogonalTriangularAndGiveTheMatrix(string name, bool full, bool pivoting)
    {
        var data = Case(name);
        CheckFactors(new QrDecomposition<double>(Read(data, value => value), full, pivoting), full, value => value, 1e-14, Scale(data));
        CheckFactors(new QrDecomposition<float>(Read(data, value => (float)value), full, pivoting), full, value => value, 1e-6, Scale(data));
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void Solve_WithPivoting_MatchesNumPyLeastSquares(string name)
    {
        var data = Case(name);
        var qr = new QrDecomposition<double>(Read(data, value => value), pivoting: true);
        var solution = qr.Solve(new Vector<double>(Numbers(data, "rightHandSide")));
        Assert.Equal(qr.A.Columns, solution.Length);
        if (Required(data, "leastSquares").Type == JTokenType.Null)
        {
            // The generator stores no solution when the condition number is 1e11 or more.
            Assert.Equal("badly_scaled", name);
            return;
        }

        AssertSolution(data, solution);
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void Solve_WithoutPivoting_SolvesOrRefuses(string name)
    {
        var data = Case(name);
        var qr = new QrDecomposition<double>(Read(data, value => value));
        var right = new Vector<double>(Numbers(data, "rightHandSide"));
        if ((int)Required(data, "rank") < qr.A.Columns)
        {
            Assert.Throws<MatrixFactorizationException>(() => qr.Solve(right));
        }
        else if (name != "badly_scaled")
        {
            AssertSolution(data, qr.Solve(right));
        }
    }

    [Fact]
    public void RelativeTolerance_DecidesTheRank()
    {
        var matrix = new Matrix<double>(new[,] { { 1.0, 0.0 }, { 0.0, 1e-3 } });

        Assert.Equal(2, new QrDecomposition<double>(matrix).Rank);
        Assert.Equal(1, new QrDecomposition<double>(matrix, relativeTolerance: 1e-2).Rank);
        Assert.Throws<MatrixFactorizationException>(
            () => new QrDecomposition<double>(matrix, relativeTolerance: 1e-2).Solve(new Vector<double>(2)));
        Assert.Throws<ArgumentOutOfRangeException>(() => new QrDecomposition<double>(matrix, relativeTolerance: -1.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new QrDecomposition<double>(matrix, relativeTolerance: double.NaN));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void InputIsNotModified(bool pivoting)
    {
        var matrix = Read(Case("tall"), value => value);
        var before = matrix.Clone();

        new QrDecomposition<double>(matrix, pivoting: pivoting).Solve(new Vector<double>(matrix.Rows));

        for (int i = 0; i < matrix.Rows; i++)
        {
            for (int j = 0; j < matrix.Columns; j++)
            {
                Assert.Equal(before[i, j], matrix[i, j]);
            }
        }
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.NegativeInfinity)]
    public void NonFiniteInput_Throws(double value)
    {
        var matrix = new Matrix<double>(3, 2);
        matrix[1, 1] = value;

        Assert.Throws<ArgumentException>(() => new QrDecomposition<double>(matrix));
    }

    [Fact]
    public void Solve_WithTheWrongLength_Throws()
        => Assert.Throws<ArgumentException>(
            () => new QrDecomposition<double>(Read(Case("tall"), value => value)).Solve(new Vector<double>(3)));

    /// <summary>Larger than one block of reflections, with columns that depend on each other.</summary>
    [Theory]
    [InlineData(90, 70, 70)]
    [InlineData(90, 70, 41)]
    [InlineData(70, 90, 70)]
    [InlineData(70, 90, 33)]
    public void SeveralBlocks_GiveTheMatrixAndItsRank(int rows, int columns, int rank)
    {
        var random = new Random(rows + columns + rank);
        var left = new double[rows, rank];
        var right = new double[rank, columns];
        for (int k = 0; k < rank; k++)
        {
            for (int i = 0; i < rows; i++) left[i, k] = random.NextDouble() - 0.5;
            for (int j = 0; j < columns; j++) right[k, j] = random.NextDouble() - 0.5;
        }

        var matrix = new Matrix<double>(left).Multiply(new Matrix<double>(right));
        foreach (bool pivoting in new[] { false, true })
        {
            var qr = new QrDecomposition<double>(matrix, pivoting: pivoting);
            Assert.Equal(rank, qr.Rank);
            CheckFactors(qr, false, value => value, 1e-13, 1.0);
        }
    }

    private static void CheckFactors<T>(
        QrDecomposition<T> qr, bool full, Func<T, double> read, double tolerance, double scale)
    {
        int m = qr.A.Rows;
        int n = qr.A.Columns;
        int count = full ? m : Math.Min(m, n);
        Assert.Equal((m, count), (qr.Q.Rows, qr.Q.Columns));
        Assert.Equal((count, n), (qr.R.Rows, qr.R.Columns));

        for (int i = 0; i < count; i++)
        {
            for (int j = 0; j < Math.Min(i, n); j++)
            {
                Assert.Equal(0.0, read(qr.R[i, j]));
            }

            for (int j = 0; j <= i; j++)
            {
                double dot = Enumerable.Range(0, m).Sum(row => read(qr.Q[row, i]) * read(qr.Q[row, j]));
                Assert.InRange(dot, (i == j ? 1.0 : 0.0) - tolerance, (i == j ? 1.0 : 0.0) + tolerance);
            }
        }

        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                double sum = Enumerable.Range(0, count).Sum(k => read(qr.Q[i, k]) * read(qr.R[k, j]));
                double entry = read(qr.A[i, qr.Permutation[j]]);
                Assert.InRange(sum, entry - tolerance * scale, entry + tolerance * scale);
            }
        }
    }

    private static void AssertSolution(JObject data, Vector<double> solution)
    {
        var expected = Numbers(data, "leastSquares");
        double norm = Math.Sqrt(expected.Sum(value => value * value));
        double tolerance = 1e-14 * Condition(data) * norm + 1e-300;
        Assert.Equal(expected.Length, solution.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.InRange(solution[i], expected[i] - tolerance, expected[i] + tolerance);
        }
    }

    private static void AssertEntries(
        JObject expected, string field, int rows, int columns, Matrix<double> actual, double tolerance)
    {
        var values = Numbers(expected, field);
        Assert.Equal((rows, columns), (actual.Rows, actual.Columns));
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < columns; j++)
            {
                double entry = values[i * columns + j];
                Assert.InRange(actual[i, j], entry - tolerance, entry + tolerance);
            }
        }
    }

    private static double Scale(JObject data)
    {
        double largest = Numbers(data, "singularValues")[0];
        return largest == 0.0 ? 1.0 : largest;
    }

    /// <summary>The ratio of the largest singular value to the smallest one that is not zero.</summary>
    private static double Condition(JObject data)
    {
        int rank = (int)Required(data, "rank");
        var singular = Numbers(data, "singularValues");
        return rank == 0 ? 1.0 : singular[0] / singular[rank - 1];
    }

    private static Matrix<T> Read<T>(JObject data, Func<double, T> convert)
    {
        int rows = (int)Required(data, "rows");
        int columns = (int)Required(data, "columns");
        var values = Numbers(data, "values");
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

    private static JObject Case(string name) => Part(Part(Reference.Value, "matrices"), name);

    private static JObject Part(JObject data, string field)
        => Required(data, field) as JObject ?? throw new InvalidDataException($"The fixture entry '{field}' is not an object.");

    private static JToken Required(JObject data, string field)
        => data[field] ?? throw new InvalidDataException($"The fixture has no '{field}'.");

    private static double[] Numbers(JObject data, string field)
        => Required(data, field).Select(value => (double)value).ToArray();
}
