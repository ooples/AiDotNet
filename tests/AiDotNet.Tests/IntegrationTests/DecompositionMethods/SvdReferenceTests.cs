using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AiDotNet.DecompositionMethods.MatrixDecomposition;
using AiDotNet.Enums.AlgorithmTypes;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.DecompositionMethods;

/// <summary>
/// Compares <see cref="SvdDecomposition{T}"/> with NumPy on the matrices written by
/// <c>scripts/reference-fixtures/decompositions.py</c>.
/// </summary>
/// <remarks>
/// A product of factors that equals A does not show a wrong decomposition: rotations with the wrong
/// angle keep the product. So the values, the rank and the orthogonality are checked as well.
/// </remarks>
public class SvdReferenceTests
{
    private const double DoubleTolerance = 1e-12;
    private const double SingleTolerance = 2e-6;

    private static readonly Lazy<JObject> Reference = new(() => JObject.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "IntegrationTests", "DecompositionMethods", "ReferenceData", "decompositions.json"))));

    private static readonly SvdAlgorithmType[] Algorithms =
    {
        SvdAlgorithmType.GolubReinsch,
        SvdAlgorithmType.Jacobi,
        SvdAlgorithmType.Randomized,
        SvdAlgorithmType.PowerIteration,
        SvdAlgorithmType.TruncatedSVD,
        SvdAlgorithmType.DividedAndConquer,
    };

    private static readonly string[] Names =
    {
        "tall", "wide", "square", "zero_first_column", "zero_middle_column", "zero_last_column",
        "zero_first_row_and_column", "zero_on_bidiagonal", "strictly_upper", "shift", "rank_two",
        "rank_three_tall", "ones", "zeros", "one_by_one", "one_row", "one_column", "repeated_values",
        "badly_scaled", "tiny", "huge", "hilbert",
    };

    public static IEnumerable<object[]> Cases()
        => Algorithms.SelectMany(algorithm => Names.Select(name => new object[] { name, algorithm }));

    [Fact]
    public void EveryReferenceMatrixIsTested()
    {
        var stored = Case(null).Properties().Select(property => property.Name).OrderBy(name => name, StringComparer.Ordinal);
        Assert.Equal(Names.OrderBy(name => name, StringComparer.Ordinal), stored);
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void Double_MatchesNumPy(string name, SvdAlgorithmType algorithm)
        => Check(name, algorithm, value => value, value => value, "rank", DoubleTolerance);

    [Theory]
    [MemberData(nameof(Cases))]
    public void Single_MatchesNumPy(string name, SvdAlgorithmType algorithm)
        => Check(name, algorithm, value => (float)value, value => value, "rankSingle", SingleTolerance);

    [Theory]
    [MemberData(nameof(Cases))]
    public void Solve_MatchesNumPyLeastSquares(string name, SvdAlgorithmType algorithm)
    {
        var data = Case(name);
        var solution = new SvdDecomposition<double>(Read(data, value => value), algorithm)
            .Solve(new Vector<double>(Numbers(data, "rightHandSide")));

        Assert.Equal((int)Required(data, "columns"), solution.Length);
        if (Required(data, "leastSquares").Type == JTokenType.Null)
        {
            // The generator stores no solution when the condition number is 1e11 or more.
            Assert.Equal("badly_scaled", name);
            return;
        }

        var expected = Numbers(data, "leastSquares");
        var singular = Numbers(data, "singularValues");
        int rank = (int)Required(data, "rank");

        // Least squares amplifies rounding by the condition number of the part that is kept.
        double condition = rank == 0 ? 1.0 : singular[0] / singular[rank - 1];
        double norm = Math.Sqrt(expected.Sum(value => value * value));
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.InRange(solution[i], expected[i] - 1e-14 * condition * norm - 1e-300, expected[i] + 1e-14 * condition * norm + 1e-300);
        }
    }

    [Theory]
    [MemberData(nameof(AlgorithmCases))]
    public void InputIsNotModified(SvdAlgorithmType algorithm)
    {
        var matrix = Read(Case("tall"), value => value);
        var before = matrix.Clone();

        _ = new SvdDecomposition<double>(matrix, algorithm);

        for (int i = 0; i < matrix.Rows; i++)
        {
            for (int j = 0; j < matrix.Columns; j++)
            {
                Assert.Equal(before[i, j], matrix[i, j]);
            }
        }
    }

    [Theory]
    [InlineData(4, 3)]
    [InlineData(3, 4)]
    public void RandomizedZeroMatrix_HasThinOrthonormalFactors(int rows, int columns)
    {
        var svd = new SvdDecomposition<double>(new Matrix<double>(rows, columns), SvdAlgorithmType.Randomized);
        int k = Math.Min(rows, columns);
        Assert.Equal((rows, k, k, k, columns), (svd.U.Rows, svd.U.Columns, svd.S.Length, svd.Vt.Rows, svd.Vt.Columns));
        for (int i = 0; i < k; i++)
        {
            Assert.Equal(0.0, svd.S[i]);
            for (int j = 0; j < k; j++)
            {
                double expected = i == j ? 1.0 : 0.0;
                Assert.Equal(expected, Enumerable.Range(0, rows).Sum(r => svd.U[r, i] * svd.U[r, j]), 12);
                Assert.Equal(expected, Enumerable.Range(0, columns).Sum(c => svd.Vt[i, c] * svd.Vt[j, c]), 12);
            }
        }
    }

    [Theory]
    [InlineData(2, 2, 1e-160)]
    [InlineData(4, 2, 1e-160)]
    [InlineData(2, 4, 1e-200)]
    [InlineData(4, 2, 1e-310)]
    public void RandomizedSvd_PreservesTinyTrailingDirections(int rows, int columns, double tiny)
    {
        var matrix = new Matrix<double>(rows, columns);
        matrix[0, 0] = 1;
        matrix[1, 1] = tiny;
        if (rows > 2) matrix[2, 1] = 2 * tiny;
        if (columns > 2) matrix[1, 2] = 2 * tiny;
        var svd = new SvdDecomposition<double>(matrix, SvdAlgorithmType.Randomized);

        Assert.Equal((rows, 2, 2, 2, columns), (svd.U.Rows, svd.U.Columns, svd.S.Length, svd.Vt.Rows, svd.Vt.Columns));
        AssertOrthonormal(2, rows, (r, c) => svd.U[r, c], DoubleTolerance);
        AssertOrthonormal(2, columns, (r, c) => svd.Vt[c, r], DoubleTolerance);
        Assert.Equal(1, svd.S[0], 12);
        // A tolerance relative to the largest value would accept losing the entire small direction.
        double expected = rows == columns ? 1 : Math.Sqrt(5);
        Assert.InRange(Math.Abs(svd.S[1] / tiny - expected), 0, DoubleTolerance);
        for (int i = 1; i < rows; i++)
        for (int j = 1; j < columns; j++)
        {
            double reconstructed = svd.U[i, 0] * svd.S[0] * svd.Vt[0, j] + svd.U[i, 1] * svd.S[1] * svd.Vt[1, j];
            Assert.InRange(Math.Abs((reconstructed - matrix[i, j]) / tiny), 0, DoubleTolerance);
        }
    }

    [Theory]
    [InlineData(1e-310)]
    [InlineData(-1e-310)]
    [InlineData(double.Epsilon)]
    public void RandomizedSvd_PreservesSubnormalValues(double value)
    {
        var matrix = new Matrix<double>(1, 1);
        matrix[0, 0] = value;
        var svd = new SvdDecomposition<double>(matrix, SvdAlgorithmType.Randomized);
        Assert.True(svd.S[0] > 0);
        Assert.InRange(Math.Abs(Math.Abs(value) - svd.S[0]), 0.0, double.Epsilon);
        Assert.InRange(Math.Abs(value - svd.U[0, 0] * svd.S[0] * svd.Vt[0, 0]), 0.0, double.Epsilon);
    }

    [Fact]
    public void Solve_WithTheWrongLength_Throws()
    {
        var svd = new SvdDecomposition<double>(Read(Case("tall"), value => value));

        Assert.Throws<ArgumentException>(() => svd.Solve(new Vector<double>(3)));
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void NonFiniteInput_Throws(double value)
    {
        var matrix = new Matrix<double>(3, 2);
        matrix[1, 1] = value;

        Assert.Throws<ArgumentException>(() => new SvdDecomposition<double>(matrix));
        Assert.Throws<ArgumentException>(() => new SvdDecomposition<double>(matrix, SvdAlgorithmType.Randomized));
    }

    public static IEnumerable<object[]> AlgorithmCases() => Algorithms.Select(algorithm => new object[] { algorithm });

    private static void Check<T>(
        string name, SvdAlgorithmType algorithm, Func<double, T> convert, Func<T, double> read, string rankField, double tolerance)
    {
        var data = Case(name);
        var matrix = Read(data, convert);
        var svd = new SvdDecomposition<T>(matrix, algorithm);
        var expected = Numbers(data, "singularValues");
        double scale = expected[0] == 0.0 ? 1.0 : expected[0];

        Assert.Equal(expected.Length, svd.S.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.InRange(read(svd.S[i]), expected[i] - tolerance * scale, expected[i] + tolerance * scale);
            Assert.True(i == 0 || read(svd.S[i]) <= read(svd.S[i - 1]), "The singular values are not in descending order.");
        }

        Assert.Equal((int)Required(data, rankField), svd.Rank);

        AssertOrthonormal(svd.U.Columns, svd.U.Rows, (row, column) => read(svd.U[row, column]), tolerance);
        AssertOrthonormal(svd.Vt.Rows, svd.Vt.Columns, (row, column) => read(svd.Vt[column, row]), tolerance);

        for (int i = 0; i < matrix.Rows; i++)
        {
            for (int j = 0; j < matrix.Columns; j++)
            {
                double sum = 0.0;
                for (int k = 0; k < expected.Length; k++)
                {
                    sum += read(svd.U[i, k]) * read(svd.S[k]) * read(svd.Vt[k, j]);
                }

                double entry = read(matrix[i, j]);
                Assert.InRange(sum, entry - tolerance * scale, entry + tolerance * scale);
            }
        }
    }

    private static void AssertOrthonormal(int count, int length, Func<int, int, double> entry, double tolerance)
    {
        for (int i = 0; i < count; i++)
        {
            for (int j = 0; j <= i; j++)
            {
                double dot = 0.0;
                for (int row = 0; row < length; row++)
                {
                    dot += entry(row, i) * entry(row, j);
                }

                double expected = i == j ? 1.0 : 0.0;
                Assert.InRange(dot, expected - tolerance, expected + tolerance);
            }
        }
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

    private static JObject Case(string? name)
    {
        var token = Required(Reference.Value, "matrices");
        return (name is null ? token : Required((JObject)token, name)) as JObject
            ?? throw new InvalidDataException($"The fixture entry '{name}' is not an object.");
    }

    private static JToken Required(JObject data, string field)
        => data[field] ?? throw new InvalidDataException($"The fixture has no '{field}'.");

    private static double[] Numbers(JObject data, string field)
        => Required(data, field).Select(value => (double)value).ToArray();
}
