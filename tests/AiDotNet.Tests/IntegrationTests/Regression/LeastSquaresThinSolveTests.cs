using System;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Regression;

/// <summary>
/// Ordinary least squares solves the tall design through a thin QR factorization and the SVD of the small R
/// factor (#2952): the full SVD it replaced built an m x m left factor, which cost O(m^2) memory and O(d m^3) time
/// (18.5 GB and 10 s for a 4,000 x 20 fit).
/// </summary>
public class LeastSquaresThinSolveTests
{
    private static (Matrix<double> X, Vector<double> Y, double[] Weights) Problem(int rows, int columns, int seed, double noise)
    {
        var random = new Random(seed);
        var x = new Matrix<double>(rows, columns);
        var y = new Vector<double>(rows);
        var weights = new double[columns];
        for (int j = 0; j < columns; j++) weights[j] = random.NextDouble() * 4.0 - 2.0;
        for (int i = 0; i < rows; i++)
        {
            double sum = 0.5;
            for (int j = 0; j < columns; j++)
            {
                double value = random.NextDouble() * 2.0 - 1.0;
                x[i, j] = value;
                sum += weights[j] * value;
            }

            y[i] = sum + noise * (random.NextDouble() - 0.5);
        }

        return (x, y, weights);
    }

    /// <summary>The normal-equation solution [intercept, coefficients...] by Gaussian elimination, for comparison.</summary>
    private static double[] NormalEquations(Matrix<double> x, Vector<double> y)
    {
        int n = x.Rows, d = x.Columns + 1;
        var a = new double[d, d + 1];
        for (int i = 0; i < n; i++)
        {
            for (int p = 0; p < d; p++)
            {
                double xp = p == 0 ? 1.0 : x[i, p - 1];
                for (int q = 0; q < d; q++) a[p, q] += xp * (q == 0 ? 1.0 : x[i, q - 1]);
                a[p, d] += xp * y[i];
            }
        }

        for (int k = 0; k < d; k++)
        {
            int pivot = k;
            for (int r = k + 1; r < d; r++) if (Math.Abs(a[r, k]) > Math.Abs(a[pivot, k])) pivot = r;
            for (int c = 0; c <= d; c++) (a[k, c], a[pivot, c]) = (a[pivot, c], a[k, c]);
            for (int r = 0; r < d; r++)
            {
                if (r == k) continue;
                double f = a[r, k] / a[k, k];
                for (int c = k; c <= d; c++) a[r, c] -= f * a[k, c];
            }
        }

        var solution = new double[d];
        for (int k = 0; k < d; k++) solution[k] = a[k, d] / a[k, k];
        return solution;
    }

    [Fact]
    public void Tall_fit_matches_the_normal_equation_solution()
    {
        var (x, y, _) = Problem(3000, 20, seed: 7, noise: 0.3);
        var model = new MultipleRegression<double>();
        model.Train(x, y);

        var expected = NormalEquations(x, y);
        Assert.Equal(expected[0], model.Intercept, 9);
        for (int j = 0; j < 20; j++) Assert.Equal(expected[j + 1], model.Coefficients[j], 9);
    }

    [Fact]
    public void Collinear_columns_still_get_the_minimum_norm_split()
    {
        // y = 1 + 3 x1 + 2 x3 with x2 a copy of x1: every split of the 3 between x1 and x2 fits exactly, and the
        // pseudo-inverse (minimum-norm) answer gives each half.
        var random = new Random(3);
        const int rows = 400;
        var x = new Matrix<double>(rows, 3);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            double x1 = random.NextDouble() * 2.0 - 1.0, x3 = random.NextDouble() * 2.0 - 1.0;
            x[i, 0] = x1;
            x[i, 1] = x1;
            x[i, 2] = x3;
            y[i] = 1.0 + 3.0 * x1 + 2.0 * x3;
        }

        var model = new MultipleRegression<double>();
        model.Train(x, y);

        Assert.Equal(1.0, model.Intercept, 8);
        Assert.Equal(1.5, model.Coefficients[0], 8);
        Assert.Equal(1.5, model.Coefficients[1], 8);
        Assert.Equal(2.0, model.Coefficients[2], 8);
    }

    [Fact]
    public void Wide_design_keeps_the_exact_minimum_norm_solution()
    {
        // Fewer rows than columns takes the full SVD (no QR); the fit still interpolates the data.
        var (x, y, _) = Problem(6, 10, seed: 11, noise: 0.0);
        var model = new MultipleRegression<double>();
        model.Train(x, y);

        var predictions = model.Predict(x);
        for (int i = 0; i < 6; i++) Assert.Equal(y[i], predictions[i], 8);
    }

    [Fact]
    public void Householder_bidiagonalization_still_reconstructs_the_matrix()
    {
        // The reflectors are applied as rank-1 updates instead of dense (m - k) x (m - k) matrices.
        var (x, _, _) = Problem(120, 6, seed: 13, noise: 0.0);
        var decomposition = new AiDotNet.DecompositionMethods.MatrixDecomposition.BidiagonalDecomposition<double>(x);
        var (u, b, v) = decomposition.GetFactors();

        var rebuilt = u.Multiply(b).Multiply(v.Transpose());
        for (int i = 0; i < x.Rows; i++)
            for (int j = 0; j < x.Columns; j++) Assert.Equal(x[i, j], rebuilt[i, j], 10);

        var identity = u.Transpose().Multiply(u);
        for (int i = 0; i < u.Columns; i++)
            for (int j = 0; j < u.Columns; j++) Assert.Equal(i == j ? 1.0 : 0.0, identity[i, j], 10);

        // Bidiagonal: nothing below the diagonal or above the superdiagonal.
        for (int i = 0; i < b.Rows; i++)
            for (int j = 0; j < b.Columns; j++)
                if (j < i || j > i + 1) Assert.Equal(0.0, b[i, j], 10);
    }

#if NET8_0_OR_GREATER
    [Fact]
    public void Tall_bidiagonalization_does_not_form_dense_reflectors()
    {
        // 1,500 x 10: the full m x m U is 18 MB and is kept; forming each (m - k) x (m - k) reflector and its product
        // cost ~5 more of those per column (over 900 MB for this matrix).
        var (x, _, _) = Problem(1500, 10, seed: 17, noise: 0.0);
        _ = new AiDotNet.DecompositionMethods.MatrixDecomposition.BidiagonalDecomposition<double>(Problem(40, 10, seed: 1, noise: 0.0).X);

        long before = GC.GetTotalAllocatedBytes(precise: true);
        _ = new AiDotNet.DecompositionMethods.MatrixDecomposition.BidiagonalDecomposition<double>(x);
        long bytes = GC.GetTotalAllocatedBytes(precise: true) - before;

        Assert.True(bytes < 600L * 1024 * 1024, $"Bidiagonalizing 1,500 x 10 allocated {bytes / 1048576.0:F0} MB.");
    }
#endif

#if NET8_0_OR_GREATER
    [Fact]
    public void Fit_memory_is_linear_in_the_rows()
    {
        // The full SVD allocated 1.19 GB at 1,000 rows and 18.5 GB at 4,000 (4x per doubling). The thin solve holds
        // a few copies of the 10,000 x 21 design (1.7 MB each).
        var (small, smallY, _) = Problem(1000, 20, seed: 5, noise: 0.1);
        var (large, largeY, _) = Problem(10000, 20, seed: 5, noise: 0.1);
        new MultipleRegression<double>().Train(small, smallY); // JIT and statics

        long smallBytes = AllocatedBy(() => new MultipleRegression<double>().Train(small, smallY));
        long largeBytes = AllocatedBy(() => new MultipleRegression<double>().Train(large, largeY));

        Assert.True(largeBytes < 96L * 1024 * 1024, $"A 10,000 x 20 fit allocated {largeBytes / 1048576.0:F1} MB.");
        // 10x the rows: linear growth is 10x; the full SVD grew 100x.
        Assert.True(largeBytes < 20L * Math.Max(smallBytes, 1L << 20),
            $"Allocation grew from {smallBytes / 1048576.0:F2} MB to {largeBytes / 1048576.0:F2} MB for 10x the rows.");
    }

    private static long AllocatedBy(Action action)
    {
        long before = GC.GetAllocatedBytesForCurrentThread();
        action();
        return GC.GetAllocatedBytesForCurrentThread() - before;
    }
#endif
}
