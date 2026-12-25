using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Regression;

/// <summary>The kernels on flat arrays against their definitions, written out directly.</summary>
public class FlatKernelTests
{
    private static double[] Draw(int count, int seed)
    {
        var random = new Random(seed);
        var values = new double[count];
        for (int i = 0; i < count; i++) values[i] = (random.NextDouble() * 4) - 2;
        return values;
    }

    private static void Same(double expected, double actual, double tolerance = 1e-9)
        => Assert.True(Math.Abs(expected - actual) <= tolerance * Math.Max(1, Math.Abs(expected)), $"expected {expected:R}, got {actual:R}");

    [Fact]
    public void ALocalFitFindsAPlaneAndReportsWhatItCannotSolve()
    {
        double[] x = Draw(40 * 2, 7), query = { 0.3, -0.2, 1, 1 };
        var y = Enumerable.Range(0, 40).Select(i => 2 + (3 * x[i * 2]) - x[(i * 2) + 1]).ToArray();
        var (coefficients, outcomes) = LocalLinearFit.Solve(query, x, y, 2, 0, 30, 1e-6, 1e-15);
        for (int row = 0; row < 2; row++)
        {
            Assert.Equal(LocalLinearFit.Outcome.Solved, outcomes[row]);
            Same(2, coefficients[row * 3]);
            Same(3, coefficients[(row * 3) + 1]);
            Same(-1, coefficients[(row * 3) + 2]);
        }

        Assert.Equal(LocalLinearFit.Outcome.NoWeight, LocalLinearFit.Solve(new[] { 90.0, 90 }, x, y, 2, 0.5, 30, 1e-6, 1e-15).Outcomes[0]);
        Assert.Equal(LocalLinearFit.Outcome.Singular, LocalLinearFit.Solve(new[] { 0.0, 0 }, new double[80], y, 2, 1, 30, 1e-6, 1e-15).Outcomes[0]);
    }

    [Fact]
    public void ALocalFitWeighsNearRowsMore()
    {
        // The rows at distance 1/2 weigh (1 - 1/8)^3 = 343/512, the row at the query 1; equal weights would give 1/3.
        var (coefficients, outcomes) = LocalLinearFit.Solve(new[] { 0.0 }, new[] { -0.5, 0, 0.5 }, new[] { 1.0, 0, 0 }, 1, 1, 3, 1e-6, 1e-15);
        Assert.Equal(LocalLinearFit.Outcome.Solved, outcomes[0]);
        Same(343.0 / 1198, coefficients[0]);
        Same(-1, coefficients[1]);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void PerceptronGradientsMatchFiniteDifferences(bool rectifiedOutput)
    {
        const int rows = 6, columns = 5;
        double[] x = Draw(10 * columns, 8), y = Draw(10, 9);
        var weights = new List<Matrix<double>> { Fill(7, columns, 10), Fill(4, 7, 11), Fill(1, 4, 12) };
        var biases = new List<Vector<double>> { new(Draw(7, 13)), new(Draw(4, 14)), new(new[] { 1.5 }) };
        var kernel = new PerceptronGradients(x, y, rectifiedHidden: true, rectifiedOutput, errorScale: 2);
        double Evaluate(out List<Matrix<double>> weightGradients, out List<Vector<double>> biasGradients)
        {
            weightGradients = weights.ConvertAll(w => new Matrix<double>(w.Rows, w.Columns));
            biasGradients = biases.ConvertAll(b => new Vector<double>(b.Length));
            return rows * kernel.Compute(3, rows, weights, biases, weightGradients, biasGradients);
        }

        Evaluate(out var byWeight, out var byBias);
        const double step = 1e-6;
        for (int layer = 0; layer < 3; layer++)
        {
            for (int o = 0; o < weights[layer].Rows; o++)
            {
                for (int i = 0; i < weights[layer].Columns; i++)
                {
                    double value = weights[layer][o, i];
                    weights[layer][o, i] = value + step;
                    double above = Evaluate(out _, out _);
                    weights[layer][o, i] = value - step;
                    double below = Evaluate(out _, out _);
                    weights[layer][o, i] = value;
                    Same((above - below) / (2 * step), byWeight[layer][o, i], 1e-6);
                }

                double bias = biases[layer][o];
                biases[layer][o] = bias + step;
                double upper = Evaluate(out _, out _);
                biases[layer][o] = bias - step;
                double lower = Evaluate(out _, out _);
                biases[layer][o] = bias;
                Same((upper - lower) / (2 * step), byBias[layer][o], 1e-6);
            }
        }
    }

    private static Matrix<double> Fill(int rows, int columns, int seed)
    {
        var values = Draw(rows * columns, seed);
        var matrix = new Matrix<double>(rows, columns);
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < columns; c++) matrix[r, c] = values[(r * columns) + c];
        return matrix;
    }
}
