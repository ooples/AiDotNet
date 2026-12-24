using System;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.Fixtures;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

/// <summary>
/// The linear regressions leave threads to the tensor library, which works on the calling thread when it may use one
/// thread only, as in a browser. Their results must be the same, bit for bit, however many threads there are.
/// </summary>
[Collection(EngineCurrentGlobalStateCollection.Name)]
public class LinearModelThreadCountTests
{
    private static RegressionBase<double> Create(string model) => model switch
    {
        "Multiple" => new MultipleRegression<double>(),
        "Ridge" => new RidgeRegression<double>(new RidgeRegressionOptions<double> { Alpha = 2.0 }),
        "Lasso" => new LassoRegression<double>(new LassoRegressionOptions<double> { Alpha = 0.01 }),
        "ElasticNet" => new ElasticNetRegression<double>(new ElasticNetRegressionOptions<double> { Alpha = 0.01 }),
        "Polynomial" => new PolynomialRegression<double>(),
        "Robust" => new RobustRegression<double>(),
        "Orthogonal" => new OrthogonalRegression<double>(),
        "Poisson" => new PoissonRegression<double>(),
        _ => throw new ArgumentOutOfRangeException(nameof(model), model, "No such model."),
    };

    /// <summary>Data large enough for the matrix products to be shared between threads.</summary>
    private static (Matrix<double> X, Vector<double> Y) Data(int rows, int columns)
    {
        var random = new Random(11);
        var x = new Matrix<double>(rows, columns);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            double sum = 0.0;
            for (int j = 0; j < columns; j++)
            {
                x[i, j] = 2.0 * random.NextDouble() - 1.0;
                sum += x[i, j] / (1 + j);
            }

            y[i] = Math.Round(Math.Exp(1.0 + 0.3 * sum + 0.2 * random.NextDouble()));
        }

        return (x, y);
    }

    [Theory]
    [InlineData("Multiple", 3000, 100)]
    [InlineData("Ridge", 3000, 100)]
    [InlineData("Ridge", 100, 1500)]
    [InlineData("Lasso", 3000, 100)]
    [InlineData("ElasticNet", 3000, 100)]
    [InlineData("Polynomial", 3000, 60)]
    [InlineData("Robust", 1500, 60)]
    [InlineData("Orthogonal", 1500, 60)]
    [InlineData("Poisson", 3000, 60)]
    public void AFit_IsTheSame_WithOneThreadAndWithSeveral(string name, int rows, int columns)
    {
        var (x, y) = Data(rows, columns);
        int previous = CpuParallelSettings.MaxDegreeOfParallelism;
        try
        {
            CpuParallelSettings.MaxDegreeOfParallelism = 1;
            var single = Create(name);
            single.Train(x, y);
            double[] expected = single.Predict(x).ToArray();

            foreach (int threads in new[] { 2, 3, 8 })
            {
                CpuParallelSettings.MaxDegreeOfParallelism = threads;
                var several = Create(name);
                several.Train(x, y);
                Assert.Equal(single.Coefficients.ToArray(), several.Coefficients.ToArray());
                Assert.Equal(single.Intercept, several.Intercept);
                Assert.Equal(expected, several.Predict(x).ToArray());
            }
        }
        finally
        {
            CpuParallelSettings.MaxDegreeOfParallelism = previous;
        }
    }
}
