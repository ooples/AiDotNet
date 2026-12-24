using AiDotNet.Models;
using AiDotNet.Models.Inputs;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Regularization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.MetaLearning;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

/// <summary>ADMM on a linear model with an intercept, which carries no penalty.</summary>
public class AdmmInterceptReferenceTests
{
    private const int Rows = 24;

    /// <summary>
    /// The lasso of scikit-learn 1.10.0 on the same data, from tools/reference-data/lasso_intercept_reference.py. Its
    /// alpha is the strength divided by the number of rows, because it averages the squared error.
    /// </summary>
    [Theory]
    [InlineData(100)]
    [InlineData(1000)]
    public void DefaultSettings_ReturnTheLassoOfScikitLearn(int iterations)
        // The default tolerance, 1e-4 per coefficient, leaves an error of that size.
        => MatchesScikitLearn(new ADMMOptimizerOptions<double, Matrix<double>, Vector<double>>(), iterations, 5e-4);

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ATightTolerance_ReturnsTheLassoOfScikitLearn(bool adaptiveRho)
        => MatchesScikitLearn(new ADMMOptimizerOptions<double, Matrix<double>, Vector<double>>
        {
            UseAdaptiveRho = adaptiveRho,
            AbsoluteTolerance = 1e-9,
            UseEarlyStopping = false,
        }, 1000, 1e-6);

    private static void MatchesScikitLearn(
        ADMMOptimizerOptions<double, Matrix<double>, Vector<double>> options, int iterations, double tolerance)
    {
        double[] expected = { 0.5773268207425087, -0.4996149244710946, 0.0, 0.19163848181509616, 5.130248209577646 };
        options.MaxIterations = iterations;
        options.Regularization = Lasso();
        var optimizer = new ADMMOptimizer<double, Matrix<double>, Vector<double>>(null, options);
        optimizer.SetModel(new LinearVectorModel(4));

        var result = optimizer.Optimize(Data(4));

        var solution = Assert.IsType<LinearVectorModel>(result.BestSolution).GetParameters();
        Assert.Equal(expected.Length, solution.Length);
        Assert.Equal(0.0, solution[2]);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(solution[i] - expected[i]) <= tolerance, $"parameter {i}: {solution[i]:R}, scikit-learn {expected[i]:R}");
        Assert.True(result.Iterations < iterations, $"no convergence in {iterations} iterations");
    }

    [Fact]
    public void DefaultPenalty_IsAnL1OfStrengthOneTenth_WithAndWithoutOptions()
    {
        foreach (var optimizer in new[]
                 {
                     new ADMMOptimizer<double, Matrix<double>, Vector<double>>(null),
                     new ADMMOptimizer<double, Matrix<double>, Vector<double>>(
                         null, new ADMMOptimizerOptions<double, Matrix<double>, Vector<double>>()),
                 })
        {
            var penalty = Assert.IsType<L1Regularization<double, Matrix<double>, Vector<double>>>(optimizer.ActiveRegularization);
            Assert.Equal(0.1, penalty.GetOptions().Strength);
            Assert.False(optimizer.RegularizationExplicitlyConfigured);
        }
    }

    [Fact]
    public void ModelThatIsNotLinearInTheFeatures_IsRefusedWithTheCounts()
    {
        var optimizer = new ADMMOptimizer<double, Matrix<double>, Vector<double>>(
            null, new ADMMOptimizerOptions<double, Matrix<double>, Vector<double>> { Regularization = Lasso() });
        optimizer.SetModel(new LinearVectorModel(4));

        var error = Assert.Throws<ArgumentException>(() => optimizer.Optimize(Data(2)));

        Assert.Contains("needs 2 or 3 parameters, but it has 5", error.Message);
    }

    private static L1Regularization<double, Matrix<double>, Vector<double>> Lasso()
        => new(new RegularizationOptions { Strength = 1.5 });

    private static OptimizationInputData<double, Matrix<double>, Vector<double>> Data(int columns)
    {
        var x = new Matrix<double>(Rows, columns);
        var y = new Vector<double>(Rows);
        for (int row = 0; row < Rows; row++)
        {
            var features = new double[4];
            for (int column = 0; column < 4; column++) features[column] = Math.Sin((row + 1.0) * (column + 1.3)) + 0.5 * column;
            for (int column = 0; column < columns; column++) x[row, column] = features[column];
            y[row] = 5.0 + 0.7 * features[0] - 0.6 * features[1] + 0.02 * features[2] + 0.3 * features[3]
                + 0.05 * Math.Sin(5.0 * row);
        }

        return new OptimizationInputData<double, Matrix<double>, Vector<double>>
        {
            XTrain = x, YTrain = y, XValidation = x, YValidation = y, XTest = x, YTest = y,
        };
    }
}
