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
    [Fact]
    public void Lasso_WithIntercept_MatchesScikitLearn()
    {
        var optimizer = Optimizer(iterations: 1000);
        optimizer.SetModel(new LinearVectorModel(4));

        optimizer.Optimize(Data(4));

        var solution = optimizer.SplitVariable;
        Assert.Equal(5, solution.Length);
        Assert.Equal(0.5773268207425087, solution[0], 6);
        Assert.Equal(-0.4996149244710946, solution[1], 6);
        Assert.Equal(0.0, solution[2]);
        Assert.Equal(0.19163848181509616, solution[3], 6);
        Assert.Equal(5.130248209577646, solution[4], 6);
    }

    [Fact]
    public void ModelThatIsNotLinearInTheFeatures_IsRefusedWithTheCounts()
    {
        var optimizer = Optimizer(iterations: 5);
        optimizer.SetModel(new LinearVectorModel(4));

        var error = Assert.Throws<ArgumentException>(() => optimizer.Optimize(Data(2)));

        Assert.Contains("needs 2 or 3 parameters, but it has 5", error.Message);
    }

    // A fixed rho: the adaptive one changes the problem the split variable solves on the way.
    private static ADMMOptimizer<double, Matrix<double>, Vector<double>> Optimizer(int iterations) => new(
        null, new ADMMOptimizerOptions<double, Matrix<double>, Vector<double>>
        {
            Rho = 1.0,
            UseAdaptiveRho = false,
            UseEarlyStopping = false,
            MaxIterations = iterations,
            Seed = 17,
            Regularization = new L1Regularization<double, Matrix<double>, Vector<double>>(new RegularizationOptions { Strength = 1.5 }),
        });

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
