using System.Threading.Tasks;
using System;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Regression;

/// <summary>
/// Issue #2925: with OptimizeHyperparameters the GP must not collapse the length scale (every prediction was 0), the
/// weights must be solved with the optimized kernel, and the fitted hyperparameters must survive Serialize/Deserialize.
/// </summary>
public class GaussianProcessRegressionHyperparameterTests
{
    private static (Matrix<double> X, Vector<double> Y) Data()
    {
        var rng = new Random(31);
        var x = new Matrix<double>(240, 4);
        var y = new Vector<double>(240);
        for (int i = 0; i < 240; i++)
        {
            for (int j = 0; j < 4; j++) x[i, j] = rng.NextDouble() * 10 - 5;
            y[i] = 2 * x[i, 0] - x[i, 1] + 0.5 * x[i, 2] * x[i, 3] + rng.NextDouble();
        }

        return (x, y);
    }

    private static Matrix<double> Queries() => new Matrix<double>(new double[,]
    {
        { 1, -2, 0.5, 3 },
        { 0, 0, 0, 0 },
        { -3, 2, 1, -1 },
    });

    [Fact(Timeout = 300000)]
    public async Task OptimizeHyperparameters_PredictsCloseToTruth()
    {
        await Task.Yield();
        var (x, y) = Data();
        var options = new GaussianProcessRegressionOptions { OptimizeHyperparameters = true };
        var gp = new GaussianProcessRegression<double>(options);
        gp.Train(x, y);
        var predictions = gp.Predict(Queries());

        // truth (noise mean 0.5): 5.25, 0.5, -8.0; scikit-learn (C * RBF + WhiteKernel): 5.32, 0.49, -8.03
        Assert.Equal(5.25, predictions[0], 0.75);
        Assert.Equal(0.5, predictions[1], 0.75);
        Assert.Equal(-8.0, predictions[2], 0.75);
        Assert.True(options.LengthScale > 1.0, $"length scale collapsed to {options.LengthScale}");
    }

    [Fact(Timeout = 300000)]
    public async Task OptimizeHyperparameters_PredictsBetterThanStartingHyperparameters()
    {
        await Task.Yield();
        var (x, y) = Data();
        var fixedGp = new GaussianProcessRegression<double>(new GaussianProcessRegressionOptions());
        fixedGp.Train(x, y);
        var optimizedGp = new GaussianProcessRegression<double>(new GaussianProcessRegressionOptions { OptimizeHyperparameters = true });
        optimizedGp.Train(x, y);

        var truth = new[] { 5.25, 0.5, -8.0 };
        var fixedPred = fixedGp.Predict(Queries());
        var optimizedPred = optimizedGp.Predict(Queries());
        double fixedError = 0, optimizedError = 0;
        for (int i = 0; i < 3; i++)
        {
            fixedError += Math.Abs(fixedPred[i] - truth[i]);
            optimizedError += Math.Abs(optimizedPred[i] - truth[i]);
        }

        Assert.True(optimizedError < fixedError, $"optimized error {optimizedError} vs fixed {fixedError}");
    }

    [Fact(Timeout = 300000)]
    public async Task FittedHyperparameters_SurviveSerializeDeserialize()
    {
        await Task.Yield();
        var (x, y) = Data();
        var gp = new GaussianProcessRegression<double>(new GaussianProcessRegressionOptions { OptimizeHyperparameters = true });
        gp.Train(x, y);
        var expected = gp.Predict(Queries());

        var restored = new GaussianProcessRegression<double>();
        restored.Deserialize(gp.Serialize());
        var actual = restored.Predict(Queries());

        for (int i = 0; i < 3; i++)
        {
            Assert.Equal(expected[i], actual[i], 8);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task LogLikelihood_UsesTheFullLogDeterminant()
    {
        await Task.Yield();
        var gp = new GaussianProcessRegression<double>(new GaussianProcessRegressionOptions());
        var method = typeof(GaussianProcessRegression<double>).GetMethod(
            "ComputeLogLikelihood", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic);
        Assert.NotNull(method);
        var k = new Matrix<double>(new double[,] { { 2, 1 }, { 1, 2 } });
        var y = new Vector<double>(new[] { 1.0, 0.0 });

        // log N(y; 0, K) = -y^T K^-1 y / 2 - log det K / 2 - n log(2 pi) / 2, with det K = 3 and y^T K^-1 y = 2/3.
        double expected = -1.0 / 3.0 - 0.5 * Math.Log(3.0) - Math.Log(2 * Math.PI);
        double actual = Convert.ToDouble(method?.Invoke(gp, new object[] { k, y }));
        Assert.Equal(expected, actual, 10);
    }
}
