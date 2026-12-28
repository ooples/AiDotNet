using System.Diagnostics;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Regression;

/// <summary>
/// Verifies that iterative, ensemble, tree, boosting, GA, and SVM regressors honor
/// cooperative <see cref="BuildCancellation"/> promptly during training.
/// </summary>
public class RegressionCancellationTests
{
    private static readonly TimeSpan PromptCancellationLimit = TimeSpan.FromSeconds(2);

    private static (Matrix<double> X, Vector<double> Y) CreateDataset(int rows = 40, int cols = 4)
    {
        var rng = new Random(42);
        var x = new Matrix<double>(rows, cols);
        var y = new Vector<double>(rows);
        for (int r = 0; r < rows; r++)
        {
            double target = 0;
            for (int c = 0; c < cols; c++)
            {
                double val = rng.NextDouble() * 4.0 - 2.0;
                x[r, c] = val;
                target += (c + 1) * val;
            }

            y[r] = target + (rng.NextDouble() - 0.5) * 0.1;
        }

        return (x, y);
    }

    private static async Task AssertPromptCancellationAsync(Func<Task> trainAction)
    {
        using var cts = new CancellationTokenSource();
        cts.Cancel();

        var sw = Stopwatch.StartNew();
        using (BuildCancellation.Enter(cts.Token))
        {
            await Assert.ThrowsAnyAsync<OperationCanceledException>(trainAction);
        }

        sw.Stop();
        Assert.True(sw.Elapsed < PromptCancellationLimit,
            $"Expected cancellation within {PromptCancellationLimit.TotalSeconds}s, but took {sw.Elapsed.TotalMilliseconds:F1}ms.");
    }

    private static void AssertPromptCancellation(Action trainAction)
    {
        using var cts = new CancellationTokenSource();
        cts.Cancel();

        var sw = Stopwatch.StartNew();
        using (BuildCancellation.Enter(cts.Token))
        {
            Assert.ThrowsAny<OperationCanceledException>(trainAction);
        }

        sw.Stop();
        Assert.True(sw.Elapsed < PromptCancellationLimit,
            $"Expected cancellation within {PromptCancellationLimit.TotalSeconds}s, but took {sw.Elapsed.TotalMilliseconds:F1}ms.");
    }

    [Fact]
    public Task GradientBoostingRegression_CancelsPromptly()
    {
        var (x, y) = CreateDataset();
        var model = new GradientBoostingRegression<double>(new GradientBoostingRegressionOptions
        {
            NumberOfTrees = 500,
            Seed = 1
        });
        return AssertPromptCancellationAsync(() => model.TrainAsync(x, y));
    }

    [Fact]
    public void HistGradientBoostingRegression_CancelsPromptly()
    {
        var (x, y) = CreateDataset();
        var model = new HistGradientBoostingRegression<double>(new HistGradientBoostingOptions
        {
            NumberOfIterations = 500,
            Seed = 1
        });
        AssertPromptCancellation(() => model.Train(x, y));
    }

    [Fact]
    public Task RandomForestRegression_CancelsPromptly()
    {
        var (x, y) = CreateDataset();
        var model = new RandomForestRegression<double>(new RandomForestRegressionOptions
        {
            NumberOfTrees = 500,
            Seed = 1
        });
        return AssertPromptCancellationAsync(() => model.TrainAsync(x, y));
    }

    [Fact]
    public Task ExtremelyRandomizedTreesRegression_CancelsPromptly()
    {
        var (x, y) = CreateDataset();
        var model = new ExtremelyRandomizedTreesRegression<double>(new ExtremelyRandomizedTreesRegressionOptions
        {
            NumberOfTrees = 500,
            Seed = 1
        });
        return AssertPromptCancellationAsync(() => model.TrainAsync(x, y));
    }

    [Fact]
    public Task NGBoostRegression_CancelsPromptly()
    {
        var (x, y) = CreateDataset();
        var model = new NGBoostRegression<double>(new NGBoostRegressionOptions<double>
        {
            NumberOfIterations = 500,
            Seed = 1
        });
        return AssertPromptCancellationAsync(() => model.TrainAsync(x, y));
    }

    [Fact]
    public Task AdaBoostR2Regression_CancelsPromptly()
    {
        var (x, y) = CreateDataset();
        var model = new AdaBoostR2Regression<double>(new AdaBoostR2RegressionOptions
        {
            NumberOfEstimators = 500,
            Seed = 1
        });
        return AssertPromptCancellationAsync(() => model.TrainAsync(x, y));
    }

    [Fact]
    public Task QuantileRegressionForests_CancelsPromptly()
    {
        var (x, y) = CreateDataset();
        var model = new QuantileRegressionForests<double>(new QuantileRegressionForestsOptions
        {
            NumberOfTrees = 500,
            Seed = 1
        });
        return AssertPromptCancellationAsync(() => model.TrainAsync(x, y));
    }

    [Fact]
    public Task ExplainableBoostingMachineRegression_CancelsPromptly()
    {
        var (x, y) = CreateDataset();
        var model = new ExplainableBoostingMachineRegression<double>(new ExplainableBoostingMachineOptions
        {
            NumberOfOuterIterations = 500,
            Seed = 1
        });
        return AssertPromptCancellationAsync(() => model.TrainAsync(x, y));
    }

    [Fact]
    public void GeneticAlgorithmRegression_CancelsPromptly()
    {
        var (x, y) = CreateDataset();
        var model = new GeneticAlgorithmRegression<double>();
        AssertPromptCancellation(() => model.Train(x, y));
    }

    [Fact]
    public void SupportVectorRegression_CancelsPromptly()
    {
        var (x, y) = CreateDataset();
        var model = new SupportVectorRegression<double>(new SupportVectorRegressionOptions
        {
            MaxIterations = 10000
        });
        AssertPromptCancellation(() => model.Train(x, y));
    }

    [Fact]
    public async Task GradientBoostingRegression_CancelsMidTrainingPromptly()
    {
        var (x, y) = CreateDataset(rows: 120, cols: 6);
        var model = new GradientBoostingRegression<double>(new GradientBoostingRegressionOptions
        {
            NumberOfTrees = 10000,
            Seed = 1
        });

        using var cts = new CancellationTokenSource();
        cts.CancelAfter(50);

        var sw = Stopwatch.StartNew();
        using (BuildCancellation.Enter(cts.Token))
        {
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => model.TrainAsync(x, y));
        }

        sw.Stop();
        Assert.True(sw.Elapsed < PromptCancellationLimit,
            $"Expected mid-training cancellation within {PromptCancellationLimit.TotalSeconds}s, but took {sw.Elapsed.TotalMilliseconds:F1}ms.");
    }

    [Fact]
    public void HistGradientBoostingRegression_CancelsMidTrainingPromptly()
    {
        var (x, y) = CreateDataset(rows: 120, cols: 6);
        var model = new HistGradientBoostingRegression<double>(new HistGradientBoostingOptions
        {
            NumberOfIterations = 10000,
            Seed = 1
        });

        using var cts = new CancellationTokenSource();
        cts.CancelAfter(50);

        var sw = Stopwatch.StartNew();
        using (BuildCancellation.Enter(cts.Token))
        {
            Assert.ThrowsAny<OperationCanceledException>(() => model.Train(x, y));
        }

        sw.Stop();
        Assert.True(sw.Elapsed < PromptCancellationLimit,
            $"Expected mid-training cancellation within {PromptCancellationLimit.TotalSeconds}s, but took {sw.Elapsed.TotalMilliseconds:F1}ms.");
    }
}
