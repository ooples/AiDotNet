using System;
using System.Diagnostics;
using System.Threading;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Inputs;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

/// <summary>
/// Verifies that iterative optimizers honor cooperative <see cref="BuildCancellation"/> requests promptly.
/// </summary>
public class OptimizerCancellationTests
{
    private static OptimizationInputData<double, Matrix<double>, Vector<double>> CreateInputData()
    {
        var x = new Matrix<double>(20, 3);
        var y = new Vector<double>(20);
        for (int r = 0; r < 20; r++)
        {
            x[r, 0] = r * 0.1;
            x[r, 1] = (r % 5) * 0.2;
            x[r, 2] = 1.0;
            y[r] = 2.0 * x[r, 0] - 1.5 * x[r, 1] + 0.5;
        }

        return new OptimizationInputData<double, Matrix<double>, Vector<double>>
        {
            XTrain = x,
            YTrain = y,
            XValidation = x,
            YValidation = y,
            XTest = x,
            YTest = y
        };
    }

    private static IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new MultipleRegression<double>();

    private static void AssertCancelsPromptly(IOptimizer<double, Matrix<double>, Vector<double>> optimizer)
    {
        var inputData = CreateInputData();
        using var cts = new CancellationTokenSource();
        cts.Cancel();

        var sw = Stopwatch.StartNew();
        using (BuildCancellation.Enter(cts.Token))
        {
            Assert.ThrowsAny<OperationCanceledException>(() => optimizer.Optimize(inputData));
        }
        sw.Stop();

        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(2),
            $"{optimizer.GetType().Name} took {sw.Elapsed.TotalMilliseconds:F1}ms to cancel (expected < 2000ms).");
    }

    [Fact]
    public void AdamOptimizer_CancelsPromptly()
    {
        var options = new AdamOptimizerOptions<double, Matrix<double>, Vector<double>> { MaxIterations = 10000 };
        AssertCancelsPromptly(new AdamOptimizer<double, Matrix<double>, Vector<double>>(CreateModel(), options));
    }

    [Fact]
    public void AdamWOptimizer_CancelsPromptly()
    {
        var options = new AdamWOptimizerOptions<double, Matrix<double>, Vector<double>> { MaxIterations = 10000 };
        AssertCancelsPromptly(new AdamWOptimizer<double, Matrix<double>, Vector<double>>(CreateModel(), options));
    }

    [Fact]
    public void LBFGSOptimizer_CancelsPromptly()
    {
        var options = new LBFGSOptimizerOptions<double, Matrix<double>, Vector<double>> { MaxIterations = 10000 };
        AssertCancelsPromptly(new LBFGSOptimizer<double, Matrix<double>, Vector<double>>(CreateModel(), options));
    }

    [Fact]
    public void StochasticGradientDescentOptimizer_CancelsPromptly()
    {
        var options = new StochasticGradientDescentOptimizerOptions<double, Matrix<double>, Vector<double>> { MaxIterations = 10000 };
        AssertCancelsPromptly(new StochasticGradientDescentOptimizer<double, Matrix<double>, Vector<double>>(CreateModel(), options));
    }

    [Fact]
    public void RootMeanSquarePropagationOptimizer_CancelsPromptly()
    {
        var options = new RootMeanSquarePropagationOptimizerOptions<double, Matrix<double>, Vector<double>> { MaxIterations = 10000 };
        AssertCancelsPromptly(new RootMeanSquarePropagationOptimizer<double, Matrix<double>, Vector<double>>(CreateModel(), options));
    }

    [Fact]
    public void NelderMeadOptimizer_CancelsPromptly()
    {
        var options = new NelderMeadOptimizerOptions<double, Matrix<double>, Vector<double>> { MaxIterations = 10000 };
        AssertCancelsPromptly(new NelderMeadOptimizer<double, Matrix<double>, Vector<double>>(CreateModel(), options));
    }

    [Fact]
    public void SimulatedAnnealingOptimizer_CancelsPromptly()
    {
        var options = new SimulatedAnnealingOptions<double, Matrix<double>, Vector<double>> { MaxIterations = 10000 };
        AssertCancelsPromptly(new SimulatedAnnealingOptimizer<double, Matrix<double>, Vector<double>>(CreateModel(), options));
    }

    [Fact]
    public void ParticleSwarmOptimizer_CancelsPromptly()
    {
        var options = new ParticleSwarmOptimizationOptions<double, Matrix<double>, Vector<double>>
        {
            MaxIterations = 10000,
            SwarmSize = 5
        };
        AssertCancelsPromptly(new ParticleSwarmOptimizer<double, Matrix<double>, Vector<double>>(CreateModel(), options));
    }

    [Fact]
    public void DifferentialEvolutionOptimizer_CancelsPromptly()
    {
        var options = new DifferentialEvolutionOptions<double, Matrix<double>, Vector<double>>
        {
            MaxIterations = 10000,
            PopulationSize = 6
        };
        AssertCancelsPromptly(new DifferentialEvolutionOptimizer<double, Matrix<double>, Vector<double>>(CreateModel(), options));
    }
}
