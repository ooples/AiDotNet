using System.Threading.Tasks;
using System;
using System.Collections.Generic;
using AiDotNet.HyperparameterOptimization;
using AiDotNet.Models;
using Xunit;

namespace AiDotNet.Tests.UnitTests.HyperparameterOptimization;

/// <summary>
/// Issue #2929: BayesianOptimizer and PopulationBasedTrainingOptimizer must keep integer parameters on the declared
/// step grid Min + k * Step (optuna IntDistribution(step)), as RandomSearch and GridSearch already do.
/// </summary>
public class IntegerStepGridTests
{
    private static readonly HashSet<int> Grid = new() { 3, 5, 7, 9 };

    private static HyperparameterSearchSpace Space()
    {
        var space = new HyperparameterSearchSpace();
        space.AddContinuous("lr", 1e-5, 1e-1, logScale: true);
        space.AddInteger("n", 3, 9, 2);
        space.AddCategorical("c", "a", "b", "c");
        return space;
    }

    private static double Objective(Dictionary<string, object> p, HashSet<int> seen)
    {
        int n = (int)p["n"];
        seen.Add(n);
        return Math.Pow(Math.Log10((double)p["lr"]) + 3, 2) + Math.Abs(n - 5);
    }

    [Fact(Timeout = 120000)]
    public async Task BayesianOptimizer_ProposesOnlyStepGridIntegers()
    {
        await Task.Yield();
        var seen = new HashSet<int>();
        new BayesianOptimizer<double, object, object>(false, AcquisitionFunctionType.ExpectedImprovement, 5, 2.0, seed: 1)
            .Optimize(p => Objective(p, seen), Space(), 40);

        Assert.Subset(Grid, seen);
        Assert.True(seen.Count > 1);
    }

    [Fact(Timeout = 120000)]
    public async Task PopulationBasedTraining_PerturbsOnlyToStepGridIntegers()
    {
        await Task.Yield();
        var seen = new HashSet<int>();
        new PopulationBasedTrainingOptimizer<double, object, object>(
                maximize: false, populationSize: 4, readyInterval: 1, exploitFraction: 0.5, perturbFactor: 0.5, seed: 3)
            .Optimize(p => Objective(p, seen), Space(), 80);

        Assert.Subset(Grid, seen);
    }

    [Theory(Timeout = 60000)]
    [InlineData(3.0, 3)]
    [InlineData(3.9, 3)]
    [InlineData(4.0, 5)]
    [InlineData(6.2, 7)]
    [InlineData(9.0, 9)]
    [InlineData(12.0, 9)]
    [InlineData(-4.0, 3)]
    public async Task SnapToGrid_RoundsToNearestGridPoint(double value, int expected)
    {
        await Task.Yield();
        var dist = new IntegerDistribution { Min = 3, Max = 9, Step = 2 };
        Assert.Equal(expected, dist.SnapToGrid(value));
    }

    [Fact(Timeout = 60000)]
    public async Task SnapToGrid_ClampsToLargestGridPointBelowMax()
    {
        await Task.Yield();
        // Min = 0, Max = 10, Step = 3: grid {0, 3, 6, 9}
        var dist = new IntegerDistribution { Min = 0, Max = 10, Step = 3 };
        Assert.Equal(9, dist.SnapToGrid(10));
    }
}
