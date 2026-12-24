using System;
using System.Linq;
using System.Threading;
using AiDotNet.FitnessCalculators;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Regularization;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Regression;

/// <summary>
/// The regularizer, the outlier removal and the fitness calculator of the genetic regression were accepted and ignored,
/// and 30% of the rows took no part in the fit.
/// </summary>
public class GeneticAlgorithmRegressionSettingsTests
{
    private static GeneticAlgorithmOptimizerOptions<double, Matrix<double>, Vector<double>> Evolution(int generations = 1000) => new()
    {
        MaxGenerations = generations, MaxGenerationsWithoutImprovement = generations, MaxIterations = generations, Seed = 1,
    };

    private static (Matrix<double> X, Vector<double> Y) Data(int rows)
    {
        var random = new ReferenceLcg(7);
        var x = new Matrix<double>(rows, 2);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            x[i, 0] = random.Normal();
            x[i, 1] = 3.0 * random.Normal();
            y[i] = 5.0 + (4.0 * x[i, 0]) - x[i, 1] + (2.0 * random.Normal());
        }

        return (x, y);
    }

    private static IRegularization<double, Matrix<double>, Vector<double>>? Penalty(string kind)
    {
        var options = new RegularizationOptions { Strength = 40.0 };
        return kind switch
        {
            "L1" => new L1Regularization<double, Matrix<double>, Vector<double>>(options),
            "L2" => new L2Regularization<double, Matrix<double>, Vector<double>>(options),
            _ => null,
        };
    }

    [Theory]
    [Trait("category", "unit")]
    [InlineData("none", false)]
    [InlineData("L1", false)]
    [InlineData("L2", false)]
    [InlineData("L2", true)]
    public void TheEvolutionApproachesTheSolutionOfTheSameProblem(string kind, bool squaredError)
    {
        var (x, y) = Data(40);
        var evolution = Evolution();
        if (squaredError) evolution.FitnessCalculator = new MeanSquaredErrorFitnessCalculator<double, Matrix<double>, Vector<double>>();
        var model = new GeneticAlgorithmRegression<double>(gaOptions: evolution, regularization: Penalty(kind));
        model.Train(x, y);
        var exact = new MultipleRegression<double>(regularization: Penalty(kind));
        exact.Train(x, y);

        Assert.InRange(model.Coefficients[0], exact.Coefficients[0] - 0.05, exact.Coefficients[0] + 0.05);
        Assert.InRange(model.Coefficients[1], exact.Coefficients[1] - 0.05, exact.Coefficients[1] + 0.05);
        Assert.InRange(model.Intercept, exact.Intercept - 0.05, exact.Intercept + 0.05);
    }

    private sealed class CountingFitness : MeanSquaredErrorFitnessCalculator<double, Matrix<double>, Vector<double>>
    {
        private int _calls;

        public int Calls => _calls;

        protected override double GetFitnessScore(DataSetStats<double, Matrix<double>, Vector<double>> dataSet)
        {
            Interlocked.Increment(ref _calls);
            return base.GetFitnessScore(dataSet);
        }
    }

    private sealed class KeepFirstTwenty : IOutlierRemoval<double, Matrix<double>, Vector<double>>
    {
        public (Matrix<double> CleanedInputs, Vector<double> CleanedOutputs) RemoveOutliers(Matrix<double> inputs, Vector<double> outputs)
            => (inputs.GetSubMatrix(0, 0, 20, inputs.Columns), outputs.GetSubVector(0, 20));
    }

    [Fact]
    [Trait("category", "unit")]
    public void TheFitnessCalculatorOfTheOptions_ScoresTheCandidates()
    {
        var (x, y) = Data(20);
        var fitness = new CountingFitness();
        var evolution = Evolution(generations: 5);
        evolution.PopulationSize = 20;
        evolution.FitnessCalculator = fitness;
        new GeneticAlgorithmRegression<double>(gaOptions: evolution).Train(x, y);

        Assert.True(fitness.Calls >= 100, $"{fitness.Calls} calls for 5 generations of 20 candidates");
    }

    [Fact]
    [Trait("category", "unit")]
    public void RemovedOutliers_TakeNoPart()
    {
        var (x, y) = Data(40);
        for (int i = 20; i < 40; i++) y[i] = 1000.0;
        var cleaned = new GeneticAlgorithmRegression<double>(gaOptions: Evolution(20), outlierRemoval: new KeepFirstTwenty());
        cleaned.Train(x, y);
        var alone = new GeneticAlgorithmRegression<double>(gaOptions: Evolution(20));
        alone.Train(x.GetSubMatrix(0, 0, 20, 2), y.GetSubVector(0, 20));

        Assert.Equal(alone.Coefficients.ToArray(), cleaned.Coefficients.ToArray());
        Assert.Equal(alone.Intercept, cleaned.Intercept);
    }

    [Theory]
    [Trait("category", "unit")]
    [InlineData(1)]
    [InlineData(12)]
    public void ConstantTarget_IsPredictedByTheIntercept(int rows)
    {
        var (x, _) = Data(rows);
        var model = new GeneticAlgorithmRegression<double>(gaOptions: Evolution(5));
        model.Train(x, new Vector<double>(Enumerable.Repeat(7.5, rows).ToArray()));

        Assert.Equal(new[] { 0.0, 0.0 }, model.Coefficients.ToArray());
        Assert.Equal(7.5, model.Intercept, 12);
    }
}
