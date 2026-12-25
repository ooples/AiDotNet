using System;
using System.Linq;
using AiDotNet.FitnessCalculators;
using AiDotNet.Genetics;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Regression;

/// <summary>
/// Issue #2970 bug 4: genes start in [-1, 1] and mutate by about 0.1, and neither X nor y was standardized, so the GA
/// could not reach coefficients on the target's scale (diabetes predictions 2.7 to 3.1 for a target mean of 154,
/// R^2 -3.85); it also fitted only the first 70% of the rows in their given order. The reference is ordinary least
/// squares: the GA minimizes the same squared error, so its fit must come close to the OLS R^2 whatever the units.
/// </summary>
public class GeneticAlgorithmRegressionScaleTests
{
    [Fact]
    [Trait("category", "unit")]
    public void TargetOnItsOwnScale_SortedRows_ApproachesLeastSquares()
    {
        // 300 rows of y = 150 + 30 x1 - 20 x2 + 10 N(0, 1), presented sorted by y so a head-of-file split misses the top.
        var rng = new ReferenceLcg(2026);
        var rows = Enumerable.Range(0, 300).Select(_ =>
        {
            double x1 = rng.Normal(), x2 = rng.Normal();
            return (x1, x2, y: 150 + 30 * x1 - 20 * x2 + 10 * rng.Normal());
        }).OrderBy(r => r.y).ToArray();
        var x = new Matrix<double>(300, 2);
        var y = new double[300];
        for (int i = 0; i < 300; i++)
        {
            x[i, 0] = rows[i].x1;
            x[i, 1] = rows[i].x2;
            y[i] = rows[i].y;
        }

        var model = new GeneticAlgorithmRegression<double>(new RegressionOptions<double> { Seed = 1 },
            new GeneticAlgorithmOptimizerOptions<double, Matrix<double>, Vector<double>>
            {
                MaxGenerations = 300,
                MaxGenerationsWithoutImprovement = 300,
                MaxIterations = 300,
                Seed = 1
            });
        model.Train(x, new Vector<double>(y));
        var predicted = model.Predict(x).ToArray();

        // The OLS fit explains about 93% of the variance (noise 10 against signal sqrt(30^2 + 20^2) = 36).
        var ols = new MultipleRegression<double>();
        ols.Train(x, new Vector<double>(y));
        double olsR2 = ReferenceLcg.RSquared(y, ols.Predict(x).ToArray());
        double gaR2 = ReferenceLcg.RSquared(y, predicted);

        Assert.True(gaR2 > olsR2 - 0.05, $"GA R^2 {gaR2:F4}, least squares {olsR2:F4}");
        Assert.True(Math.Abs(predicted.Average() - y.Average()) < 5, $"mean prediction {predicted.Average():F3}, mean target {y.Average():F3}");

        // The evolved candidate's own bias (the last gene) is part of the published intercept: the generating
        // intercept is 150, and least squares recovers it to within the noise.
        Assert.True(Math.Abs(model.Intercept - ols.Intercept) < 5, $"intercept {model.Intercept:F3}, least squares {ols.Intercept:F3}");
    }

    [Fact]
    [Trait("category", "unit")]
    public void DefaultSettings_TwentyFeatures_ApproachesLeastSquares()
    {
        // The evolution was scored on 15% of the rows (30 here, for 21 parameters) and only swapped the values its random
        // start had. A Python copy of it reached at most R^2 0.35 on eight such data sets; the present one at least 0.96.
        var (x, y) = LinearData(200, 20);
        var model = new GeneticAlgorithmRegression<double>(new RegressionOptions<double> { Seed = 1 });
        model.Train(x, new Vector<double>(y));
        var ols = new MultipleRegression<double>();
        ols.Train(x, new Vector<double>(y));

        double gaR2 = ReferenceLcg.RSquared(y, model.Predict(x).ToArray());
        double olsR2 = ReferenceLcg.RSquared(y, ols.Predict(x).ToArray());
        Assert.True(gaR2 > olsR2 - 0.1, $"GA R^2 {gaR2:F4}, least squares {olsR2:F4}");
    }

    [Fact]
    [Trait("category", "unit")]
    public void GenerationCallback_ReturningFalse_StopsTheEvolution()
    {
        var (x, y) = LinearData(60, 3);
        var model = new GeneticAlgorithmRegression<double>(new RegressionOptions<double> { Seed = 1 },
            new GeneticAlgorithmOptimizerOptions<double, Matrix<double>, Vector<double>>
            {
                MaxGenerations = 1000,
                MaxGenerationsWithoutImprovement = 1000
            });
        var generations = new System.Collections.Generic.List<int>();
        ITrainingEpochReporter<double> reporter = model;
        reporter.TrainingEpochCallback = progress =>
        {
            generations.Add(progress.Epoch);
            Assert.Equal(1000, progress.TotalEpochs);
            return progress.Epoch < 2;
        };

        model.Train(x, new Vector<double>(y));

        Assert.Equal(new[] { 0, 1, 2 }, generations);
        Assert.Equal(60, model.Predict(x).Length);
    }

    [Fact]
    [Trait("category", "unit")]
    public void BlendCrossover_DrawsGenesAroundTheParents_WithoutBuildingModels()
    {
        int built = 0;
        var algorithm = new StandardGeneticAlgorithm<double, Matrix<double>, Vector<double>>(
            () =>
            {
                built++;
                return new VectorModel<double>(new Vector<double>(2));
            },
            new MeanSquaredErrorFitnessCalculator<double, Matrix<double>, Vector<double>>());
        var parameters = algorithm.GetGeneticParameters();
        parameters.CrossoverOperator = "Blend";
        algorithm.ConfigureGeneticParameters(parameters);
        var first = algorithm.CreateIndividual(new[] { new ModelParameterGene<double>(0, 1.0), new ModelParameterGene<double>(1, 5.0) });
        var second = algorithm.CreateIndividual(new[] { new ModelParameterGene<double>(0, 3.0), new ModelParameterGene<double>(1, 5.0) });

        for (int i = 0; i < 50; i++)
        {
            var children = algorithm.Crossover(first, second, 1.0).ToList();
            Assert.Equal(2, children.Count);
            foreach (var child in children)
            {
                var genes = child.GetGenes().ToArray();
                Assert.InRange(genes[0].Value, 0.0, 4.0);
                Assert.NotEqual(1.0, genes[0].Value);
                Assert.NotEqual(3.0, genes[0].Value);
                Assert.Equal(5.0, genes[1].Value);
            }
        }

        Assert.Equal(0, built);
    }

    private static (Matrix<double> X, double[] Y) LinearData(int rows, int features)
    {
        var rng = new ReferenceLcg(7);
        var x = new Matrix<double>(rows, features);
        var y = new double[rows];
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < features; j++)
            {
                x[i, j] = rng.Normal();
                y[i] += (j % 2 == 0 ? 1.0 : -1.0) * (1 + j % 3) * x[i, j];
            }

            y[i] += rng.Normal();
        }

        return (x, y);
    }
}
