using System;
using AiDotNet.Enums;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Regularization;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Regression;

/// <summary>
/// Issue #2970 bug 1: the L2 penalty scaled the gradient and the Hessian by the same factor, which leaves the Newton
/// step H^-1 g unchanged, so the penalty never reached the coefficients. The reference is scikit-learn's
/// LogisticRegression(C = 1 / (n lambda)) objective, mean cross-entropy + lambda / 2 ||W||^2 over the non-intercept
/// weights of all classes, minimized with scipy BFGS to gradient 1e-12 on the data below (lambda = 0.1).
/// </summary>
public class MultinomialLogisticRegressionL2Tests
{
    [Fact]
    [Trait("category", "unit")]
    public void L2Penalty_ShrinksTheFitToTheRegularizedOptimum()
    {
        // 150 rows, class c = i mod 3, x = (c + N(0, 1), c / 2 + N(0, 1)).
        var rng = new ReferenceLcg(777);
        var x = new Matrix<double>(150, 2);
        var y = new Vector<double>(150);
        for (int i = 0; i < 150; i++)
        {
            int c = i % 3;
            x[i, 0] = c + rng.Normal();
            x[i, 1] = 0.5 * c + rng.Normal();
            y[i] = c;
        }

        var regularization = new L2Regularization<double, Matrix<double>, Vector<double>>(
            new RegularizationOptions { Type = RegularizationType.L2, Strength = 0.1 });
        var model = new MultinomialLogisticRegression<double>(
            new MultinomialLogisticRegressionOptions<double> { MaxIterations = 200, Tolerance = 1e-12 }, regularization);
        model.Train(x, y);

        // Without the penalty row 0 is [0.0207, 0.3626, 0.6167]; the penalized optimum moves it toward uniform.
        var expected = new[]
        {
            new[] { 0.06868418275320542, 0.3709190367566941, 0.5603967804901006 },
            new[] { 0.6567759721712635, 0.25222707164322056, 0.09099695618551598 },
            new[] { 0.19181044631546917, 0.41707023673728044, 0.39111931694725044 },
            new[] { 0.26793112498456007, 0.40871729745541924, 0.3233515775600207 },
            new[] { 0.07514878129676208, 0.3922746694018921, 0.5325765493013458 }
        };
        var probabilities = model.PredictProbabilities(x);
        for (int i = 0; i < expected.Length; i++)
        {
            for (int c = 0; c < 3; c++)
            {
                Assert.Equal(expected[i][c], probabilities[i, c], 6);
            }
        }
    }
}
