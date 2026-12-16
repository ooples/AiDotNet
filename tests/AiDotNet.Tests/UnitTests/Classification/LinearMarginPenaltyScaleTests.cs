using System;
using AiDotNet.Classification.Linear;
using AiDotNet.Classification.SVM;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Classification;

/// <summary>
/// Issue #2972 bugs 1 and 2. The references are the exact hinge-loss SVM optima (dual QP with an unpenalized bias, solved
/// with scipy SLSQP, the problem libsvm's SVC(kernel="linear") solves) on the data below:
/// ||w|| = 1.3656 at C = 0.1, 0.7003 at C = 0.01, and 0.4757 for SGD's alpha/2 ||w||^2 + mean hinge at alpha = 1
/// (the SVM with C = 1 / (alpha n)).
/// </summary>
public class LinearMarginPenaltyScaleTests
{
    // 200 rows, x ~ N(0, I_2), label 1 when x1 + 0.5 x2 + 0.7 N(0, 1) > 0.
    private static (Matrix<double> X, Vector<double> Y) Data()
    {
        var rng = new ReferenceLcg(99);
        var x = new Matrix<double>(200, 2);
        var y = new Vector<double>(200);
        for (int i = 0; i < 200; i++)
        {
            x[i, 0] = rng.Normal();
            x[i, 1] = rng.Normal();
            y[i] = x[i, 0] + 0.5 * x[i, 1] + 0.7 * rng.Normal() > 0 ? 1 : 0;
        }

        return (x, y);
    }

    // The weight norm of a linear decision function f(x) = w . x + b, read off f at the origin and the unit vectors.
    private static double WeightNorm(Func<Matrix<double>, double[]> decision)
    {
        var probe = new Matrix<double>(new double[,] { { 0, 0 }, { 1, 0 }, { 0, 1 } });
        var f = decision(probe);
        double w1 = f[1] - f[0], w2 = f[2] - f[0];
        return Math.Sqrt(w1 * w1 + w2 * w2);
    }

    /// <summary>
    /// The SGD solver shrank the weights by lr / (C n) per sample AND scaled the hinge step by C, so it solved the SVM at
    /// C^2: at C = 0.1 its weights matched the exact SVM at C = 0.01 (||w|| 0.70 instead of 1.37).
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void LinearSvc_PenalizesWithC_NotCSquared()
    {
        var (x, y) = Data();
        var model = new LinearSupportVectorClassifier<double>(new SVMOptions<double> { C = 0.1, Seed = 42 });
        model.Train(x, y);

        double norm = WeightNorm(probe =>
        {
            var scores = model.DecisionFunction(probe);
            return new[] { scores[0, 0], scores[1, 0], scores[2, 0] };
        });

        const double exactAtC = 1.3656039963825797;
        Assert.True(Math.Abs(norm - exactAtC) < 0.15 * exactAtC,
            $"||w|| = {norm:R}; the exact SVM at C = 0.1 has {exactAtC}, at C^2 = 0.01 it has 0.7003");
    }

    /// <summary>
    /// The Alpha penalty was applied once per epoch against n per-sample data steps, about n/2 times weaker than
    /// scikit-learn's alpha (||w|| 1.96 where the optimum is 0.47 at alpha = 1). It is now applied with every sample.
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void SgdClassifier_AppliesAlphaPerSample()
    {
        var (x, y) = Data();
        var model = new SGDClassifier<double>(new LinearClassifierOptions<double>
        {
            Alpha = 1.0,
            LearningRate = 0.01,
            Seed = 42
        });
        model.Train(x, y);

        double norm = WeightNorm(probe =>
        {
            var scores = model.DecisionFunctionBatch(probe);
            return new[] { scores[0], scores[1], scores[2] };
        });

        const double exact = 0.4756731450231915;
        Assert.True(Math.Abs(norm - exact) < 0.25 * exact,
            $"||w|| = {norm:R}; the optimum of alpha/2 ||w||^2 + mean hinge at alpha = 1 has {exact}");
    }
}
