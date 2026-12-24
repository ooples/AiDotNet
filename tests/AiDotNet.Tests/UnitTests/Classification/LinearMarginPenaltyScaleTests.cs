using System;
using AiDotNet.Classification.Linear;
using AiDotNet.Classification.SVM;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Classification;

/// <summary>
/// Issue #2972 bugs 1 and 2. The linear SVM reference is scikit-learn 1.10's SVC(kernel="linear", tol=1e-12) on the data
/// below: ||w|| = 1.3656 at C = 0.1 and 0.7003 at C = 0.01. The SGD references are scikit-learn's SGDClassifier and
/// Perceptron themselves.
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
        var model = new LinearSupportVectorClassifier<double>(new LinearSupportVectorClassifierOptions<double>
        {
            C = 0.1,
            Loss = LinearSvmLoss.Hinge,
            InterceptScaling = 1000.0,
        });
        model.Train(x, y);

        double norm = WeightNorm(probe =>
        {
            var scores = model.DecisionFunction(probe);
            return new[] { scores[0, 0], scores[1, 0], scores[2, 0] };
        });

        // The large intercept scaling takes the penalty off the intercept, as in SVC.
        const double exactAtC = 1.3656044913508787;
        Assert.True(Math.Abs(norm - exactAtC) < 1e-4,
            $"||w|| = {norm:R}; scikit-learn's SVC at C = 0.1 has {exactAtC}, at C^2 = 0.01 it has 0.7003");
    }

    // 200 rows: x1, x2 informative, x3, x4 irrelevant; label 1 when x1 + 0.5 x2 + 0.7 N(0, 1) > 0.
    private static (Matrix<double> X, Vector<double> Y) SparseData()
    {
        var rng = new ReferenceLcg(4711);
        var x = new Matrix<double>(200, 4);
        var y = new Vector<double>(200);
        for (int i = 0; i < 200; i++)
        {
            for (int j = 0; j < 4; j++) x[i, j] = rng.Normal();
            y[i] = x[i, 0] + 0.5 * x[i, 1] + 0.7 * rng.Normal() > 0 ? 1 : 0;
        }

        return (x, y);
    }

    // The weights and intercept of a linear decision function, read off f at the origin and the unit vectors.
    private static (double[] Weights, double Intercept) Coefficients(Func<Matrix<double>, Vector<double>> decision, int features)
    {
        var probe = new Matrix<double>(features + 1, features);
        for (int j = 0; j < features; j++) probe[j + 1, j] = 1;
        var f = decision(probe);
        var weights = new double[features];
        for (int j = 0; j < features; j++) weights[j] = f[j + 1] - f[0];
        return (weights, f[0]);
    }

    /// <summary>
    /// The Alpha penalty was applied once per epoch against n per-sample data steps, about n/2 times weaker than
    /// scikit-learn's alpha, and there was no elastic net. The penalty now runs per sample in scikit-learn's order
    /// (L2 shrink, data step, cumulative L1 penalty), so a fit with a constant learning rate and no shuffling
    /// reproduces scikit-learn 1.10's SGDClassifier(learning_rate="constant", eta0=0.01, alpha=0.05, max_iter=20,
    /// tol=None, shuffle=False) step for step, including the exact zeros the L1 penalty gives the irrelevant features.
    /// </summary>
    public static TheoryData<LinearLoss, LinearPenalty, double, double[], double> SgdReferences => new()
    {
        { LinearLoss.Hinge, LinearPenalty.L2, 0.15, new[] { 1.4815553888745785, 0.854782750863949, 0.07572481439784987, 0.02257303906029735 }, -0.11999999999999998 },
        { LinearLoss.Hinge, LinearPenalty.L1, 0.15, new[] { 1.5915340862818301, 0.8557962446844253, 0.0, 0.0 }, -0.10999999999999999 },
        { LinearLoss.Hinge, LinearPenalty.ElasticNet, 0.5, new[] { 1.5303698722852568, 0.842703218398653, 0.0, 0.0 }, -0.10999999999999999 },
        { LinearLoss.Log, LinearPenalty.L2, 0.15, new[] { 1.4991819031304208, 0.8854566792877526, 0.06647530316171449, 0.08092527313541442 }, -0.03630266650262762 },
        { LinearLoss.Log, LinearPenalty.L1, 0.15, new[] { 1.7376844738639277, 0.8961412242832936, 0.0, 0.0 }, -0.03666442230235772 },
        { LinearLoss.Log, LinearPenalty.ElasticNet, 0.5, new[] { 1.595709048400296, 0.8892747740847856, 0.0, 0.0 }, -0.03891206266301694 }
    };

    [Theory]
    [Trait("category", "unit")]
    [MemberData(nameof(SgdReferences))]
    public void SgdClassifier_MatchesScikitLearnStepForStep(
        LinearLoss loss, LinearPenalty penalty, double l1Ratio, double[] expectedWeights, double expectedIntercept)
    {
        var (x, y) = SparseData();
        var model = new SGDClassifier<double>(new SGDClassifierOptions<double>
        {
            Loss = loss,
            Penalty = penalty,
            Alpha = 0.05,
            L1Ratio = penalty == LinearPenalty.ElasticNet ? l1Ratio : null,
            LearningRateSchedule = SGDLearningRateSchedule.Constant,
            LearningRate = 0.01,
            MaxIterations = 20,
            IterationsWithoutImprovement = 20,
            Shuffle = false
        });
        model.Train(x, y);

        var (weights, intercept) = Coefficients(model.DecisionFunctionBatch, 4);
        for (int j = 0; j < 4; j++)
        {
            Assert.True(Math.Abs(weights[j] - expectedWeights[j]) < 1e-8,
                $"{loss}/{penalty} w[{j}] = {weights[j]:R}, scikit-learn gives {expectedWeights[j]:R}");
        }

        Assert.True(Math.Abs(intercept - expectedIntercept) < 1e-8,
            $"{loss}/{penalty} intercept = {intercept:R}, scikit-learn gives {expectedIntercept:R}");
    }

    /// <summary>
    /// The perceptron is SGD with the perceptron loss: scikit-learn 1.10's Perceptron(penalty="elasticnet",
    /// alpha=0.01, l1_ratio=0.5, eta0=1, max_iter=10, tol=None, shuffle=False).
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void Perceptron_ElasticNet_MatchesScikitLearnStepForStep()
    {
        var (x, y) = SparseData();
        var model = new PerceptronClassifier<double>(new PerceptronOptions<double>
        {
            Penalty = LinearPenalty.ElasticNet,
            Alpha = 0.01,
            L1Ratio = 0.5,
            LearningRate = 1.0,
            MaxIterations = 10,
            IterationsWithoutImprovement = 10,
            Shuffle = false
        });
        model.Train(x, y);

        var expected = new[] { 2.413129121024325, 0.11832244493564921, 0.0, 0.0 };
        var (weights, intercept) = Coefficients(model.DecisionFunctionBatch, 4);
        for (int j = 0; j < 4; j++)
        {
            Assert.True(Math.Abs(weights[j] - expected[j]) < 1e-8, $"w[{j}] = {weights[j]:R}, scikit-learn gives {expected[j]:R}");
        }

        Assert.True(Math.Abs(intercept) < 1e-8, $"intercept = {intercept:R}, scikit-learn gives 0");
    }

    [Fact]
    [Trait("category", "unit")]
    public void SgdClassifier_RejectsL1RatioOutsideTheUnitInterval()
    {
        var (x, y) = SparseData();
        var model = new SGDClassifier<double>(new SGDClassifierOptions<double>
        {
            Penalty = LinearPenalty.ElasticNet,
            L1Ratio = 1.5
        });
        Assert.Throws<InvalidOperationException>(() => model.Train(x, y));
    }
}
