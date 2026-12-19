using System;
using AiDotNet.Data.Structures;
using AiDotNet.LossFunctions;
using AiDotNet.MetaLearning.Algorithms;
using AiDotNet.MetaLearning.Models;
using AiDotNet.MetaLearning.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.MetaLearning;

/// <summary>
/// One PACOH meta step with <c>UseFirstOrder = false</c> against PyTorch autograd through the MAP adaptation
/// (tools/reference-data/pacoh_full_order_reference.py): the adapted parameters depend on the prior mean and on the
/// prior log-variance through every regularized step, so both prior gradients carry that path. The prior variance is
/// tiny (ln σ² = −18) so the Monte Carlo Gibbs risk is within 1e-7 of its expectation after the step.
/// </summary>
public class PACOHFullOrderGradientTests
{
    private static MetaLearningTask<double, Matrix<double>, Vector<double>> Task(
        double[] xs, double[] ys, double[] xq, double[] yq) => new()
    {
        SupportSetX = Column(xs),
        SupportSetY = new Vector<double>(ys),
        QuerySetX = Column(xq),
        QuerySetY = new Vector<double>(yq),
        NumWays = 1,
        NumShots = xs.Length,
        NumQueryPerClass = xq.Length,
        Name = "pacoh-full-order"
    };

    private static Matrix<double> Column(double[] values)
    {
        var matrix = new Matrix<double>(values.Length, 1);
        for (int i = 0; i < values.Length; i++) matrix[i, 0] = values[i];
        return matrix;
    }

    [Fact]
    [Trait("category", "unit")]
    public void Full_order_step_matches_pytorch()
    {
        var model = new LinearVectorModel(1);
        model.SetParameters(new Vector<double>(new[] { 0.01, 0.02 }));
        var options = new PACOHOptions<double, Matrix<double>, Vector<double>>(model)
        {
            InnerLearningRate = 0.1,
            OuterLearningRate = 0.01,
            AdaptationSteps = 2,
            UseFirstOrder = false,
            GradientClipThreshold = null,
            KLCoefficient = 0.5 * Math.Exp(-18.0),
            InitialLogVariance = -18.0,
            NumPosteriorSamples = 200,
            Delta = 0.05,
            LossFunction = new MeanSquaredErrorLoss<double>(),
            Seed = 3
        };
        var algorithm = new PACOHAlgorithm<double, Matrix<double>, Vector<double>>(options);

        algorithm.MetaTrain(new TaskBatch<double, Matrix<double>, Vector<double>>(new[]
        {
            Task(new[] { 1.0, -0.5, 0.3 }, new[] { 1.0, -0.2, 0.4 }, new[] { 0.6, -1.0 }, new[] { 0.5, -0.8 }),
            Task(new[] { 0.2, 0.9, -0.7 }, new[] { -0.3, 0.8, -0.1 }, new[] { -0.4, 0.8 }, new[] { -0.2, 0.6 })
        }));

        var mean = algorithm.GetMetaModel().GetParameters();
        Assert.Equal(0.016134913868, mean[0], 6);
        Assert.Equal(0.018623633742, mean[1], 6);
        // The first-order step would give ln σ² = (-17.999982446, -17.999988955).
        Assert.Equal(-17.999959554153, algorithm.PriorLogVariance[0], 6);
        Assert.Equal(-17.999998263987, algorithm.PriorLogVariance[1], 6);
    }
}
