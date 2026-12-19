using System;
using AiDotNet.LossFunctions;
using AiDotNet.MetaLearning.Algorithms;
using AiDotNet.Data.Structures;
using AiDotNet.MetaLearning.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.MetaLearning;
using Xunit;

namespace AiDotNet.Tests.UnitTests.MetaLearning;

/// <summary>
/// One MAML++ meta step on a linear model against PyTorch autograd (tools/reference-data/maml_plus_plus_reference.py):
/// second order differentiates through the inner updates (create_graph=True), and the multi-step loss is
/// sum_i v_i L_query(theta_i) (Antoniou et al. 2019, Sec. 4) in both first- and second-order modes (issue #3000).
/// </summary>
public class MAMLPlusPlusMetaGradientTests
{
    private static MetaLearningTask<double, Matrix<double>, Vector<double>> Task() => new()
    {
        SupportSetX = new Matrix<double>(new double[,] { { 1.0, 0.5 }, { -0.3, 0.8 }, { 0.2, -1.0 }, { 0.7, 0.1 } }),
        SupportSetY = new Vector<double>(new[] { 1.0, -0.5, 0.3, 0.9 }),
        QuerySetX = new Matrix<double>(new double[,] { { 0.4, 0.4 }, { -1.0, 0.2 }, { 0.6, -0.6 } }),
        QuerySetY = new Vector<double>(new[] { 0.2, -0.7, 0.5 }),
        NumWays = 1,
        NumShots = 4,
        NumQueryPerClass = 3,
        Name = "maml-pp-reference"
    };

    [Theory]
    [Trait("category", "unit")]
    [InlineData(false, false, 0.43182426283, -0.220544410701, -0.030089173817)]
    [InlineData(false, true, 0.426131724667, -0.230701043333, -0.075929)]
    [InlineData(true, false, 0.411286637615, -0.21955781435, -0.003267490908)]
    [InlineData(true, true, 0.408575862333, -0.226245321667, -0.0314645)]
    public void One_meta_step_matches_pytorch(bool multiStepLoss, bool firstOrder, double w0, double w1, double b)
    {
        var model = new LinearVectorModel(2);
        model.SetParameters(new Vector<double>(new[] { 0.3, -0.2, 0.1 }));
        var options = new MAMLPlusPlusOptions<double, Matrix<double>, Vector<double>>(model)
        {
            InnerLearningRate = 0.1,
            OuterLearningRate = 0.5,
            AdaptationSteps = 2,
            UseFirstOrder = firstOrder,
            UseMultiStepLoss = multiStepLoss,
            MultiStepLossWeights = new[] { 0.3, 0.5 },
            UsePerStepLearningRates = false,
            UseDerivativeOrderAnnealing = false,
            GradientClipThreshold = null,
            LossFunction = new MeanSquaredErrorLoss<double>(),
            CosineAnnealingMinRatio = 1.0
        };
        var algorithm = new MAMLPlusPlusAlgorithm<double, Matrix<double>, Vector<double>>(options);

        algorithm.MetaTrain(new TaskBatch<double, Matrix<double>, Vector<double>>(new[] { Task() }));

        var theta = algorithm.GetMetaModel().GetParameters();
        // The Hessian-vector products are central differences of analytic gradients: exact up to rounding for MSE.
        Assert.Equal(w0, theta[0], 7);
        Assert.Equal(w1, theta[1], 7);
        Assert.Equal(b, theta[2], 7);
    }

    [Theory]
    [Trait("category", "unit")]
    [InlineData(false, null, 0.40234000192, -0.209042832319, 0.012441320304, 0.11674167231, 0.282159812978)]
    [InlineData(false, 0.5, 0.40650833222, -0.216014756855, -0.000220942764, 0.107931339327, 0.291959142006)]
    [InlineData(true, null, 0.383007587, -0.220630365, -0.0623935, 0.075587353212, 0.282159812978)]
    [InlineData(true, 0.5, 0.399098153035, -0.224181808789, -0.043970189711, 0.095650564984, 0.291959142006)]
    public void Learned_step_rates_and_clipped_steps_match_pytorch(
        bool firstOrder, double? clipThreshold, double w0, double w1, double b, double alpha0, double alpha1)
    {
        // Rates and initialisation descend the same multi-step objective; with threshold 0.5 the inner steps are
        // clipped, and second order differentiates the clipped update, not a fixed scale.
        var model = new LinearVectorModel(2);
        model.SetParameters(new Vector<double>(new[] { 0.3, -0.2, 0.1 }));
        var options = new MAMLPlusPlusOptions<double, Matrix<double>, Vector<double>>(model)
        {
            InnerLearningRate = 0.1,
            OuterLearningRate = 0.5,
            AdaptationSteps = 2,
            UseFirstOrder = firstOrder,
            UseMultiStepLoss = true,
            MultiStepLossWeights = new[] { 0.3, 0.5 },
            UsePerStepLearningRates = true,
            UseDerivativeOrderAnnealing = false,
            GradientClipThreshold = clipThreshold,
            LossFunction = new MeanSquaredErrorLoss<double>(),
            CosineAnnealingMinRatio = 1.0
        };
        var algorithm = new MAMLPlusPlusAlgorithm<double, Matrix<double>, Vector<double>>(options);
        algorithm.PerStepLearningRates[1] = 0.3;

        algorithm.MetaTrain(new TaskBatch<double, Matrix<double>, Vector<double>>(new[] { Task() }));

        var theta = algorithm.GetMetaModel().GetParameters();
        Assert.Equal(w0, theta[0], 7);
        Assert.Equal(w1, theta[1], 7);
        Assert.Equal(b, theta[2], 7);
        Assert.Equal(alpha0, algorithm.PerStepLearningRates[0], 7);
        Assert.Equal(alpha1, algorithm.PerStepLearningRates[1], 7);
    }

    [Fact]
    [Trait("category", "unit")]
    public void Lowering_AdaptationSteps_after_construction_uses_the_learned_rate_prefix()
    {
        var model = new LinearVectorModel(2);
        model.SetParameters(new Vector<double>(new[] { 0.3, -0.2, 0.1 }));
        var options = new MAMLPlusPlusOptions<double, Matrix<double>, Vector<double>>(model)
        {
            InnerLearningRate = 0.1,
            AdaptationSteps = 2,
            UseFirstOrder = true,
            UseMultiStepLoss = false,
            UsePerStepLearningRates = true,
            UseDerivativeOrderAnnealing = false,
            GradientClipThreshold = null,
            LossFunction = new MeanSquaredErrorLoss<double>()
        };
        var algorithm = new MAMLPlusPlusAlgorithm<double, Matrix<double>, Vector<double>>(options);
        options.AdaptationSteps = 1;

        algorithm.MetaTrain(new TaskBatch<double, Matrix<double>, Vector<double>>(new[] { Task() }));
        Assert.Equal(0.1, algorithm.PerStepLearningRates[1], 12);
        Assert.NotNull(algorithm.Adapt(Task()));

        options.AdaptationSteps = 3;
        Assert.Throws<InvalidOperationException>(() =>
            algorithm.MetaTrain(new TaskBatch<double, Matrix<double>, Vector<double>>(new[] { Task() })));
        Assert.Throws<InvalidOperationException>(() => algorithm.Adapt(Task()));
    }
}
