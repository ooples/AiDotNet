using AiDotNet.Data.Structures;
using AiDotNet.LossFunctions;
using AiDotNet.MetaLearning.Algorithms;
using AiDotNet.MetaLearning.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.MetaLearning;
using Xunit;

namespace AiDotNet.Tests.UnitTests.MetaLearning;

/// <summary>
/// One CAVIA meta step against PyTorch autograd (tools/reference-data/cavia_reference.py). With UseFirstOrder = false
/// the query loss is differentiated through the context updates (Zintgraf et al. 2019, Alg. 1); issue #3000 found
/// the option ignored, so both settings gave the first-order update.
/// </summary>
public class CAVIAMetaGradientTests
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
        Name = "cavia-reference"
    };

    [Theory]
    [Trait("category", "unit")]
    [InlineData(false, 0.701819511467, -0.275545122133, 0.299458048, -0.134597888)]
    [InlineData(true, 0.662666666667, -0.285333333333, 0.344941312, -0.23248)]
    public void One_meta_step_matches_pytorch(bool firstOrder, double w0, double w1, double wc, double b)
    {
        // Two input features plus one context entry concatenated after them.
        var model = new LinearVectorModel(3);
        model.SetParameters(new Vector<double>(new[] { 0.3, -0.2, 0.4, 0.1 }));
        var options = new CAVIAOptions<double, Matrix<double>, Vector<double>>(model)
        {
            InnerLearningRate = 0.5,
            OuterLearningRate = 1.0,
            AdaptationSteps = 2,
            UseFirstOrder = firstOrder,
            ContextDimension = 1,
            NumContextVectors = 1,
            ContextInitValue = 0.0,
            GradientClipThreshold = null,
            LossFunction = new MeanSquaredErrorLoss<double>()
        };
        var algorithm = new CAVIAAlgorithm<double, Matrix<double>, Vector<double>>(options);

        algorithm.MetaTrain(new TaskBatch<double, Matrix<double>, Vector<double>>(new[] { Task() }));

        var theta = algorithm.GetMetaModel().GetParameters();
        Assert.Equal(w0, theta[0], 6);
        Assert.Equal(w1, theta[1], 6);
        Assert.Equal(wc, theta[2], 6);
        Assert.Equal(b, theta[3], 6);
    }
}
