using AiDotNet.Data.Structures;
using AiDotNet.Enums;
using AiDotNet.MetaLearning.Algorithms;
using AiDotNet.MetaLearning.Data;
using AiDotNet.MetaLearning.Options;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.MetaLearning;

public class MetaLearnerClassIndexAlignmentTests
{
    private static TaskBatch<double, Tensor<double>, Tensor<double>> CreateClassIndexTaskBatch(int features, int numClasses)
    {
        var supportX = new Tensor<double>(new[] { 6, features });
        var supportY = new Tensor<double>(new[] { 6, 1 });
        var queryX = new Tensor<double>(new[] { 4, features });
        var queryY = new Tensor<double>(new[] { 4, 1 });

        for (int i = 0; i < 6; i++)
        {
            for (int f = 0; f < features; f++)
            {
                supportX[i, f] = 0.1 * (i + 1) + 0.05 * f;
            }
            supportY[i, 0] = i % numClasses;
        }

        for (int i = 0; i < 4; i++)
        {
            for (int f = 0; f < features; f++)
            {
                queryX[i, f] = 0.15 * (i + 1) + 0.05 * f;
            }
            queryY[i, 0] = i % numClasses;
        }

        var task = new MetaLearningTask<double, Tensor<double>, Tensor<double>>
        {
            SupportSetX = supportX,
            SupportSetY = supportY,
            QuerySetX = queryX,
            QuerySetY = queryY,
            NumWays = numClasses,
            NumShots = 1,
            NumQueryPerClass = 1
        };

        return new TaskBatch<double, Tensor<double>, Tensor<double>>(new[] { task });
    }

    private static FeedForwardNeuralNetwork<double> CreateMultiOutputModel(int features, int numClasses)
    {
        var arch = new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputSize: features,
            outputSize: numClasses);
        return new FeedForwardNeuralNetwork<double>(arch);
    }

    [Fact]
    public void HyperNetMetaRL_MetaTrain_WithClassIndexTargets_ReturnsFiniteLoss()
    {
        var model = CreateMultiOutputModel(features: 4, numClasses: 3);
        var options = new HyperNetMetaRLOptions<double, Tensor<double>, Tensor<double>>(model)
        {
            TaskEmbeddingDim = 8,
            HyperNetHiddenDim = 8,
            AdaptationSteps = 1,
            InnerLearningRate = 0.01,
            OuterLearningRate = 0.001
        };
        var algo = new HyperNetMetaRLAlgorithm<double, Tensor<double>, Tensor<double>>(options);
        var batch = CreateClassIndexTaskBatch(features: 4, numClasses: 3);

        double loss = algo.MetaTrain(batch);

        Assert.False(double.IsNaN(loss));
        Assert.False(double.IsInfinity(loss));
    }

    [Fact]
    public void PEARL_MetaTrain_WithClassIndexTargets_ReturnsFiniteLoss()
    {
        var model = CreateMultiOutputModel(features: 4, numClasses: 3);
        var options = new PEARLOptions<double, Tensor<double>, Tensor<double>>(model)
        {
            AdaptationSteps = 1,
            InnerLearningRate = 0.01,
            OuterLearningRate = 0.001
        };
        var algo = new PEARLAlgorithm<double, Tensor<double>, Tensor<double>>(options);
        var batch = CreateClassIndexTaskBatch(features: 4, numClasses: 3);

        double loss = algo.MetaTrain(batch);

        Assert.False(double.IsNaN(loss));
        Assert.False(double.IsInfinity(loss));
    }

    [Fact]
    public void InContextRL_MetaTrain_WithClassIndexTargets_ReturnsFiniteLoss()
    {
        var model = CreateMultiOutputModel(features: 4, numClasses: 3);
        var options = new InContextRLOptions<double, Tensor<double>, Tensor<double>>(model)
        {
            AdaptationSteps = 1,
            InnerLearningRate = 0.01,
            OuterLearningRate = 0.001
        };
        var algo = new InContextRLAlgorithm<double, Tensor<double>, Tensor<double>>(options);
        var batch = CreateClassIndexTaskBatch(features: 4, numClasses: 3);

        double loss = algo.MetaTrain(batch);

        Assert.False(double.IsNaN(loss));
        Assert.False(double.IsInfinity(loss));
    }
}
