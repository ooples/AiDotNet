using AiDotNet.KnowledgeDistillation.Strategies;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.NeuralNetworks;

public class ManifoldHyperConnectionAndMorTests
{
    [Fact]
    public void ManifoldHyperConnectionLayer_ForwardAndResetState_PreservesShapeAndFiniteValues()
    {
        var layer = new ManifoldHyperConnectionLayer<float>(featureSize: 16, numStreams: 4, sinkhornIterations: 4);
        Assert.Equal(4, layer.NumStreams);
        Assert.Equal(4, layer.SinkhornIterations);
        Assert.Equal(24, layer.ParameterCount);

        var x = Tensor<float>.CreateRandom(2, 6, 16);
        var y1 = layer.Forward(x);
        var y2 = layer.Forward(y1);
        Assert.Equal(x.Shape.ToArray(), y1.Shape.ToArray());
        Assert.Equal(x.Shape.ToArray(), y2.Shape.ToArray());
        foreach (float v in y2.AsSpan())
        {
            Assert.False(float.IsNaN(v) || float.IsInfinity(v));
        }

        layer.ResetState();
        var y3 = layer.Forward(x);
        Assert.Equal(y1.AsSpan().ToArray(), y3.AsSpan().ToArray());
    }

    [Fact]
    public void MixtureOfRecursionsLayer_Forward_PreservesShapeAndDeterministicOutput()
    {
        var mor = new MixtureOfRecursionsLayer<float>(modelDimension: 16, feedForwardDimension: 32, maxDepth: 4, seed: 101);
        Assert.Equal(4, mor.MaxDepth);
        var x = Tensor<float>.CreateRandom(2, 6, 16);
        var y1 = mor.Forward(x);
        var y2 = mor.Forward(x);

        Assert.Equal(x.Shape.ToArray(), y1.Shape.ToArray());
        Assert.Equal(y1.AsSpan().ToArray(), y2.AsSpan().ToArray());
        foreach (float v in y1.AsSpan())
        {
            Assert.False(float.IsNaN(v) || float.IsInfinity(v));
        }
    }

    [Fact]
    public void SparseTopKStrategy_PullOffSafeAndContrastiveSkewKL_ComputesFiniteLoss()
    {
        var studentLogits = new Tensor<float>(new[] { 2, 4 }, new Vector<float>(new[]
        {
            4.0f, 0.1f, -0.2f, -0.5f,
            0.2f, 2.5f, 0.1f, -0.3f,
        }));
        var teacherLogits = new Tensor<float>(new[] { 2, 4 }, new Vector<float>(new[]
        {
            2.0f, 1.5f, 0.0f, -0.5f,
            0.5f, 2.0f, 0.3f, -0.1f,
        }));
        var labels = new Tensor<int>(new[] { 2 }, new Vector<int>(new[] { 0, 1 }));

        var baseStrat = new SparseTopKTailBucketDistillationStrategy<float>(topK: 3, temperature: 2.0, alpha: 0.5);
        var gatedStrat = new SparseTopKTailBucketDistillationStrategy<float>(topK: 3, temperature: 2.0, alpha: 0.5)
        {
            UsePullOffSafeGating = true,
            PullOffConfidenceThreshold = 0.50,
            UseContrastiveSkewKL = true,
            ContrastiveSkewAlpha = 0.10,
            ContrastivePenaltyBeta = 0.25,
        };

        float baseLoss = baseStrat.ComputeLossTensor(studentLogits, teacherLogits, trueLabelIndices: labels).GetFlat(0);
        float gatedLoss = gatedStrat.ComputeLossTensor(studentLogits, teacherLogits, trueLabelIndices: labels).GetFlat(0);

        Assert.False(float.IsNaN(baseLoss) || float.IsInfinity(baseLoss));
        Assert.False(float.IsNaN(gatedLoss) || float.IsInfinity(gatedLoss));
        Assert.True(gatedLoss > 0f);
    }

    [Fact]
    public void KnowledgeDistillationOptions_OnPolicyAndResumeValidation_Works()
    {
        var opts = new KnowledgeDistillationOptions<float, Matrix<float>, Matrix<float>>
        {
            ValidateAfterEpoch = false,
            EnableOnPolicyRollouts = true,
            OnPolicyRolloutInterval = 4,
            OnPolicyRolloutTokens = 16,
            CheckpointResumeIntervalSteps = 256,
            CheckpointResumePath = "ckpt_resume.bin",
        };
        opts.Validate();

        opts.OnPolicyRolloutInterval = 0;
        Assert.Throws<ArgumentOutOfRangeException>(() => opts.Validate());
    }

    [Fact]
    public async Task AiModelBuilder_EndToEnd_WithManifoldHyperConnectionAndMixtureOfRecursions_BuildsAndPredicts()
    {
        var layers = new List<AiDotNet.Interfaces.ILayer<float>>
        {
            new DenseLayer<float>(16),
            new ManifoldHyperConnectionLayer<float>(featureSize: 16, numStreams: 4),
            new MixtureOfRecursionsLayer<float>(modelDimension: 16, feedForwardDimension: 32, maxDepth: 3, seed: 7),
            new DenseLayer<float>(4),
        };
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: AiDotNet.Enums.InputType.OneDimensional,
            taskType: AiDotNet.Enums.NeuralNetworkTaskType.Regression,
            inputSize: 8,
            outputSize: 4,
            layers: layers);
        var model = new FeedForwardNeuralNetwork<float>(arch);

        var x = Tensor<float>.CreateRandom(4, 8);
        var y = Tensor<float>.CreateRandom(4, 4);

        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .BuildAsync(x, y);

        var pred = result.Predict(x);
        Assert.Equal(4, pred.Shape[0]);
        Assert.Equal(4, pred.Shape[1]);
        foreach (float v in pred.AsSpan())
        {
            Assert.False(float.IsNaN(v) || float.IsInfinity(v));
        }
    }
}
