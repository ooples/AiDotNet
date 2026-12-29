using AiDotNet.Audio.SpeechRecognition;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Audio;

public class CTCDecoderOptimizerTests
{
    [Fact]
    public void TrainingOwnerCanReplaceTheDecoderDefaultButNotAnExplicitOptimizer()
    {
        var options = new CTCDecoderOptions
        {
            EncoderDim = 8, NumEncoderLayers = 1, NumAttentionHeads = 2,
            FeedForwardDim = 16, NumMels = 4, VocabSize = 5
        };
        using var model = new CTCDecoder<double>(new NeuralNetworkArchitecture<double>(
            inputFeatures: options.NumMels, outputSize: options.VocabSize), options);
        var fallback = model.ResolveTrainingOptimizer();
        Assert.IsType<AdamWOptimizer<double, Tensor<double>, Tensor<double>>>(fallback);

        var owner = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(model);
        model.ReplaceDefaultedOptimizer(owner);
        Assert.Same(owner, model.ResolveTrainingOptimizer());
        Assert.Same(owner, model.ActiveStepOptimizer);

        model.SetBaseTrainOptimizer(owner);
        model.ReplaceDefaultedOptimizer(fallback);
        Assert.Same(owner, model.ResolveTrainingOptimizer());
        model.SetBaseTrainOptimizer(null);
        Assert.Same(fallback, model.ResolveTrainingOptimizer());
    }
}
