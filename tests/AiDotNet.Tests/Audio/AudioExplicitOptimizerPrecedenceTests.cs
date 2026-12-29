using AiDotNet.Audio.Classification;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

public class AudioExplicitOptimizerPrecedenceTests
{
    private static NeuralNetworkArchitecture<double> CreateTinyArchitecture() =>
        new(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.MultiLabelClassification,
            complexity: NetworkComplexity.Simple,
            inputSize: 16,
            outputSize: 4);

    [Fact]
    public void AudioEventDetector_ExplicitOptimizer_TakesPrecedenceOverAdoptedOptimizer()
    {
        var architecture = CreateTinyArchitecture();
        var options = new AudioEventDetectorOptions
        {
            NumMels = 16,
            FftSize = 64,
            HopLength = 32,
            SampleRate = 16000,
        };

        var probe = new AudioEventDetector<double>(architecture, options);
        var explicitOptimizer = new GradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(probe);

        var model = new AudioEventDetector<double>(architecture, options, optimizer: explicitOptimizer);

        Assert.Same(explicitOptimizer, model.ActiveStepOptimizer);
        Assert.True(((IOwnTrainingSetup<double>)model).DeclaresTrainingOptimizer);

        // Calling AdoptConfiguredOptimizer or ReplaceDefaultedOptimizer must not overwrite an explicitly passed constructor optimizer.
        var fallbackOptimizer = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(model);
        model.AdoptConfiguredOptimizer(fallbackOptimizer);
        model.ReplaceDefaultedOptimizer(fallbackOptimizer);

        Assert.Same(explicitOptimizer, model.ActiveStepOptimizer);
        Assert.True(((IOwnTrainingSetup<double>)model).DeclaresTrainingOptimizer);
    }

    [Fact]
    public void AudioEventDetector_NullOptimizer_AdoptsDefaultAsReplaceable()
    {
        var architecture = CreateTinyArchitecture();
        var options = new AudioEventDetectorOptions
        {
            NumMels = 16,
            FftSize = 64,
            HopLength = 32,
            SampleRate = 16000,
        };

        var model = new AudioEventDetector<double>(architecture, options, optimizer: null);

        Assert.NotNull(model.ActiveStepOptimizer);
        Assert.IsType<AdamOptimizer<double, Tensor<double>, Tensor<double>>>(model.ActiveStepOptimizer);

        // Because the default was adopted (not explicitly configured), ReplaceDefaultedOptimizer can replace it.
        var replacement = new GradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(model);
        model.ReplaceDefaultedOptimizer(replacement);

        Assert.Same(replacement, model.ActiveStepOptimizer);
    }
}
