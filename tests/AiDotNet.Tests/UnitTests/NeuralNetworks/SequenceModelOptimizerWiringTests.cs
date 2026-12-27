using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// Regression tests verifying that sequence, recurrent, attention, memory, and SSM neural networks
/// wire their constructor-configured or caller-supplied <c>_optimizer</c> into
/// <see cref="NeuralNetworkBase{T}.SetBaseTrainOptimizer"/> so <c>Train()</c> honors custom
/// optimizers and options learning rates instead of silently falling back to the base default.
/// </summary>
public class SequenceModelOptimizerWiringTests
{
    private static double ParameterDeltaL2(Vector<double> before, Vector<double> after)
    {
        double sum = 0.0;
        for (int i = 0; i < before.Length; i++)
        {
            double diff = after[i] - before[i];
            sum += diff * diff;
        }
        return Math.Sqrt(sum);
    }

    private static double MeasureDelta(
        NeuralNetworkBase<double> network,
        Tensor<double> input,
        Tensor<double> target)
    {
        var before = network.GetParameters().Clone();
        network.Train(input, target);
        var after = network.GetParameters();
        return ParameterDeltaL2(before, after);
    }

    [Fact]
    public void GRUNeuralNetwork_HonorsOptionsLearningRate()
    {
        var archLow = new NeuralNetworkArchitecture<double>(
            inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputDepth: 2,
            inputHeight: 4,
            inputWidth: 4,
            outputSize: 4);
        var archHigh = new NeuralNetworkArchitecture<double>(
            inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputDepth: 2,
            inputHeight: 4,
            inputWidth: 4,
            outputSize: 4);

        var lowNet = new GRUNeuralNetwork<double>(archLow, options: new GRUOptions { LearningRate = 1e-7 });
        var highNet = new GRUNeuralNetwork<double>(archHigh, options: new GRUOptions { LearningRate = 5e-2 });
        highNet.SetParameters(lowNet.GetParameters().Clone());

        var input = new Tensor<double>(new[] { 1, 2, 4 });
        var target = new Tensor<double>(new[] { 1, 4 });
        for (int i = 0; i < input.Length; i++) input[i] = 0.1 * (i + 1);
        for (int i = 0; i < target.Length; i++) target[i] = 1.0;

        double lowDelta = MeasureDelta(lowNet, input, target);
        double highDelta = MeasureDelta(highNet, input, target);

        Assert.True(highDelta > lowDelta * 100.0,
            $"Expected GRU options.LearningRate to control step size, but highDelta={highDelta}, lowDelta={lowDelta}.");
    }

    [Fact]
    public void LSTMNeuralNetwork_HonorsCustomOptimizer()
    {
        var arch = new NeuralNetworkArchitecture<double>(
            inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputDepth: 2,
            inputHeight: 4,
            inputWidth: 4,
            outputSize: 4);

        var lowOpt = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
            null, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 1e-7 });
        var highOpt = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
            null, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 5e-2 });

        var lowNet = new LSTMNeuralNetwork<double>(lowOpt, arch, null, (IActivationFunction<double>?)null, null, null);
        var highNet = new LSTMNeuralNetwork<double>(highOpt, arch, null, (IActivationFunction<double>?)null, null, null);
        highNet.SetParameters(lowNet.GetParameters().Clone());

        var input = new Tensor<double>(new[] { 1, 2, 4 });
        var target = new Tensor<double>(new[] { 1, 4 });
        for (int i = 0; i < input.Length; i++) input[i] = 0.1 * (i + 1);
        for (int i = 0; i < target.Length; i++) target[i] = 1.0;

        double lowDelta = MeasureDelta(lowNet, input, target);
        double highDelta = MeasureDelta(highNet, input, target);

        Assert.True(highDelta > lowDelta * 100.0,
            $"Expected LSTM custom optimizer to control step size, but highDelta={highDelta}, lowDelta={lowDelta}.");
    }

    [Fact]
    public void AttentionNetwork_HonorsCustomOptimizer()
    {
        var arch = new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: 8,
            outputSize: 4);

        var lowOpt = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
            null, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 1e-7 });
        var highOpt = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
            null, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 5e-2 });

        var lowNet = new AttentionNetwork<double>(arch, sequenceLength: 4, embeddingSize: 8, optimizer: lowOpt);
        var highNet = new AttentionNetwork<double>(arch, sequenceLength: 4, embeddingSize: 8, optimizer: highOpt);
        highNet.SetParameters(lowNet.GetParameters().Clone());

        var input = new Tensor<double>(new[] { 1, 8 });
        var target = new Tensor<double>(new[] { 1, 4 });
        for (int i = 0; i < input.Length; i++) input[i] = 0.1 * (i + 1);
        for (int i = 0; i < target.Length; i++) target[i] = 1.0;

        double lowDelta = MeasureDelta(lowNet, input, target);
        double highDelta = MeasureDelta(highNet, input, target);

        Assert.True(highDelta > lowDelta * 100.0,
            $"Expected AttentionNetwork custom optimizer to control step size, but highDelta={highDelta}, lowDelta={lowDelta}.");
    }

    [Fact]
    public void HopeNetwork_HonorsCustomOptimizer()
    {
        var arch = new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: 8,
            outputSize: 4);

        var lowOpt = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
            null, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 1e-7 });
        var highOpt = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
            null, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 5e-2 });

        var lowNet = new HopeNetwork<double>(arch, optimizer: lowOpt);
        var highNet = new HopeNetwork<double>(arch, optimizer: highOpt);
        highNet.SetParameters(lowNet.GetParameters().Clone());

        var input = new Tensor<double>(new[] { 1, 8 });
        var target = new Tensor<double>(new[] { 1, 256 });
        for (int i = 0; i < input.Length; i++) input[i] = 0.1 * (i + 1);
        for (int i = 0; i < target.Length; i++) target[i] = 0.5;

        double lowDelta = MeasureDelta(lowNet, input, target);
        double highDelta = MeasureDelta(highNet, input, target);

        Assert.True(highDelta > lowDelta * 100.0,
            $"Expected HopeNetwork custom optimizer to control step size, but highDelta={highDelta}, lowDelta={lowDelta}.");
    }

    [Fact]
    public void MemoryNetwork_HonorsCustomOptimizer()
    {
        var arch = new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: 8,
            outputSize: 4);

        var lowOpt = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
            null, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 1e-7 });
        var highOpt = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
            null, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 5e-2 });

        var lowNet = new MemoryNetwork<double>(arch, memorySize: 4, embeddingSize: 8, optimizer: lowOpt);
        var highNet = new MemoryNetwork<double>(arch, memorySize: 4, embeddingSize: 8, optimizer: highOpt);
        highNet.SetParameters(lowNet.GetParameters().Clone());

        var input = new Tensor<double>(new[] { 1, 8 });
        var target = new Tensor<double>(new[] { 1, 4 });
        for (int i = 0; i < input.Length; i++) input[i] = i % 8;
        for (int i = 0; i < target.Length; i++) target[i] = 1.0;

        double lowDelta = MeasureDelta(lowNet, input, target);
        double highDelta = MeasureDelta(highNet, input, target);

        Assert.True(highDelta > lowDelta * 100.0,
            $"Expected MemoryNetwork custom optimizer to control step size, but highDelta={highDelta}, lowDelta={lowDelta}.");
    }

    [Fact]
    public void DifferentiableNeuralComputer_HonorsCustomOptimizer()
    {
        var arch = new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: 8,
            outputSize: 4);

        var lowOpt = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
            null, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 1e-7 });
        var highOpt = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
            null, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 5e-2 });

        var lowNet = new DifferentiableNeuralComputer<double>(arch, memorySize: 4, memoryWordSize: 4, controllerSize: 8, readHeads: 1, optimizer: lowOpt, activationFunction: null);
        var highNet = new DifferentiableNeuralComputer<double>(arch, memorySize: 4, memoryWordSize: 4, controllerSize: 8, readHeads: 1, optimizer: highOpt, activationFunction: null);

        var input = new Tensor<double>(new[] { 8 });
        var target = new Tensor<double>(new[] { 4 });
        for (int i = 0; i < input.Length; i++) input[i] = 0.1 * (i + 1);
        for (int i = 0; i < target.Length; i++) target[i] = 1.0;

        // Warm up lazy interface layers so parameter vectors have identical length before/after Train().
        _ = lowNet.Predict(input);
        _ = highNet.Predict(input);
        highNet.SetParameters(lowNet.GetParameters().Clone());

        double lowDelta = MeasureDelta(lowNet, input, target);
        double highDelta = MeasureDelta(highNet, input, target);

        Assert.True(highDelta > lowDelta * 100.0,
            $"Expected DifferentiableNeuralComputer custom optimizer to control step size, but highDelta={highDelta}, lowDelta={lowDelta}.");
    }

    [Fact]
    public void VisionMambaModel_HonorsCustomOptimizer()
    {
        var arch = new NeuralNetworkArchitecture<double>(
            inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.ImageClassification,
            complexity: NetworkComplexity.Simple,
            inputDepth: 3,
            inputHeight: 16,
            inputWidth: 16,
            outputSize: 4);

        var options = new VisionMambaOptions
        {
            ImageHeight = 16,
            ImageWidth = 16,
            Channels = 3,
            PatchSize = 8,
            ModelDimension = 16,
            NumLayers = 1,
            StateDimension = 4,
            NumClasses = 4,
            Seed = 42,
        };

        var lowOpt = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
            null, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 1e-7 });
        var highOpt = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
            null, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 5e-2 });

        var lowNet = new VisionMambaModel<double>(arch, options: options, optimizer: lowOpt);
        var highNet = new VisionMambaModel<double>(arch, options: options, optimizer: highOpt);
        highNet.SetParameters(lowNet.GetParameters().Clone());

        var input = new Tensor<double>(new[] { 1, 3, 16, 16 });
        var target = new Tensor<double>(new[] { 1, 4 });
        for (int i = 0; i < input.Length; i++) input[i] = 0.01 * ((i % 7) + 1);
        target[0] = 1.0;

        double lowDelta = MeasureDelta(lowNet, input, target);
        double highDelta = MeasureDelta(highNet, input, target);

        Assert.True(highDelta > lowDelta * 100.0,
            $"Expected VisionMambaModel custom optimizer to control step size, but highDelta={highDelta}, lowDelta={lowDelta}.");
    }
}
