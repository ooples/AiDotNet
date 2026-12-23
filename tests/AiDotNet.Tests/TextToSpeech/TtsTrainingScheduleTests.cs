using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech;
using AiDotNet.TextToSpeech.Classic;
using AiDotNet.TextToSpeech.Latest;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>Training follows the phases and learning rates of the papers and released code without the caller's help.</summary>
public class TtsTrainingScheduleTests
{
    private static NeuralNetworkArchitecture<double> Architecture() => new(
        InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 8, outputSize: 8) { RandomSeed = 11 };

    private static Tensor<double> Tokens() => new([10.0, 17, 24, 31, 38], [5]);

    private static Tensor<double> Mel()
        => new(Enumerable.Range(0, 14 * 8).Select(i => Math.Sin(0.4 * (i / 8) + 0.3 * (i % 8))).ToArray(), [14, 8]);

    private static SpeedySpeech<double> Speedy(bool local = false) => new(Architecture(), new SpeedySpeechOptions
    {
        HiddenDim = 16, EncoderDim = 16, MelChannels = 8, EncoderDilations = [1, 2], DecoderDilations = [1, 2], MelMean = 0.0, MelStd = 1.0,
        PhonemeLocalPositions = local,
    });

    [Fact]
    public void SpeedySpeech_NumbersTheFramesOfTheUtteranceUnlessAskedForThePapersPositions()
    {
        Assert.False(new SpeedySpeechOptions().PhonemeLocalPositions);
        var sample = new TtsTrainingSample<double> { Tokens = Tokens(), Mel = Mel(), Durations = [3, 3, 3, 3, 2] };
        using var released = Speedy();
        using var paper = Speedy(local: true);
        Assert.NotEqual(released.EvaluateTrainingObjective(sample), paper.EvaluateTrainingObjective(sample));
        // One phoneme over all frames has the same positions either way.
        var single = new TtsTrainingSample<double> { Tokens = new Tensor<double>([10.0], [1]), Mel = Mel(), Durations = [14] };
        Assert.Equal(released.EvaluateTrainingObjective(single), paper.EvaluateTrainingObjective(single));
    }

    /// <summary>PyTorch's <c>ReduceLROnPlateau(factor=0.5, patience=3)</c> halves the rate in the fourth epoch without a better
    /// loss.</summary>
    [Fact]
    public void SpeedySpeech_HalvesItsRateWhenTheLossStopsFalling()
    {
        using var model = Speedy();
        var optimizer = Assert.IsAssignableFrom<GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>>>(
            PrivateState.Required(typeof(SpeedySpeech<double>), "_optimizer", model));
        for (int epoch = 0; epoch < 4; epoch++) model.EndEpoch(1.0);
        Assert.Equal(0.002, optimizer.GetCurrentLearningRate(), 12);
        model.EndEpoch(1.0);
        Assert.Equal(0.001, optimizer.GetCurrentLearningRate(), 12);
    }

    /// <summary>NATSpeech redraws the weights of its convolution blocks Xavier uniform and keeps PyTorch's biases.</summary>
    [Fact]
    public void MegaTtsConvolutionBlocks_StartAsNatSpeech()
    {
        var blocks = new MegaTtsConvBlocks<double>(AiDotNetEngine.Current, new List<LayerBase<double>>(), 64, 80, 5, 1);
        var weight = blocks.Blocks[0][0].Conv.Kernel().ToArray();
        double bound = Math.Sqrt(6.0 / ((64 + 128) * 5));
        Assert.All(weight, value => Assert.InRange(value, -bound, bound));
        Assert.InRange(Math.Sqrt(weight.Average(value => value * value)) / (bound / Math.Sqrt(3)), 0.97, 1.03);
    }
}
