using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech;
using AiDotNet.TextToSpeech.CodecBased;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

public sealed class NaturalSpeechLossTests
{
    [Fact]
    public void EvaluationIsRepeatableAndReportsTheSoftDtwWarpPenalty()
    {
        var options = new NaturalSpeechOptions
        {
            HiddenDim = 16, NumHeads = 2, NumEncoderLayers = 1, FilterChannels = 32,
            DurationFilter = 8, UpsamplingFilter = 4, Couplings = 2, CouplingLayers = 1,
            UpsampleRates = [4, 4], UpsampleKernels = [8, 8], UpsampleInitialChannels = 16,
            ResblockKernels = [3], ResblockDilations = [[1, 3]], DiscriminatorPeriods = [2, 3],
            DiscriminatorWidthDivisor = 16, MemorySize = 8, FftSize = 64, HopSize = 16,
            SampleRate = 4000, MelChannels = 8, SegmentFrames = 8
        };
        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>();
        builder.ConfigureModel(new NaturalSpeech<float>(new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 4, outputSize: 512), options));
        using var result = builder.BuildForInference();
        var model = Assert.IsType<NaturalSpeech<float>>(result.Model);
        var tokens = new Tensor<float>(new float[] { 118, 25, 22, 93 }, new[] { 4 });
        var sample = Recording(tokens, options);
        var loss = model.EvaluateTrainingObjective(sample);
        Assert.True(!float.IsNaN(loss) && !float.IsInfinity(loss));
        Assert.Equal(loss, model.EvaluateTrainingObjective(sample));
        double warp = options.SoftDtwWarp;
        options.SoftDtwWarp = 2 * warp;
        var changed = model.EvaluateTrainingObjective(sample);
        Assert.True(!float.IsNaN(changed) && !float.IsInfinity(changed));
        Assert.NotEqual(loss, changed);
        Assert.Equal(changed, model.EvaluateTrainingObjective(sample));
        options.SoftDtwWarp = warp;
        Assert.Equal(loss, model.EvaluateTrainingObjective(sample));
    }

    internal static TtsTrainingSample<T> Recording<T>(Tensor<T> tokens, NaturalSpeechOptions options)
    {
        int samples = 32 * options.HopSize;
        var ops = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<T>();
        var audio = new Tensor<T>(new[] { samples });
        for (int i = 0; i < samples; i++)
            audio[i] = ops.FromDouble(0.4 * Math.Sin(2 * Math.PI * 180 / options.SampleRate * i)
                + 0.2 * Math.Sin(2 * Math.PI * 470 / options.SampleRate * i));
        return new TtsTrainingSample<T> { Tokens = tokens, Audio = audio };
    }
}
