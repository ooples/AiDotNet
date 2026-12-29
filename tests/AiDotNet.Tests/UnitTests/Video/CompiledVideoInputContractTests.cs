using System;
using System.Linq;
using System.Reflection;
using AiDotNet.Configuration;
using AiDotNet.Engines;
using AiDotNet.Enums;
using AiDotNet.Inference;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Enhancement;
using AiDotNet.Video.Options;
using AiDotNet.Video.Restoration;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Video;

public class CompiledVideoInputContractTests
{
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void CompiledPredictionsValidateEachClipAndRecoverAfterAnInvalidPixel(bool vrt)
    {
        var outside = AiDotNetEngine.Current;
        int size = vrt ? 8 : 32;
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.FourDimensional, taskType: NeuralNetworkTaskType.Regression,
            inputFrames: 2, inputDepth: 3, inputHeight: size, inputWidth: size, outputSize: 4) { RandomSeed = 117 };
        NeuralNetworkBase<float> network = vrt
            ? new VRT<float>(architecture, optimizer: null, lossFunction: null, options: new VRTOptions
            {
                EmbedDim = 16, NumFrames = 2, NumBlocks = 4, ScaleFactor = 2,
            })
            : new BasicVSRPlusPlus<float>(architecture, options: new BasicVSRPlusPlusOptions
            {
                ScaleFactor = 2, NumFeatures = 8, NumResidualBlocks = 1, NumPropagations = 1, LearningRate = 1e-2,
            });
        using var result = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureGpuAcceleration(new GpuAccelerationConfig { UsageLevel = GpuUsageLevel.AlwaysCpu })
            .ConfigureModel(network)
            .ConfigureJitCompilation(JitCompilationConfig.Default)
            .BuildForInference();
        int[] shape = [2, 3, size, size];
        var random = new Random(117);
        var values = Enumerable.Range(0, 6 * size * size).Select(_ => (float)random.Next(256)).ToArray();
        Tensor<float> Clip(float pixel)
        {
            var data = values.ToArray();
            data[^1] = pixel;
            return new Tensor<float>(data, shape);
        }

        using var low = Clip(0f);
        using var high = Clip(255f);
        using var first = result.Predict(low);
        var expected = first.ToArray();
        using var second = result.Predict(high);
        var field = result.GetType().GetField("_compiledPredictor", BindingFlags.NonPublic | BindingFlags.Instance);
        var predictor = Assert.IsType<CompiledNeuralPredictor<float>>(field?.GetValue(result));
        Assert.Equal(2, predictor.CompiledPredictionCount);
        Assert.False(expected.SequenceEqual(second.ToArray()));

        foreach (var invalid in new[] { -1f, 256f, float.NaN, float.PositiveInfinity, float.NegativeInfinity })
        {
            using var bad = Clip(invalid);
            Assert.Throws<InputContractViolationException>(() => result.Predict(bad));
            Assert.Same(outside, AiDotNetEngine.Current);
        }
        using var again = result.Predict(low);
        Assert.Equal(3, predictor.CompiledPredictionCount);
        Assert.Equal(expected, again.ToArray());
        using var warm = Assert.IsType<AiDotNet.Models.Results.AiModelResult<float, Tensor<float>, Tensor<float>>>(result.Clone());
        using var zeros = new Tensor<float>(shape);
        using var probe = warm.Predict(zeros);
        using var replay = warm.Predict(low);
        Assert.Equal(expected, replay.ToArray());
        Assert.Same(outside, AiDotNetEngine.Current);
    }
}
