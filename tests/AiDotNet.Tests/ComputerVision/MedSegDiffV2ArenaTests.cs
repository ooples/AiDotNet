using System;
using System.Linq;
using AiDotNet.ComputerVision.Segmentation.Diffusion;
using AiDotNet.ComputerVision.Segmentation.Medical;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

[Collection("InferenceArena")]
public sealed class MedSegDiffV2ArenaTests
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void CompiledDenoiserMatchesEagerAcrossStepsAndEnsembleMembers(bool medical)
    {
        NeuralNetworkBase<double> Network()
        {
            var arch = new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
                NetworkComplexity.Deep, inputSize: 0, inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 1);
            return medical
                ? new MedSegDiffV2<double>(arch, options: new MedSegDiffV2Options
                {
                    Seed = 23, NumClasses = 1, ModelChannels = 32, ChannelMultipliers = [1, 2],
                    ResBlocksPerLevel = 1, DiffusionSteps = 21, EnsembleSize = 2
                })
                : new MedSegDiffV2Segmentation<double>(arch, options: new MedSegDiffV2SegmentationOptions
                {
                    Seed = 23, NumClasses = 1, ModelChannels = 32, ChannelMultipliers = [1, 2],
                    ResBlocksPerLevel = 1, DiffusionSteps = 21, EnsembleSize = 2
                });
        }

        var image = new Tensor<double>(Enumerable.Range(0, 3 * 32 * 32).Select(i => Math.Sin(i * 0.13)).ToArray(),
            new[] { 1, 3, 32, 32 });
        var model = Network();
        using var eager = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureJitCompilation(new AiDotNet.Configuration.JitCompilationConfig { Enabled = false })
            .BuildForInference();
        var expected = eager.Predict(image).ToArray();
        using var compiled = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(Network())
            .ConfigureJitCompilation(new AiDotNet.Configuration.JitCompilationConfig { Enabled = true, ThrowOnFailure = true })
            .BuildForInference();
        Assert.Equal(expected, compiled.Predict(image).ToArray());
    }

    [Fact]
    public void TwoReverseChainsMatchWithoutScratchReuseAndDoNotAlias()
    {
        var arch = new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Deep, inputSize: 0, inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 1);
        var options = new MedSegDiffV2SegmentationOptions
        {
            Seed = 23, NumClasses = 1, ModelChannels = 32, ChannelMultipliers = [1, 2],
            ResBlocksPerLevel = 1, DiffusionSteps = 21, EnsembleSize = 2
        };
        var image = new Tensor<double>(Enumerable.Range(0, 3 * 32 * 32).Select(i => Math.Sin(i * 0.13)).ToArray(),
            new[] { 1, 3, 32, 32 });
        var input = image.ToArray();
        using var fit = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(new MedSegDiffV2Segmentation<double>(arch, options: options))
            .BuildForInference();
        bool enabled = InferenceArenaSettings.Enabled;
        bool recycle = InferenceArenaSettings.RecycleLayerScratch;
        bool diffusion = InferenceArenaSettings.DiffusionDenoiseEnabled;
        try
        {
            InferenceArenaSettings.Enabled = true;
            InferenceArenaSettings.RecycleLayerScratch = true;
            InferenceArenaSettings.DiffusionDenoiseEnabled = true;
            var recycled = fit.Predict(image);
            var snapshot = recycled.ToArray();
            Assert.All(snapshot, v => Assert.InRange(v, 0.0, 1.0));
            Assert.Equal(snapshot, fit.Predict(image).ToArray());
            InferenceArenaSettings.Enabled = false;
            Assert.Equal(snapshot, fit.Predict(image).ToArray());
            Assert.Equal(snapshot, recycled.ToArray());
            Assert.Equal(input, image.ToArray());
        }
        finally
        {
            InferenceArenaSettings.DiffusionDenoiseEnabled = diffusion;
            InferenceArenaSettings.RecycleLayerScratch = recycle;
            InferenceArenaSettings.Enabled = enabled;
        }
    }
}
