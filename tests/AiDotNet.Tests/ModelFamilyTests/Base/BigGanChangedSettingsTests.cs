using System.Threading.Tasks;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

public class BigGanChangedSettingsTests
{
    [Fact(Timeout = 120000)]
    public async Task BigGan_ChangedSettingsGate_SkipsDisabledAuxiliaryWeights_AndAppliesEnabledWeights()
    {
        await Task.Yield();
        BigGAN<float> CreateBigGan(bool enableFeatureMatching)
        {
            var gan = new BigGAN<float>(new BigGANOptions
            {
                LatentSize = 16, NumClasses = 10, ClassEmbeddingDim = 8, ImageChannels = 1, ImageHeight = 8, ImageWidth = 8,
                GeneratorChannels = 8, DiscriminatorChannels = 8, CriticIterations = 1, AverageDecay = 0, Seed = 17,
            });
            if (enableFeatureMatching)
            {
                gan.EnableFeatureMatching();
                gan.FeatureMatchingLayers = [0];
                gan.FeatureMatchingWeight = 2.0;
            }
            return gan;
        }

        var noise = new Tensor<float>([2, 16]);
        var images = new Tensor<float>([2, 1, 8, 8]);
        for (int i = 0; i < noise.Length; i++) noise[i] = ((i * 19) % 13 - 6) * 0.1f;
        for (int i = 0; i < images.Length; i++) images[i] = ((i * 23) % 11 - 5) * 0.1f;

        // Default BigGAN has UseFeatureMatching=false and gradient penalty off: switched-off weights are skipped.
        var defaultOutcomes = AiDotNet.Tests.ModelFamilyTests.Base.ChangedSettingsGate.CheckNetwork<float>(
            typeof(BigGanChangedSettingsTests),
            nameof(BigGan_ChangedSettingsGate_SkipsDisabledAuxiliaryWeights_AndAppliesEnabledWeights),
            () => CreateBigGan(enableFeatureMatching: false),
            net => net.Train(noise, images));
        Assert.False(defaultOutcomes.ContainsKey("Single.FeatureMatchingWeight"));
        Assert.False(defaultOutcomes.ContainsKey("Single.AuxiliaryLossWeight"));
        Assert.Equal("Matches", defaultOutcomes["Single.LearningRate"]);

        // When feature matching is enabled, both FeatureMatchingWeight and AuxiliaryLossWeight must reach the step.
        var enabledOutcomes = AiDotNet.Tests.ModelFamilyTests.Base.ChangedSettingsGate.CheckNetwork<float>(
            typeof(BigGanChangedSettingsTests),
            nameof(BigGan_ChangedSettingsGate_SkipsDisabledAuxiliaryWeights_AndAppliesEnabledWeights),
            () => CreateBigGan(enableFeatureMatching: true),
            net => net.Train(noise, images));
        Assert.Equal("Matches", enabledOutcomes["Single.FeatureMatchingWeight"]);
        Assert.Equal("Matches", enabledOutcomes["Single.AuxiliaryLossWeight"]);
    }
}
