using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.NeuralNetworks;

public class CycleGANTests : GANModelTestBase<float>
{
    // The published networks at a small width on 16x16 images.
    protected override int[] InputShape => [1, 3, 16, 16];
    protected override int[] OutputShape => [1, 3, 16, 16];

    protected override INeuralNetworkModel<float> CreateNetwork()
        => new CycleGAN<float>(new CycleGANOptions
        {
            ImageHeight = 16,
            ImageWidth = 16,
            GeneratorChannels = 4,
            ResidualBlocks = 1,
            DiscriminatorChannels = 4,
            DiscriminatorLayers = 1,
        });
}
