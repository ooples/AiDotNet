using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.NeuralNetworks;

public class DenseNetNetworkTests : NeuralNetworkModelTestBase<float>
{
    // Per Huang et al. 2017: CIFAR-10 uses 32x32 input with 10 classes
    protected override int[] InputShape => [1, 3, 32, 32];
    protected override int[] OutputShape => [10];

    protected override INeuralNetworkModel<float> CreateNetwork()
    {
        // CIFAR variant per paper: 3 blocks, growth rate 12, small stem
        var options = new DenseNetOptions
        {
            Variant = DenseNetVariant.Custom,
            NumClasses = 10,
            InputHeight = 32,
            InputWidth = 32,
            InputChannels = 3,
            GrowthRate = 12,
            CompressionFactor = 0.5,
            CustomBlockLayers = [4, 4, 4] // 3 blocks per CIFAR paper
        };

        // The model's own default loss: cross-entropy on the raw class scores, as the paper trains.
        return new DenseNetNetwork<float>(options);
    }
}
