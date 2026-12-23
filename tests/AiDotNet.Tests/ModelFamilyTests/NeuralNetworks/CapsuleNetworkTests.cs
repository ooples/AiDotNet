using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.NeuralNetworks;

public class CapsuleNetworkTests : NeuralNetworkModelTestBase<float>
{
    // CapsuleNetwork per Sabour et al. 2017 ("Dynamic Routing Between Capsules"):
    // 28×28×1 MNIST input, one capsule length per class.
    protected override int[] InputShape => [1, 28, 28];
    protected override int[] OutputShape => [10];

    protected override INeuralNetworkModel<float> CreateNetwork()
        => new CapsuleNetwork<float>();
}
