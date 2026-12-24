using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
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

    /// <summary>The margin loss is defined for one class per image, so the targets are one-hot rows.</summary>
    protected override Tensor<float> CreateRandomTargetTensor(int[] shape, Random rng)
    {
        var target = new Tensor<float>(shape);
        int classes = shape[^1];
        for (int row = 0; row < target.Length / classes; row++) target[row * classes + rng.Next(classes)] = 1f;
        return target;
    }
}
