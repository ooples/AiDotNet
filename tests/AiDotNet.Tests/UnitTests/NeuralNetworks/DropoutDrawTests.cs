using System.Linq;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

public class DropoutDrawTests
{
    /// <summary>
    /// The masks of successive steps are independent: with a rate of 0.8, two of them keep the same unit with a chance of
    /// 0.2 * 0.2 = 0.04. Seeds that differed only in their low bits gave masks that shared most of their units.
    /// </summary>
    [Theory]
    [InlineData(1)]
    [InlineData(42)]
    [InlineData(1234567)]
    public void SuccessiveMasks_AreIndependent(int seed)
    {
        const int units = 20000, steps = 12;
        var layer = new DropoutLayer<double>(0.8) { RandomSeed = seed };
        layer.SetTrainingMode(true);
        var ones = Tensor<double>.CreateDefault([1, units], 1.0);
        var kept = Enumerable.Range(0, steps).Select(_ => layer.Forward(ones).ToArray().Select(v => v != 0).ToArray()).ToArray();

        Assert.All(kept, mask => Assert.InRange(mask.Count(k => k) / (double)units, 0.18, 0.22));
        for (int i = 0; i < steps; i++)
            for (int j = i + 1; j < steps; j++)
                Assert.InRange(kept[i].Zip(kept[j], (a, b) => a && b).Count(both => both) / (double)units, 0.03, 0.05);
    }
}
