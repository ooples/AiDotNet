using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.NeuralNetworks;

public class Word2VecTests : NeuralNetworkModelTestBase<float>
{
    // Each token id gets its word vector of the default 100 values.
    protected override int[] InputShape => [1, 4];
    protected override int[] OutputShape => [1, 4, 100];

    protected override INeuralNetworkModel<float> CreateNetwork()
        => new Word2Vec<float>();
}
