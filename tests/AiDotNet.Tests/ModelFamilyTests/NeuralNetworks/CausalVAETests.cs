using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.NeuralNetworks;

public class CausalVAETests : NeuralNetworkModelTestBase<double>
{
    // One image of 8 x 8 pixels in, the values of its three concepts out.
    protected override int[] InputShape => [1, 8, 8];
    protected override int[] OutputShape => [3];

    protected override INeuralNetworkModel<double> CreateNetwork() => new CausalVAE<double>(
        new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.Regression,
            inputDepth: 1, inputHeight: 8, inputWidth: 8, outputSize: 3),
        concepts: 3,
        new CausalVAEOptions { EncoderUnits = [32], DecoderUnits = [32], MaskUnits = 8, Seed = 2 });
}
