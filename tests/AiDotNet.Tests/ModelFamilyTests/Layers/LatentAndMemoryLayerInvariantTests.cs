using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Layers;

// Subscribes the value-residual, Engram and recurrent-depth layers to the LayerTestBase invariant harness.
// The two-input layers run with their positional companion (the first-layer value, the token ids) and only the
// primary input is perturbed.

public sealed class ValueResidualLayerInvariantTests : LayerTestBase<double>
{
    protected override int[] InputShape => [2, 3, 4];
    protected override int[][] CompanionInputShapes(int[] primaryShape) => [primaryShape];
    protected override ILayer<double> CreateLayer() => new ValueResidualLayer<double>(4);
}

public sealed class ValueResidualLayerPackedInvariantTests : LayerTestBase<double>
{
    protected override int[] InputShape => [2, 3, 8];
    protected override ILayer<double> CreateLayer() => new ValueResidualLayer<double>(4);
}

public sealed class EngramConditionalMemoryLayerInvariantTests : LayerTestBase<double>
{
    // Hidden states [B, T, 8] with the token ids [B, T] as the companion (the harness's values round to
    // integer keys, which is all the hash needs).
    protected override int[] InputShape => [2, 4, 8];
    protected override int[][] CompanionInputShapes(int[] primaryShape) => [[primaryShape[0], primaryShape[1]]];
    protected override ILayer<double> CreateLayer() => new EngramConditionalMemoryLayer<double>(8, 31, 4);
}

public sealed class EngramConditionalMemoryLayerPackedInvariantTests : LayerTestBase<double>
{
    // The packed single-tensor form: 8 hidden features followed by one token-id channel.
    protected override int[] InputShape => [1, 4, 9];
    protected override ILayer<double> CreateLayer() => new EngramConditionalMemoryLayer<double>(8, 31, 4);
}

public sealed class RecurrentDepthBlockLayerInvariantTests : LayerTestBase<double>
{
    protected override int[] InputShape => [1, 3, 8];
    protected override ILayer<double> CreateLayer() =>
        new RecurrentDepthBlockLayer<double>(8, 2, 16, meanIterations: 2, coreLayerCount: 1, backpropIterations: 2);
}
