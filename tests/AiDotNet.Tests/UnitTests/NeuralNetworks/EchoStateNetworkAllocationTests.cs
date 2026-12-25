using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// Guards the fixed-matrix execution path used while an echo-state reservoir runs over a sequence.
/// </summary>
public sealed class EchoStateNetworkAllocationTests
{
    [Fact]
    public void Predict_OverALongSequence_ReusesFixedWeightLayouts()
    {
        const int width = 64;
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputSize: width,
            outputSize: 1);
        using var model = new EchoStateNetwork<float>(
            architecture,
            reservoirSize: width,
            reservoirInputScalarActivation: null);
        var input = new Tensor<float>([200, width]);
        for (int i = 0; i < input.Length; i++)
            input[i] = (i % width + 1) / 100f;

        // Warm JIT and engine dispatch. The next prediction runs all 200 steps again.
        _ = model.Predict(input);

#if NET5_0_OR_GREATER
        long before = GC.GetAllocatedBytesForCurrentThread();
#else
        long before = GC.GetTotalMemory(forceFullCollection: false);
#endif
        var output = model.Predict(input);
#if NET5_0_OR_GREATER
        long allocatedBytes = GC.GetAllocatedBytesForCurrentThread() - before;
#else
        long allocatedBytes = GC.GetTotalMemory(forceFullCollection: false) - before;
#endif
        GC.KeepAlive(output);

        // Re-transposing both 64x64 float matrices for every step creates at least 6,553,600 bytes
        // of matrix payload alone. Leave ample room for the state vectors while keeping that former
        // implementation deterministically outside the contract.
        Assert.True(
            allocatedBytes < 4_000_000,
            $"A 200-step prediction allocated {allocatedBytes:N0} bytes; fixed reservoir " +
            "weight layouts must be derived once and reused across time steps.");
    }
}
