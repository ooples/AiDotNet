using System;
using System.Linq;
using AiDotNet.NeuralNetworks.Layers.SSM;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Diagnostics;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks.Layers.SSM;

/// <summary>
/// A training step of <see cref="GatedDeltaNetLayer{T}"/> on the GPU engine stays on the device: the per-head query/key
/// normalization used to broadcast its norm to the head shape, which an engine tiled on the host under a gradient tape --
/// a download and an upload per normalization, twice per layer call, forward and backward.
/// </summary>
public class GatedDeltaNetGpuResidencyTests
{
    private const int Batch = 2, SeqLen = 16, ModelDim = 32, Heads = 4;

    [SkippableFact]
    [Trait("Category", "GPU")]
    public void TrainingForwardAndBackward_DownloadNothing()
    {
        DirectGpuTensorEngine? gpu = null;
        try { gpu = new DirectGpuTensorEngine(); }
        catch (Exception ex) when (ex is not OutOfMemoryException) { /* no GPU backend on this host */ }
        bool available = gpu is not null && gpu.SupportsGpu && gpu.IsGpuAvailable;
        // The required GPU lane runs this case with AIDOTNET_REQUIRE_GPU_TESTS=1: there a missing GPU fails, not skips.
        if (Environment.GetEnvironmentVariable("AIDOTNET_REQUIRE_GPU_TESTS") == "1")
            Assert.True(available, "AIDOTNET_REQUIRE_GPU_TESTS=1 but no GPU engine is available on this host.");
        Skip.If(!available, "No GPU engine available on this host.");

        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = gpu;
        try
        {
            var layer = new GatedDeltaNetLayer<float>(SeqLen, ModelDim, Heads);
            var rng = new Random(3);
            var data = new float[Batch * SeqLen * ModelDim];
            for (int i = 0; i < data.Length; i++) data[i] = (float)(rng.NextDouble() * 2 - 1);
            var input = new Tensor<float>(new[] { Batch, SeqLen, ModelDim }, new Vector<float>(data));
            var projection = new Tensor<float>(new[] { Batch, SeqLen, ModelDim }, new Vector<float>(System.Linq.Enumerable.Reverse(data).ToArray()));

            void Step()
            {
                using var tape = new GradientTape<float>();
                var output = layer.Forward(input);
                var loss = gpu.ReduceSum(gpu.TensorMultiply(output, projection), new[] { 0, 1, 2 }, keepDims: false);
                _ = tape.ComputeGradients(loss, layer.GetTrainableParameters());
            }

            Step(); // warm: uploads the weights and the inputs once
            using var scope = GpuResidencyScope.Begin(captureOperations: true);
            Step();
            Assert.True(scope.Downloads == 0,
                $"A warm GatedDeltaNet training step downloaded {scope.Downloads} time(s):\n" + string.Join("\n", scope.Events));
        }
        finally
        {
            AiDotNetEngine.Current = previous;
            gpu?.Dispose();
        }
    }
}
