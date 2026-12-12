using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Diagnostics;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Diagnostics;

/// <summary>
/// The loss-attribution probes on the GPU engine: the per-layer weight writes must reach the device forward (the
/// resident weight buffers are invalidated), and the model must come back bit-identical. Skipped without a GPU.
/// </summary>
[Collection("DiffusionGpuCuda")]
public sealed class LossAttributionGpuTests
{
    [SkippableFact]
    [Trait("Category", "GPU")]
    public void Probes_ReachTheGpuForward_AndRestoreTheModel()
    {
        DirectGpuTensorEngine? gpu = null;
        try { gpu = new DirectGpuTensorEngine(); }
        catch { /* no GPU backend on this host */ }

        var previous = AiDotNetEngine.Current;
        try
        {
            Skip.If(gpu is null || !gpu.SupportsGpu || !gpu.IsGpuAvailable,
                "No GPU engine available on this host; the GPU loss-attribution path cannot be exercised.");
            AiDotNetEngine.Current = gpu;

            const int In = 8, V = 5, N = 32;
            var layers = new List<ILayer<float>>
            {
                new InputLayer<float>(In),
                new DenseLayer<float>(16, activationFunction: new TanhActivation<float>()),
                new DenseLayer<float>(V, activationFunction: new IdentityActivation<float>()),
            };
            var arch = new NeuralNetworkArchitecture<float>(
                inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
                inputSize: In, outputSize: V, layers: layers);
            using var net = new FeedForwardNeuralNetwork<float>(arch, lossFunction: new CrossEntropyWithLogitsLoss<float>());
            var rng = new Random(11);
            var x = new Tensor<float>(new[] { N, In });
            for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
            var y = new Tensor<float>(new[] { N });
            for (int i = 0; i < N; i++) y[i] = i % V;
            var before = net.Predict(x).ToArray();
            var paramsBefore = net.GetParameters().ToArray();

            var report = net.ComputeLossAttribution(x, y, new LossAttributionRequest
            {
                TokenMetrics = true,
                BitPlaneSensitivity = true,
                MaxEvalSamples = N,
                MaxLayers = 8,
            });

            Assert.Null(report.Error);
            var output = Assert.Single(report.LayerAblations ?? Array.Empty<LayerAblationEntry>(), a => a.LayerIndex == 2);
            Assert.Equal(Math.Log(V), output.AblatedNllNats, 4);
            Assert.Equal(paramsBefore, net.GetParameters().ToArray());
            Assert.Equal(before, net.Predict(x).ToArray());
        }
        finally
        {
            AiDotNetEngine.Current = previous;
            gpu?.Dispose();
        }
    }
}
