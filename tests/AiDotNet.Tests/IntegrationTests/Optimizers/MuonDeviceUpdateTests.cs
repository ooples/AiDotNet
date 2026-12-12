using System;
using System.Collections.Generic;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Optimizers;

/// <summary>
/// Muon applies its orthogonalized matrix update and its auxiliary AdamW update on the device when the engine is a GPU
/// engine. The device trajectory must match the host one, with decoupled weight decay, for parameters that start on the
/// host (as model parameters do).
/// </summary>
[Collection("EngineCurrentGlobalState")]
public class MuonDeviceUpdateTests
{
    private const int Rows = 16, Cols = 8, Steps = 3;

    private static MuonOptimizer<float, Matrix<float>, Vector<float>> CreateMuon() =>
        new(null, new MuonOptimizerOptions<float, Matrix<float>, Vector<float>>
        {
            InitialLearningRate = 0.02,
            WeightDecay = 0.1,
            UseAdaptiveLearningRate = false,
            EnableGradientClipping = false,
        });

    private static float[] Values(int n, int seed)
    {
        var v = new float[n];
        for (int i = 0; i < n; i++) v[i] = (float)Math.Sin(0.37 * (i + 1) * seed) * 0.5f;
        return v;
    }

    private static (float[] Matrix, float[] Vector) Run()
    {
        var muon = CreateMuon();
        var w = new Tensor<float>(new[] { Rows, Cols }, new Vector<float>(Values(Rows * Cols, 1)));
        var b = new Tensor<float>(new[] { Cols }, new Vector<float>(Values(Cols, 2)));
        for (int s = 1; s <= Steps; s++)
        {
            var gw = new Tensor<float>(new[] { Rows, Cols }, new Vector<float>(Values(Rows * Cols, 10 + s)));
            var gb = new Tensor<float>(new[] { Cols }, new Vector<float>(Values(Cols, 20 + s)));
            muon.Step(new TapeStepContext<float>(
                parameters: new[] { w, b },
                gradients: new Dictionary<Tensor<float>, Tensor<float>> { [w] = gw, [b] = gb },
                loss: 0f));
        }
        return (w.ToArray(), b.ToArray());
    }

    [SkippableFact]
    public void DeviceStep_MatchesHostStep_ForHostParameters()
    {
        var gpu = new DirectGpuTensorEngine();
        if (!gpu.IsGpuAvailable)
        {
            gpu.Dispose();
            Skip.If(true, "GPU engine unavailable.");
        }

        var saved = AiDotNetEngine.Current;
        try
        {
            AiDotNetEngine.Current = new CpuEngine();
            var (hostW, hostB) = Run();
            AiDotNetEngine.Current = gpu;
            var (deviceW, deviceB) = Run();

            var initialW = Values(Rows * Cols, 1);
            double moved = 0;
            for (int i = 0; i < hostW.Length; i++) moved = Math.Max(moved, Math.Abs(hostW[i] - initialW[i]));
            Assert.True(moved > 1e-3, $"The host steps barely moved the matrix (max change {moved:G4}).");

            // Newton-Schulz runs its matrix products in the device GEMM, so the two agree to GEMM rounding, not bits.
            for (int i = 0; i < hostW.Length; i++)
                Assert.True(Math.Abs(hostW[i] - deviceW[i]) <= 2e-3, $"matrix[{i}]: host {hostW[i]}, device {deviceW[i]}");
            for (int i = 0; i < hostB.Length; i++)
                Assert.True(Math.Abs(hostB[i] - deviceB[i]) <= 1e-5, $"vector[{i}]: host {hostB[i]}, device {deviceB[i]}");
        }
        finally
        {
            AiDotNetEngine.Current = saved;
            gpu.Dispose();
        }
    }
}
