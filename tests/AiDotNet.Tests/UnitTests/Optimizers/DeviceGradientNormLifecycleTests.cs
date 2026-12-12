using System;
using System.Collections.Generic;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

/// <summary>
/// The device-side global gradient norm a GPU clip by norm leaves pending: the step reports it as its pre-clip norm,
/// AdamW reuses it in place of the anomaly scan only when it measured the gradients the update uses, and cleanup
/// releases the handle (and the device buffers it holds).
/// </summary>
[Collection("TrainingDiagnosticsSequential")]
public class DeviceGradientNormLifecycleTests
{
    private static DirectGpuTensorEngine? TryGpu()
    {
        var gpu = new DirectGpuTensorEngine();
        if (Environment.GetEnvironmentVariable("AIDOTNET_REQUIRE_GPU_TESTS") == "1")
            Assert.True(gpu.IsGpuAvailable, "The required GPU backend failed to initialize.");
        if (gpu.IsGpuAvailable) return gpu;
        gpu.Dispose();
        return null;
    }

    private static void OnGpu(Action<DirectGpuTensorEngine> body)
    {
        using var gpu = TryGpu();
        Skip.If(gpu is null, "No DirectGpuTensorEngine available.");
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = gpu!;
        try { body(gpu!); }
        finally { AiDotNetEngine.Current = previous; }
    }

    // A gradient whose values are still pending on the device (an engine op's output), the case the deferred clip takes.
    private static Tensor<float> DeviceGradient(DirectGpuTensorEngine gpu, params float[] values) =>
        gpu.TensorMultiplyScalar(new Tensor<float>(new[] { values.Length }, new Vector<float>(values)), 1f);

    private static Dictionary<Tensor<float>, Tensor<float>> Gradients(Tensor<float> parameter, Tensor<float> gradient) =>
        new(AiDotNet.Helpers.TensorReferenceComparer<Tensor<float>>.Instance) { [parameter] = gradient };

    private static AdamWOptimizer<float, Tensor<float>, Tensor<float>> AdamW(double maxNorm) =>
        new(model: null, options: new AdamWOptimizerOptions<float, Tensor<float>, Tensor<float>>
        {
            InitialLearningRate = 0.01,
            WeightDecay = 0.0,
            EnableGradientClipping = true,
            GradientClippingMethod = GradientClippingMethod.ByNorm,
            MaxGradientNorm = maxNorm,
            RegularizationOrder = RegularizationOrder.ClipThenRegularize,
        });

    private static float[] Values(Tensor<float> tensor) => tensor.ToArray();

    [SkippableFact]
    public void AdamW_deferred_gpu_clip_reports_the_step_norm_through_Step()
    {
        OnGpu(gpu =>
        {
            var adamw = AdamW(maxNorm: 100.0);
            var parameter = new Tensor<float>(new[] { 2 }, new Vector<float>(new[] { 1f, 1f }));
            adamw.Step(new TapeStepContext<float>(new[] { parameter },
                Gradients(parameter, DeviceGradient(gpu, 3f, 4f)), 0f));

            Assert.NotNull(adamw.LastStepGradientNorm);
            Assert.Equal(5.0, adamw.LastStepGradientNorm!.Value, 4);
            Assert.False(adamw.HasPendingDeviceGradientNorm);
        });
    }

    [SkippableFact]
    public void AdamW_deferred_gpu_clip_reports_a_nonfinite_norm_and_skips_the_update()
    {
        OnGpu(gpu =>
        {
            var adamw = AdamW(maxNorm: 1.0);
            var parameter = new Tensor<float>(new[] { 2 }, new Vector<float>(new[] { 1f, 1f }));
            adamw.Step(new TapeStepContext<float>(new[] { parameter },
                Gradients(parameter, DeviceGradient(gpu, float.PositiveInfinity, 1f)), 0f));

            Assert.NotNull(adamw.LastStepGradientNorm);
            Assert.True(double.IsInfinity(adamw.LastStepGradientNorm!.Value) || double.IsNaN(adamw.LastStepGradientNorm.Value));
            Assert.Equal(new[] { 1f, 1f }, Values(parameter));
        });
    }

    [SkippableFact]
    public void AdamW_clip_ahead_norm_is_not_reused_after_the_regularizer_makes_gradients_nonfinite()
    {
        OnGpu(gpu =>
        {
            var adamw = AdamW(maxNorm: 1.0);
            var parameter = new Tensor<float>(new[] { 2 }, new Vector<float>(new[] { 10f, 10f }));
            var gradients = Gradients(parameter, DeviceGradient(gpu, 3f, 4f));

            // ClipThenRegularize: the clip runs first on finite gradients, then a regularizer (L2 at strength 1e38 on a
            // parameter of 10) overflows them to infinity before the step.
            adamw.ClipTapeGradientsAhead(new[] { parameter }, gradients);
            gradients[parameter] = DeviceGradient(gpu, float.PositiveInfinity, float.PositiveInfinity);
            adamw.Step(new TapeStepContext<float>(new[] { parameter }, gradients, 0f));

            // The update is rejected instead of writing infinite moments into the weights.
            var after = Values(parameter);
            Assert.Equal(new[] { 10f, 10f }, after);
            // The step still reports the norm the clip measured (the pre-clip norm, 5).
            Assert.Equal(5.0, adamw.LastStepGradientNorm!.Value, 4);
        });
    }

    [SkippableFact]
    public void AdamW_clip_ahead_with_finite_regularized_gradients_still_updates()
    {
        OnGpu(gpu =>
        {
            var adamw = AdamW(maxNorm: 1.0);
            var parameter = new Tensor<float>(new[] { 2 }, new Vector<float>(new[] { 10f, 10f }));
            var gradients = Gradients(parameter, DeviceGradient(gpu, 3f, 4f));

            adamw.ClipTapeGradientsAhead(new[] { parameter }, gradients);
            adamw.Step(new TapeStepContext<float>(new[] { parameter }, gradients, 0f));

            var after = Values(parameter);
            Assert.True(after[0] < 10f && after[1] < 10f, $"[{after[0]}, {after[1]}]");
        });
    }

    [SkippableFact]
    public void Base_clipped_optimizer_releases_the_pending_norm_on_gpu_cleanup_and_reset()
    {
        OnGpu(gpu =>
        {
            var sgd = new StochasticGradientDescentOptimizer<float, Tensor<float>, Tensor<float>>(model: null,
                options: new StochasticGradientDescentOptimizerOptions<float, Tensor<float>, Tensor<float>>
                {
                    InitialLearningRate = 0.01,
                    EnableGradientClipping = true,
                    GradientClippingMethod = GradientClippingMethod.ByNorm,
                    MaxGradientNorm = 100.0,
                });
            var parameter = new Tensor<float>(new[] { 2 }, new Vector<float>(new[] { 1f, 1f }));

            sgd.Step(new TapeStepContext<float>(new[] { parameter }, Gradients(parameter, DeviceGradient(gpu, 3f, 4f)), 0f));
            Assert.True(sgd.HasPendingDeviceGradientNorm, "the base clip leaves its device norm pending until read");
            Assert.Equal(5.0, sgd.LastStepGradientNorm!.Value, 4);
            sgd.DisposeGpuState();
            Assert.False(sgd.HasPendingDeviceGradientNorm);

            sgd.Step(new TapeStepContext<float>(new[] { parameter }, Gradients(parameter, DeviceGradient(gpu, 3f, 4f)), 0f));
            Assert.True(sgd.HasPendingDeviceGradientNorm);
            sgd.Reset();
            Assert.False(sgd.HasPendingDeviceGradientNorm);
        });
    }

    /// <summary>
    /// A clip-ahead that makes no device norm (clipping turned off after a step left one pending) marks its dictionary
    /// as clipped ahead, but the pending handle belongs to the earlier step's gradients: the new step must not report
    /// that norm as its own.
    /// </summary>
    [SkippableFact]
    public void Clip_ahead_without_a_device_norm_does_not_report_the_previous_steps_norm()
    {
        OnGpu(gpu =>
        {
            var options = new StochasticGradientDescentOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = 0.01,
                EnableGradientClipping = true,
                GradientClippingMethod = GradientClippingMethod.ByNorm,
                MaxGradientNorm = 100.0,
            };
            var sgd = new StochasticGradientDescentOptimizer<float, Tensor<float>, Tensor<float>>(model: null, options: options);
            var parameter = new Tensor<float>(new[] { 2 }, new Vector<float>(new[] { 1f, 1f }));

            sgd.Step(new TapeStepContext<float>(new[] { parameter }, Gradients(parameter, DeviceGradient(gpu, 3f, 4f)), 0f));
            Assert.True(sgd.HasPendingDeviceGradientNorm, "the fixture needs a pending norm from the first step");

            options.EnableGradientClipping = false;
            var next = Gradients(parameter, DeviceGradient(gpu, 6f, 8f));
            sgd.ClipTapeGradientsAhead(new[] { parameter }, next);
            sgd.Step(new TapeStepContext<float>(new[] { parameter }, next, 0f));

            Assert.Null(sgd.LastStepGradientNorm);
            Assert.False(sgd.HasPendingDeviceGradientNorm);
        });
    }
}
