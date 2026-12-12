// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.NeuralNetworks;

/// <summary>
/// The eager tape step (TrainWithTape, the path a model takes when the compiled fused step does not apply) on the GPU
/// engine must follow the CPU engine's trajectory. Its parameters live in one ParameterBuffer, every parameter a view of
/// a flat array. Three bugs made the GPU step train on wrong values: the device weight cache served every view the
/// buffer cached for the whole flat array (the first parameter's data), the post-step invalidation dropped the device
/// optimizer's update, and the device optimizer was off unless an environment variable opted in. (Measured on a
/// 27M-parameter LM: GPU loss 10.91 -> 9.55 over five steps while the CPU engine went 10.91 -> 5.81.)
/// </summary>
[Collection("TrainingDiagnosticsSequential")]
public class GpuEagerTapeStepMatchesCpuTests
{
    private const int Inputs = 16, Hidden = 32, Outputs = 4, Batch = 32, Steps = 6;

    // Warm eager steps the readback test measures.
    private const int MeasuredSteps = 3;

    // The reads a warm eager step may make, by the method that issues them, and the bytes of each: a device norm
    // record for the network clip, one for the optimizer clip (left on the device by the clip and read once by AdamW's
    // finiteness check, which it replaces the anomaly scan for), and the loss.
    private static readonly (string Caller, int Bytes)[] AllowedReadbacks =
    {
        ("NeuralNetworkBase`1.ApplyGradientClipping", NormRecordBytes),
        ("GradientBasedOptimizerBase`3.TryCheckClippedDeviceNormFinite", NormRecordBytes),
        ("NeuralNetworkBase`1.TrainWithTape", sizeof(float)),
    };

    private const int NormRecordBytes = AiDotNet.Tensors.Engines.Gpu.DeterministicGradientNorm.RecordWords * sizeof(uint);

    // A probe site reads "{count}x {total bytes} B {issuing frame} <- {caller}".
    private static readonly System.Text.RegularExpressions.Regex ReadbackSite = new(
        @"^(?<count>\d+)x (?<bytes>[\d,]+) B .* <- (?<caller>\S+)$",
        System.Text.RegularExpressions.RegexOptions.None, TimeSpan.FromSeconds(1));

    private sealed class ClipProbe : AdamWOptimizer<float, Tensor<float>, Tensor<float>>
    {
        public ClipProbe() : base(null) { }
        public static void Clip(TapeStepContext<float> context) => ApplyTapeGlobalNormGradientClipping(context, 1.0);
    }

    [SkippableFact]
    public void Gpu_norm_overflow_falls_back_to_double_precision_clipping()
    {
        using var gpu = new DirectGpuTensorEngine();
        if (Environment.GetEnvironmentVariable("AIDOTNET_REQUIRE_GPU_TESTS") == "1")
            Assert.True(gpu.IsGpuAvailable, "The required GPU backend failed to initialize.");
        Skip.If(!gpu.IsGpuAvailable, "No DirectGpuTensorEngine available.");
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = gpu;
        try
        {
            var param = new Tensor<float>(new[] { 1 });
            var grad = gpu.TensorMultiplyScalar(new Tensor<float>(new[] { 1 }, new Vector<float>(new[] { 3e19f })), 1f);
            ClipProbe.Clip(new TapeStepContext<float>(new[] { param },
                new Dictionary<Tensor<float>, Tensor<float>> { [param] = grad }, 0f));
            Assert.InRange(grad.ToArray()[0], 0.99999f, 1.00001f);
        }
        finally { AiDotNetEngine.Current = previous; }
    }

    /// <summary>A network that always takes the eager tape step.</summary>
    private sealed class EagerNetwork : NeuralNetwork<float>
    {
        public EagerNetwork(NeuralNetworkArchitecture<float> architecture, IGradientBasedOptimizer<float, Tensor<float>, Tensor<float>> optimizer)
            : base(architecture, optimizer) { }

        protected override bool SupportsFusedCompiledTraining => false;
    }

    private static EagerNetwork BuildNetwork(int hidden = Hidden, double? maxGradientNorm = null)
    {
        var layers = new List<ILayer<float>>
        {
            new DenseLayer<float>(hidden, (IActivationFunction<float>)new ReLUActivation<float>()),
            // A norm gain read through the device weight path, at a nonzero offset of the flat parameter array.
            new LayerNormalizationLayer<float>(hidden),
            new DenseLayer<float>(Outputs, (IActivationFunction<float>?)null),
        };
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
            inputSize: Inputs, outputSize: Outputs, layers: layers);
        var options = new AdamWOptimizerOptions<float, Tensor<float>, Tensor<float>> { InitialLearningRate = 1e-2 };
        if (maxGradientNorm is { } norm)
        {
            options.EnableGradientClipping = true;
            options.GradientClippingMethod = GradientClippingMethod.ByNorm;
            options.MaxGradientNorm = norm;
        }
        return new EagerNetwork(architecture, new AdamWOptimizer<float, Tensor<float>, Tensor<float>>(null, options));
    }

    private static (Tensor<float> X, Tensor<float> Y) Data()
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(20261102);
        var x = new Tensor<float>(new[] { Batch, Inputs });
        var y = new Tensor<float>(new[] { Batch, Outputs });
        for (int r = 0; r < Batch; r++)
        {
            for (int i = 0; i < Inputs; i++) x[r, i] = (float)(rng.NextDouble() * 2 - 1);
            for (int o = 0; o < Outputs; o++) y[r, o] = (float)(rng.NextDouble() * 2 - 1);
        }
        return (x, y);
    }

    /// <summary>
    /// The eager path's own decision for models it cannot pack into one flat buffer (over the parameter threshold, or
    /// with tied weights): every parameter is then its own tensor, and the post-step flush must still keep its device
    /// update.
    /// </summary>
    private static void SkipParameterBuffer(EagerNetwork net)
    {
        var flags = System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic;
        var baseType = typeof(NeuralNetworkBase<float>);
        System.Reflection.FieldInfo Field(string name) => baseType.GetField(name, flags)
            ?? throw new InvalidOperationException($"NeuralNetworkBase has no field {name}.");
        int version = Field("_layerStructureVersion").GetValue(net) is int v
            ? v : throw new InvalidOperationException("_layerStructureVersion is not an int.");
        Field("_skipParameterBuffer").SetValue(net, true);
        Field("_skipParameterBufferVersion").SetValue(net, version);
    }

    /// <summary>
    /// The #2433 transfer contract: a warm eager GPU step with the default global-norm clipping and the anomaly guard
    /// reads back no gradient or weight. Those host passes downloaded every device gradient each step (27M-parameter
    /// LM: 164 readbacks, 538 MB per step), so their bytes grew with the model; the device step reads only scalars, the
    /// same count and bytes at any width. A 16x wider hidden layer is the control that would expose a per-parameter
    /// download.
    /// </summary>
    [SkippableFact]
    public void Gpu_eager_step_reads_back_no_gradients_at_any_width()
    {
        using var gpu = new DirectGpuTensorEngine();
        if (Environment.GetEnvironmentVariable("AIDOTNET_REQUIRE_GPU_TESTS") == "1")
            Assert.True(gpu.SupportsGpu && gpu.IsGpuAvailable, "The required GPU backend failed to initialize.");
        Skip.If(!gpu.SupportsGpu || !gpu.IsGpuAvailable, "No DirectGpuTensorEngine available.");

        var narrow = ReadbackTotalsOverWarmSteps(gpu, Hidden);
        var wide = ReadbackTotalsOverWarmSteps(gpu, Hidden * 16);
        AssertOnlyScalarReadbacks(narrow, "narrow");
        AssertOnlyScalarReadbacks(wide, "wide");
    }

    /// <summary>
    /// Every read over the measured steps is one of <see cref="AllowedReadbacks"/>, once per step at its exact size,
    /// and each of them happened: a gradient download is a read from another caller or of another size, and a probe
    /// that recorded nothing fails on the missing loss read. Totals, not per-step averages, so a step that splits or
    /// adds a read cannot hide behind integer division.
    /// </summary>
    private static void AssertOnlyScalarReadbacks((long Count, long Bytes, int Parameters, string[] Sites) run, string name)
    {
        string context = $"{name} model, {run.Parameters} parameters, {MeasuredSteps} steps: {run.Count} readbacks, "
            + $"{run.Bytes} B ({string.Join("; ", run.Sites)})";
        var seen = new HashSet<string>(StringComparer.Ordinal);
        foreach (string site in run.Sites)
        {
            var match = ReadbackSite.Match(site);
            Assert.True(match.Success, $"unparsed readback site '{site}'; {context}");
            string caller = match.Groups["caller"].Value;
            long count = long.Parse(match.Groups["count"].Value, System.Globalization.CultureInfo.InvariantCulture);
            long bytes = long.Parse(match.Groups["bytes"].Value, System.Globalization.NumberStyles.AllowThousands,
                System.Globalization.CultureInfo.InvariantCulture);
            var allowed = AllowedReadbacks.Where(a => a.Caller == caller).ToArray();
            Assert.True(allowed.Length == 1, $"readback from an unexpected caller '{caller}'; {context}");
            Assert.True(count == MeasuredSteps && bytes == (long)allowed[0].Bytes * MeasuredSteps,
                $"'{caller}' should read {allowed[0].Bytes} B once per step; {context}");
            seen.Add(caller);
        }

        foreach (var (caller, _) in AllowedReadbacks)
            Assert.True(seen.Contains(caller), $"no readback from '{caller}'; {context}");
        Assert.Equal(AllowedReadbacks.Length * (long)MeasuredSteps, run.Count);
        Assert.Equal(AllowedReadbacks.Sum(a => (long)a.Bytes) * MeasuredSteps, run.Bytes);
    }

    private static (long Count, long Bytes, int Parameters, string[] Sites) ReadbackTotalsOverWarmSteps(IEngine engine, int hidden)
    {
        var previous = AiDotNetEngine.Current;
        bool priorCapture = GpuLaunchProbe.CaptureReadbackSites;
        AiDotNetEngine.Current = engine;
        try
        {
            var net = BuildNetwork(hidden);
            var (x, y) = Data();
            net.SetTrainingMode(true);
            net.Predict(x);
            net.SetTrainingMode(true);
            for (int s = 0; s < 3; s++) net.Train(x, y);      // warm: device state, kernels and caches exist
            int parameters = net.GetParameters().Length;     // before the probe: it reads every weight

            GpuLaunchProbe.CaptureReadbackSites = true;
            GpuLaunchProbe.Reset();
            for (int s = 0; s < MeasuredSteps; s++)
            {
                long beforeDispatch = GpuLaunchProbe.AdamWDispatches;
                net.Train(x, y);
                Assert.True(GpuLaunchProbe.AdamWDispatches > beforeDispatch, "eager training did not dispatch GPU AdamW");
            }
            return (GpuLaunchProbe.Readbacks, GpuLaunchProbe.ReadbackBytes,
                parameters, GpuLaunchProbe.ReadbackSites);
        }
        finally
        {
            GpuLaunchProbe.CaptureReadbackSites = priorCapture;
            AiDotNetEngine.Current = previous;
        }
    }

    private static List<double> Trajectory(IEngine engine, float[] initialParameters, bool withoutParameterBuffer)
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = engine;
        try
        {
            var net = BuildNetwork();
            var (x, y) = Data();
            net.SetTrainingMode(true);
            net.Predict(x);                                   // materialize the lazy layers
            net.SetTrainingMode(true);
            net.UpdateParameters(new Vector<float>((float[])initialParameters.Clone()));
            if (withoutParameterBuffer) SkipParameterBuffer(net);
            var losses = new List<double>();
            for (int s = 0; s < Steps; s++)
            {
                long beforeDispatch = GpuLaunchProbe.AdamWDispatches;
                net.Train(x, y);
                if (engine is DirectGpuTensorEngine)
                    Assert.True(GpuLaunchProbe.AdamWDispatches > beforeDispatch,
                        $"step {s}: eager training did not dispatch GPU AdamW");
                losses.Add(Convert.ToDouble(net.GetLastLoss()));
            }
            return losses;
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void Gpu_eager_step_follows_the_cpu_trajectory(bool withoutParameterBuffer)
    {
        var gpu = new DirectGpuTensorEngine();
        try
        {
            if (Environment.GetEnvironmentVariable("AIDOTNET_REQUIRE_GPU_TESTS") == "1")
                Assert.True(gpu.SupportsGpu && gpu.IsGpuAvailable, "The required GPU backend failed to initialize.");
            Skip.If(!gpu.SupportsGpu || !gpu.IsGpuAvailable, "No DirectGpuTensorEngine available.");

            // One shared initialization for both engines.
            float[] init;
            var previous = AiDotNetEngine.Current;
            AiDotNetEngine.Current = new CpuEngine();
            try
            {
                var seedNet = BuildNetwork();
                seedNet.Predict(Data().X);
                init = seedNet.GetParameters().ToArray();
            }
            finally
            {
                AiDotNetEngine.Current = previous;
            }

            var cpu = Trajectory(new CpuEngine(), init, withoutParameterBuffer);
            var gpuLosses = Trajectory(gpu, init, withoutParameterBuffer);
            string Show(List<double> l) => string.Join(" -> ", l.Select(v => v.ToString("G5")));
            Assert.True(cpu[^1] < 0.9 * cpu[0], $"the CPU reference did not learn: {Show(cpu)}");
            for (int s = 0; s < Steps; s++)
                Assert.True(Math.Abs(gpuLosses[s] - cpu[s]) <= 2e-3 * Math.Max(1.0, Math.Abs(cpu[s])),
                    $"step {s}: GPU {Show(gpuLosses)} vs CPU {Show(cpu)}");
        }
        finally
        {
            gpu.Dispose();
        }
    }

    // Far below this model's gradient norm, so the optimizer's clip scales every gradient.
    private const double TinyClipNorm = 1e-4;

    /// <summary>
    /// The published gradient surface is the gradient the step computed, on either engine. On the GPU engine a layer
    /// keeps the step's device gradients until something reads them, and the optimizer's own global-norm clip (on by
    /// default) then scales the step's gradient tensors in place. A layer that referenced those tensors instead of
    /// copying them published the clipped gradient on the GPU while the CPU engine published the unclipped one. The
    /// second step checks that the layer's reused device copies are refilled, not left holding the first step.
    /// </summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void Gpu_published_gradients_match_the_cpu_engine_when_the_optimizer_clips(bool withoutParameterBuffer)
    {
        var gpu = new DirectGpuTensorEngine();
        try
        {
            if (Environment.GetEnvironmentVariable("AIDOTNET_REQUIRE_GPU_TESTS") == "1")
                Assert.True(gpu.SupportsGpu && gpu.IsGpuAvailable, "The required GPU backend failed to initialize.");
            Skip.If(!gpu.SupportsGpu || !gpu.IsGpuAvailable, "No DirectGpuTensorEngine available.");

            float[] init;
            var previous = AiDotNetEngine.Current;
            AiDotNetEngine.Current = new CpuEngine();
            try
            {
                var seedNet = BuildNetwork(Hidden, TinyClipNorm);
                seedNet.Predict(Data().X);
                init = seedNet.GetParameters().ToArray();
            }
            finally
            {
                AiDotNetEngine.Current = previous;
            }

            var cpu = PublishedGradientsPerStep(new CpuEngine(), init, withoutParameterBuffer);
            var onGpu = PublishedGradientsPerStep(gpu, init, withoutParameterBuffer);
            for (int s = 0; s < cpu.Count; s++)
            {
                Assert.Equal(cpu[s].Length, onGpu[s].Length);
                double normSq = 0.0, maxAbs = 0.0;
                foreach (float g in cpu[s])
                {
                    normSq += (double)g * g;
                    maxAbs = Math.Max(maxAbs, Math.Abs(g));
                }
                Assert.True(Math.Sqrt(normSq) > 100 * TinyClipNorm,
                    $"step {s}: gradient norm {Math.Sqrt(normSq):G4} is too small for the optimizer clip to engage");
                double tolerance = 2e-3 * maxAbs;
                for (int i = 0; i < cpu[s].Length; i++)
                    Assert.True(Math.Abs(onGpu[s][i] - cpu[s][i]) <= tolerance,
                        $"step {s}, gradient {i}: GPU published {onGpu[s][i]:G6}, CPU published {cpu[s][i]:G6} "
                        + $"(largest |gradient| {maxAbs:G4})");
            }
        }
        finally
        {
            gpu.Dispose();
        }
    }

    private static List<float[]> PublishedGradientsPerStep(IEngine engine, float[] initialParameters, bool withoutParameterBuffer)
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = engine;
        try
        {
            var net = BuildNetwork(Hidden, TinyClipNorm);
            var (x, y) = Data();
            net.SetTrainingMode(true);
            net.Predict(x);                                   // materialize the lazy layers
            net.SetTrainingMode(true);
            net.UpdateParameters(new Vector<float>((float[])initialParameters.Clone()));
            if (withoutParameterBuffer) SkipParameterBuffer(net);
            var published = new List<float[]>();
            for (int s = 0; s < 2; s++)
            {
                net.Train(x, y);
                published.Add(net.GetParameterGradients().ToArray());
            }
            return published;
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }
}
