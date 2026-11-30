#if NET8_0_OR_GREATER
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.DistributedTraining;

public sealed partial class MultiProcessGpuDistributedAcceptanceTests
{
    public sealed record RankInvariantStep(int[] GradientBits, int[] WeightBits);

    // This observer downloads the values passed to Adam. Timing is measured by the separate,
    // uninstrumented benchmark workers. Both world sizes run the same optimizer and loss.
    private sealed class RecordingAdam(
        AdamOptimizerOptions<float, Tensor<float>, Tensor<float>> options,
        List<RankInvariantStep> steps) : AdamOptimizer<float, Tensor<float>, Tensor<float>>(null, options),
        AiDotNet.Interfaces.IGradientBasedOptimizer<float, Tensor<float>, Tensor<float>>
    {
        void AiDotNet.Interfaces.IGradientBasedOptimizer<float, Tensor<float>, Tensor<float>>.Step(TapeStepContext<float> context)
        {
            var gradients = context.Parameters.SelectMany(p => context.Gradients[p].ToArray())
                .Select(BitConverter.SingleToInt32Bits).ToArray();
            // GPU Adam commits its device writes when the public Step finishes its batch.
            base.Step(context);
            var weights = context.Parameters.SelectMany(p => p.ToArray())
                .Select(BitConverter.SingleToInt32Bits).ToArray();
            steps.Add(new RankInvariantStep(gradients, weights));
        }
    }

    private static bool ExactGateUsesGpu()
    {
        string target = Environment.GetEnvironmentVariable("AIDOTNET_DDP_EXACT_TARGET") ?? "cpu";
        Assert.Contains(target, new[] { "cpu", "gpu" });
        if (target == "gpu") Assert.True(DetectedNvidiaGpus.Value.Count >= 2, "Two visible NVIDIA devices are required.");
        return target == "gpu";
    }

    [SkippableFact(Timeout = 240000)]
    public async Task SingleDeviceReference_StreamingGradientsAndAdamUpdatesMatchCpu()
    {
        string? name = Environment.GetEnvironmentVariable("AIDOTNET_DDP_REFERENCE_DEVICE");
        Skip.If(string.IsNullOrEmpty(name), "Set AIDOTNET_DDP_REFERENCE_DEVICE to OpenCL or CUDA.");
        Assert.True(Enum.TryParse<AiDotNet.Engines.GpuDeviceType>(name, ignoreCase: true, out var device));
        Assert.True(device is AiDotNet.Engines.GpuDeviceType.OpenCL or AiDotNet.Engines.GpuDeviceType.CUDA);
        ArmWorkerBudget(TimeSpan.FromSeconds(180));
        WorkerSpec Spec(int rank, int world, string transport, string session, int port, int batch)
        {
            var worker = CpuSpec(rank, world, transport, session, port, batch, 3, 2026, 88, sampleCount: 33);
            worker.RankInvariantGradients = true;
            worker.CaptureRankInvariantSteps = true;
            return worker;
        }
        var spec = Spec(0, 1, "SingleProcess", Guid.NewGuid().ToString("N"), 0, 16);
        using var cpu = StartWorkerProcess(spec);
        var reference = RequireSucceededResult(await WaitForWorkerAsync(cpu, PhaseTimeout(CpuPhaseLimit)), "CPU");
        spec.UseGpu = true;
        spec.DeviceType = device;
        using var gpu = StartWorkerProcess(spec);
        var candidate = RequireSucceededResult(await WaitForWorkerAsync(gpu, PhaseTimeout(CpuPhaseLimit)), device.ToString());
        Assert.False(reference.SupportsGpu);
        Assert.True(candidate.SupportsGpu, candidate.EngineName);
        Assert.Contains(device.ToString(), candidate.EngineName, StringComparison.OrdinalIgnoreCase);
        void CheckTrajectory(WorkerResult result, string label)
        {
            Assert.Equal(3, reference.RankInvariantSteps.Count);
            Assert.Equal(3, result.RankInvariantSteps.Count);
            for (int i = 0; i < reference.RankInvariantSteps.Count; i++)
            {
                var expected = reference.RankInvariantSteps[i];
                var observed = result.RankInvariantSteps[i];
                AssertSameBits(expected.GradientBits, observed.GradientBits, $"{label} step {i + 1} gradient");
                AssertSameBits(expected.WeightBits, observed.WeightBits, $"{label} step {i + 1} weights");
            }
            Assert.Equal(BitConverter.DoubleToInt64Bits(reference.FinalMse), BitConverter.DoubleToInt64Bits(result.FinalMse));
        }
        CheckTrajectory(candidate, device.ToString());
        foreach (string transport in new[] { "SharedMemory", "GlooTcp" })
        {
            string session = Guid.NewGuid().ToString("N");
            int port = transport == "GlooTcp" ? FindFreePortPair() : 0;
            var a = Spec(0, 2, transport, session, port, 7);
            var b = Spec(1, 2, transport, session, port, 9);
            b.UseGpu = true;
            b.DeviceType = device;
            b.PhysicalGpuIndex = 0;
            using var rank0 = StartWorkerProcess(a);
            using var rank1 = StartWorkerProcess(b);
            var (zero, one) = await WaitForWorkerPairAsync(rank0, rank1, PhaseTimeout(CpuPhaseLimit));
            var cpuRank = RequireSucceededResult(zero, $"{transport} CPU rank");
            var gpuRank = RequireSucceededResult(one, $"{transport} {device} rank");
            Assert.NotEqual(cpuRank.ProcessId, gpuRank.ProcessId);
            Assert.False(cpuRank.SupportsGpu);
            Assert.True(gpuRank.SupportsGpu, gpuRank.EngineName);
            Assert.Contains(device.ToString(), gpuRank.EngineName, StringComparison.OrdinalIgnoreCase);
            CheckTrajectory(cpuRank, $"{transport} CPU rank");
            CheckTrajectory(gpuRank, $"{transport} {device} rank");
        }
    }

    [Theory(Timeout = 300000)]
    [InlineData("SharedMemory", 8, 48)]
    [InlineData("GlooTcp", 8, 48)]
    [InlineData("SharedMemory", 7, 33)]
    [InlineData("GlooTcp", 7, 33)]
    public async Task RankCountInvariant_StreamingGradientsAndWeights_HaveIdenticalBits(string transport, int firstShard, int sampleCount)
    {
        bool useGpu = ExactGateUsesGpu();
        ArmWorkerBudget(TimeSpan.FromSeconds(260));
        const int stepCount = 3;
        const int parameterCount = 1864;
        string session = "rank_bits_" + Guid.NewGuid().ToString("N");
        int port = transport == "GlooTcp" ? FindFreePortPair() : 29500;
        WorkerSpec Spec(int world, int rank) => new()
        {
            Rank = rank, WorldSize = world, BackendKind = world == 1 ? "SingleProcess" : transport,
            SessionName = session, MasterPort = port, UseGpu = useGpu, PhysicalGpuIndex = rank,
            SampleCount = sampleCount, LocalBatchSize = world == 1 ? 16 : rank == 0 ? firstShard : 16 - firstShard,
            MaxSteps = stepCount,
            DataSeed = 2026, InitWeightSeed = 88, CaptureRankInvariantSteps = true, RankInvariantGradients = true,
        };

        using var baseline = StartWorkerProcess(Spec(1, 0));
        var single = RequireSucceededResult(await WaitForWorkerAsync(baseline, PhaseTimeout(CpuPhaseLimit)), "global batch");
        using var rank0 = StartWorkerProcess(Spec(2, 0));
        using var rank1 = StartWorkerProcess(Spec(2, 1));
        var (a, b) = await WaitForWorkerPairAsync(rank0, rank1, PhaseTimeout(CpuPhaseLimit));
        var zero = RequireSucceededResult(a, "rank 0");
        var one = RequireSucceededResult(b, "rank 1");
        Assert.NotEqual(zero.ProcessId, one.ProcessId);
        if (useGpu)
        {
            Assert.Equal("0", single.CudaVisibleDevices);
            Assert.Equal("0", zero.CudaVisibleDevices);
            Assert.Equal("1", one.CudaVisibleDevices);
        }

        foreach (var run in new[] { single, zero, one })
        {
            Assert.Equal(useGpu, run.SupportsGpu);
            Assert.True(run.DeterministicMode);
            Assert.Equal(stepCount, run.RankInvariantSteps.Count);
            Assert.Equal(parameterCount, run.FinalWeights.Length);
            Assert.True(run.FinalMse < run.InitialMse);
            foreach (var step in run.RankInvariantSteps)
            {
                Assert.Equal(parameterCount, step.GradientBits.Length);
                Assert.Equal(parameterCount, step.WeightBits.Length);
                Assert.All(step.GradientBits, x => Assert.True(float.IsFinite(BitConverter.Int32BitsToSingle(x))));
                Assert.All(step.WeightBits, x => Assert.True(float.IsFinite(BitConverter.Int32BitsToSingle(x))));
            }
        }

        foreach (var rank in new[] { zero, one })
        {
            for (int s = 0; s < stepCount; s++)
            {
                AssertSameBits(single.RankInvariantSteps[s].GradientBits, rank.RankInvariantSteps[s].GradientBits,
                    $"rank {rank.Rank}, step {s + 1}, optimizer gradient");
                AssertSameBits(single.RankInvariantSteps[s].WeightBits, rank.RankInvariantSteps[s].WeightBits,
                    $"rank {rank.Rank}, step {s + 1}, updated weights");
            }
            Assert.Equal(BitConverter.DoubleToInt64Bits(single.FinalMse), BitConverter.DoubleToInt64Bits(rank.FinalMse));
        }
    }

    [Fact(Timeout = 300000)]
    public async Task RankCountInvariant_AdamCheckpointResumesExactlyInBothDirections()
    {
        bool useGpu = ExactGateUsesGpu();
        ArmWorkerBudget(TimeSpan.FromSeconds(260));

        WorkerSpec Spec(int rank, int world, string session, int steps, string? checkpoint = null, bool resume = false)
        {
            var spec = CpuSpec(rank, world, "SharedMemory", session, 0, 16 / world, steps, 9090, 333,
                checkpointDir: checkpoint, saveFrequency: 2, resume: resume);
            spec.UseGpu = useGpu;
            spec.PhysicalGpuIndex = rank;
            spec.RankInvariantGradients = true;
            return spec;
        }

        var reference = await RunOneCpuProcessAsync(Spec(0, 1, string.Empty, 5), "uninterrupted Adam");
        foreach (int firstWorld in new[] { 1, 2 })
        {
            string checkpoint = Path.Combine(_tempRoot, "exact-" + firstWorld);
            async Task<WorkerResult> Run(int world, int steps, bool resume)
            {
                string session = "exact_resume_" + Guid.NewGuid().ToString("N");
                var zero = Spec(0, world, session, steps, checkpoint, resume);
                if (world == 1) return await RunOneCpuProcessAsync(zero, "single Adam");
                var pair = await RunTwoCpuProcessesAsync(zero, Spec(1, world, session, steps, checkpoint, resume), "distributed Adam");
                AssertSameBits(pair.Rank0.FinalWeights.Select(BitConverter.SingleToInt32Bits).ToArray(),
                    pair.Rank1.FinalWeights.Select(BitConverter.SingleToInt32Bits).ToArray(), "distributed replicas");
                return pair.Rank0;
            }
            var saved = await Run(firstWorld, 2, false);
            Assert.False(saved.FinalWeights.SequenceEqual(reference.FinalWeights));
            var resumed = await Run(3 - firstWorld, 5, true);
            Assert.Equal(reference.FinalLearningRate, resumed.FinalLearningRate);
            AssertSameBits(reference.FinalWeights.Select(BitConverter.SingleToInt32Bits).ToArray(),
                resumed.FinalWeights.Select(BitConverter.SingleToInt32Bits).ToArray(), $"resume from {firstWorld} ranks");
            Assert.Equal(BitConverter.DoubleToInt64Bits(reference.FinalMse), BitConverter.DoubleToInt64Bits(resumed.FinalMse));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task RankCountInvariant_InconsistentRankPoliciesAreRejectedOnBothWorkers()
    {
        ArmWorkerBudget(TimeSpan.FromSeconds(100));
        string session = "rank_policy_" + Guid.NewGuid().ToString("N");
        var a = CpuSpec(0, 2, "SharedMemory", session, 0, 8, 1, 101, 77);
        var b = CpuSpec(1, 2, "SharedMemory", session, 0, 8, 1, 101, 77);
        a.RankInvariantGradients = true;
        using var rank0 = StartWorkerProcess(a);
        using var rank1 = StartWorkerProcess(b);
        var (zero, one) = await WaitForWorkerPairAsync(rank0, rank1, PhaseTimeout(CpuPhaseLimit));
        foreach (var worker in new[] { zero, one })
        {
            Assert.NotEqual(0, worker.ExitCode);
            var result = Assert.IsType<WorkerResult>(worker.Result);
            Assert.Contains("All ranks must use the same RankInvariantGradients policy", result.ExceptionMessage);
        }
    }

    private static void AssertSameBits(int[] expected, int[] actual, string label)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(expected[i] == actual[i],
                $"{label}, element {i}: one rank 0x{expected[i]:X8}, two ranks 0x{actual[i]:X8}");
        }
    }
}
#endif
