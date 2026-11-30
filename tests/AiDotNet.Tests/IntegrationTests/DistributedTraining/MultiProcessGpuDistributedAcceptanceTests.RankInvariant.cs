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
        List<RankInvariantStep> steps) : AdamOptimizer<float, Tensor<float>, Tensor<float>>(null, options)
    {
        protected override void StepCore(TapeStepContext<float> context)
        {
            var gradients = context.Parameters.SelectMany(p => context.Gradients[p].ToArray())
                .Select(BitConverter.SingleToInt32Bits).ToArray();
            base.StepCore(context);
            var weights = context.Parameters.SelectMany(p => p.ToArray())
                .Select(BitConverter.SingleToInt32Bits).ToArray();
            steps.Add(new RankInvariantStep(gradients, weights));
        }
    }

    [SkippableTheory(Timeout = 300000)]
    [InlineData("SharedMemory")]
    [InlineData("GlooTcp")]
    public async Task RankCountInvariant_StreamingGradientsAndWeights_HaveIdenticalBits(string transport)
    {
        string? target = Environment.GetEnvironmentVariable("AIDOTNET_DDP_EXACT_TARGET");
        Skip.If(target is not ("cpu" or "gpu"), "Run the explicit rank-invariance acceptance command.");
        bool useGpu = target == "gpu";
        if (useGpu) Assert.True(DetectedNvidiaGpus.Value.Count >= 2, "Two visible NVIDIA devices are required.");
        ArmWorkerBudget(TimeSpan.FromSeconds(260));
        const int stepCount = 3;
        const int parameterCount = 1864;
        string session = "rank_bits_" + Guid.NewGuid().ToString("N");
        int port = transport == "GlooTcp" ? FindFreePortPair() : 29500;
        WorkerSpec Spec(int world, int rank) => new()
        {
            Rank = rank, WorldSize = world, BackendKind = world == 1 ? "SingleProcess" : transport,
            SessionName = session, MasterPort = port, UseGpu = useGpu, PhysicalGpuIndex = rank,
            SampleCount = 48, LocalBatchSize = 16 / world, MaxSteps = stepCount,
            DataSeed = 2026, InitWeightSeed = 88, CaptureRankInvariantSteps = true,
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
