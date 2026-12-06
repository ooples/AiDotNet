using System.Diagnostics;
using AiDotNet.Deployment.Optimization.Quantization.Strategies;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Quantization;

/// <summary>
/// Timing harness: unblocked (rank-1 update of every remaining column) vs lazy-batched block GPTQ on identical
/// inputs. Reports raw Stopwatch medians only; asserts only that both produce the same codes.
/// </summary>
public class GptqBlockBenchmarkTests
{
    private readonly ITestOutputHelper _output;

    public GptqBlockBenchmarkTests(ITestOutputHelper output)
    {
        _output = output;
    }

    [Fact]
    [Trait("Category", "Sweep")]
    public void Benchmark_BlockedVsUnblocked_RawMedians()
    {
        int size = int.TryParse(Environment.GetEnvironmentVariable("GPTQ_BENCH_SIZE"), out var s) ? s : 1024;
        const int matrices = 4;
        const int repeats = 3;
        int rows = size, cols = size, samples = size;

        var inputs = new List<(double[] W, double[] H)>();
        for (int m = 0; m < matrices; m++)
        {
            var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(100 + m);
            var w = new double[rows * cols];
            for (int i = 0; i < w.Length; i++) w[i] = (rng.NextDouble() - 0.5) * 0.1;
            var x = new double[samples * cols];
            for (int i = 0; i < x.Length; i++) x[i] = rng.NextDouble() - 0.5;
            // H = 2 X^T X via the engine's matmul (setup, not timed).
            var xt = TransformQuantizationHelper.Transpose(x, cols);
            var h = TransformQuantizationHelper.MatMul(xt, cols, samples, x, cols);
            for (int i = 0; i < h.Length; i++) h[i] *= 2.0;
            inputs.Add((w, h));
        }

        GptqCoderOptions Opt(int block) => new() { Bits = 4, GroupSize = 128, Symmetric = true, DampPercent = 0.01, BlockSize = block };

        // Warm-up on the first matrix.
        GptqBlockCoder.Quantize(inputs[0].W, rows, cols, inputs[0].H, null, Opt(GptqBlockCoder.DefaultBlockSize));
        GptqBlockCoder.Quantize(inputs[0].W, rows, cols, inputs[0].H, null, Opt(cols));

        var blockedMs = new List<double>();
        var unblockedMs = new List<double>();
        for (int rep = 0; rep < repeats; rep++)
        {
            foreach (var (w, h) in inputs)
            {
                // ABBA ordering per matrix.
                bool blockedFirst = rep % 2 == 0;
                for (int k = 0; k < 2; k++)
                {
                    bool blocked = (k == 0) == blockedFirst;
                    long t0 = Stopwatch.GetTimestamp();
                    GptqBlockCoder.Quantize(w, rows, cols, h, null, Opt(blocked ? GptqBlockCoder.DefaultBlockSize : cols));
                    double ms = (Stopwatch.GetTimestamp() - t0) * 1000.0 / Stopwatch.Frequency;
                    (blocked ? blockedMs : unblockedMs).Add(ms);
                }
            }
        }

        static double Median(List<double> v)
        {
            var sorted = v.OrderBy(x => x).ToArray();
            int mid = sorted.Length / 2;
            return sorted.Length % 2 == 1 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid]);
        }

        _output.WriteLine($"GPTQ {rows}x{cols}, {matrices} matrices x {repeats} repeats, 4-bit, group 128, double precision");
        _output.WriteLine($"unblocked median ms per matrix: {Median(unblockedMs):F1} (all: {string.Join(", ", unblockedMs.Select(v => v.ToString("F1")))})");
        _output.WriteLine($"blocked   median ms per matrix: {Median(blockedMs):F1} (all: {string.Join(", ", blockedMs.Select(v => v.ToString("F1")))})");

        var a = GptqBlockCoder.Quantize(inputs[0].W, rows, cols, inputs[0].H, null, Opt(GptqBlockCoder.DefaultBlockSize));
        var b = GptqBlockCoder.Quantize(inputs[0].W, rows, cols, inputs[0].H, null, Opt(cols));
        int mismatches = 0;
        double maxDiff = 0;
        for (int i = 0; i < a.Codes.Length; i++)
        {
            if (a.Codes[i] != b.Codes[i]) mismatches++;
            maxDiff = Math.Max(maxDiff, Math.Abs(a.Dequantized[i] - b.Dequantized[i]));
        }
        _output.WriteLine($"blocked vs unblocked: code mismatches={mismatches}/{a.Codes.Length}, max |dequant diff|={maxDiff:E3}");
        Assert.True(mismatches <= a.Codes.Length / 100000 + 1, $"{mismatches} code mismatches");
    }
}
