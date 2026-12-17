using System;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Motion;
using AiDotNet.Video.Options;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Video.Motion;

/// <summary>
/// RAFT's correlation lookup and ConvGRU against torchvision 0.29 (<c>optical_flow.raft.CorrBlock</c> and
/// <c>ConvGRU</c>), in double precision. The expected numbers were produced by running those modules on the same
/// closed-form inputs.
/// </summary>
public class RAFTReferenceTests
{
    private static RAFT<double> CreateModel(int numFeatures) => new(
        new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.Regression,
            inputHeight: 64, inputWidth: 64, inputDepth: 3, outputSize: 2),
        new RAFTOptions { NumFeatures = numFeatures, NumIterations = 1, CorrelationLevels = 4, CorrelationRadius = 4 });

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task Correlation_MatchesTorchvisionCorrBlock()
    {
        // xUnit 2.9 only enforces Timeout on async tests (a synchronous one fails before it runs).
        await System.Threading.Tasks.Task.Yield();
        const int C = 8, H = 16, W = 16;
        var fmap1 = new Tensor<double>([1, C, H, W]);
        var fmap2 = new Tensor<double>([1, C, H, W]);
        var flow = new Tensor<double>([1, 2, H, W]);
        for (int c = 0; c < C; c++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                {
                    fmap1[0, c, y, x] = Math.Sin(0.37 * c + 0.21 * y - 0.13 * x + 0.5);
                    fmap2[0, c, y, x] = Math.Cos(0.29 * c - 0.17 * y + 0.23 * x + 0.1);
                }
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
            {
                // A non-constant flow: the old warp-then-shift lookup used the neighbour's flow for each window cell.
                flow[0, 0, y, x] = 3 * Math.Sin(0.31 * y + 0.47 * x);
                flow[0, 1, y, x] = 3 * Math.Cos(0.41 * y - 0.19 * x);
            }

        var corr = CreateModel(16).ComputeCorrelation(fmap1, fmap2, flow);
        Assert.Equal(new[] { 1, 324, H, W }, corr.Shape.ToArray());

        // torchvision's window is transposed relative to AiDotNet's (dy outer, dx inner); the reference was
        // reordered to AiDotNet's layout before these values were taken.
        double[] sumSq = { 14536.902531297355, 9645.64903602718, 2613.058100994786, 286.3092484715829 };
        double[] sum = { 2097.541723464059, 958.0906193560209, 623.764473953858, 158.9107448920327 };
        for (int level = 0; level < 4; level++)
        {
            double s = 0, sq = 0;
            for (int ch = level * 81; ch < (level + 1) * 81; ch++)
                for (int y = 0; y < H; y++)
                    for (int x = 0; x < W; x++)
                    {
                        double v = corr[0, ch, y, x];
                        s += v;
                        sq += v * v;
                    }
            Assert.Equal(sumSq[level], sq, 1e-8 * sumSq[level]);
            Assert.Equal(sum[level], s, 1e-8 * Math.Abs(sum[level]));
        }

        Assert.Equal(0.11429829439538867, corr[0, 40, 7, 9], 1e-12);
        Assert.Equal(0.0, corr[0, 3, 2, 13], 1e-12);
        Assert.Equal(-0.14892111381677967, corr[0, 121, 10, 4], 1e-12);
        Assert.Equal(1.0023235155422205, corr[0, 158, 5, 5], 1e-12);
        Assert.Equal(-0.9785373497383704, corr[0, 193, 12, 3], 1e-12);
        Assert.Equal(0.38246129468721124, corr[0, 283, 8, 8], 1e-12);
        Assert.Equal(0.0, corr[0, 303, 1, 14], 1e-12);
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task ConvGru_MatchesTorchvisionConvGRU()
    {
        // xUnit 2.9 only enforces Timeout on async tests (a synchronous one fails before it runs).
        await System.Threading.Tasks.Task.Yield();
        const int Hidden = 4, Input = 10, H = 5, W = 6;
        var model = CreateModel(Hidden);
        var h = new Tensor<double>([1, Hidden, H, W]);
        var x = new Tensor<double>([1, Input, H, W]);
        for (int y = 0; y < H; y++)
            for (int col = 0; col < W; col++)
            {
                for (int c = 0; c < Hidden; c++) h[0, c, y, col] = Math.Tanh(Math.Sin(0.5 * c + 0.3 * y + 0.7 * col));
                for (int c = 0; c < Input; c++) x[0, c, y, col] = Math.Cos(0.23 * c - 0.41 * y + 0.19 * col);
            }

        // The first call sizes the lazy gate convs from what they are fed: [h, x] for z and r, [r*h, x] for q.
        _ = model.GRUUpdate(h, x);

        // Layers: 5 feature + 5 context encoder convs, the correlation conv, then the z, r and q convs.
        for (int k = 0; k < 3; k++)
        {
            var conv = Assert.IsType<ConvolutionalLayer<double>>(model.Layers[11 + k]);
            Assert.Equal(Hidden * (Hidden + Input) * 9 + Hidden, conv.ParameterCount);
            var p = new double[conv.ParameterCount];
            for (int i = 0; i < p.Length; i++) p[i] = 0.1 * Math.Sin(0.37 * i + 1.3 * k + 0.2);
            conv.SetParameters(new Vector<double>(p));
        }

        var output = model.GRUUpdate(h, x);

        double sum = 0, sumSq = 0;
        for (int i = 0; i < output.Length; i++)
        {
            sum += output.Data.Span[i];
            sumSq += output.Data.Span[i] * output.Data.Span[i];
        }
        Assert.Equal(2.3917183884671958, sum, 1e-10);
        Assert.Equal(12.262411690773884, sumSq, 1e-10);
        Assert.Equal(0.03884670416932992, output[0, 0, 0, 0], 1e-12);
        Assert.Equal(0.11056133918043534, output[0, 1, 2, 3], 1e-12);
        Assert.Equal(-0.21442123261217705, output[0, 2, 4, 5], 1e-12);
        Assert.Equal(-0.3318914285157494, output[0, 3, 1, 4], 1e-12);
    }
}
