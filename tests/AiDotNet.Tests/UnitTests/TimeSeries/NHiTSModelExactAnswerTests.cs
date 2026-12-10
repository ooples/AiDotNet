using System;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.UnitTests.TimeSeries;

/// <summary>
/// Exact-answer checks for <see cref="NHiTSModel{T}"/> (issue #2809). No reference implementation is available in
/// the fixture venv (no torch / darts / neuralforecast), so the N-HiTS forward is pinned by setting every parameter
/// through <c>SetParameters</c> and recomputing the forecast by hand: ceil-mode max / average pooling, the doubly
/// residual blocks (each block's backcast is subtracted before the next block pools), and the interpolation of a
/// block's forecast knots onto the horizon (torch <c>F.interpolate</c>, align_corners=False, as neuralforecast uses).
/// </summary>
/// <remarks>
/// Configuration: L = 5, H = 4, two stacks of two blocks, one hidden layer of width 2.
/// Stack 0: kernel 2, pooled length ceil(5/2) = 3 with windows anchored at the most recent value, so the windows are
/// [x0], [x1, x2], [x3, x4]; ceil(4/2) = 2 knots. Stack 1: kernel 1 (identity pooling), 4 knots (no interpolation).
/// Parameter layout relied on (pinned by <see cref="ParameterLayout_WeightsThenBiasesBlockByBlock"/>): stacks in
/// order; per stack every weight then every bias, block by block; per block the hidden layer, the backcast head, the
/// knot head; weights stored [in, out] row-major.
/// An untrained model keeps mean 0 / std 1, so normalization is the identity; dropout only acts while training.
/// </remarks>
public class NHiTSModelExactAnswerTests
{
    private const int L = 5;
    private const int H = 4;
    private const int Hidden = 2;
    private const int Blocks = 2;
    private const double Tol = 1e-12;

    private static readonly int[] Kernel = { 2, 1 };
    private static readonly int[] Pooled = { 3, 5 };
    private static readonly int[] Knots = { 2, 4 };

    private static NHiTSModel<double> CreateModel(
        NHiTSPoolingMode mode0 = NHiTSPoolingMode.MaxPool,
        NHiTSInterpolationMode interp0 = NHiTSInterpolationMode.Linear,
        NHiTSPoolingMode mode1 = NHiTSPoolingMode.AvgPool) => new(new NHiTSOptions<double>
        {
            NumStacks = 2,
            NumBlocksPerStack = Blocks,
            LookbackWindow = L,
            ForecastHorizon = H,
            HiddenLayerSize = Hidden,
            NumHiddenLayers = 1,
            PoolingKernelSizes = new[] { Kernel[0], Kernel[1] },
            PoolingModes = new[] { mode0, mode1 },
            InterpolationModes = new[] { interp0, NHiTSInterpolationMode.Linear }
        });

    // Per-block parameter counts and offsets.
    private static int BlockWeights(int s) => Pooled[s] * Hidden + Hidden * L + Hidden * Knots[s];
    private static int BlockBiases(int s) => Hidden + L + Knots[s];
    private static int StackSize(int s) => Blocks * (BlockWeights(s) + BlockBiases(s));
    private static int StackOffset(int s) => s == 0 ? 0 : StackSize(0);
    private static int TotalSize => StackSize(0) + StackSize(1);

    private static int OWin(int s, int b) => StackOffset(s) + b * BlockWeights(s);       // [Pooled, Hidden]
    private static int OWback(int s, int b) => OWin(s, b) + Pooled[s] * Hidden;           // [Hidden, L]
    private static int OWknot(int s, int b) => OWback(s, b) + Hidden * L;                 // [Hidden, Knots]
    private static int Obin(int s, int b) => StackOffset(s) + Blocks * BlockWeights(s) + b * BlockBiases(s);
    private static int Obback(int s, int b) => Obin(s, b) + Hidden;
    private static int Obknot(int s, int b) => Obback(s, b) + L;

    [Fact]
    public void ParameterLayout_WeightsThenBiasesBlockByBlock()
    {
        var model = CreateModel();
        // Stack 0: 2 x (6 + 10 + 4 weights, 2 + 5 + 2 biases) = 58; stack 1: 2 x (10 + 10 + 8, 2 + 5 + 4) = 78.
        Assert.Equal(136, TotalSize);
        Assert.Equal(136L, model.ParameterCount);
        var p = model.GetParameters();
        for (int s = 0; s < 2; s++)
        {
            for (int b = 0; b < Blocks; b++)
            {
                // Biases start at zero; the random weight blocks do not.
                for (int i = 0; i < BlockBiases(s); i++) Assert.Equal(0.0, p[Obin(s, b) + i]);
                Assert.NotEqual(0.0, p[OWin(s, b)]);
                Assert.NotEqual(0.0, p[OWknot(s, b) + Hidden * Knots[s] - 1]);
            }
        }
    }

    [Fact]
    public void MaxPooling_ResidualAcrossBlocks_KnotInterpolation_ClosedForm()
    {
        var p = new double[TotalSize];

        // Stack 0, block 0: pooled (max) = [x0, max(x1,x2), max(x3,x4)].
        //   h = [relu(pooled2), relu(pooled1)]; backcast = h0 at every step; knots = [h1, h0].
        p[OWin(0, 0) + 2 * Hidden + 0] = 1.0;
        p[OWin(0, 0) + 1 * Hidden + 1] = 1.0;
        for (int t = 0; t < L; t++) p[OWback(0, 0) + 0 * L + t] = 1.0;
        p[OWknot(0, 0) + 1 * Knots[0] + 0] = 1.0;
        p[OWknot(0, 0) + 0 * Knots[0] + 1] = 1.0;

        // Stack 0, block 1 reads residual r = x - h0: h = [relu(pool(r)0) = relu(r0), 0]; knots = [h0, -h0].
        p[OWin(0, 1) + 0 * Hidden + 0] = 1.0;
        p[OWknot(0, 1) + 0 * Knots[0] + 0] = 1.0;
        p[OWknot(0, 1) + 0 * Knots[0] + 1] = -1.0;

        // Stack 1, block 0 reads the same residual r (block 1 had no backcast): h = [relu(r0), relu(-r1)];
        //   knots (= forecast, 4 knots for 4 steps) = [h0, h1, 0, 0] + [0.25, -0.5, 0, 1]. Block 1: all zero.
        p[OWin(1, 0) + 0 * Hidden + 0] = 1.0;
        p[OWin(1, 0) + 1 * Hidden + 1] = -1.0;
        p[OWknot(1, 0) + 0 * Knots[1] + 0] = 1.0;
        p[OWknot(1, 0) + 1 * Knots[1] + 1] = 1.0;
        p[Obknot(1, 0) + 0] = 0.25;
        p[Obknot(1, 0) + 1] = -0.5;
        p[Obknot(1, 0) + 3] = 1.0;

        var model = CreateModel();
        model.SetParameters(new Vector<double>(p));
        var x = new Vector<double>(new[] { 8.0, 1.0, 2.0, 4.0, 5.0 });

        // Stack 0 block 0: pooled = [8, 2, 5] (average pooling would give [8, 1.5, 4.5]); h = [5, 2]; knots [2, 5].
        //   Linear interpolation of 2 knots onto 4 steps samples knot positions 0 (clamped from -0.25), 0.25, 0.75,
        //   1.25 (-> the last knot): [2, 0.75*2 + 0.25*5, 0.25*2 + 0.75*5, 5] = [2, 2.75, 4.25, 5].
        //   Residual: x - 5 = [3, -4, -3, -1, 0].
        // Stack 0 block 1: pooled = [3, max(-4,-3), max(-1,0)] = [3, -3, 0]; h0 = 3; knots [3, -3] -> [3, 1.5, -1.5, -3].
        // Stack 1 block 0: h = [relu(3), relu(4)] = [3, 4]; forecast [3.25, 3.5, 0, 1].
        double[] expected = { 2 + 3 + 3.25, 2.75 + 1.5 + 3.5, 4.25 - 1.5 + 0, 5 - 3 + 1 };
        Assert.Equal(new[] { 8.25, 7.75, 2.75, 3.0 }, expected);

        var f = model.ForecastHorizon(x);
        for (int i = 0; i < H; i++) Assert.Equal(expected[i], f[i], Tol);
        Assert.Equal(8.25, model.PredictSingle(x), Tol);

        // The batched path (one row per lookback window) gives the same first step.
        var batch = model.Predict(new Matrix<double>(new[,] { { 8.0, 1.0, 2.0, 4.0, 5.0 } }));
        Assert.Equal(8.25, batch[0], Tol);

        // Average pooling for stack 0 changes block 0's hidden values to [4.5, 1.5]: knots [1.5, 4.5] ->
        // [1.5, 2.25, 3.75, 4.5]; residual x - 4.5 = [3.5, -3.5, -2.5, -0.5, 0.5]; stack 0 block 1 (avg pool, window
        // [x0] alone) h0 = 3.5 -> [3.5, 1.75, -1.75, -3.5]; stack 1: h = [3.5, 3.5] -> [3.75, 3, 0, 1].
        var avg = CreateModel(mode0: NHiTSPoolingMode.AvgPool);
        avg.SetParameters(new Vector<double>(p));
        var g = avg.ForecastHorizon(x);
        double[] expectedAvg = { 1.5 + 3.5 + 3.75, 2.25 + 1.75 + 3.0, 3.75 - 1.75 + 0, 4.5 - 3.5 + 1 };
        for (int i = 0; i < H; i++) Assert.Equal(expectedAvg[i], g[i], Tol);
    }

    [Theory]
    [InlineData(NHiTSInterpolationMode.Linear, 2.0, 2.75, 4.25, 5.0)]
    // Keys cubic convolution (a = -0.75) with clamped indices at positions -0.25, 0.25, 0.75, 1.25:
    // knot weights (1.10546875, -0.10546875), (0.7734375, 0.2265625), (0.2265625, 0.7734375), (-0.10546875, 1.10546875).
    [InlineData(NHiTSInterpolationMode.Cubic, 2 * 1.10546875 - 5 * 0.10546875, 2 * 0.7734375 + 5 * 0.2265625,
        2 * 0.2265625 + 5 * 0.7734375, -2 * 0.10546875 + 5 * 1.10546875)]
    public void KnotInterpolation_ToLongerHorizon(NHiTSInterpolationMode mode, double f0, double f1, double f2, double f3)
    {
        // Only the stack-0 block-0 knot bias is non-zero: knots = [2, 5] whatever the input.
        var p = new double[TotalSize];
        p[Obknot(0, 0) + 0] = 2.0;
        p[Obknot(0, 0) + 1] = 5.0;
        var model = CreateModel(interp0: mode);
        model.SetParameters(new Vector<double>(p));

        var f = model.ForecastHorizon(new Vector<double>(new[] { 0.3, -1.0, 2.0, 0.5, 7.0 }));
        Assert.Equal(f0, f[0], Tol);
        Assert.Equal(f1, f[1], Tol);
        Assert.Equal(f2, f[2], Tol);
        Assert.Equal(f3, f[3], Tol);
    }

    [Fact]
    public void ArbitraryParameters_MatchHandWrittenForward()
    {
        var rng = new Random(2809);
        var p = new double[TotalSize];
        for (int i = 0; i < p.Length; i++) p[i] = Math.Round(rng.NextDouble() * 2.0 - 1.0, 3);
        var model = CreateModel();
        model.SetParameters(new Vector<double>(p));
        double[] x = { 0.5, -1.25, 2.0, 0.75, -0.5 };

        var residual = (double[])x.Clone();
        var forecast = new double[H];
        for (int s = 0; s < 2; s++)
        {
            bool max = s == 0;
            for (int b = 0; b < Blocks; b++)
            {
                // Pool: windows of Kernel[s] ending at the most recent value; the oldest one may be short.
                int k = Kernel[s], n = Pooled[s];
                var pooled = new double[n];
                for (int w = 0; w < n; w++)
                {
                    int end = L - (n - 1 - w) * k, start = Math.Max(0, end - k);
                    double acc = max ? double.NegativeInfinity : 0.0;
                    for (int t = start; t < end; t++) acc = max ? Math.Max(acc, residual[t]) : acc + residual[t];
                    pooled[w] = max ? acc : acc / (end - start);
                }

                var h = new double[Hidden];
                for (int o = 0; o < Hidden; o++)
                {
                    double acc = p[Obin(s, b) + o];
                    for (int i = 0; i < n; i++) acc += pooled[i] * p[OWin(s, b) + i * Hidden + o];
                    h[o] = Math.Max(0.0, acc);
                }

                var backcast = new double[L];
                for (int o = 0; o < L; o++)
                {
                    double acc = p[Obback(s, b) + o];
                    for (int i = 0; i < Hidden; i++) acc += h[i] * p[OWback(s, b) + i * L + o];
                    backcast[o] = acc;
                }

                int m = Knots[s];
                var knots = new double[m];
                for (int o = 0; o < m; o++)
                {
                    double acc = p[Obknot(s, b) + o];
                    for (int i = 0; i < Hidden; i++) acc += h[i] * p[OWknot(s, b) + i * m + o];
                    knots[o] = acc;
                }

                for (int step = 0; step < H; step++)
                {
                    // torch linear, align_corners=False.
                    double src = Math.Max(0.0, (step + 0.5) * m / H - 0.5);
                    int i0 = (int)Math.Floor(src), i1 = Math.Min(i0 + 1, m - 1);
                    double w1 = src - i0;
                    forecast[step] += knots[i0] * (1.0 - w1) + knots[i1] * w1;
                }

                for (int t = 0; t < L; t++) residual[t] -= backcast[t];
            }
        }

        var actual = model.ForecastHorizon(new Vector<double>(x));
        for (int i = 0; i < H; i++) Assert.Equal(forecast[i], actual[i], 1e-10);
    }
}
