using System;
using System.Linq;
using System.Reflection;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.VisionLanguage;

/// <summary>
/// Checks of GOT-OCR2's SAM ViTDet encoder and projector on their own; GotOcr2ReferenceTests compares the whole model with the
/// official code.
/// </summary>
public class GotOcr2BehaviourTests
{
    // A 32 px page of 8 px patches: a 4x4 grid. Block 0 uses 2x2 windows; block 1 (every 2nd) is global.
    private static SamViTDetEncoderLayer<double> Encoder() => new(32, 8, 8, 2, 2, 16, 2, 2, 4);

    private static Tensor<double> Random2D(int rows, int cols, int seed)
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var t = new Tensor<double>(new[] { rows, cols });
        for (int i = 0; i < t.Length; i++) t[i] = rng.NextDouble() - 0.5;
        return t;
    }

    private static double RowDiff(Tensor<double> a, Tensor<double> b, int row) =>
        Enumerable.Range(0, a.Shape[1]).Sum(c => Math.Abs(a[row, c] - b[row, c]));

    [Fact]
    public void WindowedBlock_StaysInsideItsWindow_AndGlobalBlock_DoesNot()
    {
        using var encoder = Encoder();
        using var tokens = Random2D(16, 8, 7);
        using var altered = tokens.Clone();
        for (int c = 0; c < 8; c++) altered[0, c] += 1.0;
        // Token 0 is (0,0) in window (0,0). Token 15 is (3,3) in window (1,1).
        var windowedA = encoder.Attention(0, tokens);
        var windowedB = encoder.Attention(0, altered);
        Assert.True(RowDiff(windowedA, windowedB, 15) < 1e-12, "Block 0 let token (3,3) see token (0,0) across windows.");
        Assert.True(RowDiff(windowedA, windowedB, 1) > 1e-9, "Block 0 hid token (0,0) from (0,1) in its own window.");
        var globalA = encoder.Attention(1, tokens);
        var globalB = encoder.Attention(1, altered);
        Assert.True(RowDiff(globalA, globalB, 15) > 1e-9, "Block 1 is global yet token (3,3) did not see token (0,0).");
    }

    [Fact]
    public void RelativeBias_IsTheDecomposedHeightPlusWidthTerm()
    {
        // bias[(qh,qw),(kh,kw)] = q . Rh[qh - kh + S - 1] + q . Rw[qw - kw + S - 1] (Li et al. 2022).
        using var encoder = Encoder();
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(13);
        Tensor<double> Fill(string field)
        {
            var table = (Tensor<double>)(typeof(SamViTDetEncoderLayer<double>)
                .GetField(field, BindingFlags.NonPublic | BindingFlags.Instance)
                ?.GetValue(encoder) ?? throw new InvalidOperationException(field));
            for (int i = 0; i < table.Length; i++) table[i] = rng.NextDouble() - 0.5;
            return table;
        }
        var rh = Fill("_relativeGlobalHeight");
        var rw = Fill("_relativeGlobalWidth");
        const int s = 4, hd = 4, batch = 2;
        var q = new Tensor<double>(new[] { batch, s * s, hd });
        for (int i = 0; i < q.Length; i++) q[i] = rng.NextDouble() - 0.5;
        var bias = encoder.RelativeBias(1, q, s, batch);
        for (int b = 0; b < batch; b++)
            for (int qh = 0; qh < s; qh++)
                for (int qw = 0; qw < s; qw++)
                    for (int kh = 0; kh < s; kh++)
                        for (int kw = 0; kw < s; kw++)
                        {
                            double expected = 0;
                            for (int c = 0; c < hd; c++)
                                expected += q[b, (qh * s) + qw, c] * (rh[0, qh - kh + s - 1, c] + rw[0, qw - kw + s - 1, c]);
                            Assert.Equal(expected, bias[b, (qh * s) + qw, (kh * s) + kw], 10);
                        }
    }

    [Fact]
    public void Projector_ReducesTheGridFourTimesPerSide()
    {
        using var projector = new GotOcr2ProjectorLayer<double>(4, 6, 8);
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(9);
        using var map = new Tensor<double>(new[] { 4, 8, 8 });
        for (int i = 0; i < map.Length; i++) map[i] = rng.NextDouble();
        using var tokens = projector.Forward(map);
        Assert.Equal(new[] { 4, 6 }, tokens.Shape.ToArray());
    }
}
