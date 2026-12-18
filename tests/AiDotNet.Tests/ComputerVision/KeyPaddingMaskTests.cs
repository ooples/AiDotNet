using System;
using AiDotNet.Document.LayoutAware;
using AiDotNet.Document.Options;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// Issue #3015 item 2: a key-padding mask keeps padding out of every real token's attention (torch's
/// <c>src_key_padding_mask</c>, HF's <c>attention_mask</c>), so appending padding leaves the real tokens' outputs
/// exactly as they were without it.
/// </summary>
public class KeyPaddingMaskTests
{
    private static Tensor<double> Random(int[] shape, int seed)
    {
        var x = new Tensor<double>(shape);
        var rng = new Random(seed);
        for (int i = 0; i < x.Length; i++) x[i] = rng.NextDouble() * 2 - 1;
        return x;
    }

    private static void AssertPrefixEqual(Tensor<double> expected, Tensor<double> padded, int prefixLength, double tolerance)
    {
        for (int i = 0; i < prefixLength; i++)
            Assert.True(Math.Abs(expected[i] - padded[i]) <= tolerance, $"[{i}]: {expected[i]} vs {padded[i]}");
    }

    [Fact]
    public void EncoderLayer_PaddedKeys_LeaveRealTokensUnchanged()
    {
        var layer = new TransformerEncoderLayer<double>(4, 32, 16);
        layer.SetTrainingMode(false);
        var x = Random(new[] { 1, 6, 16 }, 1);
        var padded = new Tensor<double>(new[] { 1, 9, 16 });
        for (int i = 0; i < x.Length; i++) padded[i] = x[i];
        var pad = Random(new[] { 1, 3, 16 }, 2);
        for (int i = 0; i < pad.Length; i++) padded[x.Length + i] = pad[i];
        var mask = new Tensor<double>(new[] { 1, 9 });
        for (int i = 0; i < 6; i++) mask[i] = 1;

        var y = layer.Forward(x);
        var yMasked = layer.Forward(padded, mask);
        var yUnmasked = layer.Forward(padded);
        AssertPrefixEqual(y, yMasked, x.Length, 1e-10);
        double gap = 0;
        for (int i = 0; i < x.Length; i++) gap = Math.Max(gap, Math.Abs(y[i] - yUnmasked[i]));
        Assert.True(gap > 1e-6, "without the mask the padding must change the real tokens (the test would be vacuous)");
    }

    [Fact]
    public void DecoderLayer_PaddedMemory_LeavesOutputUnchanged()
    {
        var layer = new TransformerDecoderLayer<double>(numHeads: 4, feedForwardDim: 32, sequenceLength: 8);
        layer.SetTrainingMode(false);
        var target = Random(new[] { 1, 4, 16 }, 3);
        var memory = Random(new[] { 1, 5, 16 }, 4);
        var paddedMemory = new Tensor<double>(new[] { 1, 7, 16 });
        for (int i = 0; i < memory.Length; i++) paddedMemory[i] = memory[i];
        var pad = Random(new[] { 1, 2, 16 }, 5);
        for (int i = 0; i < pad.Length; i++) paddedMemory[memory.Length + i] = pad[i];
        var mask = new Tensor<double>(new[] { 1, 7 });
        for (int i = 0; i < 5; i++) mask[i] = 1;

        var y = layer.Forward(target, memory);
        var yMasked = layer.Forward(target, paddedMemory, mask);
        AssertPrefixEqual(y, yMasked, y.Length, 1e-10);
    }

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task LayoutLM_PaddingRows_LeaveRealTokenLogitsUnchanged()
    {
        await System.Threading.Tasks.Task.Yield();
        var arch = new NeuralNetworkArchitecture<double>(inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification, inputHeight: 64, inputWidth: 64, inputDepth: 3, outputSize: 5);
        using var model = new LayoutLM<double>(arch, new LayoutLMOptions
        {
            HiddenDim = 32, NumLayers = 2, NumHeads = 4, VocabSize = 100, NumClasses = 5, MaxSequenceLength = 16,
        });
        model.SetTrainingMode(false);
        var rng = new Random(7);
        var rows = new Tensor<double>(new[] { 8, 5 });
        var padded = new Tensor<double>(new[] { 12, 5 });
        for (int t = 0; t < 8; t++)
        {
            rows[t, 0] = padded[t, 0] = 1 + rng.Next(99);
            int x0 = rng.Next(500), y0 = rng.Next(500);
            rows[t, 1] = padded[t, 1] = x0;
            rows[t, 2] = padded[t, 2] = y0;
            rows[t, 3] = padded[t, 3] = x0 + 1 + rng.Next(400);
            rows[t, 4] = padded[t, 4] = y0 + 1 + rng.Next(400);
        }

        var y = model.Predict(rows);
        var yp = model.Predict(padded);
        Assert.Equal(8, y.Shape[0]);
        AssertPrefixEqual(y, yp, y.Length, 1e-10);
    }
}
