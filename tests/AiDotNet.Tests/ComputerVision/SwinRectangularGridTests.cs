using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// Issue #3015 item 1: a Swin block and a patch merge read the real (H, W) of a non-square token map. The block on an
/// 8 x 12 map must match transformers SwinLayer with input_dimensions (8, 12) (tools/reference-data/swin_rect_reference.py),
/// and a layer built without a grid must refuse a token count that is not a square rather than guess.
/// </summary>
public class SwinRectangularGridTests
{
    private static JsonElement Fixture()
    {
        const string name = "swin_rect_reference.json";
        string relative = Path.Combine("ComputerVision", "ReferenceData", name);
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        if (!File.Exists(path))
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
            path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        }
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    }

    /// <summary>The fixture's synthetic(): LayerNorm scales in [0.5, 1.5), biases in [-0.1, 0.1), matrices uniform
    /// with Kaiming variance.</summary>
    private static double[] Synthetic(string name, int[] shape)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        var u = EastReferenceTests.Uniforms(name, count);
        if (shape.Length == 1 && name.EndsWith(".weight", StringComparison.Ordinal))
            return u.Select(v => 0.5 + v).ToArray();
        if (name.EndsWith(".bias", StringComparison.Ordinal))
            return u.Select(v => 0.1 * (2 * v - 1)).ToArray();
        double bound = Math.Sqrt(6.0 / (count / shape[0]));
        return u.Select(v => bound * (2 * v - 1)).ToArray();
    }

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task Block_OnEightByTwelveMap_MatchesTransformersSwinLayer()
    {
        await System.Threading.Tasks.Task.Yield();
        var fixture = Fixture();
        int h = fixture.GetProperty("height").GetInt32(), w = fixture.GetProperty("width").GetInt32();
        int dim = fixture.GetProperty("dim").GetInt32();
        var block = new SwinTransformerBlockLayer<double>(dim, fixture.GetProperty("heads").GetInt32(),
            fixture.GetProperty("window").GetInt32(), fixture.GetProperty("shift").GetInt32(), mlpRatio: 4, exactGelu: true,
            inputHeight: h, inputWidth: w);
        block.SetTrainingMode(false);
        var x = new Tensor<double>(new[] { 1, h * w, dim },
            new Vector<double>(EastReferenceTests.Uniforms("x", h * w * dim).Select(v => 2 * v - 1).ToArray()));
        _ = block.Forward(x);

        var loader = new TorchStateDictLoader<double>(Synthetic, AiDotNetEngine.Current);
        var m = block.ReferenceModules;
        loader.LayerNorm(m.Norm1, "norm1");
        loader.Linear(m.Qkv, "attn.qkv");
        loader.Linear(m.Projection, "attn.proj");
        loader.Tensor(m.RelativePositionBiasTable, "attn.relative_position_bias_table");
        loader.LayerNorm(m.Norm2, "norm2");
        loader.Linear(m.Fc1, "mlp.fc1");
        loader.Linear(m.Fc2, "mlp.fc2");

        var y = block.Forward(x);
        var expected = fixture.GetProperty("output").EnumerateArray().Select(e => e.GetDouble()).ToArray();
        Assert.Equal(expected.Length, y.Length);
        // The fixture is float64 except for one step: transformers' eager attention takes its softmax in float32
        // (softmax(..., dtype=torch.float32).to(query.dtype)), so every recorded value carries float32 rounding of the
        // attention weights. An independent float64 implementation of SwinLayer on the same weights reads
        // -2.8731054432212946 at [0], as this block does (-2.873105443221296), and differs from the fixture by up to
        // 8.2e-7 over the 768 values; the same implementation with a float32 softmax comes within 1e-9 at [0].
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - y[i]) < 1e-6, $"[{i}]: {expected[i]} vs {y[i]}");
    }

    [Fact]
    public void Block_WithoutGrid_RefusesNonSquareTokenCount()
    {
        var block = new SwinTransformerBlockLayer<double>(8, 2, 4);
        Assert.ThrowsAny<ArgumentException>(() => block.Forward(new Tensor<double>(new[] { 1, 96, 8 })));
    }

    [Fact]
    public void Merge_UsesGivenGrid_AndRefusesGuessing()
    {
        // An 8 x 12 map built with its grid merges to 4 x 6 = 24 tokens; without a grid, 96 tokens are refused.
        var merge = new SwinPatchMergingLayer<double>(1, 8, 12);
        merge.SetTrainingMode(false);
        var x = new Tensor<double>(new[] { 1, 96, 1 }, new Vector<double>(Enumerable.Range(0, 96).Select(i => (double)i).ToArray()));
        var y = merge.Forward(x);
        Assert.Equal(new[] { 1, 24, 2 }, y.Shape.ToArray());
        Assert.ThrowsAny<ArgumentException>(() => new SwinPatchMergingLayer<double>(1).Forward(x));
    }

    [Fact]
    public void Merge_OddGrid_PadsWithZerosLikeTheReference()
    {
        // Mask2Former's D2SwinTransformer PatchMerging pads an odd side with one zero row/column
        // (F.pad(x, (0, 0, 0, W % 2, 0, H % 2))): a 3 x 5 map merges like the zero-padded 4 x 6 map, to 2 x 3 tokens.
        var odd = new SwinPatchMergingLayer<double>(2, 3, 5);
        var even = new SwinPatchMergingLayer<double>(2, 4, 6);
        odd.SetTrainingMode(false);
        even.SetTrainingMode(false);
        var x = new Tensor<double>(new[] { 1, 15, 2 }, new Vector<double>(Enumerable.Range(0, 30).Select(i => Math.Sin(0.7 * i + 0.3)).ToArray()));
        var padded = new Tensor<double>(new[] { 1, 24, 2 });
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 5; c++)
                for (int d = 0; d < 2; d++)
                    padded[0, r * 6 + c, d] = x[0, r * 5 + c, d];

        var y = odd.Forward(x);
        even.Forward(padded);
        even.SetParameters(odd.GetParameters());
        var expected = even.Forward(padded);

        Assert.Equal(new[] { 1, 6, 4 }, y.Shape.ToArray());
        Assert.Equal(expected.ToArray(), y.ToArray());
    }
}
