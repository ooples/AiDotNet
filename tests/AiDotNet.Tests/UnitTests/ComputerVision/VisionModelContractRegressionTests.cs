using AiDotNet.ComputerVision.Detection.Backbones;
using AiDotNet.ComputerVision.Detection.ObjectDetection.RCNN;
using AiDotNet.ComputerVision.Detection.ObjectDetection.YOLO;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.ComputerVision;

/// <summary>
/// Regression tests for issue #2988 items 1-6: Swin's shifted-window mask, save/load of registered parameter
/// components, backbone seeding, cold detector Deserialize, per-image R-CNN Predict and CSPDarknet's parameter vector.
/// </summary>
public class VisionModelContractRegressionTests
{
    private static Tensor<double> Rand(int seed, params int[] shape)
    {
        var r = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var t = new Tensor<double>(shape);
        for (int i = 0; i < t.Length; i++) t[i] = r.NextDouble() * 2 - 1;
        return t;
    }

    private static double MaxAbsDiff(Tensor<double> a, Tensor<double> b)
    {
        Assert.Equal(a.Length, b.Length);
        double m = 0;
        for (int i = 0; i < a.Length; i++) m = Math.Max(m, Math.Abs(a[i] - b[i]));
        return m;
    }

    // ---- 1. Shifted-window attention mask ----

    [Theory]
    [InlineData(2)]
    [InlineData(0)]
    public void SwinBlock_TokensFromDifferentSubRegions_DoNotInteract(int shift)
    {
        // One block, dim 8, 2 heads, window 4, 8x8 tokens. In the shifted block token (0, 0) and tokens (7, 7) and
        // (0, 7) share a window after the roll but belong to different sub-regions: Swin's mask keeps them apart, so
        // changing token (0, 0) must leave both outputs exactly unchanged (it used to move them by 0.135 and 0.094).
        // Without shift they are in different windows anyway. Only channel 0 is perturbed: a uniform offset across
        // all channels would be removed by the pre-attention LayerNorm and never reach attention at all.
        var block = new SwinTransformerBlock<double>(8, 2, 4, shift);
        var x = Rand(3, 1, 64, 8);
        var xp = Rand(3, 1, 64, 8);
        xp[0, 0, 0] += 0.75;

        var y = block.Forward(x, 8, 8);
        var yp = block.Forward(xp, 8, 8);

        for (int c = 0; c < 8; c++)
        {
            Assert.Equal(y[0, 63, c], yp[0, 63, c], 14);
            Assert.Equal(y[0, 7, c], yp[0, 7, c], 14);
        }

        // Token (0, 0) itself does change, and so does token (1, 1), which shares its window and sub-region in both
        // configurations: the perturbation really reaches attention.
        double self = 0, neighbour = 0;
        for (int c = 0; c < 8; c++)
        {
            self = Math.Max(self, Math.Abs(y[0, 0, c] - yp[0, 0, c]));
            neighbour = Math.Max(neighbour, Math.Abs(y[0, 9, c] - yp[0, 9, c]));
        }
        Assert.True(self > 1e-6);
        Assert.True(neighbour > 1e-6, $"allowed neighbour (1, 1) did not change ({neighbour})");
    }

    [Fact]
    public void SwinBlock_NonWindowMultipleGrid_ShiftedNeighboursStillAttend()
    {
        // 6x6 tokens, window 4, shift 2: the reference pads to 8x8 BEFORE the roll and masks that padded map. Tokens
        // (3, 0) and (4, 0) are vertical neighbours that land in one window and one sub-region there. Rolling the
        // unpadded 6x6 map and masking with padded-map boundaries put them in different sub-regions instead.
        var block = new SwinTransformerBlock<double>(8, 2, 4, 2);
        var x = Rand(5, 1, 36, 8);
        var xp = Rand(5, 1, 36, 8);
        xp[0, 3 * 6 + 0, 0] += 0.75;

        var y = block.Forward(x, 6, 6);
        var yp = block.Forward(xp, 6, 6);

        double neighbour = 0;
        for (int c = 0; c < 8; c++) neighbour = Math.Max(neighbour, Math.Abs(y[0, 4 * 6 + 0, c] - yp[0, 4 * 6 + 0, c]));
        Assert.True(neighbour > 1e-6, $"neighbour (4, 0) was masked off from (3, 0) ({neighbour})");
    }

    // ---- 2. Registered parameter components survive save/load ----

    [Fact]
    public void SwinTransformer_SaveLoad_RestoresNormsAndBiasTables()
    {
        var x = Rand(1, 1, 3, 64, 64);
        var model = new SwinTransformer<double>(new SwinTransformerOptions());
        model.SetTrainingMode(false);
        model.Predict(x);
        var p = model.GetParameters();
        var r = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(9);
        for (int i = 0; i < p.Length; i++) p[i] += (r.NextDouble() * 2 - 1) * 0.01;
        model.SetParameters(p);
        var expected = model.Predict(x);

        var loaded = new SwinTransformer<double>(new SwinTransformerOptions());
        loaded.Deserialize(model.Serialize());
        loaded.SetTrainingMode(false);

        var restored = loaded.GetParameters();
        Assert.Equal(p.Length, restored.Length);
        for (int i = 0; i < p.Length; i++) Assert.Equal(p[i], restored[i]);
        Assert.Equal(0.0, MaxAbsDiff(expected, loaded.Predict(x)));
    }

    // ---- 3. Backbones honor Options.Seed ----

    [Fact]
    public void Backbones_WithTheSameSeed_AreIdentical()
    {
        var x = Rand(2, 1, 3, 64, 64);
        double Diff(Func<AiDotNet.NeuralNetworks.NeuralNetworkBase<double>> make)
        {
            var a = make();
            var b = make();
            a.SetTrainingMode(false);
            b.SetTrainingMode(false);
            return MaxAbsDiff(a.Predict(x), b.Predict(x));
        }

        Assert.Equal(0.0, Diff(() => new ResNet<double>(new ResNetBackboneOptions { Seed = 42 })));
        Assert.Equal(0.0, Diff(() => new SwinTransformer<double>(new SwinTransformerOptions { Seed = 42 })));
        Assert.Equal(0.0, Diff(() => new EfficientNet<double>(new EfficientNetBackboneOptions { Seed = 42 })));
    }

    // ---- 4. Detectors load into a freshly constructed instance ----

    private static ObjectDetectionOptions<double> Small() => new()
    {
        Size = ModelSize.Nano, NumClasses = 5, InputSize = new[] { 64, 64 }, UsePretrained = false
    };

    [Fact]
    public void YOLOv8_Deserialize_IntoFreshInstance()
    {
        var x = Rand(4, 1, 3, 64, 64);
        var source = new YOLOv8<double>(Small());
        source.SetTrainingMode(false);
        var expected = source.Predict(x);

        var loaded = new YOLOv8<double>(Small());
        loaded.Deserialize(source.Serialize());   // threw ParameterLayoutNotReadyException
        loaded.SetTrainingMode(false);

        Assert.Equal(0.0, MaxAbsDiff(expected, loaded.Predict(x)));
    }

    // ---- 5. R-CNN Predict returns one row per image ----

    [Fact]
    public void FasterRCNN_BatchedPredict_HasOneRowPerImage()
    {
        var model = new FasterRCNN<double>(Small());
        model.SetTrainingMode(false);
        var one = Rand(5, 1, 3, 64, 64);
        var other = Rand(6, 1, 3, 64, 64);
        var two = new Tensor<double>(new[] { 2, 3, 64, 64 });
        for (int i = 0; i < one.Length; i++) { two[i] = one[i]; two[one.Length + i] = other[i]; }

        var single = model.Predict(other);
        var batched = model.Predict(two);

        Assert.Equal(2, batched.Shape[0]);
        Assert.Equal(single.Shape[^1], batched.Shape[^1]);
        int row = single.Shape[^1];
        for (int i = 0; i < row; i++) Assert.Equal(single[i], batched[row + i], 10);
    }

    // ---- 6. CSPDarknet: each weight once ----

    [Fact]
    public void CSPDarknet_ParameterVector_HoldsEachWeightOnce()
    {
        var model = new CSPDarknet<double>(options: new CSPDarknetOptions());
        model.Predict(Rand(7, 1, 3, 64, 64));
        Assert.Equal(6785152L, model.ParameterCount);   // 13,569,408 when the stage convs were counted twice

        var p = model.GetParameters();
        var r = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(8);
        for (int i = 0; i < p.Length; i++) p[i] = r.NextDouble();
        model.SetParameters(p);
        var back = model.GetParameters();
        for (int i = 0; i < p.Length; i++) Assert.Equal(p[i], back[i]);
    }
}
