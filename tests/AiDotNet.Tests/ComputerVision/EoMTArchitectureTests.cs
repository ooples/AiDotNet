using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ComputerVision.Segmentation.Foundation;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// EoMT (tue-mps/eomt): the paper configurations' parameter counts from a formula that mirrors the construction, against
/// the released COCO panoptic ViT-L 640 checkpoint and the paper's Table 3; the same formula against the built network of
/// a small configuration; and that the small configuration predicts at the image's size, trains with the set-prediction
/// loss through its masked-attention training forward, and segments panoptically.
/// </summary>
public class EoMTArchitectureTests
{
    /// <summary>
    /// EoMT's parameters: timm's DINOv2 ViT (patch projection, class and register tokens, the patch position table, the
    /// pre-norm blocks with LayerScale, the final norm), the queries, the class head (K + 1), the 3-layer mask MLP, and the
    /// ScaleBlocks (2×2 transposed convolution, bias-free 3×3 depthwise convolution, LayerNorm).
    /// </summary>
    private static long Count(EoMTConfiguration c)
    {
        long d = c.EmbedDim, mlp = c.MlpDim, grid = (long)c.GridHeight * c.GridWidth;
        long n = c.Channels * (long)c.PatchSize * c.PatchSize * d + d + d + c.RegisterTokens * d + grid * d;
        n += c.Depth * (4 * d + 3 * d * d + 3 * d + d * d + d + d + d * mlp + mlp + mlp * d + d + d);
        n += 2 * d + c.Queries * d + d * (c.Classes + 1) + c.Classes + 1 + 3 * (d * d + d);
        n += c.UpscaleBlocks * (4 * d * d + d + 9 * d + 2 * d);
        return n;
    }

    [Fact]
    public void PaperConfigs_ParameterCount_AreTheReleasedAndPublishedCounts()
    {
        var defaults = new EoMTOptions();
        Assert.Equal(EoMTModelSize.Large, defaults.ModelSize);
        Assert.Equal(200, defaults.NumQueries);
        Assert.Equal(133, defaults.NumClasses);
        var large = EoMT<double>.Configuration(defaults, 640, 640, 3);
        Assert.Equal(4, large.QueryBlocks);
        Assert.Equal(2, large.UpscaleBlocks);
        // tue-mps/coco_panoptic_eomt_large_640 model.safetensors (without the loss's empty_weight and the
        // attn_mask_probs buffers); the paper's Tables 1-4 give 316M.
        Assert.Equal(316_695_686L, Count(large));
        // Table 3: ViT-B 93M and ViT-S 24M (COCO, 640).
        var b = EoMT<double>.Configuration(new EoMTOptions { ModelSize = EoMTModelSize.Base }, 640, 640, 3);
        var s = EoMT<double>.Configuration(new EoMTOptions { ModelSize = EoMTModelSize.Small }, 640, 640, 3);
        Assert.Equal(3, b.QueryBlocks);
        Assert.Equal(93L, (long)Math.Round(Count(b) / 1e6));
        Assert.Equal(24L, (long)Math.Round(Count(s) / 1e6));
    }

    private static EoMTOptions Tiny() => new()
    {
        ModelSize = EoMTModelSize.Small,
        EmbedDim = 32,
        Depth = 3,
        Heads = 2,
        QueryBlocks = 2,
        NumQueries = 5,
        NumClasses = 4,
        Seed = 11,
    };

    private static NeuralNetworkArchitecture<double> Architecture(int size) => new(
        inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.ImageSegmentation,
        inputHeight: size, inputWidth: size, inputDepth: 3, outputSize: 4);

    private static Tensor<double> Picture(int height, int width)
    {
        var values = new double[3 * height * width];
        for (int i = 0; i < values.Length; i++) values[i] = 0.5 + 0.4 * Math.Sin(0.13 * i) * Math.Cos(0.07 * (i / width));
        return new Tensor<double>(values, new[] { 1, 3, height, width });
    }

    private static Tensor<double> Labels(int height, int width)
        => new(Enumerable.Range(0, height * width).Select(i => (double)((i % width) * 2 / width + 2 * ((i / width) * 2 / height))).ToArray(),
            new[] { 1, height, width });

    [Fact(Timeout = 300000)]
    public async Task TinyConfig_ParameterCount_MatchesTheFormula()
    {
        await Task.Run(() =>
        {
            var model = new EoMT<double>(Architecture(32), options: Tiny());
            Assert.Equal(Count(model.Network.Configuration), model.GetParameterCount());
        });
    }

    [Fact(Timeout = 300000)]
    public async Task TinyConfig_PredictsAtTheImagesSize_TrainsWithTheSetLoss_AndSegmentsPanoptically()
    {
        await Task.Run(() =>
        {
            var model = new EoMT<double>(Architecture(32), options: Tiny());
            var image = Picture(32, 32);
            // The training forward: one prediction before each query block and the final one, masks at stride 4.
            var predictions = model.Network.Forward(image, model.MaskProbabilities(), new Random(1));
            Assert.Equal(3, predictions.Count);
            Assert.All(predictions, p => Assert.Equal(new[] { 1, 5, 8, 8 }, p.MaskLogits.Shape.ToArray()));
            Assert.All(predictions, p => Assert.Equal(new[] { 1, 5, 5 }, p.ClassLogits.Shape.ToArray()));
            Assert.Equal(new[] { 1.0, 1.0 }, model.MaskProbabilities());

            model.SetTrainingMode(false);
            var before = model.Predict(image).ToArray();
            Assert.Equal(new[] { 1, 4, 32, 32 }, model.Predict(image).Shape.ToArray());
            var parameters = model.GetParameters().ToArray();
            model.SetTrainingMode(true);
            model.Train(image, Labels(32, 32));
            var after = model.GetParameters().ToArray();
            Assert.All(after, v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
            Assert.Contains(Enumerable.Range(0, parameters.Length), i => parameters[i] != after[i]);
            model.SetTrainingMode(false);
            var trained = model.Predict(image).ToArray();
            Assert.All(trained, v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
            Assert.Contains(Enumerable.Range(0, before.Length), i => before[i] != trained[i]);

            var panoptic = model.SegmentPanoptic(new Tensor<double>(image.ToArray(), new[] { 3, 32, 32 }));
            Assert.NotNull(panoptic);
        });
    }

    [Fact(Timeout = 300000)]
    public async Task AttentionMaskAnnealing_FollowsTheOfficialPolynomialSchedule()
    {
        await Task.Run(() =>
        {
            var options = Tiny();
            options.AttentionMaskAnnealingStartSteps = new[] { 0, 1 };
            options.AttentionMaskAnnealingEndSteps = new[] { 2, 3 };
            var model = new EoMT<double>(Architecture(32), options: options);
            Assert.Equal(new[] { 1.0, 1.0 }, model.MaskProbabilities());
            model.Train(Picture(32, 32), Labels(32, 32));
            var p = model.MaskProbabilities();
            Assert.Equal(Math.Pow(0.5, 0.9), p[0], 12);
            Assert.Equal(1.0, p[1], 12);
            model.Train(Picture(32, 32), Labels(32, 32));
            model.Train(Picture(32, 32), Labels(32, 32));
            Assert.Equal(new[] { 0.0, 0.0 }, model.MaskProbabilities());
        });
    }
}
