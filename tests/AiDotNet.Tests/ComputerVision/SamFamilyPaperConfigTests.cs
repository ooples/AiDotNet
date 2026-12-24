using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ComputerVision.Segmentation.Efficient;
using AiDotNet.ComputerVision.Segmentation.Foundation;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// RepViT-SAM (THU-MIG/RepViT <c>sam/</c>) and HQ-SAM (SysCV/sam-hq) on the shared SAM network: the paper configurations'
/// parameter counts, computed by a formula that mirrors the construction, against the official checkpoints' counts
/// (the tensors of <c>repvit_sam.pt</c> and <c>sam_hq_vit_{b,l,h}.pth</c>, BatchNorm statistics and the prompt encoder's
/// fixed Fourier matrix left out), the same formula against the built network of a small configuration, and that the
/// small configuration predicts at the image's size and trains. EoMT (tue-mps/eomt) likewise, against the released COCO
/// panoptic ViT-L 640 checkpoint and the paper's Table 3, and its masked-attention training forward and annealing.
/// </summary>
public class SamFamilyPaperConfigTests
{
    // ------------------------------------------------------------------ shared counts

    /// <summary>SAM's prompt encoder and two-way mask decoder (segment_anything's <c>PromptEncoder</c> and
    /// <c>MaskDecoder</c>), as trainable parameters.</summary>
    internal static long SamPromptAndMaskDecoder(int p = 256, int mlp = 2048, int depth = 2, int maskIn = 16, int iouHidden = 256, int maskTokens = 4)
    {
        long prompt = 4L * p + p + p                                                  // point embeddings, not-a-point, no-mask
            + (4 * (maskIn / 4) + maskIn / 4) + 2 * (maskIn / 4)                      // mask_downscaling.0, .1
            + (4L * (maskIn / 4) * maskIn + maskIn) + 2 * maskIn                       // .3, .4
            + ((long)maskIn * p + p);                                                  // .6
        long crossAttention = 3L * (p * (p / 2) + p / 2) + (long)(p / 2) * p + p;      // q, k, v at half width; out
        long layer = 4L * (p * p + p) + 2 * crossAttention + 4 * 2 * p + ((long)p * mlp + mlp + (long)mlp * p + p);
        long decoder = p + (long)maskTokens * p + depth * layer + crossAttention + 2 * p
            + ((long)p * (p / 4) * 4 + p / 4) + 2 * (p / 4) + ((long)(p / 4) * (p / 8) * 4 + p / 8)
            + maskTokens * (2L * (p * p + p) + (long)p * (p / 8) + p / 8)
            + ((long)p * iouHidden + iouHidden) + ((long)iouHidden * iouHidden + iouHidden) + ((long)iouHidden * maskTokens + maskTokens);
        return prompt + decoder;
    }

    /// <summary>The image encoder's neck: 1×1 and 3×3 bias-free convolutions, each followed by a LayerNorm.</summary>
    private static long Neck(int inputs, int o = 256) => (long)inputs * o + 2 * o + (long)o * o * 9 + 2 * o;

    // ------------------------------------------------------------------ RepViT-SAM

    /// <summary>timm's <c>make_divisible(0.25·c, 8)</c>.</summary>
    private static int ReducedWidth(int c)
    {
        int r = Math.Max(8, (int)(c * 0.25 + 4) / 8 * 8);
        if (r < 0.9 * c * 0.25) r += 8;
        return r;
    }

    /// <summary>
    /// RepViT-SAM's image encoder as trainable parameters, and the BatchNorm channels whose running mean and variance the
    /// layers also hold: the stem's two <c>Conv2d_BN</c>s, each block (a stride-1 block's <c>RepVGGDW</c> — 3×3
    /// depthwise <c>Conv2d_BN</c>, 1×1 depthwise convolution with bias, outer BatchNorm — and squeeze-and-excitation; a
    /// downsampling block's depthwise and pointwise <c>Conv2d_BN</c>s; then the channel mixer's two <c>Conv2d_BN</c>s),
    /// and SAM's neck on the last stage.
    /// </summary>
    private static (long Parameters, long BatchNormChannels) RepViTSamEncoder(int[] widths, int[] depths)
    {
        var rows = RepViTConfiguration.Stages4(widths, depths);
        int c0 = widths[0];
        long n = 27L * (c0 / 2) + 2 * (c0 / 2) + 9L * (c0 / 2) * c0 + 2 * c0;
        long bn = c0 / 2 + c0;
        int input = c0;
        foreach (var row in rows)
        {
            int c = row.Channels;
            if (row.Stride == 1)
            {
                n += 9L * c + 2 * c + 2L * c + 2 * c;
                bn += 2 * c;
                if (row.SqueezeExcite)
                {
                    int r = ReducedWidth(c);
                    n += (long)r * c + r + (long)c * r + c;
                }
            }
            else
            {
                n += 9L * input + 2 * input + (long)input * c + 2 * c;
                bn += input + c;
            }
            n += 2L * c * c + 4 * c + 2L * c * c + 2 * c;
            bn += 3 * c;
            input = c;
        }
        return (n + Neck(input), bn);
    }

    [Fact]
    public void RepViTSam_Table_IsTheOfficialRepViTTable()
    {
        // sam/repvit_sam/modeling/repvit.py, repvit(): (channels, use_se, stride) of each active row (54 rows).
        string official =
            "80,1,1 80,0,1 80,1,1 80,0,1 80,1,1 80,0,1 80,0,1 "
            + "160,0,2 160,1,1 160,0,1 160,1,1 160,0,1 160,1,1 160,0,1 160,0,1 "
            + "320,0,2 " + string.Concat(Enumerable.Repeat("320,1,1 320,0,1 ", 17)) + "320,0,1 "
            + "640,0,2 640,1,1 640,0,1";
        var table = RepViTConfiguration.Stages4(new[] { 80, 160, 320, 640 }, new[] { 7, 8, 36, 3 });
        Assert.Equal(official, string.Join(" ", table.Select(r => $"{r.Channels},{(r.SqueezeExcite ? 1 : 0)},{r.Stride}")));
        Assert.Equal(official, string.Join(" ", RepViTConfiguration.M2_3.Select(r => $"{r.Channels},{(r.SqueezeExcite ? 1 : 0)},{r.Stride}")));
        Assert.All(table, r => Assert.Equal(r.Channels >= 320, r.HardSwish));
    }

    [Fact]
    public void RepViTSam_PaperConfig_ParameterCount_IsTheOfficialCheckpoints()
    {
        var options = new RepViTSAMOptions();
        var (encoder, _) = RepViTSamEncoder(options.StageWidths, options.StageDepths);
        Assert.Equal(23_158_920L, encoder);                                    // repvit_sam.pt image_encoder.*
        Assert.Equal(6_220L + 4_058_340L, SamPromptAndMaskDecoder());          // prompt_encoder.* + mask_decoder.*
        Assert.Equal(27_223_480L, encoder + SamPromptAndMaskDecoder());        // the whole released checkpoint
    }

    private static RepViTSAMOptions TinyRepViTSam() => new()
    {
        StageWidths = new[] { 16, 24, 32, 40 },
        StageDepths = new[] { 3, 2, 3, 2 },
        Seed = 5,
    };

    private static NeuralNetworkArchitecture<double> Architecture(int size) => new(
        inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.ImageSegmentation,
        inputHeight: size, inputWidth: size, inputDepth: 3, outputSize: 1);

    private static Tensor<double> Picture(int channels, int height, int width, double phase = 0)
    {
        var values = new double[channels * height * width];
        for (int i = 0; i < values.Length; i++) values[i] = 127.5 + 100 * Math.Sin(0.13 * i + phase) * Math.Cos(0.07 * (i / width) - phase);
        return new Tensor<double>(values, new[] { 1, channels, height, width });
    }

    // The weights an optimizer step updates: BatchNorm's running statistics, which any training forward changes, are left out.
    private static double[] TrainableValues(SamNetwork<double> network)
        => network.OwnedLayers.SelectMany(layer => layer.GetTrainableParameters()).SelectMany(tensor => tensor.ToArray()).ToArray();

    private static Tensor<double> Mask(int height, int width)
        => new(Enumerable.Range(0, height * width).Select(i => (i % width >= width / 4 && i / width < 3 * height / 4) ? 1.0 : 0.0).ToArray(),
            new[] { height * width });

    [Fact(Timeout = 300000)]
    public async Task RepViTSam_TinyConfig_ParameterCount_MatchesTheFormula()
    {
        await Task.Run(() =>
        {
            var options = TinyRepViTSam();
            var model = new RepViTSAM<double>(Architecture(32), options: options);
            var (encoder, batchNorm) = RepViTSamEncoder(options.StageWidths, options.StageDepths);
            long trainable = encoder + SamPromptAndMaskDecoder();
            Assert.Equal(trainable, model.Network.OwnedLayers.Sum(l => (long)l.TrainableParameterCount));
            // ParameterCount also holds each BatchNorm's running mean and variance.
            Assert.Equal(trainable + 2 * batchNorm, model.GetParameterCount());
        });
    }

    [Theory(Timeout = 300000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task RepViTSam_TinyConfig_PredictsAtTheImagesSize_AndTrains(bool accumulate)
    {
        await Task.Run(() =>
        {
            var model = new RepViTSAM<double>(Architecture(32), options: TinyRepViTSam());
            var embedding = model.Network.EncodeImage(model.Network.Preprocess(Picture(3, 32, 32)));
            Assert.Equal(new[] { 1, 256, 2, 2 }, embedding.Shape.ToArray());                       // stride 16
            model.SetTrainingMode(false);
            var image = Picture(3, 32, 32);
            var before = model.Predict(image).ToArray();
            Assert.Equal(new[] { 1, 1, 32, 32 }, model.Predict(image).Shape.ToArray());
            var parameters = TrainableValues(model.Network);
            model.SetTrainingMode(true);
            if (accumulate)
            {
                var images = image.ToArray().Concat(Picture(3, 32, 32, 0.5).ToArray()).ToArray();
                var masks = Mask(32, 32).ToArray().Concat(Mask(32, 32).ToArray()).ToArray();
                model.TrainWithGradientAccumulation(new Tensor<double>(images, new[] { 2, 3, 32, 32 }),
                    new Tensor<double>(masks, new[] { 2, 1, 32, 32 }), batchSize: 1);
            }
            else
            {
                model.Train(image, Mask(32, 32));
            }
            var after = TrainableValues(model.Network);
            Assert.All(after, v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
            Assert.Contains(Enumerable.Range(0, parameters.Length), i => parameters[i] != after[i]);
            model.SetTrainingMode(false);
            var trained = model.Predict(image).ToArray();
            Assert.All(trained, v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
            Assert.Contains(Enumerable.Range(0, before.Length), i => before[i] != trained[i]);
        });
    }

    [Fact]
    public void RepViTBlock_RepViTSamForm_KeepsResolution_AndSurvivesRebuild()
    {
        var block = new RepViTBlockLayer<double>(16, 24, 2, true, RepViTTokenMixerForm.OuterNormBiasFree, keepsResolution: true);
        var input = new Tensor<double>(new[] { 1, 16, 6, 6 });
        for (int i = 0; i < input.Length; i++) input[i] = Math.Sin(0.37 * i + 0.1);
        block.SetTrainingMode(false);
        var original = block.Forward(input);
        Assert.Equal(new[] { 1, 24, 6, 6 }, original.Shape.ToArray());
        var metadata = block.GetMetadata().ToDictionary(kv => kv.Key, kv => (object)kv.Value);
        var rebuilt = Assert.IsType<RepViTBlockLayer<double>>(AiDotNet.Helpers.DeserializationHelper.CreateLayerFromType<double>(
            "RepViTBlockLayer`1", new[] { 16, -1, -1 }, new[] { 24, -1, -1 }, metadata));
        rebuilt.SetTrainingMode(false);
        rebuilt.Forward(input);
        Assert.Equal("OuterNormBiasFree", rebuilt.GetMetadata()["TokenMixerForm"]);
        Assert.Equal("True", rebuilt.GetMetadata()["KeepsResolution"]);
        Assert.Equal(block.ParameterCount, rebuilt.ParameterCount);
        rebuilt.SetParameters(block.GetParameters());
        var again = rebuilt.Forward(input).ToArray();
        var expected = original.ToArray();
        for (int i = 0; i < expected.Length; i++) Assert.True(Math.Abs(expected[i] - again[i]) <= 1e-12, $"rebuilt block differs at {i}.");

        // A stride-1 block's squeeze-and-excitation is timm's at the rounded width: 80 channels reduce to 24.
        var se = new RepViTBlockLayer<double>(80, 80, 1, true, RepViTTokenMixerForm.OuterNormBiasFree);
        se.Forward(new Tensor<double>(new[] { 1, 80, 4, 4 }));
        // dw 3×3 + BN, 1×1 dw with bias, outer BN, SE (80·24 + 24 + 24·80 + 80), channel mixer (two Conv2d_BN).
        long trainable = 9 * 80 + 160 + 160 + 160 + (80 * 24 + 24 + 24 * 80 + 80) + (80 * 160 + 320 + 160 * 80 + 160);
        Assert.Equal(trainable, se.TrainableParameterCount);
    }

    // ------------------------------------------------------------------ HQ-SAM

    /// <summary>SAM's ViT image encoder (<c>ImageEncoderViT</c>) as trainable parameters.</summary>
    private static long SamViT(int dim, int depth, int heads, int[] global, int grid, int window = 14, int channels = 3)
    {
        int hd = dim / heads;
        long n = (long)dim * channels * 256 + dim + (long)grid * grid * dim;
        for (int i = 0; i < depth; i++)
        {
            int span = global.Contains(i) ? grid : window;
            n += 4L * dim + 3L * dim * dim + 3 * dim + (long)dim * dim + dim + 2L * (2 * span - 1) * hd
                + 4L * dim * dim + 4 * dim + 4L * dim * dim + dim;
        }
        return n + Neck(dim);
    }

    /// <summary>HQ-SAM's decoder additions (<c>MaskDecoderHQ</c>): <c>hf_token</c>, <c>hf_mlp</c>,
    /// <c>compress_vit_feat</c>, <c>embedding_encoder</c> and <c>embedding_maskfeature</c>.</summary>
    private static long HqAdditions(int vitDim, int p = 256)
        => p + 2L * (p * p + p) + (long)p * (p / 8) + p / 8
            + ((long)vitDim * p * 4 + p) + 2 * p + ((long)p * (p / 8) * 4 + p / 8)
            + ((long)p * (p / 4) * 4 + p / 4) + 2 * (p / 4) + ((long)(p / 4) * (p / 8) * 4 + p / 8)
            + ((long)(p / 8) * (p / 4) * 9 + p / 4) + 2 * (p / 4) + ((long)(p / 4) * (p / 8) * 9 + p / 8);

    [Theory]
    [InlineData(SAMHQModelSize.ViTBase, 94_806_576L, 4.1)]
    [InlineData(SAMHQModelSize.ViTLarge, 313_676_080L, 5.1)]
    [InlineData(SAMHQModelSize.ViTHuge, 642_686_000L, 6.1)]
    public void SamHq_PaperConfigs_ParameterCount_IsTheOfficialCheckpoints(SAMHQModelSize size, long checkpoint, double learnableMegabytes)
    {
        var c = SAMHQ<double>.Configuration(new SAMHQOptions { ModelSize = size }, 1024, 1024, 3);
        Assert.True(c.HighQuality);
        long total = SamViT(c.EncoderDim, c.EncoderDepth, c.EncoderHeads, c.GlobalAttention, c.Grid) + SamPromptAndMaskDecoder() + HqAdditions(c.EncoderDim);
        Assert.Equal(checkpoint, total);                                       // sam_hq_vit_{b,l,h}.pth
        // The paper's Table 10 "Learnable" column, in MB of float32 (4.1, 5.1, 6.1).
        Assert.Equal(learnableMegabytes, Math.Round(HqAdditions(c.EncoderDim) * 4.0 / (1 << 20), 1));
    }

    [Theory(Timeout = 300000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task Sam_OutputShape_IsTheMaskOutput_NotTheLastRegisteredLayer(bool highQuality)
    {
        // The last registered layer is an auxiliary head (RepViT-SAM's IoU head, SAM-HQ's 32-channel feature
        // convolution), whose shape GetOutputShape used to report.
        await Task.Run(() =>
        {
            using NeuralNetworkBase<double> model = highQuality
                ? new SAMHQ<double>(Architecture(32), options: TinySamHq())
                : new RepViTSAM<double>(Architecture(32), options: TinyRepViTSam());
            model.SetTrainingMode(false);
            var output = model.Predict(new Tensor<double>(Picture(3, 32, 32).ToArray(), new[] { 1, 3, 32, 32 }));
            Assert.Equal(output.Shape.ToArray().Skip(1).ToArray(), model.GetOutputShape());
            Assert.Equal(new[] { 1, 32, 32 }, model.GetOutputShape());
        });
    }

    [Theory(Timeout = 300000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task Sam_LayerActivations_AreTheObservedForwardsActivations(bool highQuality)
    {
        // Chaining the registered layers used to feed encoder output into the prompt and holder layers, which throws.
        await Task.Run(() =>
        {
            using NeuralNetworkBase<double> model = highQuality
                ? new SAMHQ<double>(Architecture(32), options: TinySamHq())
                : new RepViTSAM<double>(Architecture(32), options: TinyRepViTSam());
            model.SetTrainingMode(false);
            var image = Picture(3, 32, 32);
            var activations = model.GetLayerActivations(image);
            var named = model.GetNamedLayerActivations(image);
            Assert.NotEmpty(activations);
            foreach (var pair in activations)
            {
                var expected = named[$"Layer_{pair.Key}_{model.Layers[pair.Key].GetType().Name}"];
                Assert.Equal(expected.Shape.ToArray(), pair.Value.Shape.ToArray());
                Assert.Equal(expected.ToArray(), pair.Value.ToArray());
            }
            int namedTopLevel = Enumerable.Range(0, model.Layers.Count)
                .Count(i => named.ContainsKey($"Layer_{i}_{model.Layers[i].GetType().Name}"));
            Assert.Equal(namedTopLevel, activations.Count);
        });
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Sam_ChecksNativeLayerLayoutBeforeInstallingWeights(bool highQuality)
    {
        NeuralNetworkBase<double> Build(int seed)
        {
            if (highQuality)
            {
                var options = TinySamHq();
                options.Seed = seed;
                return new SAMHQ<double>(Architecture(32), options: options);
            }
            var rep = TinyRepViTSam();
            rep.Seed = seed;
            return new RepViTSAM<double>(Architecture(32), options: rep);
        }

        using var saved = Build(7);
        using var restored = Build(11);
        var image = Picture(3, 32, 32);
        var expected = saved.Predict(image).ToArray();
        var before = restored.Predict(image).ToArray();
        var layers = restored.Layers.ToArray();
        var current = saved.Serialize();
        using var stream = new System.IO.MemoryStream(current, writable: false);
        using var reader = new System.IO.BinaryReader(stream);
        stream.Position = 2 * sizeof(int) + sizeof(byte); // magic, version, parameter encoding
        Architecture(32).ReadAndRestoreDescriptor(reader, apply: false);
        _ = reader.ReadInt32(); // architecture mirror
        int countOffset = checked((int)stream.Position);
        Assert.Equal(layers.Length, reader.ReadInt32());
        string type = reader.ReadString();
        int typeOffset = checked((int)stream.Position) - System.Text.Encoding.UTF8.GetByteCount(type);

        foreach (int offset in new[] { countOffset, typeOffset })
        {
            var incompatible = (byte[])current.Clone();
            incompatible[offset] ^= 1;
            Assert.Throws<System.IO.InvalidDataException>(() => restored.Deserialize(incompatible));
            Assert.Equal(layers.Length, restored.Layers.Count);
            for (int i = 0; i < layers.Length; ++i) Assert.Same(layers[i], restored.Layers[i]);
            Assert.Equal(before, restored.Predict(image).ToArray());
        }

        restored.Deserialize(current);
        for (int i = 0; i < layers.Length; ++i) Assert.Same(layers[i], restored.Layers[i]);
        Assert.Equal(expected, restored.Predict(image).ToArray());
    }

    private static SAMHQOptions TinySamHq() => new()
    {
        ModelSize = SAMHQModelSize.ViTBase,
        EncoderDim = 32,
        EncoderDepth = 3,
        EncoderHeads = 2,
        GlobalAttentionBlocks = new[] { 1 },
        Seed = 3,
    };

    [Fact(Timeout = 300000)]
    public async Task SamHq_TinyConfig_ParameterCount_MatchesTheFormula()
    {
        await Task.Run(() =>
        {
            var model = new SAMHQ<double>(Architecture(32), options: TinySamHq());
            long expected = SamViT(32, 3, 2, new[] { 1 }, grid: 2) + SamPromptAndMaskDecoder() + HqAdditions(32);
            Assert.Equal(expected, model.GetParameterCount());
        });
    }

    [Fact(Timeout = 300000)]
    public async Task SamHq_TinyConfig_FusesTheEarlyFeatures_PredictsAtTheImagesSize_AndTrains()
    {
        await Task.Run(() =>
        {
            var model = new SAMHQ<double>(Architecture(32), options: TinySamHq());
            var net = model.Network;
            var image = Picture(3, 32, 32);
            var embedding = net.EncodeImage(net.Preprocess(image));
            // The final 256-channel embedding, then the first global block's 32-channel ViT features.
            Assert.Equal(new[] { 1, 256 + 32, 2, 2 }, embedding.Shape.ToArray());
            var (sparse, dense) = net.EncodePrompts(null, null, new Tensor<double>(new[] { 4.0, 4.0, 20.0, 24.0 }, new[] { 1, 4 }), null);
            var (single, singleIou) = net.DecodeMasks(embedding, net.DensePositional(), sparse, dense, multimask: false);
            Assert.Equal(new[] { 1, 1, 8, 8 }, single.Shape.ToArray());
            Assert.Equal(new[] { 1, 1 }, singleIou.Shape.ToArray());
            var (multi, multiIou) = net.DecodeMasks(embedding, net.DensePositional(), sparse, dense, multimask: true);
            Assert.Equal(new[] { 1, 1, 8, 8 }, multi.Shape.ToArray());                 // SAM's best multimask + HQ
            Assert.Equal(new[] { 1, 1 }, multiIou.Shape.ToArray());

            model.SetTrainingMode(false);
            var before = model.Predict(image).ToArray();
            Assert.Equal(new[] { 1, 1, 32, 32 }, model.Predict(image).Shape.ToArray());
            var parameters = TrainableValues(model.Network);
            model.SetTrainingMode(true);
            model.Train(image, Mask(32, 32));
            var after = TrainableValues(model.Network);
            Assert.All(after, v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
            Assert.Contains(Enumerable.Range(0, parameters.Length), i => parameters[i] != after[i]);
            model.SetTrainingMode(false);
            var trained = model.Predict(image).ToArray();
            Assert.Contains(Enumerable.Range(0, before.Length), i => before[i] != trained[i]);
        });
    }

    /// <summary>sam-hq's train/train.py freezes SAM (its encoders under no_grad, its decoder's requires_grad False) and
    /// trains the HQ token, its MLP and the fusion layers on the HQ token's own mask: a step must run and move only those.</summary>
    [Theory(Timeout = 300000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task SamHq_TrainingStep_UpdatesOnlyTheHqParameters(bool accumulate)
    {
        await Task.Run(() =>
        {
            var model = new SAMHQ<double>(Architecture(32), options: TinySamHq());
            var net = model.Network;
            model.SetTrainingMode(false);
            model.Predict(Picture(3, 32, 32));                                     // every layer shaped
            var hq = net.HighQualityParameters();
            Assert.Equal(HqAdditions(32), hq.Sum(t => (long)t.Length));
            var all = net.OwnedLayers.SelectMany(layer => layer.GetTrainableParameters()).ToList();
            var before = all.Select(t => t.ToArray()).ToList();
            model.SetTrainingMode(true);
            if (accumulate)
            {
                var images = Picture(3, 32, 32).ToArray().Concat(Picture(3, 32, 32, 0.5).ToArray()).ToArray();
                var masks = Mask(32, 32).ToArray().Concat(Mask(32, 32).ToArray()).ToArray();
                model.TrainWithGradientAccumulation(new Tensor<double>(images, new[] { 2, 3, 32, 32 }),
                    new Tensor<double>(masks, new[] { 2, 1, 32, 32 }), batchSize: 1);
            }
            else
            {
                for (int step = 0; step < 3; step++) model.Train(Picture(3, 32, 32), Mask(32, 32));
            }
            bool hqMoved = false;
            for (int i = 0; i < all.Count; i++)
            {
                var after = all[i].ToArray();
                Assert.All(after, v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
                bool changed = Enumerable.Range(0, after.Length).Any(j => after[j] != before[i][j]);
                if (hq.Any(t => ReferenceEquals(t, all[i]))) hqMoved |= changed;
                else Assert.False(changed, "A frozen SAM parameter changed in an HQ-SAM training step.");
            }
            Assert.True(hqMoved, "No HQ parameter changed in an HQ-SAM training step.");
        });
    }

    /// <summary>ModelSize selects the size's ViT under the proportional encoder scale, and EncoderLayerCount sets its
    /// block count, keeping the first global block (HQ-SAM's early feature).</summary>
    [Fact]
    public void SamHq_EncoderScale_KeepsTheSizesDistinct_AndEncoderLayerCountSetsTheDepth()
    {
        SamConfiguration Of(SAMHQModelSize size, int? blocks = null)
            => SAMHQ<double>.Configuration(new SAMHQOptions { ModelSize = size, EncoderScale = (16, 3), EncoderLayerCount = blocks }, 64, 64, 3);
        var large = Of(SAMHQModelSize.ViTLarge);
        Assert.Equal((64, 8, 16), (large.EncoderDim, large.EncoderDepth, large.EncoderHeads));
        Assert.Equal(new[] { 1, 3, 5, 7 }, large.GlobalAttention);
        Assert.Equal((48, 4), (Of(SAMHQModelSize.ViTBase).EncoderDim, Of(SAMHQModelSize.ViTBase).EncoderDepth));
        Assert.Equal((80, 10), (Of(SAMHQModelSize.ViTHuge).EncoderDim, Of(SAMHQModelSize.ViTHuge).EncoderDepth));
        var one = Of(SAMHQModelSize.ViTLarge, 1);
        Assert.Equal(1, one.EncoderDepth);
        Assert.Equal(new[] { 0 }, one.GlobalAttention);
        Assert.Throws<ArgumentException>(() => new SAMHQOptions { EncoderLayerCount = 0 }.Validate());
        Assert.Equal(0.0, new SAMHQOptions().MaxGradNorm);
    }

    [Fact]
    public void SamHq_Options_RejectOtherClassCounts_AndNoGlobalBlock()
    {
        Assert.Throws<ArgumentException>(() => new SAMHQOptions { NumClasses = 2 }.Validate());
        Assert.Throws<ArgumentException>(() => new SAMHQOptions { GlobalAttentionBlocks = Array.Empty<int>() }.Validate());
        Assert.Equal(SAMHQModelSize.ViTLarge, new SAMHQOptions().ModelSize);
        Assert.Throws<ArgumentException>(() => new RepViTSAMOptions { StageWidths = new[] { 16, 24, 32 } }.Validate());
    }

    // ------------------------------------------------------------------ EoMT (tue-mps/eomt)

    /// <summary>
    /// EoMT's parameters: timm's DINOv2 ViT (patch projection, class and register tokens, the patch position table, the
    /// pre-norm blocks with LayerScale, the final norm), the queries, the class head (K + 1), the 3-layer mask MLP, and the
    /// ScaleBlocks (2×2 transposed convolution, bias-free 3×3 depthwise convolution, LayerNorm).
    /// </summary>
    private static long EoMTCount(EoMTConfiguration c)
    {
        long d = c.EmbedDim, mlp = c.MlpDim, grid = (long)c.GridHeight * c.GridWidth;
        long n = c.Channels * (long)c.PatchSize * c.PatchSize * d + d + d + c.RegisterTokens * d + grid * d;
        n += c.Depth * (4 * d + 3 * d * d + 3 * d + d * d + d + d + d * mlp + mlp + mlp * d + d + d);
        n += 2 * d + c.Queries * d + d * (c.Classes + 1) + c.Classes + 1 + 3 * (d * d + d);
        n += c.UpscaleBlocks * (4 * d * d + d + 9 * d + 2 * d);
        return n;
    }

    [Fact]
    public void EoMT_PaperConfigs_ParameterCount_AreTheReleasedAndPublishedCounts()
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
        Assert.Equal(316_695_686L, EoMTCount(large));
        // tue-mps/coco_panoptic_eomt_{base,small}_640_2x model.safetensors (the paper's Table 3 lists 93M and 24M).
        var b = EoMT<double>.Configuration(new EoMTOptions { ModelSize = EoMTModelSize.Base }, 640, 640, 3);
        var s = EoMT<double>.Configuration(new EoMTOptions { ModelSize = EoMTModelSize.Small }, 640, 640, 3);
        Assert.Equal(3, b.QueryBlocks);
        Assert.Equal(93_663_110L, EoMTCount(b));
        Assert.Equal(23_975_942L, EoMTCount(s));
    }

    private static EoMTOptions TinyEoMT() => new()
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

    private static NeuralNetworkArchitecture<double> EoMTArchitecture(int size) => new(
        inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.ImageSegmentation,
        inputHeight: size, inputWidth: size, inputDepth: 3, outputSize: 4);

    private static Tensor<double> EoMTPicture(int height, int width)
    {
        var values = new double[3 * height * width];
        for (int i = 0; i < values.Length; i++) values[i] = 0.5 + 0.4 * Math.Sin(0.13 * i) * Math.Cos(0.07 * (i / width));
        return new Tensor<double>(values, new[] { 1, 3, height, width });
    }

    private static Tensor<double> EoMTLabels(int height, int width)
        => new(Enumerable.Range(0, height * width).Select(i => (double)((i % width) * 2 / width + 2 * ((i / width) * 2 / height))).ToArray(),
            new[] { 1, height, width });

    [Fact(Timeout = 300000)]
    public async Task EoMT_TinyConfig_ParameterCount_MatchesTheFormula()
    {
        await Task.Run(() =>
        {
            var model = new EoMT<double>(EoMTArchitecture(32), options: TinyEoMT());
            Assert.Equal(EoMTCount(model.Network.Configuration), model.GetParameterCount());
        });
    }

    [Fact(Timeout = 300000)]
    public async Task EoMT_TinyConfig_PredictsAtTheImagesSize_TrainsWithTheSetLoss_AndSegmentsPanoptically()
    {
        await Task.Run(() =>
        {
            var model = new EoMT<double>(EoMTArchitecture(32), options: TinyEoMT());
            var image = EoMTPicture(32, 32);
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
            model.Train(image, EoMTLabels(32, 32));
            var after = model.GetParameters().ToArray();
            Assert.All(after, v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
            Assert.Contains(Enumerable.Range(0, parameters.Length), i => parameters[i] != after[i]);
            model.SetTrainingMode(false);
            var trained = model.Predict(image).ToArray();
            Assert.All(trained, v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
            Assert.Contains(Enumerable.Range(0, before.Length), i => before[i] != trained[i]);

            var panoptic = model.SegmentPanoptic(new Tensor<double>(image.ToArray(), new[] { 3, 32, 32 }));
            // The pixel maps cover the input; a randomly initialized model need not detect any segment.
            Assert.Equal(new[] { 32, 32 }, panoptic.SemanticMap.Shape.ToArray());
            Assert.Equal(new[] { 32, 32 }, panoptic.InstanceMap.Shape.ToArray());
            Assert.Equal(new[] { 32, 32 }, panoptic.PanopticMap.Shape.ToArray());
        });
    }

    [Fact(Timeout = 300000)]
    public async Task EoMT_Clone_KeepsTheTrainingObjective_AndASeedBuildsIdenticalWeights()
    {
        await Task.Run(() =>
        {
            var model = new EoMT<double>(EoMTArchitecture(32), options: TinyEoMT());
            var twin = new EoMT<double>(EoMTArchitecture(32), options: TinyEoMT());
            Assert.Equal(model.GetParameters().ToArray(), twin.GetParameters().ToArray());

            // The clone replays the constructor; it must still train with the set-prediction loss, not the base's
            // resolved per-pixel cross-entropy, and evaluate the same objective on the same batch.
            var clone = Assert.IsType<EoMT<double>>(model.Clone());
            Assert.True(model.UsesSetPredictionLoss);
            Assert.True(clone.UsesSetPredictionLoss);
            Assert.Equal(model.GetParameters().ToArray(), clone.GetParameters().ToArray());
            var image = EoMTPicture(32, 32);
            var labels = EoMTLabels(32, 32);
            double objective = model.SetPredictionLoss(image, labels).ToArray()[0];
            double cloned = clone.SetPredictionLoss(image, labels).ToArray()[0];
            Assert.False(double.IsNaN(objective));
            Assert.Equal(objective, cloned, 12);

            // A caller's per-pixel loss is kept across the clone too.
            var perPixel = new EoMT<double>(EoMTArchitecture(32), lossFunction: new AiDotNet.LossFunctions.CrossEntropyLoss<double>(), options: TinyEoMT());
            Assert.False(perPixel.UsesSetPredictionLoss);
            Assert.False(Assert.IsType<EoMT<double>>(perPixel.Clone()).UsesSetPredictionLoss);
        });
    }

    [Fact(Timeout = 300000)]
    public async Task EoMT_AttentionMaskAnnealing_FollowsTheOfficialPolynomialSchedule()
    {
        await Task.Run(() =>
        {
            var options = TinyEoMT();
            options.AttentionMaskAnnealingStartSteps = new[] { 0, 1 };
            options.AttentionMaskAnnealingEndSteps = new[] { 2, 3 };
            var model = new EoMT<double>(EoMTArchitecture(32), options: options);
            Assert.Equal(new[] { 1.0, 1.0 }, model.MaskProbabilities());
            model.Train(EoMTPicture(32, 32), EoMTLabels(32, 32));
            var p = model.MaskProbabilities();
            Assert.Equal(Math.Pow(0.5, 0.9), p[0], 12);
            Assert.Equal(1.0, p[1], 12);
            model.Train(EoMTPicture(32, 32), EoMTLabels(32, 32));
            model.Train(EoMTPicture(32, 32), EoMTLabels(32, 32));
            Assert.Equal(new[] { 0.0, 0.0 }, model.MaskProbabilities());
        });
    }
}
