using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.ActivationFunctions;
using AiDotNet.Augmentation.Image;
using AiDotNet.ComputerVision.Detection.TextDetection;
using AiDotNet.ComputerVision.OCR;
using AiDotNet.ComputerVision.OCR.EndToEnd;
using AiDotNet.ComputerVision.Segmentation.Medical;
using AiDotNet.Configuration;
using AiDotNet.Document.GraphBased;
using AiDotNet.Document.Options;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// Regression tests for the round-4 vision and document fixes: padded max pooling and the stems built on it
/// (#3022, #3031), linear transposed convolutions in the ODISE / VideoLISA decoders (#3039), the DocGCN graph path's
/// classifier (#3040), DocumentReader's pixel range (#3028) and SceneTextReader's rectification edges (#3036).
/// </summary>
public class VisionDocumentRegressionTests
{
    private static Tensor<double> Make(int[] shape, double[] values) => new(shape, new Vector<double>(values));

    [Fact]
    public void MaxPooling_WithPadding_MatchesTorchMaxPool2d_PaddingNeverWins()
    {
        // torch.nn.MaxPool2d(3, 2, padding=1) on this 5x5 map, and on an all-negative map where zero padding would
        // win every border window: padded positions act as -inf.
        double[] map = { 3, -1, 4, 1, -5, 9, 2, -6, 5, 3, -5, 8, 9, -7, 9, 3, 2, -3, 8, 4, 6, -2, 6, 4, -3 };
        var pool = new MaxPoolingLayer<double>(3, 2, padding: 1);
        pool.SetTrainingMode(false);
        var y = pool.Forward(Make(new[] { 1, 1, 5, 5 }, map));
        Assert.Equal(new[] { 1, 1, 3, 3 }, y.Shape.ToArray());
        Assert.Equal(new[] { 9.0, 5, 5, 9, 9, 9, 6, 8, 8 }, y.ToArray());

        var negative = new MaxPoolingLayer<double>(3, 2, padding: 1);
        negative.SetTrainingMode(true);
        var z = negative.Forward(Make(new[] { 1, 1, 5, 5 }, map.Select(v => -Math.Abs(v) - 1).ToArray()));
        Assert.Equal(new[] { -2.0, -2, -2, -3, -3, -4, -3, -3, -4 }, z.ToArray());

        Assert.Throws<ArgumentOutOfRangeException>(() => new MaxPoolingLayer<double>(3, 2, padding: 2));
    }

    [Fact]
    public void DenseNet121_StemPool_Is56x56_At224_AsTorchvisionPool0()
    {
        var arch = new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 10);
        var net = new DenseNetNetwork<double>(arch, DenseNetConfiguration.CreateDenseNet121(10));
        Tensor<double> h = new(new[] { 1, 3, 224, 224 });
        for (int k = 0; k < 4; k++) h = net.Layers[k].Forward(h);
        // torchvision densenet121: conv0 -> [1, 64, 112, 112], pool0 = MaxPool2d(3, 2, padding=1) -> [1, 64, 56, 56].
        Assert.IsType<MaxPoolingLayer<double>>(net.Layers[3]);
        Assert.Equal(new[] { 1, 64, 56, 56 }, h.Shape.ToArray());
    }

    [Fact]
    public void ResNetBottleneckEncoder_Stem_IsConvBnReluPaddedPool_AsTorchvisionResNet50()
    {
        var layers = LayerHelper<double>.CreateResNetBottleneckEncoderLayers(3, 32, 32, new[] { 256 }, new[] { 1 }).ToList();
        // torchvision resnet50: conv1 (no bias, no activation), bn1, relu, maxpool(3, 2, padding=1).
        var conv = Assert.IsType<ConvolutionalLayer<double>>(layers[0]);
        Assert.IsType<IdentityActivation<double>>(conv.ScalarActivation);
        Assert.IsType<BatchNormalizationLayer<double>>(layers[1]);
        var relu = Assert.IsType<ActivationLayer<double>>(layers[2]);
        Assert.IsType<ReLUActivation<double>>(relu.ScalarActivation);
        var pool = Assert.IsType<MaxPoolingLayer<double>>(layers[3]);
        Assert.Equal(1, pool.Padding);

        Tensor<double> h = new(new[] { 1, 3, 32, 32 });
        for (int k = 0; k < 4; k++) h = layers[k].Forward(h);
        Assert.Equal(new[] { 1, 64, 8, 8 }, h.Shape.ToArray()); // 32 -> conv 16 -> pool 8 (unpadded gave 7)
    }

    [Fact]
    public void OdiseDecoder_TransposedConvolutionsAreLinear()
    {
        // The reference decoder uses plain conv_transpose2d: no activation between the upsampling and the skip add.
        // (VideoLISA's generic decoder is gone: it is now SAM's mask decoder, see LisaFamilyArchitectureTests.)
        var odise = LayerHelper<double>.CreateODISEDecoderLayers(new[] { 4, 8, 8, 16 }, 8, 3).ToList();
        var deconvs = odise.OfType<DeconvolutionalLayer<double>>().ToList();
        Assert.Equal(4, deconvs.Count);
        Assert.All(deconvs, d => Assert.IsType<IdentityActivation<double>>(d.ScalarActivation));
    }

    [Fact]
    public void DocGcn_GraphPath_UsesReluGraphConvolutions_AndTheWholeTanhClassifier()
    {
        var arch = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification,
            inputSize: 6, outputSize: 3);
        var model = new DocGCN<double>(arch, new DocGCNOptions { NodeDim = 6, EdgeDim = 8, GcnLayers = 2, MaxNodes = 10, NumClasses = 3 });
        var convs = (List<GraphConvolutionalLayer<double>>)(typeof(DocGCN<double>)
            .GetField("_graphConvolutions", BindingFlags.NonPublic | BindingFlags.Instance)?.GetValue(model)
            ?? throw new InvalidOperationException("_graphConvolutions not found"));
        Assert.Equal(2, convs.Count);
        Assert.All(convs, c => Assert.IsType<ReLUActivation<double>>(c.ScalarActivation));

        // Luo et al.'s two-layer MLP classifier: the graph path starts its head at the tanh hidden layer.
        int start = (int)(typeof(DocGCN<double>).GetMethod("GraphHeadStart", BindingFlags.NonPublic | BindingFlags.Instance)
            ?.Invoke(model, null) ?? throw new InvalidOperationException("GraphHeadStart not found"));
        Assert.Equal(model.Layers.Count - 3, start);
        var hidden = Assert.IsType<DenseLayer<double>>(model.Layers[start]);
        Assert.IsType<TanhActivation<double>>(hidden.ScalarActivation);
        Assert.IsType<DropoutLayer<double>>(model.Layers[start + 1]);
    }

    [Fact]
    public void DocumentReader_PixelRange_IsReadFromTheWholePage()
    {
        // A 0-255 page whose top 7 rows are a dark margin (0 or 1): the first 100 values alone look like [0, 1].
        const int h = 16, w = 16;
        var values = new double[3 * h * w];
        for (int c = 0; c < 3; c++)
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                    values[(c * h + y) * w + x] = y < 7 ? (x + y) % 2 : 20 + (13 * x + 7 * y + 31 * c) % 223;
        var page = Make(new[] { 1, 3, h, w }, values);
        var reader = new DocumentReader<double>(new OCROptions<double> { UsePretrained = false });
        // Predict returns word rows ([words, 6]); the pixel convention is decided in the page preprocessing.
        var preprocess = typeof(DocumentReader<double>).GetMethod("PreprocessDocument", BindingFlags.NonPublic | BindingFlags.Instance)
            ?? throw new MissingMethodException(nameof(DocumentReader<double>), "PreprocessDocument");
        var result = Assert.IsType<Tensor<double>>(preprocess.Invoke(reader, new object[] { page }));
        Assert.Equal(page.Shape.ToArray(), result.Shape.ToArray());
        for (int i = 0; i < values.Length; i++)
        {
            double expected = Math.Min(255.0, Math.Max(0.0, (values[i] - 128.0) * 1.2 + 128.0));
            Assert.True(Math.Abs(expected - result[i]) < 1e-9, $"pixel {i}: {expected} vs {result[i]}");
        }
    }

    [Fact]
    public void SceneTextReader_Rectification_ReadsTheBoxEdges_OfATightQuadrilateral()
    {
        // f(x, y) = x + 2y is linear, so bilinear sampling reproduces it exactly, and the homography maps each output
        // corner onto its quadrilateral corner: the four output corners are f at the four polygon corners.
        const int h = 40, w = 60;
        var values = new double[h * w];
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                values[y * w + x] = x + 2.0 * y;
        var image = Make(new[] { 1, 1, h, w }, values);
        var polygon = new List<(double X, double Y)> { (10, 5), (50, 12), (46, 32), (6, 25) };
        var region = TextRegion<double>.FromPolygon(polygon, 0.9);
        region.Box = new BoundingBox<double>(6, 5, 50, 32);
        region.RotationAngle = Math.Atan2(7, 40) * 180 / Math.PI;

        var reader = new SceneTextReader<double>(new OCROptions<double> { UsePretrained = false });
        var crop = (Tensor<double>)(typeof(SceneTextReader<double>).GetMethod("CropRegion", BindingFlags.NonPublic | BindingFlags.Instance)
            ?.Invoke(reader, new object[] { image, region }) ?? throw new InvalidOperationException("CropRegion not found"));
        int outH = crop.Shape[2], outW = crop.Shape[3];
        double At(int y, int x) => crop[0, 0, y, x];
        Assert.Equal(10 + 2 * 5, At(0, 0), 6);
        Assert.Equal(50 + 2 * 12, At(0, outW - 1), 6);
        Assert.Equal(46 + 2 * 32, At(outH - 1, outW - 1), 6);
        Assert.Equal(6 + 2 * 25, At(outH - 1, 0), 6);
        Assert.DoesNotContain(0.0, crop.ToArray());
    }

    [Fact]
    public void SegMamba_TsMamba_HasOneResidual_ToMIsTheSumOfThreeMixers()
    {
        // SegMamba: TSMamba(x) = x + ToM(norm(x)), ToM = sum of three Mamba mixers. With every mixer weight zero each
        // mixer outputs 0, so the block must return x itself (the bug added 3 * norm(x) through MambaBlock's own residual).
        var arch = new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.ImageSegmentation,
            inputHeight: 32, inputWidth: 32, inputDepth: 1, outputSize: 2);
        var model = new SegMamba<double>(arch, options: new SegMambaOptions
        {
            InputChannels = 1,
            ChannelDimensions = new[] { 4, 8, 8, 8 },
            StageDepths = new[] { 1, 1, 1, 1 },
            StateDimension = 4
        });
        var toms = (System.Collections.IList)(typeof(SegMamba<double>).GetField("_tom", BindingFlags.NonPublic | BindingFlags.Instance)
            ?.GetValue(model) ?? throw new InvalidOperationException("_tom not found"));
        var tom = ((System.Collections.IList)(toms[0] ?? throw new InvalidOperationException("stage 0")))[0]
            ?? throw new InvalidOperationException("block 0");
        foreach (var name in new[] { "Forward", "Reverse", "InterSlice" })
        {
            var block = (ILayer<double>)(tom.GetType().GetField(name)?.GetValue(tom) ?? throw new InvalidOperationException(name));
            block.SetParameters(new Vector<double>(block.GetParameters().Length));
        }

        var rng = new Random(5);
        var x = new Tensor<double>(new[] { 1, 4, 4, 4, 4 });
        for (int i = 0; i < x.Length; i++) x[i] = rng.NextDouble() * 2 - 1;
        var y = (Tensor<double>)(typeof(SegMamba<double>).GetMethod("ApplyTsMamba", BindingFlags.NonPublic | BindingFlags.Instance)
            ?.Invoke(model, new[] { tom, x }) ?? throw new InvalidOperationException("ApplyTsMamba not found"));
        for (int i = 0; i < x.Length; i++)
            Assert.True(Math.Abs(x[i] - y[i]) < 1e-12, $"element {i}: {x[i]} vs {y[i]}");
    }

    [Theory]
    [InlineData(false, new[] { 16, 72, 88, 96, 240, 240, 120, 144, 288, 576, 576 }, new[] { 3, 3, 3, 5, 5, 5, 5, 5, 5, 5, 5 })]
    [InlineData(true, new[] { 16, 64, 72, 72, 120, 120, 240, 200, 184, 184, 480, 672, 672, 960, 960 },
        new[] { 3, 3, 3, 5, 5, 5, 3, 3, 3, 3, 3, 3, 5, 5, 5 })]
    public void MobileNetV3_DepthwiseWidthsAndKernels_MatchTorchvision(bool large, int[] expanded, int[] kernels)
    {
        // Expected: the depthwise convolution of every InvertedResidual in torchvision's mobilenet_v3_small / _large
        // (Howard et al. 2019, Tables 1 and 2): out_channels and kernel_size.
        var arch = new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 10);
        var net = new MobileNetV3Network<double>(arch, large ? MobileNetV3Configuration.CreateLarge(10) : MobileNetV3Configuration.CreateSmall(10));
        net.Predict(new Tensor<double>(new[] { 1, 3, 224, 224 }));
        var blocks = net.Layers.OfType<InvertedResidualBlock<double>>().ToList();
        Assert.Equal(expanded.Length, blocks.Count);
        for (int i = 0; i < blocks.Count; i++)
        {
            var dw = (ConvolutionalLayer<double>)(typeof(InvertedResidualBlock<double>).GetField("_dwConv", BindingFlags.NonPublic | BindingFlags.Instance)
                ?.GetValue(blocks[i]) ?? throw new InvalidOperationException("_dwConv not found"));
            Assert.Equal(expanded[i], dw.OutputDepth);
            Assert.Equal(kernels[i], blocks[i].KernelSize);
            Assert.Equal(kernels[i], dw.GetFilters().Shape[2]);
        }
    }

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task CapsuleNetwork_Reconstruct_DecoderReadsOnlyTheLongestDigitCapsule()
    {
        await System.Threading.Tasks.Task.Yield();
        // Sabour et al. 2017, Sec. 4.1: the reconstruction network reads the digit capsules with every capsule but the
        // selected one (the longest, at inference) masked to zero.
        var net = new CapsuleNetwork<double>();
        net.SetTrainingMode(false);
        var rng = new Random(9);
        var x = new Tensor<double>(new[] { 1, 1, 28, 28 });
        for (int i = 0; i < x.Length; i++) x[i] = rng.NextDouble();
        var predicted = net.Reconstruct(x);

        Tensor<double> h = x;
        for (int k = 0; k < 3; k++) h = net.Layers[k].Forward(h);
        var capsules = h.ToArray();
        Assert.Equal(160, capsules.Length);
        int best = Enumerable.Range(0, 10).OrderByDescending(c => Enumerable.Range(0, 16).Sum(d => capsules[c * 16 + d] * capsules[c * 16 + d])).First();
        var masked = capsules.Select((v, i) => i / 16 == best ? v : 0.0).ToArray();
        var expected = net.Layers[3].Forward(new Tensor<double>(h.Shape.ToArray(), new Vector<double>(masked)));
        var unmasked = net.Layers[3].Forward(h);

        Assert.Equal(expected.Length, predicted.Length);
        double gapToUnmasked = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - predicted[i]) < 1e-10, $"pixel {i}: {expected[i]} vs {predicted[i]}");
            gapToUnmasked = Math.Max(gapToUnmasked, Math.Abs(unmasked[i] - predicted[i]));
        }
        Assert.True(gapToUnmasked > 0, "the masked reconstruction should differ from the unmasked one");
    }

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task SOLOv2_MatrixNms_MatchesOfficialMatrixNms()
    {
        await System.Threading.Tasks.Task.Yield();
        // Expected: SOLO's matrix_nms (gaussian, sigma 2) in torch on these masks (tools/reference-data/solov2_matrix_nms_reference.py):
        // [0.9, 0.38940179, 0.67200382, 0.6, 0.5]; then sorted descending.
        var solo = new AiDotNet.ComputerVision.Segmentation.InstanceSegmentation.SOLOv2<double>(
            new AiDotNet.ComputerVision.Segmentation.InstanceSegmentation.InstanceSegmentationOptions<double>
            {
                Architecture = AiDotNet.ComputerVision.Segmentation.InstanceSegmentation.InstanceSegmentationArchitecture.SOLOv2,
                InputSize = new[] { 32, 32 },
            });
        (int r0, int r1, int c0, int c1, int cls, double score)[] spec =
        {
            (0, 8, 0, 8, 0, 0.9), (0, 8, 2, 10, 0, 0.8), (4, 12, 4, 12, 0, 0.7), (10, 16, 10, 16, 0, 0.6), (0, 8, 1, 9, 1, 0.5),
        };
        var instances = new List<AiDotNet.ComputerVision.Segmentation.InstanceSegmentation.InstanceMask<double>>();
        for (int k = 0; k < spec.Length; k++)
        {
            var m = new Tensor<double>(new[] { 16, 16 });
            for (int y = spec[k].r0; y < spec[k].r1; y++)
                for (int x = spec[k].c0; x < spec[k].c1; x++) m[y, x] = 1;
            instances.Add(new AiDotNet.ComputerVision.Segmentation.InstanceSegmentation.InstanceMask<double>(
                new BoundingBox<double>(spec[k].c0, spec[k].r0, spec[k].c1, spec[k].r1), m, spec[k].cls, spec[k].score));
        }

        var method = typeof(AiDotNet.ComputerVision.Segmentation.InstanceSegmentation.InstanceSegmenterBase<double>)
            .GetMethod("ApplyMatrixNMS", BindingFlags.NonPublic | BindingFlags.Instance);
        Assert.NotNull(method);
        var kept = (List<AiDotNet.ComputerVision.Segmentation.InstanceSegmentation.InstanceMask<double>>?)method?.Invoke(
            solo, new object[] { instances, 2.0, 0.05, 100, 500 });
        Assert.NotNull(kept);
        var scores = kept?.Select(i => i.Confidence).ToArray() ?? Array.Empty<double>();
        double[] expected = { 0.9, 0.672003823518753, 0.6, 0.5, 0.38940179347991943 };
        Assert.Equal(expected.Length, scores.Length);
        for (int i = 0; i < expected.Length; i++) Assert.True(Math.Abs(expected[i] - scores[i]) < 1e-6, $"{i}: {scores[i]} vs {expected[i]}");
    }

    [Fact(Timeout = 600000)]
    public async System.Threading.Tasks.Task SwinTinyBackbone_LayoutMatchesTransformersSwinModel()
    {
        await System.Threading.Tasks.Task.Yield();
        // transformers SwinModel(SwinConfig()) (Swin-T: embed 96, depths 2/2/6/2, heads 3/6/12/24, window 7) has
        // 27,519,354 parameters, 1,536 of them in the final LayerNorm this backbone leaves to its neck: 27,517,818.
        // The count pins the stage widths (blocks at 96/192/384/768), the patch-embedding and merge LayerNorms and the
        // bias-free merge reductions.
        var swin = new AiDotNet.ComputerVision.Detection.Backbones.SwinTransformer<double>(
            new AiDotNet.ComputerVision.Detection.Backbones.SwinTransformerOptions());
        var x = new Tensor<double>(new[] { 1, 3, 224, 224 });
        var rng = new Random(5);
        for (int i = 0; i < x.Length; i++) x[i] = rng.NextDouble();
        var features = swin.ExtractFeatures(x);
        Assert.Equal(new[] { 1, 96, 56, 56 }, features[0].Shape.ToArray());
        Assert.Equal(new[] { 1, 192, 28, 28 }, features[1].Shape.ToArray());
        Assert.Equal(new[] { 1, 384, 14, 14 }, features[2].Shape.ToArray());
        Assert.Equal(new[] { 1, 768, 7, 7 }, features[3].Shape.ToArray());
        Assert.Equal(27517818, swin.GetParameters().Length);
    }
}
