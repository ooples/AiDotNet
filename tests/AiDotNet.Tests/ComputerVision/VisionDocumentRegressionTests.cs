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
    public void OdiseAndVideoLisaDecoders_TransposedConvolutionsAreLinear()
    {
        // The reference decoders use plain conv_transpose2d: no activation between the upsampling and the skip add.
        var odise = LayerHelper<double>.CreateODISEDecoderLayers(new[] { 4, 8, 8, 16 }, 8, 3).ToList();
        var lisa = LayerHelper<double>.CreateVideoLISADecoderLayers(16, 8, 3, 2, 2).ToList();
        var deconvs = odise.Concat(lisa).OfType<DeconvolutionalLayer<double>>().ToList();
        Assert.Equal(8, deconvs.Count);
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
        var result = reader.Predict(page);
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
}
