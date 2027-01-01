using System.Reflection;
using AiDotNet.Augmentation.Image;
using AiDotNet.ComputerVision.Detection.Necks;
using AiDotNet.ComputerVision.Detection.ObjectDetection;
using AiDotNet.ComputerVision.Detection.ObjectDetection.YOLO;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.ComputerVision.Segmentation.InstanceSegmentation;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.ComputerVision;

/// <summary>
/// Regression tests for issue #3001 (detection heads, necks and segmenters) and its follow-up comment.
/// Expected values come from torchvision (<c>batched_nms</c>, <c>nms</c>), ultralytics 8.4 (<c>Detect</c> parameter
/// counts), a torch replay of Mask2Former's <c>PositionEmbeddingSine</c>, and the YOLOv3 anchor decode.
/// </summary>
public class DetectionHeadNeckReferenceTests
{
    private const BindingFlags Any = BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public;

    private static object Field(object owner, string name)
    {
        var field = owner.GetType().GetField(name, Any);
        Assert.NotNull(field);
        var value = field?.GetValue(owner);
        Assert.NotNull(value);
        return value ?? throw new InvalidOperationException(name);
    }

    private static Tensor<double> RandomImage(int seed, int h, int w)
    {
        var r = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var t = new Tensor<double>(new[] { 1, 3, h, w });
        for (int i = 0; i < t.Length; i++) t[i] = r.NextDouble();
        return t;
    }

    // ---- 1. YOLOSeg decodes the head with its (tx, ty, tw, th, obj, cls...) layout over all anchors ----

    private static YOLOSeg<double> ZeroHeadSeg(double objBias, out Tensor<double> image)
    {
        var seg = new YOLOSeg<double>(new InstanceSegmentationOptions<double> { NumClasses = 2, UsePretrained = false, InputSize = new[] { 64, 64 } });
        image = RandomImage(5, 64, 64);
        seg.Segment(image); // resolves the lazy head shapes

        var head = Field(seg, "_detectionHead");
        var convs = (System.Collections.IList)Field(head, "_convLayers");
        foreach (var conv in convs)
        {
            var layer = (AiDotNet.NeuralNetworks.Layers.ConvolutionalLayer<double>)(conv.GetType().GetProperty("Layer", Any)?.GetValue(conv)
                ?? throw new InvalidOperationException("Layer"));
            layer.GetFilters().Fill(0.0);
            var bias = layer.GetBiases() ?? throw new InvalidOperationException("bias");
            Assert.Equal(3 * 7, bias.Length);
            for (int a = 0; a < 3; a++)
            {
                int o = a * 7;
                bias[o + 0] = 3.0;   // tx
                bias[o + 1] = 0.0;   // ty
                bias[o + 2] = 0.0;   // tw
                bias[o + 3] = 0.0;   // th
                bias[o + 4] = objBias;
                bias[o + 5] = 10.0;  // class 0
                bias[o + 6] = 0.0;   // class 1
            }
        }

        return seg;
    }

    [Fact]
    public void YOLOSeg_LowObjectness_YieldsNoInstances()
    {
        // obj = -10 everywhere: every candidate scores sigmoid(-10) * sigmoid(10) = 4.5e-5. The old decode read
        // objectness from the tx channel (3) and returned 84 zero-height instances at score 0.95.
        var seg = ZeroHeadSeg(-10.0, out var image);
        Assert.Empty(seg.Segment(image).Instances);
    }

    [Fact]
    public void YOLOSeg_HighObjectness_DecodesPositiveSizeBoxesOfClassZero()
    {
        var seg = ZeroHeadSeg(10.0, out var image);
        var instances = seg.Segment(image).Instances;
        Assert.NotEmpty(instances);
        foreach (var inst in instances)
        {
            Assert.Equal(0, inst.ClassId);
            Assert.True(inst.Box.Y2 > inst.Box.Y1 && inst.Box.X2 > inst.Box.X1);
        }
    }

    [Fact]
    public void YOLOHead_Decode_UsesAnchorPriors()
    {
        // One stride-8 level, 8x8 cells, 64x64 image. Anchor 1 at cell (4, 4): t = 0, so the box is the anchor prior
        // (16 x 30, YOLOv3 COCO anchors) centred at (4.5 * 8, 4.5 * 8): (28, 21, 44, 51).
        var head = new YOLOHead<double>(new[] { 8 }, numClasses: 2, numAnchors: 3);
        var raw = new Tensor<double>(new[] { 1, 21, 8, 8 });
        for (int a = 0; a < 3; a++)
            for (int y = 0; y < 8; y++)
                for (int x = 0; x < 8; x++)
                    raw[0, a * 7 + 4, y, x] = -20.0;
        raw[0, 7 + 4, 4, 4] = 20.0;
        raw[0, 7 + 5, 4, 4] = 20.0;

        var (boxes, scores, _) = head.DecodeOutputs(new List<Tensor<double>> { raw }, new[] { 8 }, 64, 64)[0];
        int best = 0;
        for (int i = 1; i < scores.Length; i++) if (scores[i] > scores[best]) best = i;

        Assert.Equal(28.0, boxes[4 * best], 4);
        Assert.Equal(21.0, boxes[4 * best + 1], 4);
        Assert.Equal(44.0, boxes[4 * best + 2], 4);
        Assert.Equal(51.0, boxes[4 * best + 3], 4);
    }

    // ---- Follow-up 1: raw (signed) mask coefficients ----

    [Fact]
    public void YOLOSeg_MaskCoefficients_AreUsedRaw()
    {
        var seg = new YOLOSeg<double>(new InstanceSegmentationOptions<double> { NumClasses = 2, UsePretrained = false, InputSize = new[] { 64, 64 } });
        int k = (int)Field(seg, "_numPrototypes");
        var protos = new Tensor<double>(new[] { 1, k, 2, 2 });
        for (int i = 0; i < 4; i++) { protos[i] = 1.0; protos[4 + i] = 2.0; }
        var coefficients = new Tensor<double>(new[] { 1, k });
        coefficients[0] = 1.0;
        coefficients[1] = -1.0;

        var mask = seg.AssembleInstanceMask(protos, coefficients);

        // ultralytics process_mask: sigmoid(1 * 1 + (-1) * 2) = sigmoid(-1). A sigmoid on the coefficients first would
        // give sigmoid(0.731 + 0.538) = 0.78.
        double expected = 1.0 / (1.0 + Math.Exp(1.0));
        for (int i = 0; i < 4; i++) Assert.Equal(expected, mask[i], 12);
    }

    // ---- Follow-up 2: RoI sampling in the frame of the image the boxes are in ----

    [Fact]
    public void YOLOSeg_RoISampling_ScalesByImageSize()
    {
        var seg = new YOLOSeg<double>(new InstanceSegmentationOptions<double> { NumClasses = 2, UsePretrained = false, InputSize = new[] { 64, 64 } });
        // P3 of a 128x128 image is 16x16; channel 0 holds the row index, channel 1 the column index.
        var p3 = new Tensor<double>(new[] { 1, 2, 16, 16 });
        for (int y = 0; y < 16; y++)
            for (int x = 0; x < 16; x++) { p3[0, 0, y, x] = y; p3[0, 1, y, x] = x; }

        var roi = seg.ExtractRoIFeatures(p3, new BoundingBox<double>(0, 0, 64, 64), 128, 128);

        // The box covers P3 rows/cols 0..7; 5 bins sample at 0.8, 2.4, 4.0, 5.6, 7.2.
        int[] expected = { 0, 2, 4, 5, 7 };
        for (int i = 0; i < 5; i++)
        {
            Assert.Equal(expected[i], roi[0, 0, i, 0], 12);
            Assert.Equal(expected[i], roi[0, 1, 0, i], 12);
        }
    }

    // ---- 2. Per-class NMS by default ----

    private static List<Detection<double>> RiderAndHorse() => new()
    {
        new Detection<double>(new BoundingBox<double>(0, 0, 28, 28), 0, 0.95),
        new Detection<double>(new BoundingBox<double>(4, 0, 32, 28), 1, 0.88),
    };

    private static List<Detection<double>> RunNms(ObjectDetectorBase<double> detector, List<Detection<double>> detections)
    {
        var method = typeof(ObjectDetectorBase<double>).GetMethod("ApplyNms", Any);
        Assert.NotNull(method);
        return (List<Detection<double>>)(method?.Invoke(detector, new object[] { detections, 0.45 }) ?? throw new InvalidOperationException());
    }

    private static ObjectDetectionOptions<double> SmallOptions(bool agnostic = false) => new()
    {
        Size = ModelSize.Nano,
        NumClasses = 5,
        InputSize = new[] { 64, 64 },
        AgnosticNms = agnostic,
    };

    [Fact]
    public void DetectorNms_IsPerClassByDefault_MatchingBatchedNms()
    {
        // torchvision.ops.batched_nms keeps [0, 1] (IoU 0.75, different classes); ops.nms keeps [0].
        var kept = RunNms(new YOLOv8<double>(SmallOptions()), RiderAndHorse());
        Assert.Equal(2, kept.Count);
        Assert.Equal(new[] { 0, 1 }, kept.Select(d => d.ClassId).ToArray());

        var agnostic = RunNms(new YOLOv8<double>(SmallOptions(agnostic: true)), RiderAndHorse());
        Assert.Single(agnostic);
        Assert.Equal(0, agnostic[0].ClassId);
    }

    // ---- 3. YOLOv10 NMS-free selection is the global top-k ----

    [Fact]
    public void YOLOv10_NmsFreeSelection_IsGlobalTopK()
    {
        var v10 = new YOLOv10<double>(SmallOptions());
        var candidates = new List<Detection<double>>();
        for (int i = 0; i < 150; i++)
            candidates.Add(new Detection<double>(new BoundingBox<double>(i, 0, i + 10, 10), 0, 0.9 - i * 0.0001));
        candidates.Add(new Detection<double>(new BoundingBox<double>(0, 0, 5, 5), 1, 0.30));
        candidates.Add(new Detection<double>(new BoundingBox<double>(0, 0, 6, 6), 2, 0.29));

        var kept = v10.SelectGlobalTopK(candidates, 100);

        Assert.Equal(100, kept.Count);
        Assert.All(kept, d => Assert.Equal(0, d.ClassId));
        Assert.Equal(0.8901, kept[^1].Confidence, 10);
    }

    // ---- 4. YOLOv8Head is the ultralytics Detect head ----

    [Theory]
    [InlineData(new[] { 64, 128, 256 }, 80, false, 897648)]   // Detect.legacy = True (YOLOv8n), cv2 + cv3
    [InlineData(new[] { 16, 32, 64 }, 5, false, 211839)]
    [InlineData(new[] { 64, 128, 256 }, 80, true, 464896)]    // DWConv class branch (YOLOv10 / YOLO11)
    [InlineData(new[] { 16, 32, 64 }, 5, true, 193119)]
    public void YOLOv8Head_ParameterCount_MatchesUltralyticsDetect(int[] channels, int classes, bool depthwise, long expected)
    {
        // sum(p.numel() for p in cv2.parameters()) + cv3's, from ultralytics 8.4.244 (the fixed DFL arange conv,
        // 16 values with requires_grad=False, is arithmetic here and not a parameter).
        var head = new YOLOv8Head<double>(channels, classes, depthwiseClassBranch: depthwise);
        Assert.Equal(expected, head.GetParameterCount());

        var features = new List<Tensor<double>>();
        for (int i = 0; i < channels.Length; i++) features.Add(new Tensor<double>(new[] { 1, channels[i], 8 >> i, 8 >> i }));
        head.Forward(features);
        // ParameterCount includes BatchNorm running_mean/running_variance buffers for Serialize/Deserialize parity;
        // trainable chunks match Ultralytics sum(p.numel() for p in parameters()) exactly.
        long trainableCount = head.GetParameterStateChunks()
            .Where(c => c.Role == AiDotNet.Models.Parameters.ParameterSlotRole.Trainable)
            .Sum(c => (long)c.Tensor.Length);
        Assert.Equal(expected, trainableCount);
        Assert.True(head.ParameterCount > expected);
    }

    // ---- 5. BiFPN repeats own their weights; PANet mixes spatial context ----

    [Theory]
    [InlineData(1, 454)]
    [InlineData(2, 803)]
    [InlineData(3, 1152)]
    public void BiFPN_EachRepeatHasItsOwnWeights(int repeats, long expected)
    {
        // Laterals 4*5+5 + 6*5+5 + 8*5+5 = 105; every node 9C (depthwise) + C*C + C (pointwise) + 2C (BN) = 85 at C = 5;
        // per repeat: 2 top-down nodes with 2 fusion weights, bottom-up nodes with 3 and 2: 2*87 + 88 + 87 = 349.
        var neck = new BiFPN<double>(new[] { 4, 6, 8 }, 5, repeats);
        Assert.Equal(expected, neck.GetParameterCount());
        // The optimizer gets exactly those. The vector also carries each node's running mean and variance (2C), to be saved.
        Assert.Equal(expected, neck.GetParameterStateChunks()
            .Where(chunk => chunk.Role == AiDotNet.Models.Parameters.ParameterSlotRole.Trainable).Sum(chunk => (long)chunk.Tensor.Length));
        Assert.Equal(expected + (repeats * 4 * 2 * 5), neck.GetParameters().Length);
    }

    [Fact]
    public void BiFPN_CopyKeepsTheRunningStatistics()
    {
        var neck = new BiFPN<double>(new[] { 4, 6, 8 }, 5, 1);
        var features = new List<Tensor<double>>();
        for (int i = 0; i < 3; i++)
        {
            var map = new Tensor<double>(new[] { 1, 4 + (2 * i), 16 >> i, 16 >> i });
            for (int k = 0; k < map.Length; k++) map[k] = ((k * 0.37) + i) % 1.0;
            features.Add(map);
        }

        var before = neck.Forward(features)[0].ToArray();
        neck.SetTrainingMode(true);
        neck.Forward(features);
        neck.SetTrainingMode(false);
        var after = neck.Forward(features)[0].ToArray();
        Assert.NotEqual(before, after);

        var copy = Assert.IsType<BiFPN<double>>(neck.DeepCopy());
        Assert.Equal(after, copy.Forward(features)[0].ToArray());

        // A file from before the statistics were saved is refused instead of answering with those of a new neck.
        using (AiDotNet.Helpers.ModelPersistenceGuard.InternalOperation())
        {
            var earlier = EarlierPayload.WithoutStatistics(neck.Serialize(), neck.GetParameterStateChunks(), _ => true);
            var refused = Assert.Throws<System.IO.InvalidDataException>(() => copy.Deserialize(earlier));
            Assert.Contains("Train the model again", refused.Message);
        }
    }

    [Fact]
    public void PANet_UsesThreeByThreeConvolutions()
    {
        var neck = new PANet<double>(new[] { 4, 6, 8 }, 5);
        // 105 laterals + 3 levels * 2 * (25 * 9 + 5) + 2 downsample * (25 * 9 + 5)
        Assert.Equal(1945L, neck.GetParameterCount());

        var r = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(3);
        List<Tensor<double>> Stages()
        {
            var list = new List<Tensor<double>>();
            int[] ch = { 4, 6, 8 };
            for (int i = 0; i < 3; i++)
            {
                var t = new Tensor<double>(new[] { 1, ch[i], 16 >> i, 16 >> i });
                for (int k = 0; k < t.Length; k++) t[k] = (k * 0.37 + i) % 1.0 - 0.5;
                list.Add(t);
            }
            return list;
        }

        var a = Stages();
        var b = Stages();
        for (int c = 0; c < 4; c++) b[0][0, c, 0, 0] += 1.0;
        var outA = neck.Forward(a)[0];
        var outB = neck.Forward(b)[0];

        // With 1x1 convolutions only, level-0 output at (0, 1) could not see the input at (0, 0).
        double diff = 0;
        for (int c = 0; c < 5; c++) diff = Math.Max(diff, Math.Abs(outA[0, c, 0, 1] - outB[0, c, 0, 1]));
        Assert.True(diff > 1e-9, $"PANet output at (0, 1) did not change (diff {diff}).");
    }

    // ---- Follow-up 4: Mask2Former sine position encoding ----

    [Fact]
    public void Mask2FormerSinePositionEmbedding_MatchesReference()
    {
        // facebookresearch/Mask2Former position_encoding.PositionEmbeddingSine(num_pos_feats=2, normalize=True) on a 2x3
        // map, evaluated in float64: y_embed / (y_embed[-1] + eps) * 2 pi over the 1-based cumulative sums.
        double[][] expected =
        {
            new[] { 1.5707955417606774e-06, -0.9999999999987663, 0.8660257528499617, -0.4999993954002913 },
            new[] { 1.5707955417606774e-06, -0.9999999999987663, -0.8660247056521261, -0.5000012091986863 },
            new[] { 1.5707955417606774e-06, -0.9999999999987663, -2.0943944048159954e-06, 0.9999999999978068 },
            new[] { -3.1415910835174788e-06, 0.9999999999950652, 0.8660257528499617, -0.4999993954002913 },
            new[] { -3.1415910835174788e-06, 0.9999999999950652, -0.8660247056521261, -0.5000012091986863 },
            new[] { -3.1415910835174788e-06, 0.9999999999950652, -2.0943944048159954e-06, 0.9999999999978068 },
        };

        var pe = Mask2FormerTransformerDecoder.SinePositionEmbedding<double>(4, 2, 3);

        for (int row = 0; row < 6; row++)
            for (int c = 0; c < 4; c++)
                Assert.Equal(expected[row][c], pe[row, c], 10);
    }
}
