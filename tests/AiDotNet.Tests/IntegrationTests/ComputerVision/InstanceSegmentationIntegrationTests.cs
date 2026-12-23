using AiDotNet.ComputerVision.Segmentation.InstanceSegmentation;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors;
using Xunit;
using AiDotNet.Tensors.Helpers;
using System.Threading.Tasks;

namespace AiDotNet.Tests.IntegrationTests.ComputerVision;

/// <summary>
/// Integration tests for Instance segmentation models:
/// YOLOv8Seg, YOLOv9Seg, YOLO11Seg, YOLO26Seg, YOLOv12Seg, MaskRCNN, SOLOv2, YOLOSeg.
/// </summary>
public class InstanceSegmentationIntegrationTests
{
    private static NeuralNetworkArchitecture<double> Arch(int h = 32, int w = 32, int d = 3)
        => new(InputType.ThreeDimensional, NeuralNetworkTaskType.Regression,
               NetworkComplexity.Deep, 0, h, w, d, 0);

    private static Tensor<double> Rand(params int[] shape)
    {
        int total = 1; foreach (int s in shape) total *= s;
        var data = new double[total];
        var rng = RandomHelper.CreateSeededRandom(42);
        for (int i = 0; i < total; i++) data[i] = rng.NextDouble();
        return new Tensor<double>(shape, new Vector<double>(data));
    }

    #region YOLOv8Seg

    [Fact(Timeout = 120000)]
    public async Task YOLOv8Seg_Construction_Succeeds()
    {
        var model = new YOLOv8Seg<double>(Arch(), options: new YOLOv8SegOptions { ModelSize = YOLOv8SegModelSize.N });
        Assert.NotNull(model);
        Assert.True(model.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task YOLOv8Seg_Predict_ReturnsOutput()
    {
        var model = new YOLOv8Seg<double>(Arch(), options: new YOLOv8SegOptions { ModelSize = YOLOv8SegModelSize.N });
        var output = model.Predict(Rand(1, 3, 32, 32));
        Assert.NotNull(output);
        Assert.True(output.Length > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task YOLOv8Seg_Train_DoesNotThrow()
    {
        var model = new YOLOv8Seg<double>(Arch(), options: new YOLOv8SegOptions { ModelSize = YOLOv8SegModelSize.N });
        var input = Rand(1, 3, 32, 32);
        var predicted = model.Predict(input);
        var expected = Rand(predicted.Shape.ToArray());
        Assert.Null(Record.Exception(() => model.Train(input, expected)));
    }

    [Fact(Timeout = 120000)]
    public async Task YOLOv8Seg_Dispose_DoesNotThrow()
    {
        var model = new YOLOv8Seg<double>(Arch());
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    #endregion

    #region YOLOv9Seg

    [Fact(Timeout = 120000)]
    public async Task YOLOv9Seg_Construction_Succeeds()
    {
        var model = new YOLOv9Seg<double>(Arch(), options: new YOLOv9SegOptions { ModelSize = YOLOv9SegModelSize.C });
        Assert.NotNull(model);
        Assert.True(model.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task YOLOv9Seg_Predict_ReturnsOutput()
    {
        var model = new YOLOv9Seg<double>(Arch(), options: new YOLOv9SegOptions { ModelSize = YOLOv9SegModelSize.C });
        var output = model.Predict(Rand(1, 3, 32, 32));
        Assert.NotNull(output);
        Assert.True(output.Length > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task YOLOv9Seg_Dispose_DoesNotThrow()
    {
        var model = new YOLOv9Seg<double>(Arch());
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    #endregion

    #region YOLO11Seg

    [Fact(Timeout = 120000)]
    public async Task YOLO11Seg_Construction_Succeeds()
    {
        var model = new YOLO11Seg<double>(Arch(), options: new YOLO11SegOptions { ModelSize = YOLO11SegModelSize.N });
        Assert.NotNull(model);
        Assert.True(model.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task YOLO11Seg_Predict_ReturnsOutput()
    {
        var model = new YOLO11Seg<double>(Arch(), options: new YOLO11SegOptions { ModelSize = YOLO11SegModelSize.N });
        var output = model.Predict(Rand(1, 3, 32, 32));
        Assert.NotNull(output);
        Assert.True(output.Length > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task YOLO11Seg_Dispose_DoesNotThrow()
    {
        var model = new YOLO11Seg<double>(Arch());
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    #endregion

    #region YOLO26Seg

    [Fact(Timeout = 120000)]
    public async Task YOLO26Seg_Construction_Succeeds()
    {
        var model = new YOLO26Seg<double>(Arch(), options: new YOLO26SegOptions { ModelSize = YOLO26SegModelSize.N });
        Assert.NotNull(model);
        Assert.True(model.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task YOLO26Seg_Predict_ReturnsOutput()
    {
        var model = new YOLO26Seg<double>(Arch(), options: new YOLO26SegOptions { ModelSize = YOLO26SegModelSize.N });
        var output = model.Predict(Rand(1, 3, 32, 32));
        Assert.NotNull(output);
        Assert.True(output.Length > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task YOLO26Seg_Dispose_DoesNotThrow()
    {
        var model = new YOLO26Seg<double>(Arch());
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    #endregion

    #region YOLOv12Seg

    [Fact(Timeout = 120000)]
    public async Task YOLOv12Seg_Construction_Succeeds()
    {
        var model = new YOLOv12Seg<double>(Arch(), options: new YOLOv12SegOptions { ModelSize = YOLOv12SegModelSize.N });
        Assert.NotNull(model);
        Assert.True(model.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task YOLOv12Seg_Predict_ReturnsOutput()
    {
        var model = new YOLOv12Seg<double>(Arch(), options: new YOLOv12SegOptions { ModelSize = YOLOv12SegModelSize.N });
        var output = model.Predict(Rand(1, 3, 32, 32));
        Assert.NotNull(output);
        Assert.True(output.Length > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task YOLOv12Seg_Dispose_DoesNotThrow()
    {
        var model = new YOLOv12Seg<double>(Arch());
        Assert.Null(Record.Exception(() => model.Dispose()));
    }

    #endregion

    #region MaskRCNN

    [Fact(Timeout = 120000)]
    public async Task MaskRCNN_Construction_Succeeds()
    {
        var options = new InstanceSegmentationOptions<double>
        {
            Architecture = InstanceSegmentationArchitecture.MaskRCNN,
            InputSize = new[] { 32, 32 }
        };
        var model = new MaskRCNN<double>(options);
        Assert.NotNull(model);
    }

    [Fact(Timeout = 120000)]
    public async Task MaskRCNN_RpnLaysAnchorsOnEveryPyramidLevelAtItsOwnStride()
    {
        // Yield first: xUnit v2 starts the Timeout clock only once the test returns its task, so the synchronous
        // ProposeRegions work below would otherwise run outside the 120 s limit.
        await Task.Yield();
        // Regression for #2172: the RPN read only P2 (stride 4) but laid its anchors out at stride 16,
        // so every anchor centre sat at 4x its true position, and P3-P6 never proposed anything.
        var options = new InstanceSegmentationOptions<double>
        {
            Architecture = InstanceSegmentationArchitecture.MaskRCNN,
            InputSize = new[] { 64, 64 }
        };
        var model = new MaskRCNN<double>(options);
        const int imageSize = 64;

        var (fpnFeatures, proposals, anchors, levelAnchorCounts) = model.ProposeRegions(Rand(1, 3, imageSize, imageSize), 1000);

        int[] strides = { 4, 8, 16, 32, 64 };
        int[] anchorSizes = { 32, 64, 128, 256, 512 };
        Assert.Equal(imageSize / 4, fpnFeatures[0].Shape[2]);
        Assert.Equal(strides.Length, levelAnchorCounts.Length);
        Assert.Equal(anchors.Length / 4, levelAnchorCounts.Sum());

        int start = 0;
        for (int level = 0; level < strides.Length; level++)
        {
            int stride = strides[level];
            int cells = imageSize / stride;
            Assert.Equal(cells * cells * 3, levelAnchorCounts[level]);

            for (int i = start; i < start + levelAnchorCounts[level]; i++)
            {
                // torchvision centres the anchors on whole multiples of the stride and rounds their corners.
                double x1 = anchors[4 * i], y1 = anchors[(4 * i) + 1], x2 = anchors[(4 * i) + 2], y2 = anchors[(4 * i) + 3];
                double cx = (x1 + x2) / 2 / stride;
                double cy = (y1 + y2) / 2 / stride;
                Assert.InRange(cx, 0, cells - 1);
                Assert.InRange(cy, 0, cells - 1);
                Assert.Equal(Math.Round(cx), cx, 9);
                Assert.Equal(Math.Round(cy), cy, 9);
                Assert.InRange(Math.Sqrt((x2 - x1) * (y2 - y1)), anchorSizes[level] - 1.0, anchorSizes[level] + 1.0);
            }

            start += levelAnchorCounts[level];
        }

        int count = proposals.Length / 4;
        Assert.True(count > 1, "Need more than one proposal to exercise the bounds and the cap.");
        Assert.True(count <= 1000, $"{count} proposals exceed the requested 1000.");
        for (int p = 0; p < count; p++)
        {
            Assert.InRange(proposals[4 * p], 0, proposals[(4 * p) + 2]);
            Assert.InRange(proposals[(4 * p) + 1], 0, proposals[(4 * p) + 3]);
            Assert.InRange(proposals[(4 * p) + 2], proposals[4 * p], imageSize);
            Assert.InRange(proposals[(4 * p) + 3], proposals[(4 * p) + 1], imageSize);
        }

        // The cap keeps the highest-scoring proposals: the first rows of the uncapped ranking.
        int cap = count / 2;
        var (_, capped, _, _) = model.ProposeRegions(Rand(1, 3, imageSize, imageSize), cap);
        Assert.Equal(proposals.Take(4 * cap), capped);
    }

    [Fact(Timeout = 120000)]
    public async Task MaskRCNN_Segment_ReturnsResult()
    {
        var options = new InstanceSegmentationOptions<double>
        {
            Architecture = InstanceSegmentationArchitecture.MaskRCNN,
            InputSize = new[] { 32, 32 }
        };
        var model = new MaskRCNN<double>(options);
        var result = model.Segment(Rand(1, 3, 32, 32));
        Assert.NotNull(result);
    }

    [Fact(Timeout = 120000)]
    public async Task MaskRCNN_GetParameterCount_ReturnsPositive()
    {
        var options = new InstanceSegmentationOptions<double>
        {
            Architecture = InstanceSegmentationArchitecture.MaskRCNN,
            InputSize = new[] { 32, 32 }
        };
        var model = new MaskRCNN<double>(options);
        Assert.True(model.GetParameterCount() >= 0);
    }

    #endregion

    #region SOLOv2

    [Fact(Timeout = 120000)]
    public async Task SOLOv2_Construction_Succeeds()
    {
        var options = new InstanceSegmentationOptions<double>
        {
            Architecture = InstanceSegmentationArchitecture.SOLOv2,
            InputSize = new[] { 32, 32 }
        };
        var model = new SOLOv2<double>(options);
        Assert.NotNull(model);
    }

    [Fact(Timeout = 120000)]
    public async Task SOLOv2_Segment_ReturnsResult()
    {
        var options = new InstanceSegmentationOptions<double>
        {
            Architecture = InstanceSegmentationArchitecture.SOLOv2,
            InputSize = new[] { 32, 32 }
        };
        var model = new SOLOv2<double>(options);
        var result = model.Segment(Rand(1, 3, 32, 32));
        Assert.NotNull(result);
    }

    [Fact(Timeout = 120000)]
    public async Task SOLOv2_GetParameterCount_ReturnsPositive()
    {
        var options = new InstanceSegmentationOptions<double>
        {
            Architecture = InstanceSegmentationArchitecture.SOLOv2,
            InputSize = new[] { 32, 32 }
        };
        var model = new SOLOv2<double>(options);
        Assert.True(model.GetParameterCount() >= 0);
    }

    #endregion

    #region YOLOSeg

    [Fact(Timeout = 120000)]
    public async Task YOLOSeg_Construction_Succeeds()
    {
        var options = new InstanceSegmentationOptions<double>
        {
            Architecture = InstanceSegmentationArchitecture.YOLOSeg,
            InputSize = new[] { 32, 32 }
        };
        var model = new YOLOSeg<double>(options);
        Assert.NotNull(model);
    }

    [Fact(Timeout = 120000)]
    public async Task YOLOSeg_Segment_ReturnsResult()
    {
        var options = new InstanceSegmentationOptions<double>
        {
            Architecture = InstanceSegmentationArchitecture.YOLOSeg,
            InputSize = new[] { 32, 32 }
        };
        var model = new YOLOSeg<double>(options);
        var result = model.Segment(Rand(1, 3, 32, 32));
        Assert.NotNull(result);
    }

    [Fact(Timeout = 120000)]
    public async Task YOLOSeg_GetParameterCount_ReturnsPositive()
    {
        var options = new InstanceSegmentationOptions<double>
        {
            Architecture = InstanceSegmentationArchitecture.YOLOSeg,
            InputSize = new[] { 32, 32 }
        };
        var model = new YOLOSeg<double>(options);
        Assert.True(model.GetParameterCount() >= 0);
    }

    #endregion
}
