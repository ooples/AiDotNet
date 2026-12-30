using System.Diagnostics;
using AiDotNet.ComputerVision.Detection;
using AiDotNet.ComputerVision.Detection.ObjectDetection;
using AiDotNet.ComputerVision.Detection.ObjectDetection.DETR;
using AiDotNet.ComputerVision.Detection.ObjectDetection.RCNN;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.ComputerVision;

public sealed class DetrRcnnTrainAndReloadParityTests(ITestOutputHelper output)
{
    private const int Side = 64;

    private static ObjectDetectorBase<float> Create(string family)
    {
        if (family == "DETR")
        {
            return new DETR<float>(new ObjectDetectionOptions<float>
            {
                Size = ModelSize.Nano,
                NumClasses = 2,
                InputSize = new[] { Side, Side },
                Seed = 42,
                ConfidenceThreshold = 0.05,
                NmsThreshold = 0.45,
                ClassNames = new[] { "red", "green" },
                Detr = new DetrOptions
                {
                    HiddenDimension = 128,
                    AttentionHeads = 4,
                    EncoderLayers = 3,
                    DecoderLayers = 3,
                    FeedForwardDimension = 512,
                    Queries = 50,
                    Dropout = 0,
                    BackboneLearningRate = 1e-4
                }
            });
        }

        var opts = new ObjectDetectionOptions<float>
        {
            Size = ModelSize.Nano,
            NumClasses = 2,
            InputSize = new[] { Side, Side },
            Seed = 42,
            ConfidenceThreshold = 0.05,
            NmsThreshold = 0.45,
            ClassNames = new[] { "red", "green" }
        };
        return family switch
        {
            "RTDETR" => new RTDETR<float>(opts),
            "FasterRCNN" => new FasterRCNN<float>(opts),
            "CascadeRCNN" => new CascadeRCNN<float>(opts),
            _ => throw new ArgumentOutOfRangeException(nameof(family))
        };
    }

    private static void TrainStep(ObjectDetectorBase<float> model, Tensor<float> input, DetectionTrainingBatch<float> targets)
    {
        switch (model)
        {
            case DETR<float> m: m.TrainDetections(input, targets); break;
            case RTDETR<float> m: m.TrainDetections(input, targets); break;
            case FasterRCNN<float> m: m.TrainDetections(input, targets); break;
            case CascadeRCNN<float> m: m.TrainDetections(input, targets); break;
            default: throw new NotSupportedException(model.GetType().Name);
        }
    }

    private static (Tensor<float> NetworkSingle, DetectionTrainingBatch<float> TargetsSingle, Tensor<float> PixelsSingle) MakeSample()
    {
        int area = Side * Side;
        var net = new float[3 * area];
        var pix = new float[3 * area];
        var objects = new[]
        {
            (Kind: 0, Left: 6, Top: 8, Right: 26, Bottom: 30),
            (Kind: 1, Left: 34, Top: 30, Right: 58, Bottom: 58)
        };
        foreach (var o in objects)
        {
            for (int y = o.Top; y < o.Bottom; y++)
            {
                for (int x = o.Left; x < o.Right; x++)
                {
                    int idx = y * Side + x;
                    pix[o.Kind * area + idx] = 255f;
                    net[o.Kind * area + idx] = 1f;
                }
            }
        }
        var targetList = new List<DetectionTrainingTarget<float>>();
        foreach (var o in objects)
        {
            targetList.Add(new DetectionTrainingTarget<float>(
                o.Kind,
                (o.Left + o.Right) / 2f / Side,
                (o.Top + o.Bottom) / 2f / Side,
                (o.Right - o.Left) / (float)Side,
                (o.Bottom - o.Top) / (float)Side));
        }

        return (
            new Tensor<float>(new[] { 1, 3, Side, Side }, new Vector<float>(net)),
            new DetectionTrainingBatch<float>(new IReadOnlyList<DetectionTrainingTarget<float>>[] { targetList }),
            new Tensor<float>(new[] { 1, 3, Side, Side }, new Vector<float>(pix)));
    }

    [Theory]
    [InlineData("DETR")]
    [InlineData("RTDETR")]
    [InlineData("FasterRCNN")]
    [InlineData("CascadeRCNN")]
    public void TrainedDetector_SerializeDeserialize_PreservesExactPredictions(string family)
    {
        var (netX, targets, pixels) = MakeSample();
        using var model = Create(family);
        var sw = Stopwatch.StartNew();
        model.SetTrainingMode(true);
        TrainStep(model, netX, targets);
        float l1 = model.GetLastLoss();
        TrainStep(model, netX, targets);
        float l2 = model.GetLastLoss();
        model.SetTrainingMode(false);

        var predBefore = model.Predict(netX).ToArray();
        var detBefore = model.Detect(pixels, 0.05, 0.45);
        byte[] bytes = model.Serialize();

        using var reloaded = Create(family);
        reloaded.Deserialize(bytes);
        reloaded.SetTrainingMode(false);
        var predAfter = reloaded.Predict(netX).ToArray();
        var detAfter = reloaded.Detect(pixels, 0.05, 0.45);
        sw.Stop();

        float maxDiff = 0f;
        int len = Math.Min(predBefore.Length, predAfter.Length);
        for (int i = 0; i < len; i++)
            maxDiff = MathF.Max(maxDiff, MathF.Abs(predBefore[i] - predAfter[i]));

        output.WriteLine($"{family} | params={model.GetParameterCount():N0} trainable={model.TrainableParameterCount:N0} total={model.ParameterCount:N0} | L={l1:F3}->{l2:F3} | bytes={bytes.Length:N0} | maxPredDiff={maxDiff:E4} | det={detBefore.Count}/{detAfter.Count} | ms={sw.ElapsedMilliseconds}");
        Assert.NotEmpty(predBefore);
        Assert.Equal(predBefore.Length, predAfter.Length);
        Assert.True(maxDiff < 1e-4f, $"{family}: Predict mismatch after Serialize/Deserialize: maxDiff={maxDiff}");
        Assert.Equal(detBefore.Count, detAfter.Count);
        for (int i = 0; i < detBefore.Count; i++)
        {
            var beforeDet = detBefore.Detections[i];
            var afterDet = detAfter.Detections[i];
            Assert.Equal(beforeDet.ClassId, afterDet.ClassId);
            Assert.Equal(beforeDet.Confidence, afterDet.Confidence, precision: 4);
            Assert.Equal(beforeDet.Box.X1, afterDet.Box.X1, precision: 4);
            Assert.Equal(beforeDet.Box.Y1, afterDet.Box.Y1, precision: 4);
            Assert.Equal(beforeDet.Box.X2, afterDet.Box.X2, precision: 4);
            Assert.Equal(beforeDet.Box.Y2, afterDet.Box.Y2, precision: 4);
        }
    }
}
