using AiDotNet.ComputerVision.Detection;
using AiDotNet.ComputerVision.Detection.ObjectDetection;
using AiDotNet.ComputerVision.Detection.ObjectDetection.YOLO;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.ComputerVision;

public sealed class YoloTrainAndReloadParityTests(ITestOutputHelper output)
{
    private const int Side = 64;

    private static ObjectDetectorBase<float> Create(string family)
    {
        var opts = new ObjectDetectionOptions<float>
        {
            Size = ModelSize.Nano,
            NumClasses = 2,
            InputSize = new[] { Side, Side },
            Seed = 42,
            ConfidenceThreshold = 0.01,
            NmsThreshold = 0.45,
            ClassNames = new[] { "red", "green" }
        };
        return family switch
        {
            "YOLOv8" => new YOLOv8<float>(opts),
            "YOLOv9" => new YOLOv9<float>(opts),
            "YOLOv10" => new YOLOv10<float>(opts),
            "YOLOv11" => new YOLOv11<float>(opts),
            _ => throw new ArgumentOutOfRangeException(nameof(family))
        };
    }

    private static void TrainStep(ObjectDetectorBase<float> model, Tensor<float> input, DetectionTrainingBatch<float> targets)
    {
        switch (model)
        {
            case YOLOv8<float> m: m.TrainDetections(input, targets); break;
            case YOLOv9<float> m: m.TrainDetections(input, targets); break;
            case YOLOv10<float> m: m.TrainDetections(input, targets); break;
            case YOLOv11<float> m: m.TrainDetections(input, targets); break;
            default: throw new NotSupportedException(model.GetType().Name);
        }
    }

    private static (Tensor<float> Batch, DetectionTrainingBatch<float> Targets, Tensor<float> PixelsSingle) MakeBatch(int count, int seed)
    {
        var rng = new Random(seed);
        int area = Side * Side;
        var flat = new float[count * 3 * area];
        var pixelsSingle = new float[3 * area];
        var list = new List<IReadOnlyList<DetectionTrainingTarget<float>>>(count);

        for (int i = 0; i < count; i++)
        {
            int kind = i % 2;
            float cx = 0.25f + (float)rng.NextDouble() * 0.50f;
            float cy = 0.25f + (float)rng.NextDouble() * 0.50f;
            float w = 0.30f;
            float h = 0.30f;
            int x0 = MathHelper.Clamp((int)((cx - w / 2f) * Side), 0, Side - 1);
            int x1 = MathHelper.Clamp((int)((cx + w / 2f) * Side), x0 + 1, Side);
            int y0 = MathHelper.Clamp((int)((cy - h / 2f) * Side), 0, Side - 1);
            int y1 = MathHelper.Clamp((int)((cy + h / 2f) * Side), y0 + 1, Side);

            int baseOffset = i * 3 * area;
            for (int y = 0; y < Side; y++)
            {
                for (int x = 0; x < Side; x++)
                {
                    bool inside = x >= x0 && x < x1 && y >= y0 && y < y1;
                    int idx = y * Side + x;
                    float r = inside ? (kind == 0 ? 0.95f : 0.08f) : 0.06f;
                    float g = inside ? (kind == 1 ? 0.95f : 0.08f) : 0.06f;
                    float b = 0.08f;
                    flat[baseOffset + idx] = r;
                    flat[baseOffset + area + idx] = g;
                    flat[baseOffset + 2 * area + idx] = b;
                    if (i == 0)
                    {
                        pixelsSingle[idx] = r * 255f;
                        pixelsSingle[area + idx] = g * 255f;
                        pixelsSingle[2 * area + idx] = b * 255f;
                    }
                }
            }

            list.Add(new[] { new DetectionTrainingTarget<float>(kind, cx, cy, w, h) });
        }

        return (
            new Tensor<float>(new[] { count, 3, Side, Side }, new Vector<float>(flat)),
            new DetectionTrainingBatch<float>(list),
            new Tensor<float>(new[] { 1, 3, Side, Side }, new Vector<float>(pixelsSingle)));
    }

    [Theory]
    [InlineData("YOLOv8")]
    [InlineData("YOLOv9")]
    [InlineData("YOLOv10")]
    [InlineData("YOLOv11")]
    public void TrainedYolo_SerializeDeserialize_And_MultiImageLoss(string family)
    {
        var (batchX, batchY, pixels0) = MakeBatch(4, 101);
        var singleSlice = new float[3 * Side * Side];
        Array.Copy(batchX.ToArray(), 0, singleSlice, 0, singleSlice.Length);
        var singleNet = new Tensor<float>(new[] { 1, 3, Side, Side }, new Vector<float>(singleSlice));

        using var model = Create(family);
        model.SetTrainingMode(true);
        var losses = new List<float>();
        for (int step = 0; step < 12; step++)
        {
            TrainStep(model, batchX, batchY);
            losses.Add(model.GetLastLoss());
        }
        model.SetTrainingMode(false);

        var predBefore = model.Predict(singleNet).ToArray();
        var detBefore = model.Detect(pixels0, 0.001, 0.45);
        byte[] bytes = model.Serialize();

        using var reloaded = Create(family);
        reloaded.Deserialize(bytes);
        reloaded.SetTrainingMode(false);
        var predAfter = reloaded.Predict(singleNet).ToArray();
        var detAfter = reloaded.Detect(pixels0, 0.001, 0.45);

        Assert.True(predBefore.Length > 0, $"{family}: Predict returned an empty tensor.");
        Assert.Equal(predBefore.Length, predAfter.Length);
        float maxDiff = 0f;
        for (int i = 0; i < predBefore.Length; i++)
            maxDiff = MathF.Max(maxDiff, MathF.Abs(predBefore[i] - predAfter[i]));

        output.WriteLine($"{family} | L[0]={losses[0]:F4} L[5]={losses[5]:F4} L[11]={losses[11]:F4} | maxPredDiff={maxDiff:E4} | det={detBefore.Count}/{detAfter.Count} | trainable={model.TrainableParameterCount:N0} total={model.ParameterCount:N0}");
        Assert.True(maxDiff < 1e-5f, $"{family}: Predict mismatch after Serialize/Deserialize: maxDiff={maxDiff}");
        Assert.Equal(detBefore.Count, detAfter.Count);
        for (int i = 0; i < detBefore.Count; i++)
        {
            Assert.Equal(detBefore.Detections[i].ClassId, detAfter.Detections[i].ClassId);
            Assert.True(MathF.Abs(detBefore.Detections[i].Confidence - detAfter.Detections[i].Confidence) < 1e-5f);
            Assert.True(MathF.Abs(detBefore.Detections[i].Box.X1 - detAfter.Detections[i].Box.X1) < 1e-4f);
            Assert.True(MathF.Abs(detBefore.Detections[i].Box.Y1 - detAfter.Detections[i].Box.Y1) < 1e-4f);
            Assert.True(MathF.Abs(detBefore.Detections[i].Box.X2 - detAfter.Detections[i].Box.X2) < 1e-4f);
            Assert.True(MathF.Abs(detBefore.Detections[i].Box.Y2 - detAfter.Detections[i].Box.Y2) < 1e-4f);
        }
        Assert.True(model.TrainableParameterCount < model.ParameterCount, $"{family}: BatchNorm running statistics must be registered as non-trainable buffers.");
    }
}
