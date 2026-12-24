using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.ComputerVision.Detection.ObjectDetection;
using AiDotNet.ComputerVision.Detection.ObjectDetection.RCNN;
using AiDotNet.ComputerVision.Segmentation.InstanceSegmentation;
using AiDotNet.Models.Options;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// torchvision's published <c>fasterrcnn_resnet50_fpn</c> and <c>maskrcnn_resnet50_fpn</c> checkpoints, loaded unchanged
/// through the public <c>LoadWeightsAsync</c>, detect and mask the same objects in a photograph as torchvision 0.29
/// (tools/reference-data/rcnn_checkpoint_reference.py).
/// </summary>
/// <remarks>
/// The file is pinned by SHA-256. It comes from the directory <c>RCNN_CHECKPOINTS</c> names, or is downloaded once from
/// torchvision's server into the temporary folder.
/// </remarks>
public class RcnnCheckpointReferenceTests
{
    private const string Release = "https://download.pytorch.org/models/";

    private static readonly Lazy<JsonElement> Data = new(() =>
    {
        string relative = Path.Combine("tests", "AiDotNet.Tests", "ComputerVision", "ReferenceData", "rcnn_checkpoint_reference.json");
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, relative))) dir = dir.Parent;
        string path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(relative), relative);
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    });

    [Fact]
    public async Task PublishedFasterRcnn_DetectsWhatTorchvisionDetects()
    {
        var expected = Data.Value.GetProperty("models").GetProperty("FasterRCNN");
        string checkpoint = await PublishedDetectionCheckpoints.CheckpointAsync(Release, "RCNN_CHECKPOINTS",
            expected.GetProperty("file").GetString() ?? string.Empty, expected.GetProperty("sha256").GetString() ?? string.Empty);
        // torchvision numbers the classes by COCO category id, 1 to 90. Every other option stays at its default.
        using var model = new FasterRCNN<double>(new ObjectDetectionOptions<double> { Size = ModelSize.Medium, NumClasses = 90 });
        await model.LoadWeightsAsync(checkpoint);
        model.SetTrainingMode(false);

        var detections = model.Detect(PublishedDetectionCheckpoints.Photograph()).Detections;

        PublishedDetectionCheckpoints.AssertDetections(expected.GetProperty("detections"), detections, "Faster R-CNN");
        Assert.Equal("person", detections[0].ClassName);
    }

    [Fact]
    public async Task PublishedMaskRcnn_MasksWhatTorchvisionMasks()
    {
        var expected = Data.Value.GetProperty("models").GetProperty("MaskRCNN");
        string checkpoint = await PublishedDetectionCheckpoints.CheckpointAsync(Release, "RCNN_CHECKPOINTS",
            expected.GetProperty("file").GetString() ?? string.Empty, expected.GetProperty("sha256").GetString() ?? string.Empty);
        var model = new MaskRCNN<double>(new InstanceSegmentationOptions<double> { NumClasses = 90 });
        await model.LoadWeightsAsync(checkpoint);

        var instances = model.Segment(PublishedDetectionCheckpoints.Photograph()).Instances;

        PublishedDetectionCheckpoints.AssertDetections(expected.GetProperty("detections"),
            instances.Select(i => new Detection<double>(i.Box, i.ClassId, i.Confidence)).ToList(), "Mask R-CNN");
        Assert.Equal(expected.GetProperty("mask_pixels").EnumerateArray().Select(v => v.GetInt32()),
            instances.Select(i => (int)i.Mask.ToArray().Sum()));
    }
}
