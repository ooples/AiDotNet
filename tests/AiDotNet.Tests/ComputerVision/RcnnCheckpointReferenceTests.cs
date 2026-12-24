using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.ComputerVision.Detection.ObjectDetection;
using AiDotNet.ComputerVision.Detection.ObjectDetection.RCNN;
using AiDotNet.ComputerVision.Segmentation.InstanceSegmentation;
using AiDotNet.ComputerVision.Weights;
using AiDotNet.ModelLoading;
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

    // Inert numeric fixtures. The PyTorch pair was written with torch.save(...,
    // _use_new_zipfile_serialization=False) for {"model": {"weight": t}, "optimizer": {"weight": t}},
    // t = torch.tensor([1.25, -2.0]). Both entries share a storage. NumPy used
    // pickle.dumps({"model": {"weight": np.array([1.25, -2], dtype="<f4")}}, protocol=...).
    private const string Legacy2 =
        "gAKKCmz8nEb5IGqoUBkugAJN6QMugAJ9cQAoWBAAAABwcm90b2NvbF92ZXJzaW9ucQFN6QNYDQAAAGxpdHRsZV9lbmRpYW5xAohYCgAA" +
        "AHR5cGVfc2l6ZXNxA31xBChYBQAAAHNob3J0cQVLAlgDAAAAaW50cQZLBFgEAAAAbG9uZ3EHSwR1dS6AAn1xAChYBQAAAG1vZGVscQF9" +
        "cQJYBgAAAHdlaWdodHEDY3RvcmNoLl91dGlscwpfcmVidWlsZF90ZW5zb3JfdjIKcQQoKFgHAAAAc3RvcmFnZXEFY3RvcmNoCkZsb2F0" +
        "U3RvcmFnZQpxBlgNAAAAMjkxOTQ1NTY0NzA4OHEHWAMAAABjcHVxCEsCTnRxCVFLAEsChXEKSwGFcQuJY2NvbGxlY3Rpb25zCk9yZGVy" +
        "ZWREaWN0CnEMKVJxDXRxDlJxD3NYCQAAAG9wdGltaXplcnEQfXERaANoD3N1LoACXXEAWA0AAAAyOTE5NDU1NjQ3MDg4cQFhLgIAAAAA" +
        "AAAAAACgPwAAAMA=";
    private const string Legacy5 =
        "gAWVDQAAAAAAAACKCmz8nEb5IGqoUBkugAWVBAAAAAAAAABN6QMugAWVWAAAAAAAAAB9lCiMEHByb3RvY29sX3ZlcnNpb26UTekDjA1s" +
        "aXR0bGVfZW5kaWFulIiMCnR5cGVfc2l6ZXOUfZQojAVzaG9ydJRLAowDaW50lEsEjARsb25nlEsEdXUugAWVwwAAAAAAAAB9lCiMBW1v" +
        "ZGVslH2UjAZ3ZWlnaHSUjAx0b3JjaC5fdXRpbHOUjBJfcmVidWlsZF90ZW5zb3JfdjKUk5QoKIwHc3RvcmFnZZSMBXRvcmNolIwMRmxv" +
        "YXRTdG9yYWdllJOUjA0yOTE5NDU1NjQ3MDg4lIwDY3B1lEsCTnSUUUsASwKFlEsBhZSJjAtjb2xsZWN0aW9uc5SMC09yZGVyZWREaWN0" +
        "lJOUKVKUdJRSlHOMCW9wdGltaXplcpR9lGgDaBVzdS6ABZUUAAAAAAAAAF2UjA0yOTE5NDU1NjQ3MDg4lGEuAgAAAAAAAAAAAKA/AAAA" +
        "wA==";
    private const string NumPy2 =
        "gAJ9cQBYBQAAAG1vZGVscQF9cQJYBgAAAHdlaWdodHEDY251bXB5Ll9jb3JlLm11bHRpYXJyYXkKX3JlY29uc3RydWN0CnEEY251bXB5" +
        "Cm5kYXJyYXkKcQVLAIVxBmNfY29kZWNzCmVuY29kZQpxB1gBAAAAYnEIWAYAAABsYXRpbjFxCYZxClJxC4dxDFJxDShLAUsChXEOY251" +
        "bXB5CmR0eXBlCnEPWAIAAABmNHEQiYiHcRFScRIoSwNYAQAAADxxE05OTkr/////Sv////9LAHRxFGKJaAdYCgAAAAAAwqA/AAAAw4Bx" +
        "FWgJhnEWUnEXdHEYYnNzLg==";
    private const string NumPy4 =
        "gASVqAAAAAAAAAB9lIwFbW9kZWyUfZSMBndlaWdodJSMFm51bXB5Ll9jb3JlLm11bHRpYXJyYXmUjAxfcmVjb25zdHJ1Y3SUk5SMBW51" +
        "bXB5lIwHbmRhcnJheZSTlEsAhZRDAWKUh5RSlChLAUsChZRoB4wFZHR5cGWUk5SMAmY0lImIh5RSlChLA4wBPJROTk5K/////0r/////" +
        "SwB0lGKJQwgAAKA/AAAAwJR0lGJzcy4=";
    private const string NumPy5 =
        "gAWVkwAAAAAAAAB9lIwFbW9kZWyUfZSMBndlaWdodJSME251bXB5Ll9jb3JlLm51bWVyaWOUjAtfZnJvbWJ1ZmZlcpSTlCiWCAAAAAAA" +
        "AAAAAKA/AAAAwJSMBW51bXB5lIwFZHR5cGWUk5SMAmY0lImIh5RSlChLA4wBPJROTk5K/////0r/////SwB0lGJLAoWUjAFDlHSUUpRz" +
        "cy4=";

    private static void WithCheckpoint(byte[] bytes, string extension, Action<string> check)
    {
        string path = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + extension);
        try
        {
            File.WriteAllBytes(path, bytes);
            check(path);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Theory]
    [InlineData(2)]
    [InlineData(5)]
    public void CheckpointReader_LoadsExtensionlessLegacyTorchSaveAndFiltersOptimizer(int protocol)
    {
        var cached = DetectorCheckpoint.CacheName("https://example.invalid/weights?format=pytorch");
        Assert.Empty(Path.GetExtension(cached));
        WithCheckpoint(Convert.FromBase64String(protocol == 2 ? Legacy2 : Legacy5), Path.GetExtension(cached), path =>
        {
            Assert.True(DetectorCheckpoint.IsTorch(path));
            using var file = TorchCheckpointFile.Open(path, strictAxes: true,
                include: name => !name.StartsWith("optimizer", StringComparison.Ordinal));
            Assert.Equal("model.weight", Assert.Single(file.Names));
            Assert.Equal(new[] { 1.25, -2.0 }, file.Read("model.weight", [2]));
            DetectorCheckpoint.Load(path, "fixture", "weight",
                source => Assert.Equal(new[] { 1.25, -2.0 }, source.Read("weight", [2])), _ => false);
        });
    }

    [Theory]
    [InlineData(2)]
    [InlineData(4)]
    [InlineData(5)]
    public void CheckpointReader_LoadsCompleteDetectron2NumPyDictionary(int protocol)
    {
        string fixture = protocol switch { 2 => NumPy2, 4 => NumPy4, _ => NumPy5 };
        WithCheckpoint(Convert.FromBase64String(fixture), ".pkl", path =>
        {
            var state = new WeightLoader().LoadWeights(path);
            Assert.Equal("model.weight", Assert.Single(state.Keys));
            Assert.Equal(new[] { 1.25f, -2.0f }, state["model.weight"].ToArray());
            DetectorCheckpoint.Load(path, "fixture", "weight",
                source => Assert.Equal(new[] { 1.25, -2.0 }, source.Read("weight", [2])), _ => false);
        });
    }

    [Fact]
    public void CheckpointReader_RejectsPartialNumPyDictionaryAfterCompletedArray()
    {
        var bytes = Convert.FromBase64String(NumPy2);
        // Remove STOP after SETITEM has already placed the complete weight into the dictionary.
        var prefix = bytes.Take(bytes.Length - 1).ToArray();
        var loader = new WeightLoader();
        WithCheckpoint(prefix, ".pkl", path =>
            Assert.Throws<EndOfStreamException>(() => loader.LoadWeights(path)));
        // BININT is missing its payload. The reader error must not become a successful partial load.
        WithCheckpoint([.. prefix, 0x4A], ".pkl", path =>
            Assert.Throws<EndOfStreamException>(() => loader.LoadWeights(path)));
        WithCheckpoint([.. prefix, 0xFF, 0x2E], ".pkl", path =>
            Assert.Throws<InvalidDataException>(() => loader.LoadWeights(path)));
    }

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
