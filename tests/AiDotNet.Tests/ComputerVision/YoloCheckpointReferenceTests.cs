using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Net.Http;
using System.Security.Cryptography;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.ComputerVision.Detection;
using AiDotNet.ComputerVision.Detection.ObjectDetection;
using AiDotNet.ComputerVision.Detection.ObjectDetection.YOLO;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// The checkpoints ultralytics published for YOLOv8n, YOLOv9t, YOLOv10n and YOLO11n, loaded unchanged through the public
/// <c>LoadWeightsAsync</c>, detect the same objects in a photograph as ultralytics 8.4.253
/// (tools/reference-data/yolo_checkpoint_reference.py).
/// </summary>
/// <remarks>
/// The files are pinned by SHA-256. They come from the directory <c>YOLO_CHECKPOINTS</c> names, or are downloaded once
/// from ultralytics' release into the temporary folder.
/// </remarks>
public class YoloCheckpointReferenceTests
{
    // ultralytics' end-to-end path holds boxes in single precision.
    private const double Tolerance = 1e-4;

    private const string Release = "https://github.com/ultralytics/assets/releases/download/v8.3.0/";

    private static readonly Lazy<JsonElement> Data = new(() =>
    {
        string relative = Path.Combine("tests", "AiDotNet.Tests", "ComputerVision", "ReferenceData", "yolo_checkpoint_reference.json");
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, relative))) dir = dir.Parent;
        string path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(relative), relative);
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    });

    [Theory]
    [InlineData("YOLOv8")]
    [InlineData("YOLOv9")]
    [InlineData("YOLOv10")]
    [InlineData("YOLOv11")]
    public async Task PublishedCheckpoint_DetectsWhatUltralyticsDetects(string name)
    {
        var expected = Data.Value.GetProperty("models").GetProperty(name);
        string checkpoint = await CheckpointAsync(Release, "YOLO_CHECKPOINTS", expected.GetProperty("file").GetString() ?? string.Empty,
            expected.GetProperty("sha256").GetString() ?? string.Empty);
        // Everything but the size stays at its default.
        var options = new ObjectDetectionOptions<double> { Size = ModelSize.Nano };
        using ObjectDetectorBase<double> model = name switch
        {
            "YOLOv8" => new YOLOv8<double>(options),
            "YOLOv9" => new YOLOv9<double>(options),
            "YOLOv10" => new YOLOv10<double>(options),
            _ => new YOLOv11<double>(options),
        };
        await model.LoadWeightsAsync(checkpoint);
        model.SetTrainingMode(false);
        var image = Photograph();

        AssertDetections(expected.GetProperty("detections"), model.Detect(image).Detections, name);
        AssertDetections(expected.GetProperty("low_confidence_detections"),
            model.Detect(image, Data.Value.GetProperty("low_confidence").GetDouble(), model.NmsThreshold).Detections, name + " at low confidence");
    }

    internal static void AssertDetections(JsonElement expected, List<Detection<double>> actual, string what)
    {
        var rows = expected.EnumerateArray().Select(r => r.EnumerateArray().Select(v => v.GetDouble()).ToArray()).ToArray();
        Assert.Equal(rows.Length, actual.Count);
        for (int i = 0; i < rows.Length; i++)
        {
            var (x1, y1, x2, y2) = actual[i].Box.ToXYXY();
            double[] values = { x1, y1, x2, y2, actual[i].Confidence };
            Assert.Equal((int)rows[i][5], actual[i].ClassId);
            for (int k = 0; k < values.Length; k++)
                Assert.True(Math.Abs(rows[i][k] - values[k]) <= Tolerance * Math.Max(1.0, Math.Abs(rows[i][k])),
                    $"{what} detection {i} value {k}: reference {rows[i][k]:R}, AiDotNet {values[k]:R}.");
        }
    }

    internal static Tensor<double> Photograph()
    {
        var stored = Data.Value.GetProperty("image");
        int height = stored.GetProperty("height").GetInt32(), width = stored.GetProperty("width").GetInt32();
        byte[] rgb = Convert.FromBase64String(stored.GetProperty("rgb").GetString() ?? string.Empty);
        var values = new double[rgb.Length];
        for (int i = 0; i < rgb.Length; i++) values[((i % 3) * height * width) + (i / 3)] = rgb[i];
        return new Tensor<double>(values, new[] { 1, 3, height, width });
    }

    /// <summary>The verified file from the directory the environment variable names, or downloaded once.</summary>
    internal static async Task<string> CheckpointAsync(string release, string variable, string file, string sha256)
    {
        string directory = Environment.GetEnvironmentVariable(variable) is { Length: > 0 } supplied
            ? supplied
            : Path.Combine(Path.GetTempPath(), "aidotnet-published-checkpoints");
        string path = Path.Combine(directory, file);
        if (!File.Exists(path))
        {
            Directory.CreateDirectory(directory);
            string partial = path + "." + Guid.NewGuid().ToString("N");
            try
            {
                using (var client = new HttpClient { Timeout = TimeSpan.FromMinutes(10) })
                    File.WriteAllBytes(partial, await client.GetByteArrayAsync(release + file));
                Verify(partial, sha256);
                // Several test hosts can fill the folder at once; the first verified file stays.
                try { File.Move(partial, path); }
                catch (IOException) when (File.Exists(path)) { }
            }
            finally
            {
                File.Delete(partial);
            }
        }
        Verify(path, sha256);
        return path;
    }

    private static void Verify(string path, string expected)
    {
        using var input = File.OpenRead(path);
        using var sha = SHA256.Create();
        string actual = BitConverter.ToString(sha.ComputeHash(input)).Replace("-", string.Empty);
        if (!actual.Equals(expected, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException($"{path} has SHA-256 {actual}; expected {expected}.");
    }
}
