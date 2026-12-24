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
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// What the tests of published detector checkpoints share: the files, pinned by SHA-256, the photograph they are run on
/// (tools/reference-data/detection_shared_reference.py) and the comparison of the detections.
/// </summary>
internal static class PublishedDetectionCheckpoints
{
    private const double Tolerance = 1e-4;

    internal static readonly Lazy<JsonElement> Data = new(() =>
        JsonDocument.Parse(File.ReadAllText(DataFile("detection_shared_reference.json"))).RootElement);

    internal static string DataFile(string name)
    {
        string relative = Path.Combine("tests", "AiDotNet.Tests", "ComputerVision", "ReferenceData", name);
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, relative))) dir = dir.Parent;
        return Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), relative);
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

    /// <summary>
    /// The verified file from the directory the environment variable names, or downloaded once from
    /// <paramref name="release"/>, a prefix of the file name or (without <paramref name="appendFile"/>) the whole address.
    /// </summary>
    internal static async Task<string> CheckpointAsync(string release, string variable, string file, string sha256, bool appendFile = true)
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
                using (var content = await client.GetStreamAsync(appendFile ? release + file : release))
                using (var output = File.Create(partial))
                    await content.CopyToAsync(output);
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
