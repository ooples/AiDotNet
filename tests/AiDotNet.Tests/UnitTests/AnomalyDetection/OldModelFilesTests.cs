using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Reflection;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.AnomalyDetection;
using AiDotNet.Clustering.Base;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>
/// Files written by commit a7fa169184c (WriteSavedModelsTests on the branch proven/detectors-old-files) with every detector and
/// clustering at its default settings. Each either gives the scores, threshold and labels it gave there, also after saving it again,
/// or is refused with the detector's name and the reason. Nothing may load and answer differently.
/// </summary>
public class OldModelFilesTests
{
    private static readonly Lazy<JsonElement> Fixture = new(() => JsonDocument.Parse(File.ReadAllText(FixturePath())).RootElement.Clone());

    // Their scores changed after that commit, and the old ones are not computed any more
    private static readonly string[] Refused = { "INFLODetector", "PCADetector" };

    public static IEnumerable<object[]> Names() => Fixture.Value.EnumerateObject()
        .Where(entry => entry.Value.TryGetProperty("Gzip", out _)).Select(entry => new object[] { entry.Name });

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Names))]
    public async Task OldFile_AnswersAsBeforeOrIsRefused(string name)
    {
        await Task.Yield();
        var saved = Fixture.Value.GetProperty(name);
        int columns = saved.GetProperty("Columns").GetInt32();
        var rows = Rows(columns, 0);
        var query = Rows(columns, 0.15);
        byte[] file = Unzip(saved.GetProperty("Gzip").GetBytesFromBase64());

        if (Create(name) is AnomalyDetectorBase<double> detector)
        {
            var refusal = Record.Exception(() => detector.Deserialize(file));
            if (refusal is not null)
            {
                Assert.Contains(name, Refused);
                Assert.StartsWith(name + ":", Assert.IsType<InvalidDataException>(refusal).Message);
                return;
            }

            var again = (AnomalyDetectorBase<double>)Create(name);
            again.Deserialize(detector.Serialize());
            foreach (var model in new[] { detector, again, (AnomalyDetectorBase<double>)detector.DeepCopy() })
            {
                AssertClose(Number(saved.GetProperty("Threshold")), model.Threshold, "threshold");
                AssertClose(Numbers(saved, "Scores"), model.ScoreAnomalies(rows).ToArray(), "scores");
                AssertClose(Numbers(saved, "QueryScores"), model.ScoreAnomalies(query).ToArray(), "scores of new rows");
                Assert.Equal(Numbers(saved, "Labels"), model.Predict(rows).ToArray());
                Assert.Equal(Numbers(saved, "QueryLabels"), model.Predict(query).ToArray());
            }

            return;
        }

        var clustering = (ClusteringBase<double>)Create(name);
        clustering.Deserialize(file);
        var restored = (ClusteringBase<double>)Create(name);
        restored.Deserialize(clustering.Serialize());
        foreach (var model in new[] { clustering, restored, (ClusteringBase<double>)clustering.DeepCopy() })
        {
            Assert.Equal(Numbers(saved, "Labels"), model.Predict(rows).ToArray());
            Assert.Equal(Numbers(saved, "QueryLabels"), model.Predict(query).ToArray());
        }
    }

    /// <summary>
    /// The LSTM of that version drew its weights from the shared generator and ignored its learning rate. Its file scores as it did there
    /// (above), and training it on gives the loaded detector, its copy and a second load the same scores.
    /// </summary>
    [Fact(Timeout = 300000)]
    public async Task OldLstmFile_TrainsOnTheSameAsItsCopy()
    {
        await Task.Yield();
        byte[] file = Unzip(Fixture.Value.GetProperty("LSTMDetector").GetProperty("Gzip").GetBytesFromBase64());
        var rows = Rows(1, 0);
        var loaded = (AnomalyDetectorBase<double>)Create("LSTMDetector");
        loaded.Deserialize(file);
        var second = (AnomalyDetectorBase<double>)Create("LSTMDetector");
        second.Deserialize(file);
        var copy = (AnomalyDetectorBase<double>)loaded.DeepCopy();
        double[][] scores = new[] { loaded, second, copy }.Select(detector =>
        {
            detector.Fit(rows);
            return detector.ScoreAnomalies(rows).ToArray();
        }).ToArray();
        Assert.All(scores[0], score => Assert.True(score >= 0 && score < double.PositiveInfinity));
        Assert.Equal(scores[0], scores[1]);
        Assert.Equal(scores[0], scores[2]);
    }

    private static void AssertClose(double[] expected, double[] actual, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) AssertClose(expected[i], actual[i], $"{what}, row {i}");
    }

    private static void AssertClose(double expected, double actual, string what)
        => Assert.True(expected.Equals(actual) || Math.Abs(expected - actual) <= 1e-9 * Math.Max(1.0, Math.Abs(expected)),
            $"{what}: {expected:R} in the old version, now {actual:R}");

    private static double[] Numbers(JsonElement saved, string property) => saved.GetProperty(property).EnumerateArray().Select(Number).ToArray();

    // JSON has no infinity: those are strings
    private static double Number(JsonElement value) => value.ValueKind == JsonValueKind.String
        ? double.Parse(value.GetString() ?? "", System.Globalization.CultureInfo.InvariantCulture)
        : value.GetDouble();

    private static object Create(string name)
    {
        var definition = typeof(AnomalyDetectorBase<>).Assembly.GetTypes()
            .Single(type => type.IsGenericTypeDefinition && type.IsPublic && type.Name == name + "`1");
        var constructor = definition.MakeGenericType(typeof(double)).GetConstructors()
            .First(candidate => candidate.GetParameters().All(parameter => parameter.IsOptional));
        return constructor.Invoke(BindingFlags.OptionalParamBinding, null,
            constructor.GetParameters().Select(_ => Type.Missing).ToArray(), null);
    }

    private static Matrix<double> Rows(int columns, double shift)
    {
        var rows = new Matrix<double>(48, columns);
        for (int i = 0; i < rows.Rows; i++)
            for (int j = 0; j < columns; j++)
                rows[i, j] = 2 + j + Math.Sin(0.37 * i + 1.3 * j) + 0.02 * i + (3 * (i % 3) + (i % 16 == 7 ? 6 : 0)) + shift * (j + 1);
        return rows;
    }

    private static byte[] Unzip(byte[] data)
    {
        using var stream = new GZipStream(new MemoryStream(data, writable: false), CompressionMode.Decompress);
        using var bytes = new MemoryStream();
        stream.CopyTo(bytes);
        return bytes.ToArray();
    }

    private static string FixturePath()
    {
        string relative = Path.Combine("UnitTests", "AnomalyDetection", "ReferenceData", "saved-models-a7fa169184c.json");
        for (var folder = new DirectoryInfo(AppContext.BaseDirectory); folder is not null; folder = folder.Parent)
        {
            foreach (string path in new[] { Path.Combine(folder.FullName, relative), Path.Combine(folder.FullName, "tests", "AiDotNet.Tests", relative) })
            {
                if (File.Exists(path)) return path;
            }
        }

        throw new FileNotFoundException(relative);
    }
}
