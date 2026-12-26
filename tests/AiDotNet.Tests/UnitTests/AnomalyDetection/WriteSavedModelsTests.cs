using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Reflection;
using System.Text.Json;
using AiDotNet.AnomalyDetection;
using AiDotNet.Clustering.Base;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>
/// Not a check: writes the fixture saved-models-a7fa169184c.json with the detectors and clusterings of this commit at their default
/// settings, for the tests that open such files with later versions. Every entry has the threshold, scores and labels of the training
/// rows and of new rows, and the gzip-compressed file as base64.
/// </summary>
public class WriteSavedModelsTests(ITestOutputHelper output)
{
    private static readonly string[] Series =
    {
        "ARIMADetector", "AnomalyTransformerDetector", "LSTMDetector", "MatrixProfileDetector", "MovingAverageDetector", "NBEATSDetector",
        "STLDetector", "SeasonalHybridESDDetector", "SpectralResidualDetector",
    };

    private static readonly string[] Detectors =
    {
        "AveragingDetector", "BayesianDetector", "CBLOFDetector", "COFDetector", "COPODDetector", "ChiSquareDetector", "DAGMMDetector",
        "DBSCANDetector", "DeepSVDDDetector", "DixonQTestDetector", "ECODDetector", "EllipticEnvelopeDetector", "ExtendedIsolationForest",
        "FairCutForest", "FastABODDetector", "FeatureBaggingDetector", "GESDDetector", "GMMDetector", "GrubbsTestDetector",
        "HDBSCANDetector", "INFLODetector", "IQRDetector", "IsolationForest", "KMeansDetector", "KNNDetector", "KernelPCADetector",
        "LDCOFDetector", "LSCPDetector", "LoOPDetector", "LocalOutlierFactor", "MADDetector", "MaximumDetector", "PCADetector",
        "PercentileDetector", "RobustPCADetector", "SUODDetector", "ZScoreDetector",
    };

    private static readonly string[] Clusterings =
    {
        "AffinityPropagation", "BisectingKMeans", "CLARANS", "COPKMeans", "DBSCAN", "FuzzyCMeans", "GMeans", "GaussianMixtureModel", "HDBSCAN",
        "KMeans", "KMedoids", "MiniBatchKMeans", "OPTICS", "OnlineKMeans", "SelfOrganizingMap", "XMeans",
    };

    [Fact]
    public void WriteFixture()
    {
        var types = typeof(AnomalyDetectorBase<>).Assembly.GetTypes().Where(type => type.IsGenericTypeDefinition && type.IsPublic).ToArray();
        var fixtures = new SortedDictionary<string, object>(StringComparer.Ordinal);
        foreach (string name in Detectors.Concat(Series).Concat(Clusterings))
        {
            int columns = Series.Contains(name) ? 1 : 2;
            var rows = Rows(columns, 48, 0);
            var query = Rows(columns, 48, 0.15);
            try
            {
                object model = Create(types.Single(type => type.Name == name + "`1"));
                double threshold = 0;
                double[] scores = Array.Empty<double>(), queryScores = Array.Empty<double>(), labels, queryLabels;
                byte[] saved;
                if (model is AnomalyDetectorBase<double> detector)
                {
                    detector.Fit(rows);
                    threshold = detector.Threshold;
                    scores = detector.ScoreAnomalies(rows).ToArray();
                    queryScores = detector.ScoreAnomalies(query).ToArray();
                    labels = detector.Predict(rows).ToArray();
                    queryLabels = detector.Predict(query).ToArray();
                    saved = detector.Serialize();
                }
                else
                {
                    var clustering = (ClusteringBase<double>)model;
                    clustering.GetOptions().Seed = 401;
                    clustering.Train(rows);
                    labels = clustering.Predict(rows).ToArray();
                    queryLabels = clustering.Predict(query).ToArray();
                    saved = clustering.Serialize();
                }

                using var buffer = new MemoryStream();
                using (var file = new GZipStream(buffer, CompressionLevel.SmallestSize, leaveOpen: true)) file.Write(saved);
                fixtures.Add(name, new
                {
                    Columns = columns, Threshold = Finite(threshold), Scores = scores.Select(Finite), Labels = labels,
                    QueryScores = queryScores.Select(Finite), QueryLabels = queryLabels, Gzip = buffer.ToArray(),
                });
                output.WriteLine($"{name}: {saved.Length} bytes");
            }
            catch (Exception error)
            {
                var cause = error is TargetInvocationException { InnerException: { } inner } ? inner : error;
                fixtures.Add(name, new { Columns = columns, Error = cause.GetType().Name + ": " + cause.Message });
                output.WriteLine($"{name}: {cause}");
            }
        }

        string path = Path.Combine(SourceFolder(), "saved-models-a7fa169184c.json");
        File.WriteAllText(path, JsonSerializer.Serialize(fixtures, new JsonSerializerOptions { WriteIndented = true }) + "\n");
        output.WriteLine(path);
    }

    // Infinity is not JSON; the reader turns these back
    private static object Finite(double value) => double.IsNaN(value) || double.IsInfinity(value) ? value.ToString("R", System.Globalization.CultureInfo.InvariantCulture) : value;

    private static object Create(Type definition)
    {
        var constructor = definition.MakeGenericType(typeof(double)).GetConstructors()
            .First(candidate => candidate.GetParameters().All(parameter => parameter.IsOptional));
        return constructor.Invoke(BindingFlags.OptionalParamBinding, null,
            constructor.GetParameters().Select(_ => Type.Missing).ToArray(), null);
    }

    private static Matrix<double> Rows(int columns, int count, double shift)
    {
        var rows = new Matrix<double>(count, columns);
        for (int i = 0; i < count; i++)
            for (int j = 0; j < columns; j++)
                rows[i, j] = 2 + j + Math.Sin(0.37 * i + 1.3 * j) + 0.02 * i + (3 * (i % 3) + (i % 16 == 7 ? 6 : 0)) + shift * (j + 1);
        return rows;
    }

    private static string SourceFolder()
    {
        for (var folder = new DirectoryInfo(AppContext.BaseDirectory); folder is not null; folder = folder.Parent)
        {
            if (File.Exists(Path.Combine(folder.FullName, "AiDotNetTests.csproj"))) return folder.FullName;
        }

        throw new DirectoryNotFoundException("The folder of AiDotNetTests.csproj");
    }
}
