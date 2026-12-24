// Regenerate saved-detectors-0.236.1.json for OldDetectorFilesTests with the 0.236.1 package.
// Run dotnet run -- <path to UnitTests/AnomalyDetection/ReferenceData> from this directory.
// Each entry holds a training row width and the gzip-compressed model as base64. Only files that load have expected labels.
// "Result of" entries hold a whole result of SerializeModel, with the labels and scores of the release.
using System.Text.Json;
using System.IO.Compression;
using AiDotNet;
using AiDotNet.AnomalyDetection;
using AiDotNet.AnomalyDetection.AngleBased;
using AiDotNet.AnomalyDetection.ClusterBased;
using AiDotNet.AnomalyDetection.DistanceBased;
using AiDotNet.AnomalyDetection.Ensemble;
using AiDotNet.AnomalyDetection.Linear;
using AiDotNet.AnomalyDetection.NeuralNetwork;
using AiDotNet.AnomalyDetection.Probabilistic;
using AiDotNet.AnomalyDetection.Statistical;
using AiDotNet.AnomalyDetection.TimeSeries;
using AiDotNet.AnomalyDetection.TreeBased;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

AiDotNetEngine.ResetToCpu();
var detectors = new (AnomalyDetectorBase<double> Detector, int Columns, bool CanLoad)[]
{
    (new AutoencoderDetector<double>(), 2, true),
    (new EllipticEnvelopeDetector<double>(), 2, true),
    (new FairCutForest<double>(), 2, true),
    (new HDBSCANDetector<double>(), 2, false),
    (new KMeansDetector<double>(), 2, false),
    (new LDCOFDetector<double>(), 2, false),
    (new XGBODDetector<double>(), 2, false),
    (new RobustPCADetector<double>(), 2, false),
    (new DeepSVDDDetector<double>(), 2, false),
    (new DevNetDetector<double>(), 2, false),
    (new SpectralResidualDetector<double>(), 1, false),
    (new ARIMADetector<double>(), 1, false),
    (new CBLOFDetector<double>(), 2, true),
    (new DBSCANDetector<double>(), 2, true),
    (new COFDetector<double>(), 2, true),
    (new KNNDetector<double>(), 2, true),
    (new LoOPDetector<double>(), 2, true),
    (new LocalOutlierFactor<double>(), 2, true),
    (new KernelPCADetector<double>(), 2, true),
    (new GESDDetector<double>(), 2, true),
    (new MADDetector<double>(), 2, true),
    (new IsolationForest<double>(), 2, true),
    (new ABODDetector<double>(), 2, false),
    (new FastABODDetector<double>(), 2, false),
    (new INFLODetector<double>(), 2, false),
    (new LOCIDetector<double>(), 2, false),
    (new SOSDetector<double>(), 2, false),
    (new PCADetector<double>(), 2, false),
    (new BayesianDetector<double>(), 2, false),
    (new GMMDetector<double>(), 2, true),
    (new ZScoreDetector<double>(), 2, true),
    (new ChiSquareDetector<double>(), 2, true),
    (new DixonQTestDetector<double>(), 2, true),
    (new MovingAverageDetector<double>(), 1, true),
    (new GrubbsTestDetector<double>(), 2, true),
    (new MCDDetector<double>(), 2, true),
    (new ESDDetector<double>(), 2, true),
    (new ModifiedZScoreDetector<double>(), 2, true),
};
Directory.CreateDirectory(args[0]);
var fixtures = new SortedDictionary<string, object>(StringComparer.Ordinal);
foreach (var (detector, columns, canLoad) in detectors)
{
    string name = detector.GetType().Name.Split('`')[0];
    var rows = new Matrix<double>(48, columns);
    for (int i = 0; i < rows.Rows; i++)
        for (int j = 0; j < columns; j++)
            rows[i, j] = 2 + j + Math.Sin(0.37 * i + 1.3 * j) + 0.02 * i;
    detector.Fit(rows);
    var labels = canLoad ? detector.Predict(rows).ToArray() : null;
    using var buffer = new MemoryStream();
    using (var file = new GZipStream(buffer, CompressionLevel.SmallestSize, leaveOpen: true))
        file.Write(detector.Serialize());
    fixtures.Add(name, new { Columns = columns, Labels = labels, Gzip = buffer.ToArray() });
}

// Whole results of the builder with a detector that no longer exists: the labels and scores, and the compressed result
foreach (var (name, detector) in new (string, AnomalyDetectorBase<double>)[]
{
    ("MCDDetector", new MCDDetector<double>()),
    ("ESDDetector", new ESDDetector<double>()),
    ("ModifiedZScoreDetector", new ModifiedZScoreDetector<double>()),
    ("ModifiedZScoreDetector-1.2", new ModifiedZScoreDetector<double>(modifiedZThreshold: 1.2)),
})
{
    var rows = new Matrix<double>(48, 2);
    for (int i = 0; i < rows.Rows; i++)
        for (int j = 0; j < rows.Columns; j++)
            rows[i, j] = 2 + j + Math.Sin(0.37 * i + 1.3 * j) + 0.02 * i;
    var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>();
    // The release asks for labels here; these detectors do not use them
    var result = builder.ConfigureModel(detector).Build(rows, new Vector<double>(rows.Rows));
    byte[] saved = builder.SerializeModel(result);
    double[] labels = result.Predict(rows).ToArray();
    Console.WriteLine($"{name}: {saved.Length} bytes, {labels.Count(v => v < 0)} anomalies");
    using var buffer = new MemoryStream();
    using (var file = new GZipStream(buffer, CompressionLevel.SmallestSize, leaveOpen: true))
        file.Write(saved);
    fixtures.Add("Result of " + name,
        new { rows.Columns, Labels = labels, Scores = detector.ScoreAnomalies(rows).ToArray(), Gzip = buffer.ToArray() });
}

File.WriteAllText(Path.Combine(args[0], "saved-detectors-0.236.1.json"),
    JsonSerializer.Serialize(fixtures, new JsonSerializerOptions { WriteIndented = true }) + "\n");
