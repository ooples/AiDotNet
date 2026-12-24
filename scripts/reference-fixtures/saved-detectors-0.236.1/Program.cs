// Writes the files of release 0.236.1 that OldDetectorFilesTests loads: each detector with its default settings, trained on
// Rows(2), and the labels it gives those rows. Usage: dotnet run <output folder>
using System.Globalization;
using System.IO.Compression;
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
using AiDotNet.Tensors.LinearAlgebra;

var detectors = new (AnomalyDetectorBase<double> Detector, int Columns)[]
{
    (new AutoencoderDetector<double>(), 2),
    (new EllipticEnvelopeDetector<double>(), 2),
    (new FairCutForest<double>(), 2),
    (new HDBSCANDetector<double>(), 2),
    (new KMeansDetector<double>(), 2),
    (new LDCOFDetector<double>(), 2),
    (new XGBODDetector<double>(), 2),
    (new RobustPCADetector<double>(), 2),
    (new DeepSVDDDetector<double>(), 2),
    (new DevNetDetector<double>(), 2),
    (new SpectralResidualDetector<double>(), 1),
    (new ARIMADetector<double>(), 1),
    (new CBLOFDetector<double>(), 2),
    (new DBSCANDetector<double>(), 2),
    (new COFDetector<double>(), 2),
    (new KNNDetector<double>(), 2),
    (new LoOPDetector<double>(), 2),
    (new LocalOutlierFactor<double>(), 2),
    (new KernelPCADetector<double>(), 2),
    (new GESDDetector<double>(), 2),
    (new MADDetector<double>(), 2),
    (new IsolationForest<double>(), 2),
    (new ABODDetector<double>(), 2),
    (new FastABODDetector<double>(), 2),
    (new INFLODetector<double>(), 2),
    (new LOCIDetector<double>(), 2),
    (new SOSDetector<double>(), 2),
    (new PCADetector<double>(), 2),
    (new BayesianDetector<double>(), 2),
    (new GMMDetector<double>(), 2),
    (new ZScoreDetector<double>(), 2),
    (new ChiSquareDetector<double>(), 2),
    (new DixonQTestDetector<double>(), 2),
    (new MovingAverageDetector<double>(), 1),
    (new GrubbsTestDetector<double>(), 2),
    (new MCDDetector<double>(), 2),
    (new ESDDetector<double>(), 2),
    (new ModifiedZScoreDetector<double>(), 2),
};
Directory.CreateDirectory(args[0]);
var expected = new List<string>();
foreach (var (detector, columns) in detectors)
{
    string name = detector.GetType().Name.Split('`')[0];
    var rows = new Matrix<double>(48, columns);
    for (int i = 0; i < rows.Rows; i++)
        for (int j = 0; j < columns; j++)
            rows[i, j] = 2 + j + Math.Sin(0.37 * i + 1.3 * j) + 0.02 * i;
    detector.Fit(rows);
    var labels = detector.Predict(rows).ToArray().Select(v => v.ToString("R", CultureInfo.InvariantCulture));
    expected.Add($"{name} {columns} {string.Join(" ", labels)}");
    using var file = new GZipStream(File.Create(Path.Combine(args[0], name + ".bin.gz")), CompressionLevel.SmallestSize);
    file.Write(detector.Serialize());
}

expected.Sort(StringComparer.Ordinal);
File.WriteAllLines(Path.Combine(args[0], "expected.txt"), expected);
