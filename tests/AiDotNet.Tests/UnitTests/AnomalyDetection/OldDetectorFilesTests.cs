using System.Globalization;
using System.IO.Compression;
using System.Threading.Tasks;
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
using AiDotNet.Interfaces;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>
/// Files written by release 0.236.1 (scripts/reference-fixtures/saved-detectors-0.236.1) of the detectors whose scoring changed
/// since. They load with the predictions of that release, or are refused with what was wrong.
/// </summary>
public class OldDetectorFilesTests
{
    [Theory(Timeout = 120000)]
    [InlineData("AutoencoderDetector")]
    [InlineData("EllipticEnvelopeDetector")]
    [InlineData("FairCutForest")]
    [InlineData("CBLOFDetector")]
    [InlineData("DBSCANDetector")]
    [InlineData("COFDetector")]
    [InlineData("KNNDetector")]
    [InlineData("LoOPDetector")]
    [InlineData("LocalOutlierFactor")]
    [InlineData("KernelPCADetector")]
    [InlineData("GESDDetector")]
    [InlineData("MADDetector")]
    [InlineData("GMMDetector")]
    [InlineData("IsolationForest")]
    [InlineData("ZScoreDetector")]
    [InlineData("ChiSquareDetector")]
    [InlineData("DixonQTestDetector")]
    [InlineData("MovingAverageDetector")]
    public async Task FileWithValidScores_PredictsAsTheReleaseDid(string name)
    {
        await Task.Yield();
        string[] expected = File.ReadAllLines(PathOf(name + ".expected.txt")).Where(line => line.Length > 0).ToArray();
        var rows = Rows(int.Parse(expected[0].Split(' ')[0], CultureInfo.InvariantCulture));
        double[] labels = expected.Skip(1).Select(v => double.Parse(v, CultureInfo.InvariantCulture)).ToArray();

        var loaded = Create(name);
        loaded.Deserialize(Saved(name));
        Assert.Equal(labels, loaded.Predict(rows).ToArray());

        // Nothing of an earlier training may remain, such as the means and deviations the old autoencoder did not have
        var refilled = Create(name);
        refilled.Fit(Rows(name == "MovingAverageDetector" ? 1 : 3));
        refilled.Deserialize(Saved(name));
        Assert.Equal(loaded.ScoreAnomalies(rows).ToArray(), refilled.ScoreAnomalies(rows).ToArray());

        // Saved again, the file has the present version and still the old scores
        var again = Create(name);
        again.Deserialize(loaded.Serialize());
        Assert.Equal(loaded.ScoreAnomalies(rows).ToArray(), again.ScoreAnomalies(rows).ToArray());
        Assert.Equal(labels, again.Predict(rows).ToArray());
    }

    /// <summary>
    /// The releases labelled rows by the cut-off of the test. Chi-square: the Wilson-Hilferty value for 2 degrees of freedom at
    /// 5%, as saved. Dixon: 0.27 + 1 / 48.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData("ZScoreDetector", 3.0, 0.0)]
    [InlineData("ChiSquareDetector", 5.99, 0.1)]
    [InlineData("DixonQTestDetector", 0.27 + 1.0 / 48, 1e-15)]
    public async Task OldStatisticalDetector_KeepsItsCutoff(string name, double cutoff, double tolerance)
    {
        await Task.Yield();
        var loaded = Create(name);
        loaded.Deserialize(Saved(name));
        Assert.Equal(cutoff, loaded.Threshold, tolerance);
        var far = new Matrix<double>(1, 2) { [0, 0] = 100.0 };
        Assert.Equal(-1.0, loaded.Predict(far)[0]);
    }

    [Theory(Timeout = 120000)]
    [InlineData("HDBSCANDetector", "applied to a different one")]
    [InlineData("KMeansDetector", "penalty for small clusters")]
    [InlineData("LDCOFDetector", "nearest-neighbour densities")]
    [InlineData("XGBODDetector", "weights were reversed")]
    [InlineData("RobustPCADetector", "distance to a mean")]
    [InlineData("DeepSVDDDetector", "centre was moved after training")]
    [InlineData("DevNetDetector", "random numbers")]
    [InlineData("SpectralResidualDetector", "padded with zeros")]
    [InlineData("ARIMADetector", "simplified estimate")]
    [InlineData("ABODDetector", "left the squared distances out")]
    [InlineData("FastABODDetector", "left the squared distances out")]
    [InlineData("INFLODetector", "influence space")]
    [InlineData("LOCIDetector", "fixed set of radii")]
    [InlineData("SOSDetector", "the other rows being scored")]
    [InlineData("PCADetector", "added the residual")]
    [InlineData("BayesianDetector", "covariance was far too small")]
    public async Task FileWithWrongScores_IsRefusedWithTheReason(string name, string reason)
    {
        await Task.Yield();
        var detector = Create(name);

        var error = Assert.Throws<InvalidDataException>(() => detector.Deserialize(Saved(name)));

        Assert.StartsWith(name + ":", error.Message);
        Assert.Contains(reason, error.Message);
        Assert.Contains("Refit", error.Message);
        Assert.False(detector.IsFitted);
    }

    [Fact(Timeout = 120000)]
    public async Task OldFairCutForest_AdvisesTrainingAgain_UntilItIsTrainedAgain()
    {
        await Task.Yield();
        var forest = new FairCutForest<double>();
        forest.Deserialize(Saved("FairCutForest"));
        Assert.Contains("Train it again", Assert.Single(Notices(forest)));

        // The notice reaches the caller through the result, also when the forest was saved again
        byte[] result = new AiModelResult<double, Matrix<double>, Vector<double>> { Model = forest }.Serialize();
        var restored = new AiModelResult<double, Matrix<double>, Vector<double>> { Model = new FairCutForest<double>() };
        restored.Deserialize(result);
        Assert.Contains("Train it again", Assert.Single(restored.TrainingNotices));

        forest.Fit(Rows(2));
        Assert.Empty(Notices(forest));
        var trained = new FairCutForest<double>();
        trained.Deserialize(Saved("FairCutForest"));
        trained.Deserialize(forest.Serialize());
        Assert.Empty(Notices(trained));
    }

    /// <summary>After new training an adopted detector works as one that never read an old file.</summary>
    [Theory(Timeout = 120000)]
    [InlineData("DBSCANDetector")]
    [InlineData("COFDetector")]
    [InlineData("LoOPDetector")]
    [InlineData("LocalOutlierFactor")]
    [InlineData("KernelPCADetector")]
    [InlineData("GESDDetector")]
    [InlineData("MADDetector")]
    [InlineData("IsolationForest")]
    public async Task TrainedAgain_ScoresAsANewDetector(string name)
    {
        await Task.Yield();
        var rows = Rows(2);
        var adopted = Create(name);
        adopted.Deserialize(Saved(name));
        adopted.Fit(rows);
        var fresh = Create(name);
        fresh.Fit(rows);
        Assert.Equal(fresh.ScoreAnomalies(rows).ToArray(), adopted.ScoreAnomalies(rows).ToArray());
        Assert.Equal(fresh.Threshold, adopted.Threshold);
    }

    /// <summary>
    /// The saved threshold can be the score of a training row, and today's code may round that score up by the last digit.
    /// The threshold is raised for that, which must keep such a row and concern no other.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData("CBLOFDetector")]
    [InlineData("COFDetector")]
    [InlineData("KNNDetector")]
    [InlineData("LoOPDetector")]
    [InlineData("LocalOutlierFactor")]
    [InlineData("KernelPCADetector")]
    [InlineData("GESDDetector")]
    [InlineData("MADDetector")]
    [InlineData("GMMDetector")]
    [InlineData("IsolationForest")]
    public async Task RaisedThreshold_ConcernsOnlyRowsOnIt(string name)
    {
        await Task.Yield();
        byte[] file = Saved(name);
        double saved = ThresholdOf(file);
        var detector = Create(name);
        detector.Deserialize(file);
        Assert.InRange(detector.Threshold - saved, 0.0, 1.0001e-12 * Math.Abs(saved));

        // The training rows and a grid around them. A row away from the saved threshold has the label of that threshold, and a
        // row on it is normal, as it was for the release.
        var rows = Rows(2);
        var grid = new Matrix<double>(1600, 2);
        for (int i = 0; i < grid.Rows; i++) (grid[i, 0], grid[i, 1]) = (0.15 * (i % 40), 0.17 * (i / 40) + 0.5);
        double[] scores = detector.ScoreAnomalies(rows).ToArray();
        foreach (var data in new[] { rows, grid })
        {
            double[] found = detector.ScoreAnomalies(data).ToArray();
            bool OnThreshold(double score) => Math.Abs(score - saved) <= 1e-12 * Math.Abs(saved);
            Assert.Equal(found.Select(score => score > saved && !OnThreshold(score) ? -1.0 : 1.0), detector.Predict(data).ToArray());
            if (data == grid) Assert.DoesNotContain(found, OnThreshold);
        }

        // The same file with a threshold one digit below the score of a row: that row stays, the next higher score does not
        double[] sorted = scores.Distinct().OrderBy(score => score).ToArray();
        int position = Enumerable.Range(sorted.Length / 2, sorted.Length / 2 - 1)
            .First(i => sorted[i] > 0.0 && sorted[i + 1] > sorted[i] * (1.0 + 1e-9));
        double onIt = sorted[position];
        double below = BitConverter.Int64BitsToDouble(BitConverter.DoubleToInt64Bits(onIt) - 1);
        var moved = Create(name);
        moved.Deserialize(WithThreshold(file, saved, below));
        double[] labels = moved.Predict(rows).ToArray();
        for (int i = 0; i < labels.Length; i++) Assert.Equal(scores[i] >= sorted[position + 1] ? -1.0 : 1.0, labels[i]);
    }

    // The threshold is the first parameter: magic, type name, parameter count, parameters
    private static double ThresholdOf(byte[] file)
    {
        using var reader = new BinaryReader(new MemoryStream(file));
        reader.ReadInt32();
        reader.ReadString();
        reader.ReadInt32();
        return reader.ReadDouble();
    }

    private static byte[] WithThreshold(byte[] file, double saved, double wanted)
    {
        byte[] to = BitConverter.GetBytes(wanted);
        var copy = (byte[])file.Clone();
        int replaced = 0;
        for (int i = 0; i + 8 <= copy.Length; i++)
        {
            if (BitConverter.ToInt64(copy, i) != BitConverter.DoubleToInt64Bits(saved)) continue;
            to.CopyTo(copy, i);
            replaced++;
        }

        // Once among the parameters and once in the named state
        Assert.Equal(2, replaced);
        return copy;
    }

    private static IReadOnlyList<string> Notices(FairCutForest<double> forest) => ((ITrainingNoticeSource)forest).TrainingNotices;

    private static AnomalyDetectorBase<double> Create(string name) => name switch
    {
        "AutoencoderDetector" => new AutoencoderDetector<double>(),
        "EllipticEnvelopeDetector" => new EllipticEnvelopeDetector<double>(),
        "FairCutForest" => new FairCutForest<double>(),
        "HDBSCANDetector" => new HDBSCANDetector<double>(),
        "KMeansDetector" => new KMeansDetector<double>(),
        "LDCOFDetector" => new LDCOFDetector<double>(),
        "XGBODDetector" => new XGBODDetector<double>(),
        "RobustPCADetector" => new RobustPCADetector<double>(),
        "DeepSVDDDetector" => new DeepSVDDDetector<double>(),
        "DevNetDetector" => new DevNetDetector<double>(),
        "SpectralResidualDetector" => new SpectralResidualDetector<double>(),
        "ARIMADetector" => new ARIMADetector<double>(),
        "ZScoreDetector" => new ZScoreDetector<double>(),
        "ChiSquareDetector" => new ChiSquareDetector<double>(),
        "DixonQTestDetector" => new DixonQTestDetector<double>(),
        "MovingAverageDetector" => new MovingAverageDetector<double>(),
        "CBLOFDetector" => new CBLOFDetector<double>(),
        "DBSCANDetector" => new DBSCANDetector<double>(),
        "COFDetector" => new COFDetector<double>(),
        "KNNDetector" => new KNNDetector<double>(),
        "LoOPDetector" => new LoOPDetector<double>(),
        "LocalOutlierFactor" => new LocalOutlierFactor<double>(),
        "KernelPCADetector" => new KernelPCADetector<double>(),
        "GESDDetector" => new GESDDetector<double>(),
        "MADDetector" => new MADDetector<double>(),
        "IsolationForest" => new IsolationForest<double>(),
        "ABODDetector" => new ABODDetector<double>(),
        "FastABODDetector" => new FastABODDetector<double>(),
        "INFLODetector" => new INFLODetector<double>(),
        "LOCIDetector" => new LOCIDetector<double>(),
        "SOSDetector" => new SOSDetector<double>(),
        "PCADetector" => new PCADetector<double>(),
        "BayesianDetector" => new BayesianDetector<double>(),
        "GMMDetector" => new GMMDetector<double>(),
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };

    // The rows the release trained on and predicted
    private static Matrix<double> Rows(int columns)
    {
        var rows = new Matrix<double>(48, columns);
        for (int i = 0; i < rows.Rows; i++)
            for (int j = 0; j < columns; j++)
                rows[i, j] = 2 + j + Math.Sin(0.37 * i + 1.3 * j) + 0.02 * i;
        return rows;
    }

    private static byte[] Saved(string name)
    {
        using var file = new GZipStream(File.OpenRead(PathOf(name + ".bin.gz")), CompressionMode.Decompress);
        using var bytes = new MemoryStream();
        file.CopyTo(bytes);
        return bytes.ToArray();
    }

    private static string PathOf(string name)
    {
        string relative = Path.Combine("UnitTests", "AnomalyDetection", "ReferenceData", "saved-detectors-0.236.1", name);
        for (var folder = new DirectoryInfo(AppContext.BaseDirectory); folder is not null; folder = folder.Parent)
        {
            string path = Path.Combine(folder.FullName, relative);
            if (File.Exists(path)) return path;
            path = Path.Combine(folder.FullName, "tests", "AiDotNet.Tests", relative);
            if (File.Exists(path)) return path;
        }

        throw new FileNotFoundException(relative);
    }
}
