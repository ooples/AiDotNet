using System.Text.Json;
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
using AiDotNet.Clustering.Options;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Results;
using AiDotNet.Serialization;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using JsonSerializationException = Newtonsoft.Json.JsonSerializationException;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>
/// Files written by release 0.236.1 (scripts/reference-fixtures/saved-detectors-0.236.1) of the detectors whose scoring changed
/// since. They load with the predictions of that release, or are refused with what was wrong.
/// </summary>
public class OldDetectorFilesTests
{
    [Fact]
    public void KNN_RoundTrip_RestoresBothScoreSettingsOverDifferentDefaults()
    {
        var rows = Rows(3);
        var source = new KNNDetector<double>(k: 3, method: KNNScoreMethod.Median, metric: DistanceMetricType.Manhattan);
        source.Fit(rows);
        var loaded = new KNNDetector<double>();
        loaded.Deserialize(source.Serialize());
        Assert.Equal(source.K, loaded.K);
        Assert.Equal(source.Method, loaded.Method);
        Assert.Equal(source.Metric, loaded.Metric);
        Assert.Equal(source.ScoreAnomalies(rows).ToArray(), loaded.ScoreAnomalies(rows).ToArray());
        Assert.Equal(source.Predict(rows).ToArray(), loaded.Predict(rows).ToArray());
    }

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
    [InlineData("GrubbsTestDetector")]
    [InlineData("MCDDetector")]
    [InlineData("ESDDetector")]
    [InlineData("ModifiedZScoreDetector")]
    public async Task FileWithValidScores_PredictsAsTheReleaseDid(string name)
    {
        await Task.Yield();
        var (rows, labels) = Expected(name);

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

    /// <summary>
    /// The files of the removed detectors, as SaveModel wrote them, load as the class that replaced each. Saved again, they name that
    /// class and keep their labels.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData("MCDDetector", "Linear", typeof(EllipticEnvelopeDetector<double>))]
    [InlineData("ESDDetector", "Statistical", typeof(GESDDetector<double>))]
    [InlineData("ModifiedZScoreDetector", "Statistical", typeof(MADDetector<double>))]
    public async Task FileOfARemovedDetector_LoadsAsItsReplacement(string name, string folder, Type replacement)
    {
        await Task.Yield();
        var (rows, labels) = Expected(name);
        string fullName = $"AiDotNet.AnomalyDetection.{folder}.{name}`1";
        byte[] file = Wrapped(Saved(name), name + "`1", fullName + "[[System.Double, mscorlib]], AiDotNet, Version=0.236.1.0");

        var loaded = Assert.IsAssignableFrom<AnomalyDetectorBase<double>>(ModelLoader.LoadFromBytes<double>(file));
        Assert.IsType(replacement, loaded);
        Assert.Equal(labels, loaded.Predict(rows).ToArray());

        byte[] state = loaded.Serialize();
        Assert.Equal(replacement.FullName, TypeNameOf(state));
        byte[] savedAgain = ModelFileHeader.WrapWithHeader(state, loaded, new[] { 2 }, new[] { 1 }, SerializationFormat.Binary);
        Assert.Equal(replacement.Name, ModelFileHeader.ReadHeader(savedAgain).TypeName);
        var again = Assert.IsAssignableFrom<AnomalyDetectorBase<double>>(ModelLoader.LoadFromBytes<double>(savedAgain));
        Assert.Equal(labels, again.Predict(rows).ToArray());
        Assert.Equal(loaded.ScoreAnomalies(rows).ToArray(), again.ScoreAnomalies(rows).ToArray());
    }

    [Theory]
    [InlineData("AiDotNet.AnomalyDetection.Linear.MCDDetector`1, AiDotNet", typeof(EllipticEnvelopeDetector<>))]
    [InlineData("MCDDetector`1", null)]
    [InlineData("AiDotNet.AnomalyDetection.Linear.mcddetector`1, AiDotNet", null)]
    [InlineData("AiDotNet.AnomalyDetection.Statistical.MCDDetector`1, AiDotNet", null)]
    [InlineData("AiDotNet.AnomalyDetection.Statistical.MyESDDetector`1, AiDotNet", null)]
    [InlineData("", null)]
    [InlineData(null, null)]
    public void OnlyTheExactOldName_FindsAReplacement(string? savedName, Type? expected)
        => Assert.Equal(expected, ReplacedModelTypes.Find(savedName));

    /// <summary>The score was 0.6745 |x - median| / MAD, the largest over the columns, and the cut-off 3.5.</summary>
    [Fact(Timeout = 120000)]
    public async Task OldModifiedZScore_KeepsItsScoreAndCutoff()
    {
        await Task.Yield();
        var detector = new MADDetector<double>();
        detector.Deserialize(Saved("ModifiedZScoreDetector"));
        var rows = Rows(2);
        var medians = Assert.IsType<Vector<double>>(detector.Medians);
        var mads = Assert.IsType<Vector<double>>(detector.MADs);

        Assert.Equal(3.5, detector.Threshold);
        double[] scores = detector.ScoreAnomalies(rows).ToArray();
        for (int i = 0; i < rows.Rows; i++)
        {
            double expected = Math.Max(Math.Abs(0.6745 * (rows[i, 0] - medians[0])) / mads[0], Math.Abs(0.6745 * (rows[i, 1] - medians[1])) / mads[1]);
            Assert.Equal(expected, scores[i], 1e-14 * expected);
        }

        var limit = new Matrix<double>(2, 2);
        (limit[0, 0], limit[0, 1]) = (medians[0] + 3.49 / 0.6745 * mads[0], medians[1]);
        (limit[1, 0], limit[1, 1]) = (medians[0] + 3.51 / 0.6745 * mads[0], medians[1]);
        Assert.Equal(new[] { 1.0, -1.0 }, detector.Predict(limit).ToArray());
    }

    /// <summary>The releases gave every row 0 in a column that was constant in training. Today a row off the constant stands out.</summary>
    [Theory(Timeout = 120000)]
    [InlineData("ZScoreDetector", "ZScoreDetector._stds")]
    [InlineData("GrubbsTestDetector", "GrubbsTestDetector._stds")]
    [InlineData("GESDDetector", "GESDDetector._stds")]
    [InlineData("ESDDetector", "ESDDetector._stds")]
    [InlineData("MADDetector", "MADDetector._mads")]
    [InlineData("ModifiedZScoreDetector", "ModifiedZScoreDetector._mads")]
    public async Task OldFileWithAConstantColumn_StillLeavesItOut(string name, string scales)
    {
        await Task.Yield();
        var detector = Create(name);
        detector.Deserialize(WithSecondElementZero(Saved(name), scales));
        var (rows, _) = Expected(name);
        var moved = new Matrix<double>(rows.Rows, 2);
        for (int i = 0; i < rows.Rows; i++) (moved[i, 0], moved[i, 1]) = (rows[i, 0], 1000.0);
        Assert.Equal(detector.ScoreAnomalies(rows).ToArray(), detector.ScoreAnomalies(moved).ToArray());

        var again = Create(name);
        again.Deserialize(detector.Serialize());
        Assert.Equal(detector.ScoreAnomalies(moved).ToArray(), again.ScoreAnomalies(moved).ToArray());
    }

    /// <summary>The cut-off is not in the file of the detector: the default comes with a notice, and the caller's own value stays.</summary>
    [Fact(Timeout = 120000)]
    public async Task OldModifiedZScore_SaysThatTheCutoffIsMissing()
    {
        await Task.Yield();
        var (rows, _) = Expected("ModifiedZScoreDetector");
        var detector = new MADDetector<double>();
        detector.Deserialize(Saved("ModifiedZScoreDetector"));
        string notice = Assert.Single(Notices(detector));
        Assert.Contains("does not contain the cut-off; 3.5 is used", notice);
        Assert.Contains("madThreshold", notice);

        var again = new MADDetector<double>();
        again.Deserialize(detector.Serialize());
        Assert.Equal(notice, Assert.Single(Notices(again)));
        detector.Fit(rows);
        Assert.Empty(Notices(detector));

        var own = new MADDetector<double>(madThreshold: 1.2);
        own.Deserialize(Saved("ModifiedZScoreDetector"));
        Assert.Equal(1.2, own.MADThreshold);
        Assert.Equal(1.2, own.Threshold);
        Assert.Empty(Notices(own));
        double[] scores = own.ScoreAnomalies(rows).ToArray();
        Assert.Equal(scores.Select(score => score > 1.2 ? -1.0 : 1.0), own.Predict(rows).ToArray());
        Assert.Contains(-1.0, own.Predict(rows).ToArray());
    }

    /// <summary>
    /// Whole results that SerializeModel of 0.236.1 wrote. They name the class in their JSON, which also has the cut-off of the
    /// modified Z-score.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData("MCDDetector", typeof(EllipticEnvelopeDetector<double>))]
    [InlineData("ESDDetector", typeof(GESDDetector<double>))]
    [InlineData("ModifiedZScoreDetector", typeof(MADDetector<double>))]
    [InlineData("ModifiedZScoreDetector-1.2", typeof(MADDetector<double>))]
    public async Task ResultWithARemovedDetector_LoadsWithItsReplacement(string name, Type replacement)
    {
        await Task.Yield();
        var expected = Fixtures.Value.GetProperty("Result of " + name);
        double[] expectedLabels = expected.GetProperty("Labels").EnumerateArray().Select(label => label.GetDouble()).ToArray();
        double[] expectedScores = expected.GetProperty("Scores").EnumerateArray().Select(score => score.GetDouble()).ToArray();
        var rows = Rows(2);

        var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>();
        var result = builder.DeserializeModel(Saved("Result of " + name));
        var again = builder.DeserializeModel(builder.SerializeModel(result));

        foreach (var loaded in new[] { result, again })
        {
            var detector = Assert.IsAssignableFrom<AnomalyDetectorBase<double>>(loaded.Model);
            Assert.IsType(replacement, detector);
            Assert.Equal(expectedLabels, loaded.Predict(rows).ToArray());
            double[] scores = detector.ScoreAnomalies(rows).ToArray();
            Assert.Equal(expectedScores.Length, scores.Length);
            for (int i = 0; i < scores.Length; i++) Assert.Equal(expectedScores[i], scores[i], 1e-12 * (1 + expectedScores[i]));
            Assert.Empty(loaded.TrainingNotices);
        }
    }

    [Theory]
    [InlineData("AiDotNet.AnomalyDetection.Linear.MCDDetectors`1[[System.Double, mscorlib]]")]
    [InlineData("AiDotNet.AnomalyDetection.Linear.mcddetector`1[[System.Double, mscorlib]]")]
    [InlineData("AiDotNet.AnomalyDetection.Statistical.MCDDetector`1[[System.Double, mscorlib]]")]
    [InlineData("AiDotNet.AnomalyDetection.Linear.MCDDetector`1")]
    [InlineData("AiDotNet.AnomalyDetection.Linear.NoSuchDetector`1[[System.Double, mscorlib]]")]
    public void AnUnknownOrSimilarName_IsRefusedInAResult(string typeName)
        => Assert.Throws<JsonSerializationException>(() => new SafeSerializationBinder().BindToType("AiDotNet", typeName));

    /// <summary>The type argument comes from the file and is checked as for every other type.</summary>
    [Fact]
    public void TypeArgumentOfARemovedDetector_IsStillChecked()
    {
        const string Name = "AiDotNet.AnomalyDetection.Linear.MCDDetector`1";
        var binder = new SafeSerializationBinder();

        Assert.Equal(typeof(EllipticEnvelopeDetector<float>), binder.BindToType("AiDotNet", Name + "[[System.Single, mscorlib]]"));
        Assert.Throws<InvalidOperationException>(() => binder.BindToType("AiDotNet", Name + "[[System.IO.FileInfo, mscorlib]]"));
        Assert.Throws<JsonSerializationException>(() => binder.BindToType("AiDotNet.Tests", Name + "[[System.Double, mscorlib]]"));
    }

    [Theory(Timeout = 120000)]
    [InlineData("MCDDetector", "EllipticEnvelopeDetector")]
    [InlineData("ESDDetector", "GESDDetector")]
    [InlineData("ModifiedZScoreDetector", "MADDetector")]
    public async Task DamagedFileOfARemovedDetector_NamesTheReplacement(string name, string replacement)
    {
        await Task.Yield();
        byte[] file = Saved(name);
        Array.Resize(ref file, file.Length - 30);
        var detector = Create(name);

        var error = Assert.Throws<InvalidDataException>(() => detector.Deserialize(file));

        Assert.Contains(name, error.Message);
        Assert.Contains("Train " + replacement, error.Message);
        Assert.False(detector.IsFitted);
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
    [InlineData("ZScoreDetector")]
    [InlineData("GrubbsTestDetector")]
    [InlineData("MCDDetector")]
    [InlineData("ESDDetector")]
    [InlineData("ModifiedZScoreDetector")]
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

    // The file as a release wrote it: the header names the class, which no longer exists
    private static byte[] Wrapped(byte[] state, string typeName, string assemblyQualifiedName)
    {
        byte[] file = ModelFileHeader.WrapWithHeader(state, new MADDetector<double>(), new[] { 2 }, new[] { 1 }, SerializationFormat.Binary);
        using var source = new MemoryStream(file);
        using var reader = new BinaryReader(source);
        using var target = new MemoryStream();
        using var writer = new BinaryWriter(target);
        for (int i = 0; i < 3; i++) writer.Write(reader.ReadInt32());
        reader.ReadString();
        reader.ReadString();
        writer.Write(typeName);
        writer.Write(assemblyQualifiedName);
        writer.Write(reader.ReadBytes((int)(source.Length - source.Position)));
        writer.Flush();
        return target.ToArray();
    }

    private static string TypeNameOf(byte[] state)
    {
        using var reader = new BinaryReader(new MemoryStream(state));
        reader.ReadInt32();
        return reader.ReadString();
    }

    // Sets the second element of a saved vector to 0: magic, type name, parameters, then the named state
    private static byte[] WithSecondElementZero(byte[] file, string vector)
    {
        var copy = (byte[])file.Clone();
        using var stream = new MemoryStream(file);
        using var reader = new BinaryReader(stream);
        reader.ReadInt32();
        reader.ReadString();
        int parameters = reader.ReadInt32();
        long start = stream.Position;
        stream.Position += 8L * parameters;
        int entries = reader.ReadInt32();
        for (int i = 0; i < entries; i++)
        {
            string name = reader.ReadString();
            int length = reader.ReadInt32();
            if (name == vector)
            {
                int second = (int)stream.Position + sizeof(int) + sizeof(double);
                double old = BitConverter.ToDouble(file, second);
                Array.Clear(copy, second, sizeof(double));
                for (int p = 0; p < parameters; p++)
                    if (BitConverter.ToDouble(file, (int)start + 8 * p) == old) Array.Clear(copy, (int)start + 8 * p, sizeof(double));
                return copy;
            }

            stream.Position += length;
        }

        throw new ArgumentException(vector);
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

    private static IReadOnlyList<string> Notices(AnomalyDetectorBase<double> detector) =>
        Assert.IsAssignableFrom<ITrainingNoticeSource>(detector).TrainingNotices;

    private static AnomalyDetectorBase<double> Create(string name) => name switch
    {
        "AutoencoderDetector" => new AutoencoderDetector<double>(),
        "EllipticEnvelopeDetector" or "MCDDetector" => new EllipticEnvelopeDetector<double>(),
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
        "GESDDetector" or "ESDDetector" => new GESDDetector<double>(),
        "MADDetector" or "ModifiedZScoreDetector" => new MADDetector<double>(),
        "GrubbsTestDetector" => new GrubbsTestDetector<double>(),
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

    [Theory(Timeout = 120000)]
    [InlineData(CovarianceType.Full)]
    [InlineData(CovarianceType.Tied)]
    [InlineData(CovarianceType.Diagonal)]
    [InlineData(CovarianceType.Spherical)]
    public async Task GmmRoundTrip_RestoresCovarianceAndFactors(CovarianceType covariance)
    {
        await Task.Yield();
        var rows = Rows(3);
        var trained = new GMMDetector<double>(2, covarianceType: covariance);
        trained.Fit(rows);
        var restored = new GMMDetector<double>(covarianceType: covariance == CovarianceType.Full
            ? CovarianceType.Diagonal : CovarianceType.Full);
        restored.Deserialize(trained.Serialize());

        Assert.Equal(covariance, restored.CovarianceType);
        Assert.Equal(trained.ScoreAnomalies(rows).ToArray(), restored.ScoreAnomalies(rows).ToArray());
    }

    // Read the versioned fixture once. Each test gets its own label array and uncompressed bytes
    // so a test that deliberately damages a file cannot alter what other tests load.
    private static readonly Lazy<JsonElement> Fixtures = new(() =>
        JsonSerializer.Deserialize<JsonElement>(File.ReadAllText(FixturePath())));

    /// <summary>
    /// These detectors used to ignore a feature without spread; now a row off its only value is an anomaly. A file without the
    /// entry that says which is meant is of the earlier kind, unless it has the entry that came with the present scoring.
    /// </summary>
    [Theory]
    [InlineData("IQRDetector")]
    [InlineData("PercentileDetector")]
    [InlineData("DixonQTestDetector")]
    public void FileOfADetectorThatIgnoredConstantFeatures_StillIgnoresThem(string name)
    {
        AnomalyDetectorBase<double> New() => name switch
        {
            "IQRDetector" => new IQRDetector<double>(),
            "PercentileDetector" => new PercentileDetector<double>(),
            _ => new DixonQTestDetector<double>(),
        };
        var training = new Matrix<double>(11, 2);
        for (int i = 0; i < training.Rows; i++)
        {
            training[i, 0] = i;
            training[i, 1] = 5;
        }

        // Ordinary; off the constant; far off in the first feature; both.
        var rows = new Matrix<double>(new double[,] { { 5, 5 }, { 5, 7 }, { 100, 5 }, { 100, 7 } });
        var current = New();
        current.Fit(training);
        var scores = current.ScoreAnomalies(rows);
        Assert.Equal(-1, current.Predict(rows)[1]);

        // The reader skips an entry whose name it does not know. The new name has the same length, so the file stays valid.
        string entry = name + "._skipsConstantFeatures";
        var bytes = System.Text.Encoding.GetEncoding("iso-8859-1");
        string file = bytes.GetString(current.Serialize());
        Assert.Contains(entry, file);
        string withoutEntry = file.Replace(entry, name + "._unknownEntryOfTheFile");
        const string marker = "AnomalyDetectorBase.LoadedScoringVersion";
        Assert.Contains(marker, withoutEntry);
        byte[] earlier = bytes.GetBytes(withoutEntry.Replace(marker, "AnomalyDetectorBase._unknownEntry1111111"));

        var recent = New();
        recent.Deserialize(bytes.GetBytes(withoutEntry));
        Assert.Equal(scores.ToArray(), recent.ScoreAnomalies(rows).ToArray());
        Assert.Equal(-1, recent.Predict(rows)[1]);

        var loaded = New();
        loaded.Fit(training);
        loaded.Deserialize(earlier);
        var again = New();
        again.Deserialize(loaded.Serialize());
        foreach (var detector in new[] { loaded, again })
        {
            Assert.Equal(new[] { 0, 0, scores[2], scores[2] }, detector.ScoreAnomalies(rows).ToArray());
            Assert.Equal(new double[] { 1, 1, -1, -1 }, detector.Predict(rows).ToArray());
        }

        // The fences of 0..10 are at -5 and 15, and the quartiles are 5 apart.
        if (name == "IQRDetector") Assert.Equal(17, loaded.ScoreAnomalies(rows)[2], 12);
        loaded.Fit(training);
        Assert.Equal(-1, loaded.Predict(rows)[1]);
    }

    private static (Matrix<double> Rows, double[] Labels) Expected(string name)
    {
        var fixture = Fixtures.Value.GetProperty(name);
        return (Rows(fixture.GetProperty("Columns").GetInt32()),
            fixture.GetProperty("Labels").EnumerateArray().Select(label => label.GetDouble()).ToArray());
    }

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
        var data = Fixtures.Value.GetProperty(name).GetProperty("Gzip").GetBytesFromBase64();
        using var stream = new GZipStream(new MemoryStream(data, writable: false), CompressionMode.Decompress);
        using var bytes = new MemoryStream();
        stream.CopyTo(bytes);
        return bytes.ToArray();
    }

    private static string FixturePath()
    {
        string relative = Path.Combine("UnitTests", "AnomalyDetection", "ReferenceData", "saved-detectors-0.236.1.json");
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
