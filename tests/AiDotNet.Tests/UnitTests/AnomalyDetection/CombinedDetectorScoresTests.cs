using AiDotNet.AnomalyDetection;
using AiDotNet.AnomalyDetection.Ensemble;
using AiDotNet.AnomalyDetection.Statistical;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>
/// A detector reports the largest finite number for a row outside a feature without spread. Means and standard deviations of
/// such scores overflowed: XGBOD could not be trained on tables with a mostly constant feature.
/// </summary>
public class CombinedDetectorScoresTests
{
    private const double Largest = double.MaxValue;

    [Fact]
    public void ScoresTooLargeToCombine_AreReplacedNextToTheOthers()
    {
        // Ten times the largest other score, 1 if that is 0, and 0 for the detector without such a score
        var training = Tensor<double>.FromMatrix(new Matrix<double>(new double[,]
        {
            { 1, Largest, 1, 0 },
            { 2, 1, 2, 0 },
            { 3, 1, 3, 0 },
            { Largest, 1, 4, double.PositiveInfinity },
        }));
        var limits = DetectorScores.Limits(training);
        Assert.Equal(new double[] { 30, 10, 0, 1 }, limits.ToArray());

        var rows = Tensor<double>.FromMatrix(new Matrix<double>(new double[,]
        {
            { Largest, 1, 5, double.PositiveInfinity },
            { 1, 2, Largest, double.NaN },
            { 1, 2, 3, 4 },
        }));
        var bounded = DetectorScores.Bound(rows, limits, out var beyond);
        Assert.Equal(new double[] { 30, 1, 5, 1, 1, 2, 0, double.NaN, 1, 2, 3, 4 }, bounded.ToArray());
        Assert.Equal(new double[] { 0, 1, 0 }, beyond.ToArray());
        var combined = new Tensor<double>(new double[] { 2, -3, 4 }, new[] { 3 });
        Assert.Equal(new double[] { 2, 10000, 4 }, DetectorScores.Raise(combined, beyond).ToArray());
        Assert.Equal(new[] { 1, Largest, double.NaN, -2 },
            DetectorScores.Finite(new Vector<double>(new[] { 1, double.PositiveInfinity, double.NaN, -2 })).ToArray());
    }

    [Fact]
    public void XGBOD_RowsOutsideAConstantFeature_AreClearOutliers()
    {
        var x = Table(mostlyConstant: true);
        var detector = new XGBODDetector<double>(contamination: 0.05);
        detector.Fit(x);

        // Only rows 7 and 23 leave the second feature's constant, and no other row comes near them
        var training = detector.ScoreAnomalies(x).ToArray();
        Assert.All(training, score => Assert.False(double.IsNaN(score) || double.IsInfinity(score)));
        var ranked = Enumerable.Range(0, x.Rows).OrderByDescending(i => training[i]).ToArray();
        Assert.Equal(new[] { 7, 23 }, ranked.Take(2).OrderBy(i => i).ToArray());
        Assert.True(training[ranked[1]] > training[ranked[2]] + 1, $"{training[ranked[1]]} next to {training[ranked[2]]}");

        // Ordinary; off the second feature; off the third, which never varied in training; off both
        var rows = new Matrix<double>(new double[,] { { 0.1, 0, 5 }, { 0.1, 1, 5 }, { 0.1, 0, 6 }, { 0.1, 1, 4 } });
        Assert.Equal(new double[] { 1, -1, -1, -1 }, detector.Predict(rows).ToArray());
        var scores = detector.ScoreAnomalies(rows).ToArray();
        Assert.True(scores[2] > training.Max() && scores[3] > training.Max());

        var single = new XGBODDetector<float>(contamination: 0.05);
        var singleTable = new Matrix<float>(x.Rows, x.Columns);
        var singleRows = new Matrix<float>(rows.Rows, rows.Columns);
        for (int i = 0; i < x.Rows; i++) for (int j = 0; j < x.Columns; j++) singleTable[i, j] = (float)x[i, j];
        for (int i = 0; i < rows.Rows; i++) for (int j = 0; j < rows.Columns; j++) singleRows[i, j] = (float)rows[i, j];
        single.Fit(singleTable);
        Assert.Equal(new float[] { 1, -1, -1, -1 }, single.Predict(singleRows).ToArray());

        var opened = new XGBODDetector<double>();
        opened.Deserialize(detector.Serialize());
        Assert.Equal(scores, opened.ScoreAnomalies(rows).ToArray());
        var copy = Assert.IsType<XGBODDetector<double>>(detector.DeepCopy());
        Assert.Equal(scores, copy.ScoreAnomalies(rows).ToArray());

        // The detector itself still reports the largest finite number
        var fences = new IQRDetector<double>();
        fences.Fit(x);
        Assert.Equal(new[] { Largest, Largest, Largest }, fences.ScoreAnomalies(rows).ToArray().Skip(1).ToArray());
    }

    /// <summary>
    /// The base detectors of earlier versions had more values in the parameter vector, and XGBOD had no limits. Such a file is
    /// read by the names of its entries.
    /// </summary>
    [Theory]
    [InlineData("LSCP")]
    [InlineData("Averaging")]
    [InlineData("Maximum")]
    [InlineData("SUOD")]
    [InlineData("FeatureBagging")]
    [InlineData("XGBOD")]
    public void FileOfAnEarlierVersion_KeepsItsAnswers(string name)
    {
        var fitted = Create<double>(name);
        fitted.Fit(Table(mostlyConstant: false));
        var rows = new Matrix<double>(new double[,] { { 0.1, 0.2, 5 }, { 0.9, -3, 5 } });
        byte[] earlier = AsEarlierVersion(fitted.Serialize(), limits: name == "XGBOD");

        var fresh = Create<double>(name);
        fresh.Deserialize(earlier);
        // Nothing of an earlier fit may remain, such as its limits
        var opened = Create<double>(name);
        opened.Fit(Table(mostlyConstant: name == "XGBOD", count: 30));
        opened.Deserialize(earlier);
        var again = Create<double>(name);
        again.Deserialize(opened.Serialize());

        foreach (var loaded in new[] { fresh, opened, again })
        {
            Assert.Equal(fitted.ScoreAnomalies(rows).ToArray(), loaded.ScoreAnomalies(rows).ToArray());
            Assert.Equal(fitted.Predict(rows).ToArray(), loaded.Predict(rows).ToArray());
        }
    }

    /// <summary>
    /// The version without limits combined every finite score as it was, also one above the limit of today. Its files give
    /// those answers, because their threshold was set for them.
    /// </summary>
    [Fact]
    public void XGBODFileWithoutLimits_CombinesLargeFiniteScoresAsBefore()
    {
        var fitted = new XGBODDetector<float>(contamination: 0.05);
        fitted.Fit(ToSingle(Table(mostlyConstant: false)));
        var loaded = new XGBODDetector<float>();
        loaded.Deserialize(AsEarlierVersion(fitted.Serialize(), limits: true));
        var rows = ToSingle(new Matrix<double>(new double[,] { { 0.1, 0.2, 5 }, { 1e18, 0.2, 5 } }));

        TField Field<TField>(string name) => Assert.IsAssignableFrom<TField>(typeof(XGBODDetector<float>)
            .GetField(name, System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)?.GetValue(loaded));
        var detectors = Field<System.Collections.IEnumerable>("_baseDetectors").Cast<AnomalyDetectorBase<float>>()
            .Select(detector => detector.ScoreAnomalies(rows).ToArray()).ToList();
        Assert.Contains(detectors, scores => scores[1] > 1.9e16f && !float.IsInfinity(scores[1]));
        var (mean, std, weights) = (Field<Vector<float>>("_featureMean"), Field<Vector<float>>("_featureStd"), Field<Vector<float>>("_weights"));
        var answers = loaded.ScoreAnomalies(rows).ToArray();
        for (int row = 0; row < rows.Rows; row++)
        {
            double expected = 0;
            for (int f = 0; f < weights.Length; f++)
            {
                double value = f < rows.Columns ? rows[row, f] : detectors[f - rows.Columns][row];
                expected += weights[f] * ((value - mean[f]) / std[f]);
            }

            Assert.InRange(answers[row], expected - 1e-3 * Math.Abs(expected) - 1e-3, expected + 1e-3 * Math.Abs(expected) + 1e-3);
        }
    }

    private static Matrix<float> ToSingle(Matrix<double> table)
    {
        var single = new Matrix<float>(table.Rows, table.Columns);
        for (int i = 0; i < table.Rows; i++)
            for (int j = 0; j < table.Columns; j++) single[i, j] = (float)table[i, j];
        return single;
    }

    // The file as an earlier version wrote it: a longer parameter vector, no limits, and XGBOD's scoring version 1 or none
    private static byte[] AsEarlierVersion(byte[] file, bool limits)
    {
        using var reader = new BinaryReader(new MemoryStream(file));
        using var output = new MemoryStream();
        using var writer = new BinaryWriter(output);
        writer.Write(reader.ReadInt32());
        writer.Write(reader.ReadString());
        int parameters = reader.ReadInt32();
        writer.Write(parameters + 5);
        writer.Write(reader.ReadBytes(sizeof(double) * parameters));
        writer.Write(new byte[sizeof(double) * 5]);

        int entries = reader.ReadInt32();
        writer.Write(entries);
        // Earlier versions saved this flag of the base class, which must not affect how the file is read
        writer.Write("AnomalyDetectorBase._skipsParameters");
        writer.Write(1);
        writer.Write(false);
        int dropped = 0;
        for (int i = 0; i < entries; i++)
        {
            string entry = reader.ReadString();
            byte[] content = reader.ReadBytes(reader.ReadInt32());
            bool version = entry.EndsWith("$scoringVersion", StringComparison.Ordinal);
            if (limits ? entry == "XGBODDetector._scoreLimits" : version)
            {
                dropped++;
                continue;
            }

            if (version) content = BitConverter.GetBytes(1);
            writer.Write(entry);
            writer.Write(content.Length);
            writer.Write(content);
        }

        Assert.Equal(1, dropped);
        writer.Write(reader.ReadBytes((int)(reader.BaseStream.Length - reader.BaseStream.Position)));
        writer.Flush();
        return output.ToArray();
    }

    private static AnomalyDetectorBase<T> Create<T>(string name) => name switch
    {
        "LSCP" => new LSCPDetector<T>(),
        "Averaging" => new AveragingDetector<T>(),
        "Maximum" => new MaximumDetector<T>(),
        "SUOD" => new SUODDetector<T>(),
        "FeatureBagging" => new FeatureBaggingDetector<T>(),
        _ => new XGBODDetector<T>(),
    };

    /// <summary>
    /// Fifteen equal rows give the local outlier factor of the others a size whose squares no longer fit in single precision:
    /// the far row was not a number and passed as normal.
    /// </summary>
    [Theory]
    [InlineData("LSCP")]
    [InlineData("Averaging")]
    [InlineData("Maximum")]
    [InlineData("SUOD")]
    [InlineData("FeatureBagging")]
    [InlineData("XGBOD")]
    public void HugeScores_GiveFiniteCombinedScores(string name)
    {
        var detector = Create<float>(name);
        var x = new Matrix<float>(30, 2);
        for (int i = 15; i < 30; i++)
        {
            x[i, 0] = 1e12f * i;
            x[i, 1] = 1e12f * (i * i % 7);
        }

        detector.Fit(x);
        var rows = new Matrix<float>(new float[,] { { 0, 0 }, { 1e30f, 0 } });
        var scores = detector.ScoreAnomalies(rows).ToArray();
        Assert.All(scores, score => Assert.False(float.IsNaN(score) || float.IsInfinity(score)));
        Assert.Equal(new float[] { 1, -1 }, detector.Predict(rows).ToArray());
    }

    private static Matrix<double> Table(bool mostlyConstant, int count = 40)
    {
        var x = new Matrix<double>(count, 3);
        for (int i = 0; i < x.Rows; i++)
        {
            x[i, 0] = Math.Sin(0.7 * i);
            x[i, 1] = mostlyConstant ? (i is 7 or 23 ? 1 : 0) : Math.Cos(1.3 * i);
            x[i, 2] = 5;
        }

        return x;
    }
}
