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

        // The detector itself still reports the largest finite number
        var fences = new IQRDetector<double>();
        fences.Fit(x);
        Assert.Equal(new[] { Largest, Largest, Largest }, fences.ScoreAnomalies(rows).ToArray().Skip(1).ToArray());
    }

    [Fact]
    public void XGBOD_FileWithoutLimits_KeepsItsAnswers()
    {
        var fitted = new XGBODDetector<double>();
        fitted.Fit(Table(mostlyConstant: false));
        var rows = new Matrix<double>(new double[,] { { 0.1, 0.2, 5 }, { 0.9, -3, 5 } });

        // The reader skips an entry whose name it does not know. The new name has the same length, so the file stays valid.
        const string entry = "XGBODDetector._scoreLimits";
        var bytes = System.Text.Encoding.GetEncoding("iso-8859-1");
        // The limits are among the saved parameters as well, where that file has no values for them.
        var saved = new XGBODDetector<double>();
        saved.Deserialize(fitted.Serialize());
        typeof(XGBODDetector<double>).GetField("_scoreLimits", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!
            .SetValue(saved, new Vector<double>(0));
        string file = bytes.GetString(saved.Serialize());
        Assert.Contains(entry, file);
        byte[] earlier = bytes.GetBytes(file.Replace(entry, "XGBODDetector._otherEntry_"));

        // Opened by a detector whose own fit had limits
        var opened = new XGBODDetector<double>();
        opened.Fit(Table(mostlyConstant: true));
        opened.Deserialize(earlier);
        Assert.Equal(fitted.ScoreAnomalies(rows).ToArray(), opened.ScoreAnomalies(rows).ToArray());
        Assert.Equal(-1, opened.Predict(new Matrix<double>(new double[,] { { 0.1, 0.2, 6 } }))[0]);
    }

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
        AnomalyDetectorBase<float> detector = name switch
        {
            "LSCP" => new LSCPDetector<float>(),
            "Averaging" => new AveragingDetector<float>(),
            "Maximum" => new MaximumDetector<float>(),
            "SUOD" => new SUODDetector<float>(),
            "FeatureBagging" => new FeatureBaggingDetector<float>(),
            _ => new XGBODDetector<float>(),
        };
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

    private static Matrix<double> Table(bool mostlyConstant)
    {
        var x = new Matrix<double>(40, 3);
        for (int i = 0; i < x.Rows; i++)
        {
            x[i, 0] = Math.Sin(0.7 * i);
            x[i, 1] = mostlyConstant ? (i is 7 or 23 ? 1 : 0) : Math.Cos(1.3 * i);
            x[i, 2] = 5;
        }

        return x;
    }
}
