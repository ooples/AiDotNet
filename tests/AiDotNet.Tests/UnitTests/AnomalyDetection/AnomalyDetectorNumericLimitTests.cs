using AiDotNet.AnomalyDetection;
using AiDotNet.AnomalyDetection.AngleBased;
using AiDotNet.AnomalyDetection.ClusterBased;
using AiDotNet.AnomalyDetection.DistanceBased;
using AiDotNet.AnomalyDetection.Linear;
using AiDotNet.AnomalyDetection.Probabilistic;
using AiDotNet.AnomalyDetection.Statistical;
using AiDotNet.AnomalyDetection.TimeSeries;
using AiDotNet.Enums;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models.Options;
using AiDotNet.Tests.IntegrationTests.ScikitLearnParity;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>
/// Data at the edges of the numeric types: identical rows, very large or shifted values, and types with few digits or a small
/// range. Every detector has to give a finite score or a clear error there.
/// </summary>
public class AnomalyDetectorNumericLimitTests
{
    private static Matrix<double> Column(params double[] values)
    {
        var x = new Matrix<double>(values.Length, 1);
        for (int i = 0; i < values.Length; i++) x[i, 0] = values[i];
        return x;
    }

    public static TheoryData<string, double> InvalidSettings()
    {
        var data = new TheoryData<string, double>();
        foreach (string name in new[] { "zscore", "iqr", "mad", "madScale", "hampel", "hampelScale", "loop" })
        {
            data.Add(name, double.NaN);
            data.Add(name, double.PositiveInfinity);
            data.Add(name, 0.0);
        }

        foreach (string name in new[] { "chi2", "dixon", "gesd", "grubbs", "sesd", "low", "high" }) data.Add(name, double.NaN);
        return data;
    }

    /// <summary>NaN fails every comparison, so it passed the old checks and gave a threshold that flags nothing.</summary>
    [Theory(Timeout = 120000)]
    [MemberData(nameof(InvalidSettings))]
    public async Task InvalidSetting_IsRefused(string name, double value)
    {
        await Task.Yield();
        Assert.Throws<ArgumentOutOfRangeException>(() =>
        {
            object detector = name switch
            {
                "zscore" => new ZScoreDetector<double>(value),
                "iqr" => new IQRDetector<double>(value),
                "mad" => new MADDetector<double>(value),
                "madScale" => new MADDetector<double>(scaleFactor: value),
                "hampel" => new HampelDetector<double>(threshold: value),
                "hampelScale" => new HampelDetector<double>(scaleFactor: value),
                "loop" => new LoOPDetector<double>(lambda: value),
                "chi2" => new ChiSquareDetector<double>(value),
                "dixon" => new DixonQTestDetector<double>(value),
                "gesd" => new GESDDetector<double>(alpha: value),
                "grubbs" => new GrubbsTestDetector<double>(value),
                "sesd" => new SeasonalHybridESDDetector<double>(alpha: value),
                "low" => new PercentileDetector<double>(lowPercentile: value),
                "high" => new PercentileDetector<double>(highPercentile: value),
                _ => throw new InvalidOperationException(name),
            };
            GC.KeepAlive(detector);
        });
    }

    /// <summary>The largest decimal is 2^96 as a double, which decimal cannot hold: the old clamp to it overflowed.</summary>
    [Fact(Timeout = 120000)]
    public async Task Bounded_ReachesTheLimitsOfEveryType()
    {
        await Task.Yield();
        Assert.Equal(decimal.MaxValue, AnomalyTensorOps.Bounded<decimal>(double.PositiveInfinity));
        Assert.Equal(decimal.MinValue, AnomalyTensorOps.Bounded<decimal>(-1e40));
        Assert.Equal(decimal.MaxValue, AnomalyTensorOps.Bounded<decimal>((double)decimal.MaxValue));
        Assert.Equal(float.MaxValue, AnomalyTensorOps.Bounded<float>(1e300));
        Assert.Equal(double.MaxValue, AnomalyTensorOps.Bounded<double>(double.PositiveInfinity));
        Assert.Equal(1.5m, AnomalyTensorOps.Bounded<decimal>(1.5));
    }

    [Theory(Timeout = 120000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task AngleBased_DecimalWithIdenticalRows_GivesAThreshold(bool fast)
    {
        await Task.Yield();
        var x = new Matrix<decimal>(12, 2);
        for (int i = 6; i < 12; i++)
        {
            x[i, 0] = i;
            x[i, 1] = i * i % 7;
        }

        AnomalyDetectorBase<decimal> detector = fast ? new FastABODDetector<decimal>(3) : new ABODDetector<decimal>();
        detector.Fit(x);
        Assert.True(detector.IsFitted);
        Assert.Equal(12, detector.Predict(x).Length);
    }

    /// <summary>Six equal rows have distance 0 to each other, so the estimated epsilon is 0 and the scores were 0 / 0.</summary>
    [Fact(Timeout = 120000)]
    public async Task DBSCAN_IdenticalRows_FlagsOnlyOtherRows()
    {
        await Task.Yield();
        var detector = new DBSCANDetector<double>();
        detector.Fit(Column(3, 3, 3, 3, 3, 3));
        var query = Column(3, 3.5, 1000);

        Assert.Equal(new[] { 0.0, double.MaxValue, double.MaxValue }, detector.ScoreAnomalies(query).ToArray());
        Assert.Equal(new[] { 1.0, -1.0, -1.0 }, detector.Predict(query).ToArray());
    }

    /// <summary>Rows 0.25 from their center score 1 wherever the cluster lies. Far from zero they scored 0.25.</summary>
    [Theory(Timeout = 120000)]
    [InlineData(0.0)]
    [InlineData(1e12)]
    public async Task LDCOF_ScoresDoNotDependOnTheOffset(double offset)
    {
        await Task.Yield();
        var x = new Matrix<double>(10, 1);
        for (int i = 0; i < 10; i++) x[i, 0] = offset + (i % 2 == 0 ? 0.25 : -0.25);
        var detector = new LDCOFDetector<double>(new LDCOFDetectorOptions { NumClusters = 1 });
        detector.Fit(x);
        Assert.All(detector.ScoreAnomalies(x).ToArray(), score => Assert.Equal(1.0, score, 1e-9));
    }

    /// <summary>
    /// The side of the longer tail does not depend on the scale. The cubes of 1e110 overflow and those of 1e-110 vanish; the
    /// factors are powers of 2, so all scores must be equal bit for bit.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(365)]
    [InlineData(-365)]
    public async Task EmpiricalTails_ScoresDoNotDependOnTheScale(int exponent)
    {
        await Task.Yield();
        double[] values = { 1, 2, 3, 4, 50, 1.5, 2.5, 3.5 };
        foreach (double sign in new[] { 1.0, -1.0 })
        {
            var x = Column(values.Select(v => sign * v).ToArray());
            var scaled = Column(values.Select(v => sign * v * Math.Pow(2.0, exponent)).ToArray());
            foreach (var create in new Func<AnomalyDetectorBase<double>>[] { () => new COPODDetector<double>(), () => new ECODDetector<double>() })
            {
                var expected = create();
                var actual = create();
                expected.Fit(x);
                actual.Fit(scaled);
                Assert.Equal(expected.ScoreAnomalies(x).ToArray(), actual.ScoreAnomalies(scaled).ToArray());
            }
        }
    }

    /// <summary>The mean of these floats, 16777217, is stored as 16777216. The fit has to subtract what the scoring subtracts.</summary>
    [Fact(Timeout = 120000)]
    public async Task RobustPCA_Float_TrainsOnTheStoredCenter()
    {
        await Task.Yield();
        var x = new Matrix<float>(20, 2);
        var shifted = new Matrix<float>(20, 2);
        for (int i = 0; i < 20; i++)
        {
            shifted[i, 0] = i % 2 == 0 ? 0f : 2f;
            shifted[i, 1] = i % 4 < 2 ? -1f : 1f;
            x[i, 0] = 16777216f + shifted[i, 0];
            x[i, 1] = shifted[i, 1];
        }

        var centered = new RobustPCADetector<float>(center: true);
        var plain = new RobustPCADetector<float>(center: false);
        centered.Fit(x);
        plain.Fit(shifted);
        Assert.Equal(plain.Threshold, centered.Threshold);
        Assert.Equal(plain.ScoreAnomalies(shifted).ToArray(), centered.ScoreAnomalies(x).ToArray());
    }

    /// <summary>numpy.histogram refuses this range too: "Too many bins for data range". Two of the edges would be equal.</summary>
    [Fact(Timeout = 120000)]
    public async Task HBOS_RangeOfTwoRoundings_IsRefused()
    {
        await Task.Yield();
        var x = Column(1.9999999999999998, 2.0000000000000004, 1.9999999999999998, 2.0000000000000004);
        Assert.Throws<ArgumentException>(() => new HBOSDetector<double>(nBins: 3).Fit(x));
    }

    /// <summary>The sum of the two middle distances, 5e38, is beyond a float; their mean is not.</summary>
    [Fact(Timeout = 120000)]
    public async Task KNN_MedianOfLargeFloats_DoesNotOverflow()
    {
        await Task.Yield();
        var x = new Matrix<float>(3, 1);
        x[1, 0] = 2e38f;
        x[2, 0] = 3e38f;
        var detector = new KNNDetector<float>(2, method: KNNScoreMethod.Median);
        detector.Fit(x);
        var scores = detector.TrainingScores ?? throw new InvalidOperationException("No training scores.");
        Assert.Equal(1.0, scores[0] / 2.5e38, 1e-6);
        Assert.Equal(1.0, scores[1] / 1.5e38, 1e-6);
        Assert.Equal(1.0, scores[2] / 2e38, 1e-6);
    }

    /// <summary>
    /// Two-sided critical values at large alpha, from the double integral over the largest value and the range in SciPy with
    /// 4 times the panels (tail = P(largest) + P(smallest) - P(both)). Adding the two ends without the overlap gave 0.2454 and
    /// 0.1785 for n = 10.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(10, 0.05, 0.46559388431579407)]
    [InlineData(10, 0.1, 0.4118448599716231)]
    [InlineData(10, 0.5, 0.23497141343118244)]
    [InlineData(10, 0.8, 0.13603807251398337)]
    [InlineData(5, 0.5, 0.4053324224975796)]
    public async Task Dixon_CriticalValue_CountsBothEndsOnce(int n, double alpha, double expected)
    {
        await Task.Yield();
        Assert.Equal(expected, new DixonQTestDetector<double>(alpha).GetQCritical(n), 1e-10);
    }

    /// <summary>Large data is worked through in blocks. The counts are whole numbers, so the block size changes no bit.</summary>
    [Fact(Timeout = 120000)]
    public async Task LOCI_BlockSize_DoesNotChangeTheScores()
    {
        await Task.Yield();
        var x = ScikitLearnDefaultsParityTests.ReferenceDataset.Load("seeds.csv").TrainX;
        var query = new Matrix<double>(new[,] { { 17.0, 15.5, 0.87, 6.0, 3.6, 8.0, 5.5 }, { 30.0, 25.0, 0.9, 8.0, 5.0, 12.0, 8.0 } });
        foreach (bool allRadii in new[] { true, false })
        {
            var whole = new LOCIDetector<double>(allRadii: allRadii);
            whole.Fit(x);
            var expected = whole.ScoreAnomalies(query).ToArray();
            int held = LOCIDetector<double>.MaxHeldDistances;
            LOCIDetector<double>.MaxHeldDistances = x.Rows * 30;
            try
            {
                var blocks = new LOCIDetector<double>(allRadii: allRadii);
                blocks.Fit(x);
                Assert.Equal((whole.TrainingScores ?? throw new InvalidOperationException()).ToArray(),
                    (blocks.TrainingScores ?? throw new InvalidOperationException()).ToArray());
                Assert.Equal(expected, blocks.ScoreAnomalies(query).ToArray());
            }
            finally
            {
                LOCIDetector<double>.MaxHeldDistances = held;
            }
        }
    }

    /// <summary>
    /// With at least as many features as rows and every direction kept, each training row scores (n - 1)^2 / n: the scores
    /// are the diagonal of the projection onto the rows' own space, which is 1 - 1 / n, times n - 1.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task PCA_MoreFeaturesThanRows_ScoresEveryTrainingRowTheSame()
    {
        await Task.Yield();
        const int n = 30;
        var random = new Random(7);
        var x = new Matrix<double>(n, 40);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < 40; j++) x[i, j] = random.NextDouble();
        var detector = new PCADetector<double>();
        detector.Fit(x);
        double expected = (n - 1.0) * (n - 1.0) / n;
        Assert.Equal(expected, detector.Threshold, 1e-9);
        Assert.All(detector.ScoreAnomalies(x).ToArray(), score => Assert.Equal(expected, score, 1e-9));
    }

#if NET5_0_OR_GREATER
    /// <summary>1.000001 rounds to 1 in half precision, so outliers that the test removed early counted as normal.</summary>
    [Fact(Timeout = 120000)]
    public async Task GESD_Half_KeepsMaskedOutliers()
    {
        await Task.Yield();
        // Rosner's test finds rows 0 to 3; row 0 lies at 0.82 of the final cut-off
        var x = HalfColumn(-2, 8, 8, 8, 3, 0, 0, 3, 1, 1, 3, 3);
        var detector = new GESDDetector<Half>(maxOutliers: 4);
        detector.Fit(x);
        var labels = detector.TrainingLabels ?? throw new InvalidOperationException("No training labels.");
        Assert.Equal(new[] { 0, 1, 2, 3 }, Enumerable.Range(0, x.Rows).Where(i => (double)labels[i] < 0).ToArray());
    }

    /// <summary>The guard of 1e-10 is 0 in half precision, so the density of identical rows was infinite.</summary>
    [Fact(Timeout = 120000)]
    public async Task LOF_HalfWithIdenticalRows_GivesFiniteScores()
    {
        await Task.Yield();
        var x = HalfColumn(1, 1, 1, 1, 1, 1, 2, 3, 5, 9);
        var detector = new LocalOutlierFactor<Half>(3);
        detector.Fit(x);
        Assert.All(detector.ScoreAnomalies(x).ToArray(), score => Assert.True(Half.IsFinite(score)));
    }

    /// <summary>A row just outside epsilon must score above 1 in half precision too.</summary>
    [Fact(Timeout = 120000)]
    public async Task DBSCAN_Half_FlagsNoise()
    {
        await Task.Yield();
        // No row has two others within 0.5, so all of them are noise
        var x = HalfColumn(0, 1, 2, 3, 4);
        var detector = new DBSCANDetector<Half>(0.5, 3);
        detector.Fit(x);
        Assert.All(detector.Predict(x).ToArray(), label => Assert.Equal(-1.0, (double)label));
    }

    private static Matrix<Half> HalfColumn(params double[] values)
    {
        var x = new Matrix<Half>(values.Length, 1);
        for (int i = 0; i < values.Length; i++) x[i, 0] = (Half)values[i];
        return x;
    }
#endif
}
