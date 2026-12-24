using AiDotNet.AnomalyDetection;
using AiDotNet.AnomalyDetection.ClusterBased;
using AiDotNet.AnomalyDetection.DistanceBased;
using AiDotNet.AnomalyDetection.Linear;
using AiDotNet.AnomalyDetection.Statistical;
using AiDotNet.AnomalyDetection.TimeSeries;
using AiDotNet.LinearAlgebra;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>Settings and data at the edges of the numeric types: a clear error or a usable score, never a silent NaN.</summary>
public class AnomalyDetectorNumericLimitTests
{
    public static TheoryData<string, double> InvalidSettings()
    {
        var data = new TheoryData<string, double>();
        foreach (string name in new[] { "iqr", "mad", "madScale", "hampel", "hampelScale", "loop" })
        {
            data.Add(name, double.NaN);
            data.Add(name, double.PositiveInfinity);
            data.Add(name, 0.0);
        }

        foreach (string name in new[] { "chi2", "grubbs", "sesd", "low", "high" }) data.Add(name, double.NaN);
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
                "iqr" => new IQRDetector<double>(value),
                "mad" => new MADDetector<double>(value),
                "madScale" => new MADDetector<double>(scaleFactor: value),
                "hampel" => new HampelDetector<double>(threshold: value),
                "hampelScale" => new HampelDetector<double>(scaleFactor: value),
                "loop" => new LoOPDetector<double>(lambda: value),
                "chi2" => new ChiSquareDetector<double>(value),
                "grubbs" => new GrubbsTestDetector<double>(value),
                "sesd" => new SeasonalHybridESDDetector<double>(alpha: value),
                "low" => new PercentileDetector<double>(lowPercentile: value),
                "high" => new PercentileDetector<double>(highPercentile: value),
                _ => throw new InvalidOperationException(name),
            };
            GC.KeepAlive(detector);
        });
    }

    /// <summary>A NaN training score, with either kind of threshold, would flag nothing without an error.</summary>
    [Theory(Timeout = 120000)]
    [InlineData(null)]
    [InlineData(0.1)]
    public async Task TrainingScoreThatIsNotANumber_IsRefused(double? contamination)
    {
        await Task.Yield();
        var detector = new FixedScores(contamination);
        var error = Assert.Throws<InvalidOperationException>(() => detector.Fit(new Matrix<double>(new[,] { { 1.0 }, { double.NaN }, { 2.0 } })));
        Assert.Contains("not a number", error.Message);
        Assert.False(detector.IsFitted);
        Assert.Null(detector.TrainingScores);

        detector.Fit(new Matrix<double>(new[,] { { 1.0 }, { 3.0 }, { 2.0 } }));
        Assert.True(detector.IsFitted);
    }

    /// <summary>A file saved with a NaN threshold loaded without an error and then never flagged a row.</summary>
    [Fact(Timeout = 120000)]
    public async Task FileWithAThresholdThatIsNotANumber_IsRefused()
    {
        await Task.Yield();
        var saved = new FixedScores(0.1);
        saved.Fit(new Matrix<double>(new[,] { { 1.0 }, { 3.0 }, { 2.0 } }));
        saved.BreakThreshold();
        var loaded = new FixedScores(0.1);
        var error = Assert.Throws<System.IO.InvalidDataException>(() => loaded.Deserialize(saved.Serialize()));
        Assert.Contains("Train the detector again", error.Message);
        Assert.False(loaded.IsFitted);
    }

    /// <summary>
    /// The offset of a constant column, with scikit-learn's support size. The oracle (1.10, the same for 12 random states):
    /// <code>
    /// X = np.array([[i%6-2.5, i//6-2.5+.25*(i%6), 2.] if i &lt; 36 else [30.+i, -20.-2*(i%5), 2.] for i in range(40)])
    /// e = EllipticEnvelope(assume_centered=True, contamination=.1, support_fraction=.9, random_state=0).fit(X)
    /// np.sqrt(e.mahalanobis([[0,0,2],[0,0,100],[3,1,2],[0,0,0]])); np.sqrt(-e.offset_)
    /// </code>
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task EllipticEnvelope_AssumeCenteredWithOutliers_MatchesScikitLearn()
    {
        await Task.Yield();
        var x = new Matrix<double>(40, 3);
        for (int i = 0; i < 40; i++)
        {
            x[i, 0] = i < 36 ? i % 6 - 2.5 : 30.0 + i;
            x[i, 1] = i < 36 ? i / 6 - 2.5 + 0.25 * (i % 6) : -20.0 - 2 * (i % 5);
            x[i, 2] = 2.0;
        }

        var detector = new EllipticEnvelopeDetector<double>(supportFraction: 0.9, contamination: 0.1, assumeCentered: true);
        detector.Fit(x);
        var scores = detector.ScoreAnomalies(new Matrix<double>(new[,] { { 0.0, 0, 2 }, { 0.0, 0, 100 }, { 3.0, 1, 2 }, { 0.0, 0, 0 } }));
        double[] expected = { 1.025385234556093, 51.26926172780465, 1.9578332252064634, 0.0 };
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], scores[i], 1e-9 * Math.Max(1.0, expected[i]));
        Assert.Equal(13.843726312778525, detector.Threshold, 1e-8);
        var labels = detector.Predict(x);
        Assert.Equal(new[] { 36, 37, 38, 39 }, Enumerable.Range(0, 40).Where(i => labels[i] == -1.0).ToArray());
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

    /// <summary>The number just above 1 was 1 again in half precision, so noise was not flagged.</summary>
    [Fact(Timeout = 120000)]
    public async Task DBSCAN_Half_FlagsNoise()
    {
        await Task.Yield();
        // Half cannot hold the ratio 10.0002 / 10, which rounds to 1
        var x = new Matrix<Half>(4, 2);
        x[3, 0] = (Half)30;
        var detector = new DBSCANDetector<Half>(10.0, 3);
        detector.Fit(x);
        var query = new Matrix<Half>(2, 2);
        query[0, 0] = (Half)10;
        query[1, 0] = (Half)10;
        query[1, 1] = (Half)0.0625;
        Assert.Equal(new[] { (Half)1, (Half)(-1) }, detector.Predict(query).ToArray());
    }

    // Scores a row by its first value, so a test decides what the scores are
    private sealed class FixedScores : AnomalyDetectorBase<double>
    {
        public FixedScores(double? contamination) : base(contamination, 42)
        {
        }

        private protected override bool HasOwnThreshold => true;

        private protected override double OwnThreshold => 2.5;

        public void BreakThreshold() => _threshold = double.NaN;

        public override void Fit(Matrix<double> X)
        {
            SetThresholdFromContamination(ScoreAnomalies(X));
            _isFitted = true;
        }

        public override Vector<double> ScoreAnomalies(Matrix<double> X) => X.GetColumn(0);
    }
}
