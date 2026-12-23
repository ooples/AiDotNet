using AiDotNet.AnomalyDetection;
using AiDotNet.AnomalyDetection.TimeSeries;
using AiDotNet.LinearAlgebra;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.IntegrationTests.AnomalyDetection;

/// <summary>
/// Integration tests for time series anomaly detection classes.
/// Verifies that each detector correctly identifies anomaly spikes in time series data.
/// </summary>
public class TimeSeriesAnomalyDetectionTests
{
    private const int AnomalyIndex = 25; // Spike injected at this position

    /// <summary>
    /// Creates a time series matrix (Nx1) with a sinusoidal pattern and one clear anomaly spike.
    /// Values range from ~8 to ~12, with a spike of 100.0 at index 25.
    /// </summary>
    private static Matrix<double> CreateTimeSeriesData()
    {
        int n = 50;
        var data = new double[n, 1];
        for (int i = 0; i < n; i++)
        {
            data[i, 0] = 10.0 + 2.0 * Math.Sin(2.0 * Math.PI * i / 12.0);
        }

        // Inject anomaly - value of 100 when normal range is [8, 12]
        data[AnomalyIndex, 0] = 100.0;

        return new Matrix<double>(data);
    }

    private static void AssertOutlierScoresHighest(Vector<double> scores, int outlierIdx)
    {
        double outlierScore = scores[outlierIdx];
        for (int i = 0; i < scores.Length; i++)
        {
            if (i == outlierIdx) continue;
            Assert.True(outlierScore > scores[i],
                $"Anomaly score ({outlierScore:F4}) at index {outlierIdx} should be higher than " +
                $"normal score ({scores[i]:F4}) at index {i}");
        }
    }

    private static void AssertPredictClassifiesCorrectly(Vector<double> predictions, int outlierIdx)
    {
        // Anomaly spike should be classified as anomaly (-1)
        Assert.Equal(-1.0, predictions[outlierIdx]);

        // Most normal points should be classified as normal (1)
        int normalCount = 0;
        int inlierCount = 0;
        for (int i = 0; i < predictions.Length; i++)
        {
            if (i == outlierIdx) continue;
            inlierCount++;
            if (predictions[i] == 1.0) normalCount++;
        }

        Assert.True(normalCount >= inlierCount * 0.8,
            $"Expected at least {inlierCount * 0.8} normal points classified correctly, got {normalCount}/{inlierCount}");
    }

    private static TValue PrivateField<TValue>(object target, string name)
    {
        for (var type = target.GetType(); type is not null; type = type.BaseType)
        {
            var field = type.GetField(name, System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic);
            if (field is not null) return (TValue)field.GetValue(target)!;
        }

        throw new InvalidOperationException($"{target.GetType().Name} has no field {name}.");
    }

    // A versioned checkpoint round-trips; the same checkpoint with its scoring-version entry removed (what a
    // checkpoint saved before the version was recorded looks like) is refused, and leaves the target unfitted.
    private static void AssertUnversionedCheckpointIsRefused(
        AnomalyDetectorBase<double> fitted, Func<AnomalyDetectorBase<double>> fresh, Matrix<double> data)
    {
        byte[] payload = fitted.Serialize();
        var restored = fresh();
        restored.Deserialize(payload);
        Assert.Equal(fitted.Predict(data).ToArray(), restored.Predict(data).ToArray());

        var legacy = fresh();
        var ex = Assert.Throws<System.IO.InvalidDataException>(() => legacy.Deserialize(WithoutStateEntry(payload, "AnomalyDetectorBase.$scoringVersion")));
        Assert.Contains("Refit", ex.Message);
        Assert.False(legacy.IsFitted);
    }

    // Rewrites a ModelBase payload (magic, type, parameter count, parameters, name-framed state block) without one
    // state entry.
    private static byte[] WithoutStateEntry(byte[] payload, string entryName)
    {
        using var reader = new System.IO.BinaryReader(new System.IO.MemoryStream(payload));
        using var buffer = new System.IO.MemoryStream();
        using var writer = new System.IO.BinaryWriter(buffer);
        writer.Write(reader.ReadInt32());
        writer.Write(reader.ReadString());
        int count = reader.ReadInt32();
        writer.Write(count);
        for (int i = 0; i < count; i++) writer.Write(reader.ReadDouble());
        int entries = reader.ReadInt32();
        var kept = new List<(string Name, byte[] Bytes)>();
        for (int i = 0; i < entries; i++)
        {
            string name = reader.ReadString();
            byte[] bytes = reader.ReadBytes(reader.ReadInt32());
            if (name != entryName) kept.Add((name, bytes));
        }

        Assert.Equal(entries - 1, kept.Count);
        writer.Write(kept.Count);
        foreach (var (name, bytes) in kept)
        {
            writer.Write(name);
            writer.Write(bytes.Length);
            writer.Write(bytes);
        }

        writer.Flush();
        return buffer.ToArray();
    }

    #region MovingAverageDetector Tests

    [Fact(Timeout = 120000)]
    public async Task MovingAverage_Construction_NotFittedByDefault()
    {
        var detector = new MovingAverageDetector<double>();
        Assert.False(detector.IsFitted);
    }

    [Fact(Timeout = 120000)]
    public async Task MovingAverage_OutlierGetsHighestScore()
    {
        var detector = new MovingAverageDetector<double>(windowSize: 5);
        var data = CreateTimeSeriesData();
        detector.Fit(data);
        Assert.True(detector.IsFitted);
        var scores = detector.ScoreAnomalies(data);
        Assert.Equal(data.Rows, scores.Length);
        AssertOutlierScoresHighest(scores, AnomalyIndex);
    }

    [Fact(Timeout = 120000)]
    public async Task MovingAverage_PredictClassifiesAnomalyCorrectly()
    {
        var detector = new MovingAverageDetector<double>(windowSize: 5);
        var data = CreateTimeSeriesData();
        detector.Fit(data);
        var predictions = detector.Predict(data);
        AssertPredictClassifiesCorrectly(predictions, AnomalyIndex);
    }

    #endregion

    #region ARIMADetector Tests

    [Fact(Timeout = 120000)]
    public async Task ARIMA_OutlierGetsHighestScore()
    {
        var detector = new ARIMADetector<double>(p: 1, d: 0, q: 0);
        var data = CreateTimeSeriesData();
        detector.Fit(data);
        var scores = detector.ScoreAnomalies(data);
        Assert.Equal(data.Rows, scores.Length);
        AssertOutlierScoresHighest(scores, AnomalyIndex);
    }

    [Fact(Timeout = 120000)]
    public async Task ARIMA_PredictClassifiesAnomalyCorrectly()
    {
        var detector = new ARIMADetector<double>(p: 1, d: 0, q: 0);
        var data = CreateTimeSeriesData();
        detector.Fit(data);
        var predictions = detector.Predict(data);
        AssertPredictClassifiesCorrectly(predictions, AnomalyIndex);
    }

    [Fact(Timeout = 120000)]
    public async Task ARIMA_MovingAverageFit_StaysInvertible_SoAPerturbationDiesAway()
    {
        // On [0, 1] the conditional sum of squares is lower outside the invertible region (theta near -1.06); a
        // coefficient there multiplies every later error by -theta, so a single perturbation grows until the
        // scores overflow.
        var detector = new ARIMADetector<double>(p: 0, d: 0, q: 1);
        detector.Fit(new Matrix<double>(new double[,] { { 0.0 }, { 1.0 } }));

        double theta = PrivateField<Vector<double>>(detector, "_maCoeffs")[0];
        Assert.True(Math.Abs(theta) < 1.0, $"MA coefficient {theta:R} is not invertible");

        double c = PrivateField<double>(detector, "_mean");
        int n = 16000;
        var x = new double[n, 1];
        for (int i = 0; i < n; i++) x[i, 0] = c;
        x[0, 0] = c + 1.0;
        var scores = detector.ScoreAnomalies(new Matrix<double>(x)).ToArray();

        Assert.Equal(n, scores.Length);
        for (int i = 0; i < n; i++)
        {
            Assert.True(!double.IsNaN(scores[i]) && !double.IsInfinity(scores[i]), $"score[{i}] = {scores[i]}");
            if (i > 0) Assert.True(scores[i] <= scores[0] * (1 + 1e-12), $"score[{i}] = {scores[i]:R} grew past the perturbation's {scores[0]:R}");
        }
    }

    [Fact(Timeout = 120000)]
    public async Task ARIMA_HugeOrders_AreRefusedBeforeFitting()
    {
        // ARIMA(0,0,5000) on 10,000 rows: a 5001-parameter search, each gradient 10,000 residual passes over
        // 10,000 rows and 5,000 lags, and a 400 MB Jacobian. Refused at once instead of running for hours.
        var detector = new ARIMADetector<double>(p: 0, d: 0, q: 5000);
        var x = new double[10000, 1];
        for (int i = 0; i < x.GetLength(0); i++) x[i, 0] = Math.Sin(0.3 * i) + 0.01 * i;
        var watch = System.Diagnostics.Stopwatch.StartNew();
        var ex = Assert.Throws<ArgumentException>(() => detector.Fit(new Matrix<double>(x)));
        Assert.True(watch.Elapsed < TimeSpan.FromSeconds(10), $"refusal took {watch.Elapsed}");
        Assert.Contains("too large to fit", ex.Message);
        Assert.False(detector.IsFitted);
    }

    [Fact(Timeout = 120000)]
    public async Task ARIMA_RealisticOrders_StillFit()
    {
        var detector = new ARIMADetector<double>(p: 5, d: 1, q: 5);
        var x = new double[2000, 1];
        for (int i = 0; i < x.GetLength(0); i++) x[i, 0] = 10 + 2 * Math.Sin(2 * Math.PI * i / 12.0) + Math.Sin(1.7 * i) * 0.3;
        detector.Fit(new Matrix<double>(x));
        Assert.True(detector.IsFitted);
        Assert.Equal(2000, detector.ScoreAnomalies(new Matrix<double>(x)).Length);
    }

    [Fact(Timeout = 120000)]
    public async Task ARIMA_CheckpointWithoutScoringVersion_IsRefusedWithARefitMessage()
    {
        var detector = new ARIMADetector<double>(p: 1, d: 0, q: 1);
        var data = CreateTimeSeriesData();
        detector.Fit(data);
        AssertUnversionedCheckpointIsRefused(detector, () => new ARIMADetector<double>(p: 1, d: 0, q: 1), data);
    }

    #endregion

    #region STLDetector Tests

    [Fact(Timeout = 120000)]
    public async Task STL_OutlierGetsHighestScore()
    {
        var detector = new STLDetector<double>(seasonLength: 12);
        var data = CreateTimeSeriesData();
        detector.Fit(data);
        var scores = detector.ScoreAnomalies(data);
        Assert.Equal(data.Rows, scores.Length);
        AssertOutlierScoresHighest(scores, AnomalyIndex);
    }

    [Fact(Timeout = 120000)]
    public async Task STL_PredictClassifiesAnomalyCorrectly()
    {
        var detector = new STLDetector<double>(seasonLength: 12);
        var data = CreateTimeSeriesData();
        detector.Fit(data);
        var predictions = detector.Predict(data);
        AssertPredictClassifiesCorrectly(predictions, AnomalyIndex);
    }

    #endregion

    #region MatrixProfileDetector Tests

    [Fact(Timeout = 120000)]
    public async Task MatrixProfile_OutlierGetsHighestScore()
    {
        var detector = new MatrixProfileDetector<double>(subsequenceLength: 5);
        var data = CreateTimeSeriesData();
        detector.Fit(data);
        var scores = detector.ScoreAnomalies(data);
        Assert.Equal(data.Rows, scores.Length);
        AssertOutlierScoresHighest(scores, AnomalyIndex);
    }

    [Fact(Timeout = 120000)]
    public async Task MatrixProfile_PredictClassifiesAnomalyCorrectly()
    {
        var detector = new MatrixProfileDetector<double>(subsequenceLength: 5);
        var data = CreateTimeSeriesData();
        detector.Fit(data);
        var predictions = detector.Predict(data);
        AssertPredictClassifiesCorrectly(predictions, AnomalyIndex);
    }

    #endregion

    #region SpectralResidualDetector Tests

    [Fact(Timeout = 120000)]
    public async Task SpectralResidual_OutlierGetsHighestScore()
    {
        var detector = new SpectralResidualDetector<double>();
        var data = CreateTimeSeriesData();
        detector.Fit(data);
        var scores = detector.ScoreAnomalies(data);
        Assert.Equal(data.Rows, scores.Length);
        AssertOutlierScoresHighest(scores, AnomalyIndex);
    }

    [Fact(Timeout = 120000)]
    public async Task SpectralResidual_PredictClassifiesAnomalyCorrectly()
    {
        var detector = new SpectralResidualDetector<double>();
        var data = CreateTimeSeriesData();
        detector.Fit(data);
        var predictions = detector.Predict(data);
        AssertPredictClassifiesCorrectly(predictions, AnomalyIndex);
    }

    [Fact(Timeout = 120000)]
    public async Task SpectralResidual_CheckpointWithoutScoringVersion_IsRefusedWithARefitMessage()
    {
        // A checkpoint saved before the saliency algorithm changed holds a threshold calibrated on the old scores;
        // loading it must not pair that threshold with the new saliency.
        var detector = new SpectralResidualDetector<double>(windowSize: 1);
        var data = CreateTimeSeriesData();
        detector.Fit(data);
        AssertUnversionedCheckpointIsRefused(detector, () => new SpectralResidualDetector<double>(windowSize: 1), data);
    }

    #endregion

    #region SeasonalHybridESDDetector Tests

    [Fact(Timeout = 120000)]
    public async Task SeasonalHybridESD_OutlierGetsHighestScore()
    {
        var detector = new SeasonalHybridESDDetector<double>(seasonLength: 12);
        var data = CreateTimeSeriesData();
        detector.Fit(data);
        var scores = detector.ScoreAnomalies(data);
        Assert.Equal(data.Rows, scores.Length);
        AssertOutlierScoresHighest(scores, AnomalyIndex);
    }

    [Fact(Timeout = 120000)]
    public async Task SeasonalHybridESD_PredictClassifiesAnomalyCorrectly()
    {
        var detector = new SeasonalHybridESDDetector<double>(seasonLength: 12);
        var data = CreateTimeSeriesData();
        detector.Fit(data);
        var predictions = detector.Predict(data);
        AssertPredictClassifiesCorrectly(predictions, AnomalyIndex);
    }

    [Fact(Timeout = 120000)]
    public async Task SeasonalHybridESD_Contamination_CapsTheAnomaliesTheTestMayFlag()
    {
        // Five large spikes on a period-7 series with small irregular noise. The contamination is the ESD's
        // max_anoms share: 0.02 of 100 rows lets it flag at most 2, 0.1 lets it find all 5, and an explicit
        // maxAnomalies takes precedence.
        int n = 100;
        var x = new double[n, 1];
        for (int i = 0; i < n; i++) x[i, 0] = 10 + 3 * Math.Sin(2 * Math.PI * i / 7.0) + 0.2 * Math.Sin(1.7 * i * i);
        foreach (int spike in new[] { 11, 30, 52, 71, 90 }) x[spike, 0] += 25;
        var data = new Matrix<double>(x);

        var capped = new SeasonalHybridESDDetector<double>(seasonLength: 7, contamination: 0.02);
        capped.Fit(data);
        var wide = new SeasonalHybridESDDetector<double>(seasonLength: 7, contamination: 0.1);
        wide.Fit(data);
        var explicitCap = new SeasonalHybridESDDetector<double>(seasonLength: 7, maxAnomalies: 3, contamination: 0.02);
        explicitCap.Fit(data);

        Assert.Equal(2, capped.AnomalyCount);
        Assert.Equal(5, wide.AnomalyCount);
        Assert.Equal(3, explicitCap.AnomalyCount);
        Assert.Equal(2, capped.Predict(data).ToArray().Count(v => v == -1.0));
        Assert.Equal(5, wide.Predict(data).ToArray().Count(v => v == -1.0));
    }

    #endregion

    #region LSTMDetector Tests

    [Fact(Timeout = 120000)]
    public async Task LSTM_OutlierGetsHighestScore()
    {
        var detector = new LSTMDetector<double>(seqLength: 5, epochs: 5);
        var data = CreateTimeSeriesData();
        detector.Fit(data);
        var scores = detector.ScoreAnomalies(data);
        Assert.Equal(data.Rows, scores.Length);
        AssertOutlierScoresHighest(scores, AnomalyIndex);
    }

    [Fact(Timeout = 120000)]
    public async Task LSTM_PredictClassifiesAnomalyCorrectly()
    {
        var detector = new LSTMDetector<double>(seqLength: 5, epochs: 5);
        var data = CreateTimeSeriesData();
        detector.Fit(data);
        var predictions = detector.Predict(data);
        AssertPredictClassifiesCorrectly(predictions, AnomalyIndex);
    }

    #endregion

    #region NBEATSDetector Tests

    [Fact(Timeout = 120000)]
    public async Task NBEATS_OutlierGetsHighestScore()
    {
        var detector = new NBEATSDetector<double>(epochs: 5);
        var data = CreateTimeSeriesData();
        detector.Fit(data);
        var scores = detector.ScoreAnomalies(data);
        Assert.Equal(data.Rows, scores.Length);
        AssertOutlierScoresHighest(scores, AnomalyIndex);
    }

    [Fact(Timeout = 120000)]
    public async Task NBEATS_PredictClassifiesAnomalyCorrectly()
    {
        var detector = new NBEATSDetector<double>(epochs: 5);
        var data = CreateTimeSeriesData();
        detector.Fit(data);
        var predictions = detector.Predict(data);
        AssertPredictClassifiesCorrectly(predictions, AnomalyIndex);
    }

    #endregion

    #region AnomalyTransformerDetector Tests

    // PyOD's version finds this spike with all of 8 random seeds in PyTorch. The paper's, the default, ranks it first with only 6 of
    // 8 on so short a series, so it is compared with its reference over seeds in AnomalyTransformerDetectorPaperTests instead.
    private static AnomalyTransformerDetector<double> SpikeFindingTransformer()
        => new(64, 4, 10, 5, variant: AiDotNet.Enums.AnomalyTransformerVariant.PyOD, numLayers: 1);

    [Fact(Timeout = 120000)]
    public async Task AnomalyTransformer_OutlierGetsHighestScore()
    {
        var detector = SpikeFindingTransformer();
        var data = CreateTimeSeriesData();
        detector.Fit(data);
        var scores = detector.ScoreAnomalies(data);
        Assert.Equal(data.Rows, scores.Length);
        AssertOutlierScoresHighest(scores, AnomalyIndex);
    }

    [Fact(Timeout = 120000)]
    public async Task AnomalyTransformer_PredictClassifiesAnomalyCorrectly()
    {
        var detector = SpikeFindingTransformer();
        var data = CreateTimeSeriesData();
        detector.Fit(data);
        var predictions = detector.Predict(data);
        AssertPredictClassifiesCorrectly(predictions, AnomalyIndex);
    }

    #endregion

    #region Cross-Detector Tests

    [Fact(Timeout = 120000)]
    public async Task AllTimeSeriesDetectors_PredictBeforeFit_Throws()
    {
        var detectors = new AnomalyDetectorBase<double>[]
        {
            new MovingAverageDetector<double>(),
            new ARIMADetector<double>(),
            new STLDetector<double>(),
            new MatrixProfileDetector<double>(),
            new SpectralResidualDetector<double>(),
            new SeasonalHybridESDDetector<double>(),
            new LSTMDetector<double>(),
            new NBEATSDetector<double>(),
            new AnomalyTransformerDetector<double>(),
        };

        var data = CreateTimeSeriesData();
        foreach (var detector in detectors)
        {
            Assert.Throws<InvalidOperationException>(() => detector.Predict(data));
        }
    }

    #endregion
}
