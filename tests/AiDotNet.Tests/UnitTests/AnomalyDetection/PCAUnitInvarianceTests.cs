using AiDotNet.AnomalyDetection.Linear;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.ScikitLearnParity;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>
/// Issue #2838: PCADetector mixed unitless and squared feature units, so multiplying every feature of UCI Seeds by 10
/// flipped 34 of 210 labels. The score is now the sum over the principal axes of the squared projection over the variance
/// along the axis (Shyu et al. 2003), of standardized columns, so even a different unit per column changes nothing.
/// </summary>
/// <remarks>Expected values: pca in scripts/reference-fixtures/anomaly_detectors.py on ReferenceData/seeds.csv.</remarks>
public class PCAUnitInvarianceTests
{
    [Fact(Timeout = 120000)]
    public async Task PCA_Seeds_ScoresAreUnitlessAndUnitChangeKeepsLabels()
    {
        await Task.Yield();
        var x = ScikitLearnDefaultsParityTests.ReferenceDataset.Load("seeds.csv").TrainX;
        var detector = new PCADetector<double>();
        detector.Fit(x);

        int[] rows = { 0, 7, 50, 100, 113, 150, 203, 209 };
        double[] expected =
        {
            4.6185432671259985, 3.4906579882441027, 3.577427821384373, 5.180447768012133,
            13.084901570526267, 4.041694380770854, 17.12586881977611, 3.367966810614619,
        };
        var scores = detector.ScoreAnomalies(x);
        for (int i = 0; i < rows.Length; i++)
        {
            Assert.True(Math.Abs(scores[rows[i]] - expected[i]) <= 1e-10 * expected[i],
                $"PCA row {rows[i]}: expected {expected[i]:R}, got {scores[rows[i]]:R}");
        }

        Assert.True(Math.Abs(detector.Threshold - 12.162282342879646) <= 1e-10 * 12.16, $"threshold {detector.Threshold:R}");
        var query = detector.ScoreAnomalies(new Matrix<double>(new[,] { { 17.0, 15.5, 0.87, 6.0, 3.6, 8.0, 5.5 } }));
        Assert.True(Math.Abs(query[0] - 29.353853720841226) <= 1e-10 * 29.35, $"query {query[0]:R}");

        // Another unit for every column: same scores, same labels
        var scaled = new Matrix<double>(x.Rows, x.Columns);
        for (int i = 0; i < x.Rows; i++)
        {
            for (int c = 0; c < x.Columns; c++)
            {
                scaled[i, c] = Math.Pow(10.0, c - 3) * x[i, c];
            }
        }

        var rescaled = new PCADetector<double>();
        rescaled.Fit(scaled);
        var scaledScores = rescaled.ScoreAnomalies(scaled);
        for (int i = 0; i < x.Rows; i++)
        {
            Assert.True(Math.Abs(scaledScores[i] - scores[i]) <= 1e-10 * scores[i], $"row {i}: {scores[i]:R} vs {scaledScores[i]:R}");
        }

        Assert.Equal(detector.Predict(x).ToArray(), rescaled.Predict(scaled).ToArray());
    }
}
