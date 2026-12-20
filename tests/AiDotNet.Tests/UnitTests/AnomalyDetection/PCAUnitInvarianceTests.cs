using AiDotNet.AnomalyDetection.Linear;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.ScikitLearnParity;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>
/// Issue #2838: PCADetector scored T^2 (unitless) + SPE (squared feature units), so multiplying every feature of
/// UCI Seeds by 10 flipped 34 of 210 labels. In PCA process monitoring T^2 and SPE are separate statistics; the
/// detector now adds them as unitless ratios, each divided by its training median.
/// </summary>
/// <remarks>
/// Expected values from NumPy on ReferenceData/seeds.csv (95% variance: 2 components):
/// <code>
/// mu = X.mean(0); S = (X - mu).T @ (X - mu) / (n - 1); w, V = np.linalg.eigh(S); w, V = w[::-1], V[:, ::-1]
/// P = (Z - mu) @ V[:, :2]; t2 = (P ** 2 / w[:2]).sum(1); spe = (((Z - mu) - P @ V[:, :2].T) ** 2).sum(1)
/// score = t2 / np.median(t2_train) + spe / np.median(spe_train)    # medians 1.66967, 0.0582442
/// </code>
/// On 10 * X the same scores come back to 5.5e-14 and no label changes.
/// </remarks>
public class PCAUnitInvarianceTests
{
    [Fact(Timeout = 120000)]
    public async Task PCA_Seeds_ScoresAreUnitlessAndUnitChangeKeepsLabels()
    {
        await Task.Yield();
        var x = ScikitLearnDefaultsParityTests.ReferenceDataset.Load("seeds.csv").TrainX;
        var detector = new PCADetector<double>();
        detector.Fit(x);
        Assert.Equal(2, detector.NComponents);

        int[] rows = { 0, 7, 50, 100, 113, 150, 203, 209 };
        double[] expected =
        {
            1.3502290279137432, 1.796469390228858, 0.9267190844792851, 0.8612350429745027,
            5.732445003478205, 2.265069763272635, 10.22473339996488, 1.5173232568560122,
        };
        var scores = detector.ScoreAnomalies(x);
        for (int i = 0; i < rows.Length; i++)
        {
            Assert.True(Math.Abs(scores[rows[i]] - expected[i]) <= 1e-10 * expected[i],
                $"PCA row {rows[i]}: expected {expected[i]:R}, got {scores[rows[i]]:R}");
        }

        Assert.True(Math.Abs(detector.Threshold - 5.159917781374879) <= 1e-10 * 5.17, $"threshold {detector.Threshold:R}");
        var query = detector.ScoreAnomalies(new Matrix<double>(new[,] { { 17.0, 15.5, 0.87, 6.0, 3.6, 8.0, 5.5 } }));
        Assert.True(Math.Abs(query[0] - 11.02399693124195) <= 1e-10 * 11.03, $"query {query[0]:R}");

        // cm -> mm: same scores, same labels
        var scaled = new Matrix<double>(x.Rows, x.Columns);
        for (int i = 0; i < x.Rows; i++)
        {
            for (int c = 0; c < x.Columns; c++)
            {
                scaled[i, c] = 10.0 * x[i, c];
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
