using AiDotNet.AnomalyDetection.NeuralNetwork;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.ScikitLearnParity;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>
/// Issue #2835: AnoGANDetector drew one latent restart per row from a single scoring stream, in row order, so row i
/// started from the i-th draw whichever row it was: on UCI Seeds (default options) scoring 10 training rows one at a
/// time instead of inside the 210-row batch changed their scores by up to 3x. Every row now starts its latent search
/// (Schlegl et al. 2017) from the same fixed set of restart codes and keeps the best loss, so its score depends only
/// on the row and the fitted model. No external oracle exists for a trained GAN; the check is the issue's own case.
/// </summary>
public class AnoGANBatchIndependenceTests
{
    [Fact(Timeout = 600000)]
    public async Task AnoGAN_Seeds_RowScoredAloneMatchesItsBatchScore()
    {
        await Task.Yield();
        var x = ScikitLearnDefaultsParityTests.ReferenceDataset.Load("seeds.csv").TrainX;
        var detector = new AnoGANDetector<double>();
        detector.Fit(x);

        var batch = detector.ScoreAnomalies(x);
        int[] rows = { 0, 21, 42, 63, 84, 105, 126, 147, 168, 189 };
        foreach (int row in rows)
        {
            var single = new Matrix<double>(1, x.Columns);
            for (int c = 0; c < x.Columns; c++)
            {
                single[0, c] = x[row, c];
            }

            double alone = detector.ScoreAnomalies(single)[0];
            Assert.True(Math.Abs(alone - batch[row]) <= 1e-9 * Math.Max(1.0, Math.Abs(batch[row])),
                $"row {row}: {alone:R} alone, {batch[row]:R} in the batch");
        }

        // Reversing the batch does not change any row's score either
        var reversed = new Matrix<double>(x.Rows, x.Columns);
        for (int i = 0; i < x.Rows; i++)
        {
            for (int c = 0; c < x.Columns; c++)
            {
                reversed[i, c] = x[x.Rows - 1 - i, c];
            }
        }

        var reversedScores = detector.ScoreAnomalies(reversed);
        for (int i = 0; i < x.Rows; i++)
        {
            Assert.True(Math.Abs(reversedScores[x.Rows - 1 - i] - batch[i]) <= 1e-9 * Math.Max(1.0, Math.Abs(batch[i])),
                $"row {i}: {batch[i]:R} in order, {reversedScores[x.Rows - 1 - i]:R} reversed");
        }
    }
}
