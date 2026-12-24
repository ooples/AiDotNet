using AiDotNet.AnomalyDetection.Linear;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.ScikitLearnParity;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>
/// Issue #2837: The minimum covariance determinant kept only candidate subsets whose covariance determinant exceeded an absolute 1e-10.
/// On UCI Seeds every subset determinant is below 5.5e-12, so it silently fell back to the classical mean and
/// covariance (its scores equalled the classical Mahalanobis distance to 1.2e-13), and multiplying every feature by
/// 10 (determinants times 1e14) switched the robust fit on and changed 28 of 210 labels. The MinCovDet rewrite for
/// #2820 compares log-determinants between candidates with no cutoff, so the fit is robust and affine-invariant.
/// </summary>
/// <remarks>
/// The classical value of row 112 is <c>np.sqrt(EmpiricalCovariance().fit(X).mahalanobis(X))[112]</c> = 3.0521
/// (scikit-learn 1.10); MinCovDet gives 16.21, 18.04, 18.21 or 18.25 depending on its random starts.
/// </remarks>
public class MCDUnitInvarianceTests
{
    [Fact(Timeout = 120000)]
    public async Task MCD_Seeds_UnitChangeKeepsEveryLabelAndDistance()
    {
        await Task.Yield();
        var x = ScikitLearnDefaultsParityTests.ReferenceDataset.Load("seeds.csv").TrainX;
        var scaled = new Matrix<double>(x.Rows, x.Columns);
        for (int i = 0; i < x.Rows; i++)
        {
            for (int c = 0; c < x.Columns; c++)
            {
                scaled[i, c] = 10.0 * x[i, c];
            }
        }

        // Same seed, so the same random starts on both unit systems
        var original = new EllipticEnvelopeDetector<double>();
        original.Fit(x);
        var rescaled = new EllipticEnvelopeDetector<double>();
        rescaled.Fit(scaled);

        var d1 = original.ScoreAnomalies(x);
        var d2 = rescaled.ScoreAnomalies(scaled);
        for (int i = 0; i < x.Rows; i++)
        {
            Assert.True(Math.Abs(d1[i] - d2[i]) <= 1e-8 * d1[i], $"row {i}: {d1[i]:R} in cm, {d2[i]:R} in mm");
        }

        Assert.Equal(original.Predict(x).ToArray(), rescaled.Predict(scaled).ToArray());

        // Robust, not the classical fit: row 112's classical distance is 3.05, its robust distance above 15
        Assert.True(d1[112] > 15.0, $"row 112 distance {d1[112]:R} looks classical");
    }
}
