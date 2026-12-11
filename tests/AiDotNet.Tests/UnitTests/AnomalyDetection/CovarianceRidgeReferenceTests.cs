using AiDotNet.AnomalyDetection.Linear;
using AiDotNet.AnomalyDetection.Probabilistic;
using AiDotNet.AnomalyDetection.Statistical;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.ScikitLearnParity;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>
/// Issue #2820 (anomaly part): ChiSquareDetector, EllipticEnvelopeDetector and BayesianDetector added an absolute
/// 1e-6 * I ridge to the covariance before inverting it. On UCI Seeds (210 x 7, ReferenceData/seeds.csv) the
/// smallest covariance eigenvalue is 3.0e-5, so the ridge moved ChiSquare's squared Mahalanobis distances by up to
/// 2.7% (row 53) and EllipticEnvelope's distances by up to 5.6% (row 112). scikit-learn's EmpiricalCovariance,
/// MinCovDet and EllipticEnvelope add no ridge; a singular covariance now throws instead of being patched.
/// </summary>
public class CovarianceRidgeReferenceTests
{
    private static readonly double[] Query = { 17.0, 15.5, 0.87, 6.0, 3.6, 8.0, 5.5 };

    /// <summary>
    /// EllipticEnvelope's Mahalanobis distances against scikit-learn 1.10. Its fit is scikit-learn's C-step
    /// (sklearn.covariance._robust_covariance.c_step) from the median and the covariance about it, without
    /// MinCovDet's random restarts and reweighting, so the oracle runs that C-step from the same start and
    /// measures with EmpiricalCovariance on the support it converges to:
    /// <code>
    /// m = np.median(X, 0); C0 = (X - m).T @ (X - m) / (n - 1); h = 105   # supportFraction 0.5
    /// support = c_step(X, h, random_state=0, initial_estimates=(m, C0))[3]
    /// emp = EmpiricalCovariance().fit(X[support])
    /// dist = np.sqrt(emp.mahalanobis(X) * (h - 1) / h)   # AiDotNet's support covariance divides by h - 1
    /// </code>
    /// The old code (ridge, and a fixed 10 C-steps that stopped two steps before convergence) gave 2.3187 for
    /// row 0 instead of 2.6325; the ridge alone gives 18.550 for row 112 instead of 19.646.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task EllipticEnvelope_Seeds_MatchesScikitLearnMahalanobis()
    {
        await Task.Yield();
        var x = ScikitLearnDefaultsParityTests.ReferenceDataset.Load("seeds.csv").TrainX;
        var detector = new EllipticEnvelopeDetector<double>();
        detector.Fit(x);

        int[] rows = { 0, 7, 50, 100, 112, 150, 203, 209 };
        double[] expected =
        {
            2.63250133689429, 2.337208715103545, 2.28224159906445, 8.110801119327787,
            19.64630534155005, 2.162974109249041, 5.390422243047266, 2.2769087130113173,
        };
        AssertRelative(expected, rows, detector.ScoreAnomalies(x), 1e-9, "EllipticEnvelope distance");
        AssertRelative(new[] { 19.574219802144295 }, new[] { 0 }, new Vector<double>(new[] { detector.Threshold }), 1e-9, "EllipticEnvelope threshold");
        AssertRelative(new[] { 17.021858180033615 }, new[] { 0 }, detector.ScoreAnomalies(QueryMatrix()), 1e-9, "EllipticEnvelope query distance");
    }

    /// <summary>
    /// ChiSquare's squared Mahalanobis distances against the exact (x - mean)' S^-1 (x - mean) with the sample
    /// covariance: <c>EmpiricalCovariance().fit(X).mahalanobis(X) * (n - 1) / n</c> (scikit-learn 1.10).
    /// The ridge gave 3.5134 for row 53 (exact 3.6107, the issue's 2.7%).
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task ChiSquare_Seeds_MatchesExactMahalanobis()
    {
        await Task.Yield();
        var x = ScikitLearnDefaultsParityTests.ReferenceDataset.Load("seeds.csv").TrainX;
        var detector = new ChiSquareDetector<double>();
        detector.Fit(x);

        int[] rows = { 0, 7, 50, 53, 100, 150, 203, 209 };
        double[] expected =
        {
            4.618543267126236, 3.4906579882441195, 3.5774278213849584, 3.6106862540310485,
            5.1804477680143055, 4.041694380770938, 17.125868819775096, 3.3679668106145666,
        };
        AssertRelative(expected, rows, detector.ScoreAnomalies(x), 1e-9, "ChiSquare D^2");
    }

    /// <summary>
    /// Bayesian's score is the negative log density of N(mean, scale * S_pop) with
    /// scale = (kappaN + 1) / (kappaN (nuN - d + 1)), kappaN = 0.01 + n, nuN = d + 2 + n, S_pop the population
    /// covariance: <c>-scipy.stats.multivariate_normal(mean, S).logpdf(X)</c> (SciPy). That covariance is ~1/n of
    /// the data's, so the ridge dominated it: row 53 was 76.89 instead of 358.91.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task Bayesian_Seeds_MatchesExactGaussianLogDensity()
    {
        await Task.Yield();
        var x = ScikitLearnDefaultsParityTests.ReferenceDataset.Load("seeds.csv").TrainX;
        var detector = new BayesianDetector<double>();
        detector.Fit(x);

        int[] rows = { 0, 7, 53, 100, 203 };
        double[] expected = { 466.2518581095635, 346.12932493401036, 358.9126279902544, 526.0960579697402, 1798.3125355196294 };
        AssertRelative(expected, rows, detector.ScoreAnomalies(x), 1e-9, "Bayesian score");
    }

    [Fact(Timeout = 120000)]
    public async Task SingularCovariance_Throws_InsteadOfRidging()
    {
        await Task.Yield();

        // Third column is constant: its row and column of the covariance are exactly zero (rank 2). The old
        // ridge turned that into a variance of 1e-6, so any query off that constant scored ~1e6 per unit.
        var data = new double[12, 3];
        for (int i = 0; i < 12; i++)
        {
            data[i, 0] = i % 4 + 0.5 * i;
            data[i, 1] = (i * 7) % 5;
            data[i, 2] = 2.5;
        }

        var x = new Matrix<double>(data);
        Assert.Contains("singular", Assert.Throws<InvalidOperationException>(() => new ChiSquareDetector<double>().Fit(x)).Message);
        Assert.Contains("singular", Assert.Throws<InvalidOperationException>(() => new EllipticEnvelopeDetector<double>().Fit(x)).Message);
        Assert.Contains("singular", Assert.Throws<InvalidOperationException>(() => new BayesianDetector<double>().Fit(x)).Message);
    }

    private static Matrix<double> QueryMatrix()
        => new(new[,] { { Query[0], Query[1], Query[2], Query[3], Query[4], Query[5], Query[6] } });

    private static void AssertRelative(double[] expected, int[] rows, Vector<double> actual, double tolerance, string what)
    {
        for (int i = 0; i < expected.Length; i++)
        {
            double got = actual[rows[i]];
            double rel = Math.Abs(got - expected[i]) / Math.Abs(expected[i]);
            Assert.True(rel <= tolerance, $"{what} row {rows[i]}: expected {expected[i]:R}, got {got:R} (relative error {rel:E2})");
        }
    }
}
