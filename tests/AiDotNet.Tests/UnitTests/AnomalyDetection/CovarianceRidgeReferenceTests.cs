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
/// MinCovDet and EllipticEnvelope add no ridge; a singular covariance is never patched with one.
/// EllipticEnvelope's scikit-learn parity (it is MinCovDet) is checked in EllipticEnvelopeDetectorReferenceTests.
/// </summary>
public class CovarianceRidgeReferenceTests
{
    private static readonly double[] Query = { 17.0, 15.5, 0.87, 6.0, 3.6, 8.0, 5.5 };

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
    /// BayesianDetector scores the negative log posterior predictive density of a Gaussian with a
    /// Normal-Inverse-Wishart prior (Murphy 2012, "Machine Learning: A Probabilistic Perspective", section 4.6.3).
    /// The detector's prior is m0 = sample mean, kappa0 = PriorStrength = 0.01, nu0 = d + 2 and S0 = diag(sample variances).
    /// Posterior (eqs. 4.209-4.212), with S = sum_i (x_i - xbar)(x_i - xbar)' the scatter matrix:
    ///   kappa_N = kappa0 + n, nu_N = nu0 + n, m_N = (kappa0 m0 + n xbar) / kappa_N = xbar,
    ///   S_N = S0 + S + kappa0 n / kappa_N (xbar - m0)(xbar - m0)' = S0 + S.
    /// Posterior predictive (eq. 4.214): multivariate Student-t T(x | m_N, S_N (kappa_N + 1) / (kappa_N nu), nu)
    /// with nu = nu_N - d + 1 (= 213 on Seeds). The oracle is SciPy's multivariate_t with those parameters:
    /// <code>
    /// k0, nu0, m0, S0 = 0.01, d + 2, X.mean(0), np.diag(X.var(0, ddof=1))
    /// xbar = X.mean(0); Sc = (X - xbar).T @ (X - xbar)
    /// kN, nuN = k0 + n, nu0 + n; mN = (k0 * m0 + n * xbar) / kN
    /// SN = S0 + Sc + k0 * n / kN * np.outer(xbar - m0, xbar - m0)
    /// df = nuN - d + 1; score = -multivariate_t(loc=mN, shape=SN * (kN + 1) / (kN * df), df=df).logpdf(X)
    /// </code>
    /// The old detector used a Gaussian with the population covariance (S / n) in place of S_N, so its
    /// covariance was ~1/n of the data's. The threshold is the score at the 95% quantile of F(d, df).
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task Bayesian_Seeds_MatchesNormalInverseWishartPredictive()
    {
        await Task.Yield();
        var x = ScikitLearnDefaultsParityTests.ReferenceDataset.Load("seeds.csv").TrainX;
        var detector = new BayesianDetector<double>();
        detector.Fit(x);

        int[] rows = { 0, 7, 53, 100, 203 };
        double[] expected = { -3.419599201271912, -4.084793064752085, -4.3213051304383585, -4.030970941588121, 2.67479025586149 };
        AssertRelative(expected, rows, detector.ScoreAnomalies(x), 1e-9, "Bayesian score");
        AssertRelative(new[] { 1.6599798913225694 }, new[] { 0 }, new Vector<double>(new[] { detector.Threshold }), 1e-9, "Bayesian threshold");
        AssertRelative(new[] { 6.176933387883894 }, new[] { 0 }, detector.ScoreAnomalies(QueryMatrix()), 1e-9, "Bayesian query score");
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
        Assert.Contains("singular", Assert.Throws<InvalidOperationException>(() => new BayesianDetector<double>().Fit(x)).Message);
    }

    /// <summary>
    /// scikit-learn's MinCovDet takes the pseudo-inverse of a singular covariance, so a constant column adds nothing to the
    /// distances and the far row is still found.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task RobustCovariance_ConstantColumn_UsesThePseudoInverse()
    {
        await Task.Yield();
        var data = new double[41, 3];
        for (int i = 0; i < 40; i++)
        {
            data[i, 0] = Math.Sin(1.7 * i);
            data[i, 1] = Math.Cos(2.9 * i);
            data[i, 2] = 2.5;
        }

        (data[40, 0], data[40, 1], data[40, 2]) = (12.0, -9.0, 2.5);
        var x = new Matrix<double>(data);
        var probe = new Matrix<double>(new[,] { { 0.1, 0.2, 2.5 }, { 0.1, 0.2, 99.0 } });
        var detector = new EllipticEnvelopeDetector<double>();
        detector.Fit(x);
        var scores = detector.ScoreAnomalies(x).ToArray();
        Assert.Equal(40, Array.IndexOf(scores, scores.Max()));
        Assert.Equal(-1.0, detector.Predict(x)[40]);
        var probes = detector.ScoreAnomalies(probe);
        Assert.Equal(probes[0], probes[1], 1e-9);

        var equal = new Matrix<double>(10, 3);
        Assert.Contains("all rows are equal", Assert.Throws<InvalidOperationException>(() => new EllipticEnvelopeDetector<double>().Fit(equal)).Message);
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
