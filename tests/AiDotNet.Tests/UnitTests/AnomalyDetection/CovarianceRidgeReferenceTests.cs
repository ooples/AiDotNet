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
    /// MCDDetector against scikit-learn 1.10's MinCovDet(support_fraction=0.5): FastMCD (30 starts, 2 C-steps
    /// each, the best 10 refined to convergence), the consistency correction and the reweighting. FastMCD starts
    /// from random subsets, and on Seeds different starts end in different local minima (200 random_state values
    /// of MinCovDet reach four raw supports), so a random-start comparison cannot be exact. Both sides therefore
    /// start from the same 30 subsets: subset t is the first 105 entries of the permutation i -> (a_t i + t) mod
    /// 210, with a_t the t-th of the 30 smallest integers coprime to 210. sklearn draws its starts with
    /// random_state.permutation(n)[:n_support], so the oracle passes a RandomState whose permutation returns those:
    /// <code>
    /// A = [1, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103,
    ///      107, 109, 113, 121, 127, 131]
    /// perms = [np.array([(a * i + t) % 210 for i in range(210)]) for t, a in enumerate(A)]
    /// class Starts(np.random.RandomState):
    ///     def __init__(self): super().__init__(0); self.calls = 0
    ///     def permutation(self, x): p = perms[self.calls]; self.calls += 1; return p.copy()
    /// m = MinCovDet(support_fraction=0.5, random_state=Starts()).fit(X)   # 30 permutation calls
    /// dist = np.sqrt(m.mahalanobis(X))                                       # 126 rows kept by reweighting
    /// </code>
    /// The old detector (h - 1 divisor, a 1e-6 ridge, 10 C-steps, no correction or reweighting) gave other values.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task MCD_Seeds_SameStarts_MatchesScikitLearnMinCovDet()
    {
        await Task.Yield();
        var x = ScikitLearnDefaultsParityTests.ReferenceDataset.Load("seeds.csv").TrainX;
        int[] a = { 1, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 121, 127, 131 };
        Assert.Equal(MCDDetector<double>.CandidateCount, a.Length);
        var starts = new int[a.Length][];
        for (int t = 0; t < a.Length; t++)
        {
            starts[t] = new int[105];
            for (int i = 0; i < 105; i++)
            {
                starts[t][i] = (a[t] * i + t) % 210;
            }
        }

        var detector = new MCDDetector<double>();
        detector.FitFromStarts(x, starts);

        int[] rows = { 0, 7, 50, 100, 112, 150, 203, 209 };
        double[] expected =
        {
            2.2641599761523916, 2.0932952397484335, 1.9785886748738235, 6.276966457748638,
            16.214257482345207, 1.9021693881116253, 4.357455508729956, 1.8372751899587938,
        };
        AssertRelative(expected, rows, detector.ScoreAnomalies(x), 1e-9, "MCD distance");
        AssertRelative(new[] { 16.059908512650118 }, new[] { 0 }, new Vector<double>(new[] { detector.Threshold }), 1e-9, "MCD threshold");
        AssertRelative(new[] { 14.385651964706241 }, new[] { 0 }, detector.ScoreAnomalies(QueryMatrix()), 1e-9, "MCD query distance");
    }

    /// <summary>
    /// BayesianDetector scores the negative log posterior predictive density of a Gaussian with a
    /// Normal-Inverse-Wishart prior (Murphy 2012, "Machine Learning: A Probabilistic Perspective", section 4.6.3).
    /// The detector's prior is m0 = sample mean, kappa0 = PriorStrength = 0.01, nu0 = d + 2 and S0 = 0 (vague).
    /// Posterior (eqs. 4.209-4.212), with S = sum_i (x_i - xbar)(x_i - xbar)' the scatter matrix:
    ///   kappa_N = kappa0 + n, nu_N = nu0 + n, m_N = (kappa0 m0 + n xbar) / kappa_N = xbar,
    ///   S_N = S0 + S + kappa0 n / kappa_N (xbar - m0)(xbar - m0)' = S.
    /// Posterior predictive (eq. 4.214): multivariate Student-t T(x | m_N, S_N (kappa_N + 1) / (kappa_N nu), nu)
    /// with nu = nu_N - d + 1 (= 213 on Seeds). The oracle is SciPy's multivariate_t with those parameters:
    /// <code>
    /// k0, nu0, m0, S0 = 0.01, d + 2, X.mean(0), np.zeros((d, d))
    /// xbar = X.mean(0); Sc = (X - xbar).T @ (X - xbar)
    /// kN, nuN = k0 + n, nu0 + n; mN = (k0 * m0 + n * xbar) / kN
    /// SN = S0 + Sc + k0 * n / kN * np.outer(xbar - m0, xbar - m0)
    /// df = nuN - d + 1; score = -multivariate_t(loc=mN, shape=SN * (kN + 1) / (kN * df), df=df).logpdf(X)
    /// </code>
    /// The old detector used a Gaussian with the population covariance (S / n) in place of S_N, so its
    /// covariance was ~1/n of the data's (row 0 scored 466.25 instead of -4.567).
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task Bayesian_Seeds_MatchesNormalInverseWishartPredictive()
    {
        await Task.Yield();
        var x = ScikitLearnDefaultsParityTests.ReferenceDataset.Load("seeds.csv").TrainX;
        var detector = new BayesianDetector<double>();
        detector.Fit(x);

        int[] rows = { 0, 7, 53, 100, 203 };
        double[] expected = { -4.567015966818959, -5.146636563355271, -5.084808582150125, -4.27938889050005, 1.6637526479250315 };
        AssertRelative(expected, rows, detector.ScoreAnomalies(x), 1e-9, "Bayesian score");
        AssertRelative(new[] { -0.7230878244670551 }, new[] { 0 }, new Vector<double>(new[] { detector.Threshold }), 1e-9, "Bayesian threshold");
        AssertRelative(new[] { 7.432124736697139 }, new[] { 0 }, detector.ScoreAnomalies(QueryMatrix()), 1e-9, "Bayesian query score");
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
        Assert.Contains("singular", Assert.Throws<InvalidOperationException>(() => new MCDDetector<double>().Fit(x)).Message);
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
