using System.Diagnostics;
using AiDotNet.AnomalyDetection;
using AiDotNet.AnomalyDetection.Linear;
using AiDotNet.LinearAlgebra;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>
/// Issue #2973 section 7: KernelPCADetector.Fit took 205 s on 2000 x 7 standard normal rows (PyOD's KPCA: 0.8 s)
/// because it ran a full Jacobi eigendecomposition of the 2000 x 2000 centered kernel although only the leading
/// 50 or fewer eigenpairs are used. Fit now computes just those with a restarted block Krylov solver
/// (AnomalyTensorOps.LeadingSymmetricEigenDescending) converged to residual 1e-11 relative to the largest
/// eigenvalue, so the scores still equal the full-decomposition ones.
/// </summary>
public class KernelPCADetectorPerformanceTests
{
    [Fact(Timeout = 300000)]
    public async Task Fit_2000x7_IsFast()
    {
        await Task.Yield();
        var x = StandardNormal(2000, 7, seed: 2973);
        var detector = new KernelPCADetector<double>();

        var watch = Stopwatch.StartNew();
        detector.Fit(x);
        watch.Stop();

        // The full eigendecomposition took 205 s here; the truncated solver needs a few GEMM-bound seconds
        Assert.True(watch.Elapsed.TotalSeconds < 30, $"KernelPCA Fit on 2000 x 7 took {watch.Elapsed.TotalSeconds:F1} s");
        var scores = detector.ScoreAnomalies(StandardNormal(20, 7, seed: 7));
        for (int i = 0; i < scores.Length; i++)
        {
            Assert.False(double.IsNaN(scores[i]) || double.IsInfinity(scores[i]));
        }
    }

    [Theory(Timeout = 300000)]
    [InlineData(KernelPCADetector<double>.KernelType.RBF)]
    [InlineData(KernelPCADetector<double>.KernelType.Polynomial)]
    [InlineData(KernelPCADetector<double>.KernelType.Linear)]
    public async Task TruncatedSolver_MatchesFullEigendecompositionScores(KernelPCADetector<double>.KernelType kernel)
    {
        await Task.Yield();
        var x = StandardNormal(300, 5, seed: 11);
        var query = StandardNormal(40, 5, seed: 12);

        var truncated = new KernelPCADetector<double>(kernel: kernel) { TruncatedEigenMinSize = 0 };
        var full = new KernelPCADetector<double>(kernel: kernel) { TruncatedEigenMinSize = int.MaxValue };
        truncated.Fit(x);
        full.Fit(x);

        AssertClose(full.ScoreAnomalies(x), truncated.ScoreAnomalies(x), "training");
        AssertClose(full.ScoreAnomalies(query), truncated.ScoreAnomalies(query), "query");
        double fullSquared = full.Threshold * full.Threshold;
        Assert.True(Math.Abs(fullSquared - truncated.Threshold * truncated.Threshold) <= 1e-9 * Math.Max(1.0, fullSquared),
            $"threshold: full {full.Threshold:R}, truncated {truncated.Threshold:R}");
    }

    [Fact(Timeout = 300000)]
    public async Task TruncatedSolver_ConvergesToLeadingEigenpairs()
    {
        await Task.Yield();
        int n = 400;
        int k = 50;
        var kernel = CenteredRbfKernel(StandardNormal(n, 6, seed: 5), gamma: 1.0 / 6);

        var truncated = AnomalyTensorOps.TruncatedSymmetricEigen(kernel, k);
        Assert.True(truncated.HasValue, "the Krylov solver did not converge");
        var (values, vectors) = truncated.GetValueOrDefault();
        var (fullValues, _) = AnomalyTensorOps.SymmetricEigenDescending(kernel);

        var got = values.ToArray();
        var expected = fullValues.ToArray();
        double scale = Math.Abs(expected[0]);
        for (int i = 0; i < k; i++)
        {
            Assert.True(Math.Abs(got[i] - expected[i]) <= 1e-10 * scale, $"eigenvalue {i}: full {expected[i]:R}, truncated {got[i]:R}");
        }

        // Orthonormal eigenvectors with K v = lambda v
        var engine = AiDotNetEngine.Current;
        var gram = engine.TensorMatMul(vectors, engine.TensorTranspose(vectors)).ToArray();
        for (int i = 0; i < k; i++)
        {
            for (int j = 0; j < k; j++)
            {
                Assert.True(Math.Abs(gram[i * k + j] - (i == j ? 1.0 : 0.0)) <= 1e-10, $"V V' [{i},{j}] = {gram[i * k + j]:R}");
            }
        }

        var product = engine.TensorMatMul(vectors, kernel).ToArray();
        var v = vectors.ToArray();
        for (int i = 0; i < k; i++)
        {
            double residual = 0;
            for (int j = 0; j < n; j++)
            {
                double r = product[i * n + j] - got[i] * v[i * n + j];
                residual += r * r;
            }

            Assert.True(Math.Sqrt(residual) <= 1e-10 * scale, $"residual of pair {i}: {Math.Sqrt(residual):E2}");
        }
    }

    private static void AssertClose(Vector<double> expected, Vector<double> actual, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        // Compared as squared scores (Hoffmann's reconstruction error itself): a row inside the retained subspace has
        // an error at rounding level, whose square root differs between any two solvers by ~1e-8
        for (int i = 0; i < expected.Length; i++)
        {
            double e = expected[i] * expected[i];
            double a = actual[i] * actual[i];
            Assert.True(Math.Abs(e - a) <= 1e-9 * Math.Max(1.0, e),
                $"{what} row {i}: full {expected[i]:R}, truncated {actual[i]:R}");
        }
    }

    // Seeded standard normal rows (Box-Muller)
    private static Matrix<double> StandardNormal(int rows, int columns, int seed)
    {
        var random = new Random(seed);
        var data = new double[rows, columns];
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < columns; j++)
            {
                double u1 = 1.0 - random.NextDouble();
                double u2 = random.NextDouble();
                data[i, j] = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
            }
        }

        return new Matrix<double>(data);
    }

    // K_c = K - row means - column means + grand mean, with K[i,j] = exp(-gamma ||x_i - x_j||^2)
    private static Tensor<double> CenteredRbfKernel(Matrix<double> x, double gamma)
    {
        int n = x.Rows;
        int d = x.Columns;
        var k = new double[n * n];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
            {
                double s = 0;
                for (int c = 0; c < d; c++)
                {
                    double diff = x[i, c] - x[j, c];
                    s += diff * diff;
                }

                k[i * n + j] = Math.Exp(-gamma * s);
            }
        }

        var means = new double[n];
        double grand = 0;
        for (int i = 0; i < n; i++)
        {
            double s = 0;
            for (int j = 0; j < n; j++)
            {
                s += k[i * n + j];
            }

            means[i] = s / n;
            grand += means[i] / n;
        }

        var centered = new double[n * n];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
            {
                centered[i * n + j] = k[i * n + j] - means[i] - means[j] + grand;
            }
        }

        return Tensor<double>.FromVector(Vector<double>.Wrap(centered), new[] { n, n });
    }

    [Fact(Timeout = 300000)]
    public async Task Scores_MatchSklearnKernelPCAReconstructionError()
    {
        // Reference: scikit-learn 1.10.0. 300 x 5 rows from ReferenceLcg(7) (row 0 shifted by +4), RBF kernel with
        // gamma = 1/5. KernelPCA(n_components=50, eigen_solver='dense').eigenvalues_ reach 95% of their total at 39
        // components; with Z = KernelPCA(n_components=39, kernel='rbf', gamma=0.2, eigen_solver='dense').fit(X).transform(X)
        // and K = rbf_kernel(X, X, gamma=0.2), the Hoffmann (2007) reconstruction error is
        // sqrt(1 - 2 mean_j K[i, j] + mean(K) - ||Z_i||^2). n = 300 >= 256, so the truncated eigensolver runs.
        await Task.Yield();
        var random = new AiDotNet.Tests.IntegrationTests.AnomalyDetection.ReferenceLcg(7);
        var data = new double[300, 5];
        for (int i = 0; i < 300; i++)
        {
            for (int j = 0; j < 5; j++)
            {
                data[i, j] = random.Normal();
            }
        }

        for (int j = 0; j < 5; j++)
        {
            data[0, j] += 4.0;
        }

        var x = new Matrix<double>(data);
        var detector = new KernelPCADetector<double>();
        detector.Fit(x);
        var scores = detector.ScoreAnomalies(x);

        Assert.Equal(0.5461145126651923, scores[0], 1e-8);
        Assert.Equal(0.5360939299186609, scores[1], 1e-8);
        Assert.Equal(0.19430080750836992, scores[2], 1e-8);
        Assert.Equal(0.2057694498765608, scores[150], 1e-8);
        Assert.Equal(0.26428154954097904, scores[299], 1e-8);
    }
}
