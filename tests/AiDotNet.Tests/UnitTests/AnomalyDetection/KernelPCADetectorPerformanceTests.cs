using System;
using System.Diagnostics;
using System.Linq;
using AiDotNet.AnomalyDetection;
using AiDotNet.AnomalyDetection.Linear;
using AiDotNet.Enums;
using AiDotNet.LinearAlgebra;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>
/// Issue #2973 section 7: KernelPCADetector.Fit took 205 s on 2000 x 7 standard normal rows (PyOD's KPCA: 0.8 s)
/// because it ran a Jacobi eigendecomposition of the 2000 x 2000 centered kernel. Fit now uses SymmetricEigenSolver, or,
/// for a small number of components, a restarted block Krylov solver (AnomalyTensorOps.LeadingSymmetricEigenDescending)
/// converged to residual 1e-11 relative to the largest eigenvalue.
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

        // The Jacobi eigendecomposition took 205 s here
        Assert.True(watch.Elapsed.TotalSeconds < 30, $"KernelPCA Fit on 2000 x 7 took {watch.Elapsed.TotalSeconds:F1} s");
        var scores = detector.ScoreAnomalies(StandardNormal(20, 7, seed: 7));
        for (int i = 0; i < scores.Length; i++)
        {
            Assert.False(double.IsNaN(scores[i]) || double.IsInfinity(scores[i]));
        }
    }

    [Theory(Timeout = 300000)]
    [InlineData(KernelType.RBF)]
    [InlineData(KernelType.Polynomial)]
    [InlineData(KernelType.Linear)]
    public async Task TruncatedSolver_MatchesFullEigendecompositionScores(KernelType kernel)
    {
        await Task.Yield();
        var x = StandardNormal(300, 5, seed: 11);
        var query = StandardNormal(40, 5, seed: 12);

        var truncated = new KernelPCADetector<double>(4, kernel) { TruncatedEigenMinSize = 0 };
        var full = new KernelPCADetector<double>(4, kernel) { TruncatedEigenMinSize = int.MaxValue };
        truncated.Fit(x);
        full.Fit(x);

        AssertClose(full.ScoreAnomalies(x), truncated.ScoreAnomalies(x), "training");
        AssertClose(full.ScoreAnomalies(query), truncated.ScoreAnomalies(query), "query");
        Assert.True(Math.Abs(full.Threshold - truncated.Threshold) <= 1e-9 * Math.Max(1.0, full.Threshold),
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

    /// <summary>
    /// Every eigenpair, orthonormal, for a full spectrum, repeated and zero eigenvalues, a diagonal and a tiny or huge scale.
    /// </summary>
    [Theory(Timeout = 300000)]
    [InlineData("kernel", 200)]
    [InlineData("repeated", 90)]
    [InlineData("zero", 40)]
    [InlineData("diagonal", 35)]
    [InlineData("tiny", 50)]
    [InlineData("huge", 50)]
    [InlineData("kernel", 1)]
    [InlineData("kernel", 2)]
    [InlineData("kernel", 3)]
    public async Task EigenSolver_ReturnsEveryEigenpair(string kind, int n)
    {
        await Task.Yield();
        double factor = kind == "tiny" ? 1e-150 : kind == "huge" ? 1e150 : 1.0;
        double[] a = kind switch
        {
            "repeated" => Enumerable.Range(0, n * n).Select(i => i / n % 3 == i % n % 3 ? 1.0 : 0.0).ToArray(),
            "zero" => new double[n * n],
            "diagonal" => Enumerable.Range(0, n * n).Select(i => i / n == i % n ? (i % n * 7 % 5) - 2.0 : 0.0).ToArray(),
            _ => CenteredRbfKernel(StandardNormal(n, 4, seed: 9), 0.25).ToArray().Select(v => v * factor).ToArray(),
        };
        var solver = new SymmetricEigenSolver(a, n);
        var vectors = solver.Vectors(n);
        double scale = Math.Max(double.Epsilon, a.Max(v => Math.Abs(v)));
        for (int i = 0; i < n; i++)
        {
            Assert.True(i == 0 || solver.Values[i] <= solver.Values[i - 1]);
            for (int j = 0; j < n; j++)
            {
                double dot = 0;
                double residual = 0;
                for (int k = 0; k < n; k++)
                {
                    dot += vectors[i * n + k] * vectors[j * n + k];
                    residual += a[j * n + k] / scale * vectors[i * n + k];
                }

                Assert.Equal(i == j ? 1.0 : 0.0, dot, 1e-12);
                Assert.Equal(0.0, residual - solver.Values[i] / scale * vectors[i * n + j], 1e-11);
            }
        }
    }

    private static void AssertClose(Vector<double> expected, Vector<double> actual, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            double e = expected[i];
            double a = actual[i];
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
        // gamma = 1/5. KernelPCA(n_components=50, eigen_solver='dense').eigenvalues_ reach 95% of the sum of those 50 at
        // 39 components; with Z = KernelPCA(n_components=39, kernel='rbf', gamma=0.2, eigen_solver='dense').fit(X).transform(X)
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
        var detector = new KernelPCADetector<double>(39);
        detector.Fit(x);
        // The detector reports the squared error
        var scores = detector.ScoreAnomalies(x).ToArray().Select(Math.Sqrt).ToArray();

        Assert.Equal(0.5461145126651923, scores[0], 1e-8);
        Assert.Equal(0.5360939299186609, scores[1], 1e-8);
        Assert.Equal(0.19430080750836992, scores[2], 1e-8);
        Assert.Equal(0.2057694498765608, scores[150], 1e-8);
        Assert.Equal(0.26428154954097904, scores[299], 1e-8);
    }
}
