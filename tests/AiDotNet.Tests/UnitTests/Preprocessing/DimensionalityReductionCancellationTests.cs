using System.Diagnostics;
using AiDotNet.Helpers;
using AiDotNet.Preprocessing.DimensionalityReduction;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Preprocessing;

/// <summary>
/// Verifies that iterative dimensionality-reduction and decomposition solvers honor
/// <see cref="BuildCancellation.ThrowIfRequested"/> promptly.
/// </summary>
public class DimensionalityReductionCancellationTests
{
    private static Matrix<double> CreateNonNegativeMatrix(int rows, int cols, int seed = 42)
    {
        var rng = new Random(seed);
        var m = new Matrix<double>(rows, cols);
        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < cols; c++)
            {
                m[r, c] = rng.NextDouble() + 0.1 + (r % 3) * 0.5;
            }
        }
        return m;
    }

    private static void AssertCancelsPromptly(Action action)
    {
        using var cts = new CancellationTokenSource();
        cts.Cancel();

        var sw = Stopwatch.StartNew();
        using (BuildCancellation.Enter(cts.Token))
        {
            var ex = Record.Exception(action);
            sw.Stop();
            Assert.True(
                ex is OperationCanceledException || (ex is AggregateException agg && BuildCancellation.Caused(agg, cts.Token)),
                $"Expected OperationCanceledException, got {ex?.GetType().Name ?? "none"}: {ex?.Message}");
            Assert.True(sw.Elapsed < TimeSpan.FromSeconds(2), $"Cancellation took {sw.Elapsed.TotalMilliseconds:F0}ms (expected <2000ms).");
        }
    }

    [Fact]
    public void TSNE_Fit_CancelsPromptly()
    {
        var x = CreateNonNegativeMatrix(20, 4);
        var model = new TSNE<double>(nComponents: 2, perplexity: 5, nIter: 500, randomState: 1);
        AssertCancelsPromptly(() => model.Fit(x));
    }

    [Fact]
    public void UMAP_Fit_CancelsPromptly()
    {
        var x = CreateNonNegativeMatrix(20, 4);
        var model = new UMAP<double>(nComponents: 2, nNeighbors: 5, nEpochs: 200, randomState: 1);
        AssertCancelsPromptly(() => model.Fit(x));
    }

    [Fact]
    public void FastICA_Fit_CancelsPromptly()
    {
        var x = CreateNonNegativeMatrix(20, 4);
        var model = new FastICA<double>(nComponents: 2, maxIterations: 200, randomState: 1);
        AssertCancelsPromptly(() => model.Fit(x));
    }

    [Fact]
    public void NMF_Fit_CancelsPromptly()
    {
        var x = CreateNonNegativeMatrix(20, 4);
        var model = new NMF<double>(nComponents: 2, maxIterations: 200, randomState: 1);
        AssertCancelsPromptly(() => model.Fit(x));
    }

    [Fact]
    public void KernelPCA_Fit_CancelsPromptly()
    {
        var x = CreateNonNegativeMatrix(20, 4);
        var model = new KernelPCA<double>(nComponents: 2);
        AssertCancelsPromptly(() => model.Fit(x));
    }

    [Fact]
    public void FactorAnalysis_Fit_CancelsPromptly()
    {
        var x = CreateNonNegativeMatrix(20, 4);
        var model = new FactorAnalysis<double>(nComponents: 2, maxIter: 200);
        AssertCancelsPromptly(() => model.Fit(x));
    }

    [Fact]
    public void Isomap_Fit_CancelsPromptly()
    {
        var x = CreateNonNegativeMatrix(20, 4);
        var model = new Isomap<double>(nComponents: 2, nNeighbors: 5);
        AssertCancelsPromptly(() => model.Fit(x));
    }

    [Fact]
    public void LocallyLinearEmbedding_Fit_CancelsPromptly()
    {
        var x = CreateNonNegativeMatrix(20, 4);
        var model = new LocallyLinearEmbedding<double>(nComponents: 2, nNeighbors: 5);
        AssertCancelsPromptly(() => model.Fit(x));
    }

    [Fact]
    public void MDS_NonMetric_Fit_CancelsPromptly()
    {
        var x = CreateNonNegativeMatrix(20, 4);
        var model = new MDS<double>(nComponents: 2, mdsType: MDSType.NonMetric, maxIter: 200, randomState: 1);
        AssertCancelsPromptly(() => model.Fit(x));
    }

    [Fact]
    public void SpectralEmbedding_Fit_CancelsPromptly()
    {
        var x = CreateNonNegativeMatrix(20, 4);
        var model = new SpectralEmbedding<double>(nComponents: 2, nNeighbors: 5);
        AssertCancelsPromptly(() => model.Fit(x));
    }

    [Fact]
    public void IncrementalPCA_Fit_CancelsPromptly()
    {
        var x = CreateNonNegativeMatrix(20, 4);
        var model = new IncrementalPCA<double>(nComponents: 2);
        AssertCancelsPromptly(() => model.Fit(x));
    }

    [Fact]
    public void DictionaryLearning_Fit_CancelsPromptly()
    {
        var x = CreateNonNegativeMatrix(20, 4);
        var model = new DictionaryLearning<double>(nComponents: 2, maxIter: 100, randomState: 1);
        AssertCancelsPromptly(() => model.Fit(x));
    }

    [Fact]
    public void SparsePCA_Fit_CancelsPromptly()
    {
        var x = CreateNonNegativeMatrix(20, 4);
        var model = new SparsePCA<double>(nComponents: 2, maxIter: 100, randomState: 1);
        AssertCancelsPromptly(() => model.Fit(x));
    }

    [Fact]
    public void MiniBatchSparsePCA_Fit_CancelsPromptly()
    {
        var x = CreateNonNegativeMatrix(20, 4);
        var model = new MiniBatchSparsePCA<double>(nComponents: 2, nIter: 100, randomState: 1);
        AssertCancelsPromptly(() => model.Fit(x));
    }

    [Fact]
    public void LatentDirichletAllocation_Fit_CancelsPromptly()
    {
        var x = CreateNonNegativeMatrix(20, 4);
        var model = new LatentDirichletAllocation<double>(nComponents: 2, maxIter: 50, randomState: 1);
        AssertCancelsPromptly(() => model.Fit(x));
    }
}
