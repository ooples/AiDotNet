using System.Diagnostics;
using AiDotNet.Helpers;
using AiDotNet.Preprocessing.FeatureSelection.Bioinformatics;
using AiDotNet.Preprocessing.FeatureSelection.Wrapper;
using AiDotNet.Preprocessing.Imputers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Preprocessing;

public class PreprocessingSelectionCancellationTests
{
    private static Matrix<double> CreateFeatureMatrix(int rows, int cols, bool withMissing = false)
    {
        var rng = new Random(42);
        var m = new Matrix<double>(rows, cols);
        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < cols; c++)
            {
                m[r, c] = (withMissing && (r + c) % 5 == 0) ? double.NaN : rng.NextDouble() * 10.0;
            }
        }
        return m;
    }

    private static Vector<double> CreateTargetVector(Matrix<double> x)
    {
        var y = new Vector<double>(x.Rows);
        for (int r = 0; r < x.Rows; r++)
        {
            y[r] = 2.0 * x[r, 0] - 1.5 * x[r, 1] + 0.5 * x[r, 2];
        }
        return y;
    }

    private static void AssertCancelsPromptly(Action action)
    {
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        using var scope = BuildCancellation.Enter(cts.Token);

        var sw = Stopwatch.StartNew();
        Assert.ThrowsAny<OperationCanceledException>(action);
        sw.Stop();
        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(2), $"Expected cancellation in <2s, took {sw.Elapsed.TotalMilliseconds:F1}ms.");
    }

    [Fact]
    public void IterativeImputer_Fit_CancelsPromptly()
    {
        var x = CreateFeatureMatrix(40, 6, withMissing: true);
        var imputer = new IterativeImputer<double>(maxIterations: 100);
        AssertCancelsPromptly(() => imputer.Fit(x));
    }

    [Fact]
    public void KNNImputer_Transform_CancelsPromptly()
    {
        var x = CreateFeatureMatrix(40, 6, withMissing: true);
        var imputer = new KNNImputer<double>(nNeighbors: 3);
        imputer.Fit(x);
        AssertCancelsPromptly(() => imputer.Transform(x));
    }

    [Fact]
    public void Boruta_Fit_CancelsPromptly()
    {
        var x = CreateFeatureMatrix(40, 8);
        var y = CreateTargetVector(x);
        var selector = new Boruta<double>(maxIterations: 100, randomState: 42);
        AssertCancelsPromptly(() => selector.Fit(x, y));
    }

    [Fact]
    public void RecursiveFeatureElimination_Fit_CancelsPromptly()
    {
        var x = CreateFeatureMatrix(40, 8);
        var y = CreateTargetVector(x);
        var selector = new RecursiveFeatureElimination<double>(nFeaturesToSelect: 2, step: 1, randomState: 42);
        AssertCancelsPromptly(() => selector.Fit(x, y));
    }

    [Fact]
    public void RFE_Fit_CancelsPromptly()
    {
        var x = CreateFeatureMatrix(40, 8);
        var y = CreateTargetVector(x);
        var selector = new RFE<double>(nFeaturesToSelect: 2, step: 1);
        AssertCancelsPromptly(() => selector.Fit(x, y));
    }

    [Fact]
    public void RFECV_Fit_CancelsPromptly()
    {
        var x = CreateFeatureMatrix(40, 8);
        var y = CreateTargetVector(x);
        var selector = new RFECV<double>(minFeatures: 2, step: 1, nFolds: 3, randomState: 42);
        AssertCancelsPromptly(() => selector.Fit(x, y));
    }

    [Fact]
    public void SequentialFeatureSelector_Forward_Fit_CancelsPromptly()
    {
        var x = CreateFeatureMatrix(40, 8);
        var y = CreateTargetVector(x);
        var selector = new SequentialFeatureSelector<double>(nFeaturesToSelect: 3, direction: SelectionDirection.Forward, nFolds: 3, randomState: 42);
        AssertCancelsPromptly(() => selector.Fit(x, y));
    }

    [Fact]
    public void SequentialFeatureSelector_Backward_Fit_CancelsPromptly()
    {
        var x = CreateFeatureMatrix(40, 8);
        var y = CreateTargetVector(x);
        var selector = new SequentialFeatureSelector<double>(nFeaturesToSelect: 3, direction: SelectionDirection.Backward, nFolds: 3, randomState: 42);
        AssertCancelsPromptly(() => selector.Fit(x, y));
    }

    [Fact]
    public void ForwardSelection_Fit_CancelsPromptly()
    {
        var x = CreateFeatureMatrix(40, 8);
        var y = CreateTargetVector(x);
        var selector = new ForwardSelection<double>(nFeaturesToSelect: 3);
        AssertCancelsPromptly(() => selector.Fit(x, y));
    }

    [Fact]
    public void BackwardElimination_Fit_CancelsPromptly()
    {
        var x = CreateFeatureMatrix(40, 8);
        var y = CreateTargetVector(x);
        var selector = new BackwardElimination<double>(nFeaturesToSelect: 3);
        AssertCancelsPromptly(() => selector.Fit(x, y));
    }

    [Fact]
    public void GeneticAlgorithmFS_Fit_CancelsPromptly()
    {
        var x = CreateFeatureMatrix(40, 8);
        var y = CreateTargetVector(x);
        var selector = new GeneticAlgorithmFS<double>(nFeaturesToSelect: 3, populationSize: 20, nGenerations: 50, randomState: 42);
        AssertCancelsPromptly(() => selector.Fit(x, y));
    }
}
