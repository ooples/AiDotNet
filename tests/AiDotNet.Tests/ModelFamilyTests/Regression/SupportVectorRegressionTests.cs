using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class SupportVectorRegressionTests : RegressionModelTestBase
{
    /// <summary>Not equivariant under a rescaling of the targets (issue #2809); see the reason.</summary>
    protected override TargetEquivariance ScaleEquivariance => TargetEquivariance.NotEquivariant(
        "The epsilon-insensitive tube and the cost C are fixed in target units, so rescaling the targets changes which rows are support vectors");

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new SupportVectorRegression<double>();

    protected override string? Reference => "sklearn.svm.SVR(kernel='rbf', C=100, epsilon=10, gamma=10)";

    /// <summary>Issue #2819's settings: C = std(y), epsilon = 5% of the target range, gamma = 1 / sum Var(X_j).</summary>
    private const string IssueSettings = "sklearn.svm.SVR(C=std(y), epsilon=0.05*range(y), gamma=1/sum Var(X_j)) (#2819 issue settings)";

    /// <summary>The defaults, which are scikit-learn's: C = 1, epsilon = 0.1, gamma = 'scale'.</summary>
    private const string Defaults = "sklearn.svm.SVR() defaults: C=1, epsilon=0.1, gamma='scale' (#2819)";

    protected override IEnumerable<string> FurtherReferences => new[] { IssueSettings, Defaults };

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
    {
        if (reference.Reference == Defaults)
        {
            return new SupportVectorRegression<double>();
        }

        if (reference.Reference == IssueSettings)
        {
            var data = reference.LoadData();
            var y = data.TrainY.ToArray();
            double mean = y.Average();
            double std = Math.Sqrt(y.Sum(v => (v - mean) * (v - mean)) / y.Length);
            double totalVariance = 0;
            for (int j = 0; j < data.TrainX.Columns; j++)
            {
                var column = data.TrainX.GetColumn(j).ToArray();
                double columnMean = column.Average();
                totalVariance += column.Sum(v => (v - columnMean) * (v - columnMean)) / column.Length;
            }

            return new SupportVectorRegression<double>(new SupportVectorRegressionOptions
            {
                KernelType = KernelType.RBF,
                C = std,
                Epsilon = 0.05 * (y.Max() - y.Min()),
                Gamma = 1.0 / totalVariance,
            });
        }

        return new SupportVectorRegression<double>(new SupportVectorRegressionOptions { KernelType = KernelType.RBF, C = 100, Epsilon = 10, Gamma = 10, Tolerance = 1e-10, MaxIterations = 1000000 });
    }

    /// <summary>
    /// SVR defaults to an RBF kernel (as scikit-learn's SVR does), whose influence decays with
    /// distance from the training points. Probing from -5 to 15 leaves the training support, where
    /// the prediction correctly relaxes toward the bias instead of continuing to rise, so the
    /// linear-extrapolation invariant does not apply.
    /// </summary>
    protected override bool MonotonicResponseInvariantApplicable => false;

    [Xunit.Fact]
    public void TrainAndPredict_IsInvariantToRowPermutationAndReversal()
    {
        var rng = new Random(2026);
        int n = 40;
        int d = 3;
        var x = new Matrix<double>(n, d);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            double x0 = rng.NextDouble() * 4.0 - 2.0;
            double x1 = rng.NextDouble() * 4.0 - 2.0;
            double x2 = rng.NextDouble() * 4.0 - 2.0;
            x[i, 0] = x0;
            x[i, 1] = x1;
            x[i, 2] = x2;
            y[i] = Math.Sin(x0) + 0.5 * x1 * x1 - 0.3 * x2;
        }

        var testX = new Matrix<double>(10, d);
        for (int i = 0; i < 10; i++)
        {
            for (int j = 0; j < d; j++)
            {
                testX[i, j] = rng.NextDouble() * 4.0 - 2.0;
            }
        }

        var original = new SupportVectorRegression<double>();
        original.Train(x, y);
        var originalPred = original.Predict(testX);

        // Reversed row order
        var revX = new Matrix<double>(n, d);
        var revY = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            int src = n - 1 - i;
            for (int j = 0; j < d; j++) revX[i, j] = x[src, j];
            revY[i] = y[src];
        }
        var reversed = new SupportVectorRegression<double>();
        reversed.Train(revX, revY);
        var reversedPred = reversed.Predict(testX);

        // Random permutation
        int[] perm = Enumerable.Range(0, n).OrderBy(_ => rng.Next()).ToArray();
        var permX = new Matrix<double>(n, d);
        var permY = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            int src = perm[i];
            for (int j = 0; j < d; j++) permX[i, j] = x[src, j];
            permY[i] = y[src];
        }
        var permuted = new SupportVectorRegression<double>();
        permuted.Train(permX, permY);
        var permutedPred = permuted.Predict(testX);

        for (int i = 0; i < testX.Rows; i++)
        {
            Xunit.Assert.Equal(originalPred[i], reversedPred[i], precision: 12);
            Xunit.Assert.Equal(originalPred[i], permutedPred[i], precision: 12);
        }
    }
}
