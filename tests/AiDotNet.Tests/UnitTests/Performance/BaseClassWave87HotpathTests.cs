using AiDotNet.Tests.Helpers;
using System.Diagnostics;
using AiDotNet.Preprocessing.FeatureSelection.Bayesian;
using AiDotNet.Preprocessing.FeatureSelection.Constraint;
using AiDotNet.Preprocessing.FeatureSelection.CostSensitive;
using AiDotNet.Preprocessing.FeatureSelection.DomainSpecific;
using AiDotNet.Preprocessing.FeatureSelection.Fairness;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave87HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave87HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static Matrix<double> MakeFeatureMatrix(int rows, int cols, int seed)
    {
        var rng = new Random(seed);
        var m = new Matrix<double>(rows, cols);
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < cols; j++)
            {
                if (j == cols - 1)
                {
                    m[i, j] = 3.5; // binary-exact constant column
                }
                else
                {
                    double wave = Math.Sin(2.0 * Math.PI * (j + 1) * i / rows);
                    m[i, j] = wave + 0.4 * (rng.NextDouble() * 2.0 - 1.0);
                }
            }
        }

        return m;
    }

    private static Matrix<double> MakeTextMatrix(int rows, int cols, int seed)
    {
        var rng = new Random(seed);
        var m = new Matrix<double>(rows, cols);
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < cols; j++)
            {
                double p = 0.05 + 0.85 * ((double)j / Math.Max(1, cols - 1));
                m[i, j] = rng.NextDouble() < p ? rng.Next(1, 5) : 0.0;
            }
        }

        return m;
    }

    private static Matrix<float> ToFloatMatrix(Matrix<double> src)
    {
        var dst = new Matrix<float>(src.Rows, src.Columns);
        for (int i = 0; i < src.Rows; i++)
        {
            for (int j = 0; j < src.Columns; j++)
            {
                dst[i, j] = (float)src[i, j];
            }
        }

        return dst;
    }

    private static Vector<double> MakeContinuousTarget(Matrix<double> x, int seed)
    {
        var rng = new Random(seed);
        var v = new Vector<double>(x.Rows);
        for (int i = 0; i < x.Rows; i++)
        {
            v[i] = 1.6 * x[i, 0] - 0.8 * x[i, 2] + 0.3 * (rng.NextDouble() * 2.0 - 1.0);
        }

        return v;
    }

    private static Vector<double> MakeClassTarget(int rows, int classes, int seed)
    {
        var rng = new Random(seed);
        var v = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            v[i] = rng.Next(0, classes);
        }

        return v;
    }

    private static Vector<double> MakeCosts(int cols, int seed)
    {
        var rng = new Random(seed);
        var v = new Vector<double>(cols);
        for (int j = 0; j < cols; j++)
        {
            v[j] = 1.0 + 9.0 * rng.NextDouble();
        }

        return v;
    }

    private static Vector<float> ToFloatVector(Vector<double> src)
    {
        var dst = new Vector<float>(src.Length);
        for (int i = 0; i < src.Length; i++)
        {
            dst[i] = (float)src[i];
        }

        return dst;
    }

    private static void AssertMatrixClose(Matrix<double> expected, Matrix<double> actual, double tol)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        for (int i = 0; i < expected.Rows; i++)
        {
            for (int j = 0; j < expected.Columns; j++)
            {
                Assert.True(
                    Math.Abs(expected[i, j] - actual[i, j]) <= tol,
                    $"Matrix mismatch at [{i},{j}]: expected={expected[i, j]}, actual={actual[i, j]}");
            }
        }
    }

    private static void AssertMatrixClose(Matrix<float> expected, Matrix<float> actual, float tol)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        for (int i = 0; i < expected.Rows; i++)
        {
            for (int j = 0; j < expected.Columns; j++)
            {
                Assert.True(
                    Math.Abs(expected[i, j] - actual[i, j]) <= tol,
                    $"Matrix<float> mismatch at [{i},{j}]: expected={expected[i, j]}, actual={actual[i, j]}");
            }
        }
    }

    private static void AssertVectorClose(Vector<double>? expected, Vector<double>? actual, double tol)
    {
        Assert.NotNull(expected);
        Assert.NotNull(actual);
        if (expected is null || actual is null) return;
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(
                Math.Abs(expected[i] - actual[i]) <= tol,
                $"Vector mismatch at [{i}]: expected={expected[i]}, actual={actual[i]}");
        }
    }

    private static void AssertVectorClose(Vector<float>? expected, Vector<float>? actual, float tol)
    {
        Assert.NotNull(expected);
        Assert.NotNull(actual);
        if (expected is null || actual is null) return;
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(
                Math.Abs(expected[i] - actual[i]) <= tol,
                $"Vector<float> mismatch at [{i}]: expected={expected[i]}, actual={actual[i]}");
        }
    }

    [Fact]
    public void BayesianNetworkSelector_DirectCpuMatchesTapeFallback_DoubleAndFloat()
    {
        var x = MakeFeatureMatrix(96, 10, 8701);
        var y = MakeContinuousTarget(x, 8711);
        var xf = ToFloatMatrix(x);
        var yf = ToFloatVector(y);

        var fastD = new BayesianNetworkSelector<double>(nFeaturesToSelect: 4);
        var fastOutD = fastD.FitTransform(x, y);

        var tapeD = new BayesianNetworkSelector<double>(nFeaturesToSelect: 4);
        Matrix<double> tapeOutD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(x, y);
        }

        AssertVectorClose(tapeD.ConnectionStrengths, fastD.ConnectionStrengths, 1e-10);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatrixClose(tapeOutD, fastOutD, 1e-12);

        var fastF = new BayesianNetworkSelector<float>(nFeaturesToSelect: 4);
        var fastOutF = fastF.FitTransform(xf, yf);

        var tapeF = new BayesianNetworkSelector<float>(nFeaturesToSelect: 4);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
        }

        AssertVectorClose(tapeF.ConnectionStrengths, fastF.ConnectionStrengths, 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatrixClose(tapeOutF, fastOutF, 1e-5f);
    }

    [Fact]
    public void BudgetConstrainedFS_DirectCpuMatchesTapeFallback_DoubleAndFloat()
    {
        var x = MakeFeatureMatrix(96, 12, 8702);
        var y = MakeContinuousTarget(x, 8712);
        var costs = MakeCosts(12, 8722);
        var xf = ToFloatMatrix(x);
        var yf = ToFloatVector(y);
        var costsF = ToFloatVector(costs);

        var fastD = new BudgetConstrainedFS<double>(budget: 22.0, featureCosts: costs);
        var fastOutD = fastD.FitTransform(x, y);

        var tapeD = new BudgetConstrainedFS<double>(budget: 22.0, featureCosts: costs);
        Matrix<double> tapeOutD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(x, y);
        }

        AssertVectorClose(tapeD.RelevanceScores, fastD.RelevanceScores, 1e-10);
        AssertVectorClose(tapeD.ValuePerCost, fastD.ValuePerCost, 1e-10);
        Assert.True(Math.Abs(tapeD.UsedBudget - fastD.UsedBudget) <= 1e-10);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatrixClose(tapeOutD, fastOutD, 1e-12);

        var fastF = new BudgetConstrainedFS<float>(budget: 22.0, featureCosts: costsF);
        var fastOutF = fastF.FitTransform(xf, yf);

        var tapeF = new BudgetConstrainedFS<float>(budget: 22.0, featureCosts: costsF);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
        }

        AssertVectorClose(tapeF.RelevanceScores, fastF.RelevanceScores, 1e-4f);
        AssertVectorClose(tapeF.ValuePerCost, fastF.ValuePerCost, 1e-4f);
        Assert.True(Math.Abs(tapeF.UsedBudget - fastF.UsedBudget) <= 1e-3f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatrixClose(tapeOutF, fastOutF, 1e-5f);
    }

    [Fact]
    public void CostSensitiveFS_DirectCpuMatchesTapeFallback_DoubleAndFloat()
    {
        var x = MakeFeatureMatrix(96, 12, 8703);
        var y = MakeContinuousTarget(x, 8713);
        var costs = MakeCosts(12, 8723);
        var xf = ToFloatMatrix(x);
        var yf = ToFloatVector(y);
        var costsF = ToFloatVector(costs);

        var fastD = new CostSensitiveFS<double>(nFeaturesToSelect: 5, costWeight: 0.4, featureCosts: costs);
        var fastOutD = fastD.FitTransform(x, y);
        double fastTotalD = fastD.GetTotalCost();

        var tapeD = new CostSensitiveFS<double>(nFeaturesToSelect: 5, costWeight: 0.4, featureCosts: costs);
        Matrix<double> tapeOutD;
        double tapeTotalD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(x, y);
            tapeTotalD = tapeD.GetTotalCost();
        }

        AssertVectorClose(tapeD.RelevanceScores, fastD.RelevanceScores, 1e-10);
        AssertVectorClose(tapeD.CostBenefitScores, fastD.CostBenefitScores, 1e-10);
        Assert.True(Math.Abs(tapeTotalD - fastTotalD) <= 1e-10);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatrixClose(tapeOutD, fastOutD, 1e-12);

        var fastF = new CostSensitiveFS<float>(nFeaturesToSelect: 5, costWeight: 0.4, featureCosts: costsF);
        var fastOutF = fastF.FitTransform(xf, yf);
        float fastTotalF = fastF.GetTotalCost();

        var tapeF = new CostSensitiveFS<float>(nFeaturesToSelect: 5, costWeight: 0.4, featureCosts: costsF);
        Matrix<float> tapeOutF;
        float tapeTotalF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
            tapeTotalF = tapeF.GetTotalCost();
        }

        AssertVectorClose(tapeF.RelevanceScores, fastF.RelevanceScores, 1e-4f);
        AssertVectorClose(tapeF.CostBenefitScores, fastF.CostBenefitScores, 1e-4f);
        Assert.True(Math.Abs(tapeTotalF - fastTotalF) <= 1e-3f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatrixClose(tapeOutF, fastOutF, 1e-5f);
    }

    [Fact]
    public void FairFeatureSelector_DirectCpuMatchesTapeFallback_DoubleAndFloat()
    {
        var x = MakeFeatureMatrix(96, 12, 8704);
        var y = MakeContinuousTarget(x, 8714);
        var xf = ToFloatMatrix(x);
        var yf = ToFloatVector(y);

        var fastD = new FairFeatureSelector<double>(nFeaturesToSelect: 4, protectedAttributeIndex: 1, fairnessWeight: 0.5);
        var fastOutD = fastD.FitTransform(x, y);
        double fastDiD = fastD.GetDisparateImpact(x, 2);

        var tapeD = new FairFeatureSelector<double>(nFeaturesToSelect: 4, protectedAttributeIndex: 1, fairnessWeight: 0.5);
        Matrix<double> tapeOutD;
        double tapeDiD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(x, y);
            tapeDiD = tapeD.GetDisparateImpact(x, 2);
        }

        AssertVectorClose(tapeD.PredictiveScores, fastD.PredictiveScores, 1e-10);
        AssertVectorClose(tapeD.FairnessScores, fastD.FairnessScores, 1e-10);
        AssertVectorClose(tapeD.CombinedScores, fastD.CombinedScores, 1e-10);
        Assert.True(Math.Abs(tapeDiD - fastDiD) <= 1e-10);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatrixClose(tapeOutD, fastOutD, 1e-12);

        var fastF = new FairFeatureSelector<float>(nFeaturesToSelect: 4, protectedAttributeIndex: 1, fairnessWeight: 0.5);
        var fastOutF = fastF.FitTransform(xf, yf);
        float fastDiF = fastF.GetDisparateImpact(xf, 2);

        var tapeF = new FairFeatureSelector<float>(nFeaturesToSelect: 4, protectedAttributeIndex: 1, fairnessWeight: 0.5);
        Matrix<float> tapeOutF;
        float tapeDiF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
            tapeDiF = tapeF.GetDisparateImpact(xf, 2);
        }

        AssertVectorClose(tapeF.PredictiveScores, fastF.PredictiveScores, 1e-4f);
        AssertVectorClose(tapeF.FairnessScores, fastF.FairnessScores, 1e-4f);
        AssertVectorClose(tapeF.CombinedScores, fastF.CombinedScores, 1e-4f);
        Assert.True(Math.Abs(tapeDiF - fastDiF) <= 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatrixClose(tapeOutF, fastOutF, 1e-5f);
    }

    [Fact]
    public void ConstraintBasedSelector_DirectCpuMatchesTapeFallback_DoubleAndFloat()
    {
        var x = MakeFeatureMatrix(96, 12, 8705);
        var y = MakeContinuousTarget(x, 8715);
        var xf = ToFloatMatrix(x);
        var yf = ToFloatVector(y);

        int[] mandatory = new[] { 3 };
        int[] forbidden = new[] { 0 };
        int[][] groups = new[] { new[] { 4, 5 } };

        var fastD = new ConstraintBasedSelector<double>(nFeaturesToSelect: 5, mandatoryFeatures: mandatory, forbiddenFeatures: forbidden, featureGroups: groups);
        var fastOutD = fastD.FitTransform(x, y);

        var tapeD = new ConstraintBasedSelector<double>(nFeaturesToSelect: 5, mandatoryFeatures: mandatory, forbiddenFeatures: forbidden, featureGroups: groups);
        Matrix<double> tapeOutD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(x, y);
        }

        AssertVectorClose(tapeD.FeatureScores, fastD.FeatureScores, 1e-10);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatrixClose(tapeOutD, fastOutD, 1e-12);

        var fastF = new ConstraintBasedSelector<float>(nFeaturesToSelect: 5, mandatoryFeatures: mandatory, forbiddenFeatures: forbidden, featureGroups: groups);
        var fastOutF = fastF.FitTransform(xf, yf);

        var tapeF = new ConstraintBasedSelector<float>(nFeaturesToSelect: 5, mandatoryFeatures: mandatory, forbiddenFeatures: forbidden, featureGroups: groups);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
        }

        AssertVectorClose(tapeF.FeatureScores, fastF.FeatureScores, 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatrixClose(tapeOutF, fastOutF, 1e-5f);
    }

    [Fact]
    public void TextFeatureSelector_DirectCpuMatchesTapeFallback_DoubleAndFloat()
    {
        var x = MakeTextMatrix(96, 12, 8706);
        var y = MakeClassTarget(96, 3, 8716);
        var xf = ToFloatMatrix(x);
        var yf = ToFloatVector(y);

        foreach (bool useChi2 in new[] { true, false })
        {
            var fastD = new TextFeatureSelector<double>(nFeaturesToSelect: 5, minDocumentFrequency: 0.05, maxDocumentFrequency: 0.90, useChiSquare: useChi2);
            var fastOutD = fastD.FitTransform(x, y);

            var tapeD = new TextFeatureSelector<double>(nFeaturesToSelect: 5, minDocumentFrequency: 0.05, maxDocumentFrequency: 0.90, useChiSquare: useChi2);
            Matrix<double> tapeOutD;
            using (new GradientTape<double>())
            {
                tapeOutD = tapeD.FitTransform(x, y);
            }

            AssertVectorClose(tapeD.DocumentFrequencies, fastD.DocumentFrequencies, 1e-10);
            AssertVectorClose(tapeD.FeatureScores, fastD.FeatureScores, 1e-10);
            Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
            AssertMatrixClose(tapeOutD, fastOutD, 1e-12);

            var fastF = new TextFeatureSelector<float>(nFeaturesToSelect: 5, minDocumentFrequency: 0.05, maxDocumentFrequency: 0.90, useChiSquare: useChi2);
            var fastOutF = fastF.FitTransform(xf, yf);

            var tapeF = new TextFeatureSelector<float>(nFeaturesToSelect: 5, minDocumentFrequency: 0.05, maxDocumentFrequency: 0.90, useChiSquare: useChi2);
            Matrix<float> tapeOutF;
            using (new GradientTape<float>())
            {
                tapeOutF = tapeF.FitTransform(xf, yf);
            }

            AssertVectorClose(tapeF.DocumentFrequencies, fastF.DocumentFrequencies, 1e-4f);
            AssertVectorClose(tapeF.FeatureScores, fastF.FeatureScores, 1e-4f);
            Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
            AssertMatrixClose(tapeOutF, fastOutF, 1e-5f);
        }
    }

    [Fact]
    public void Wave87_Benchmarks_RawStopwatchAndGcAllocations()
    {
        var xLarge = MakeFeatureMatrix(256, 32, 8799);
        var yCont = MakeContinuousTarget(xLarge, 8798);
        var costs = MakeCosts(32, 8797);
        var xText = MakeTextMatrix(256, 32, 8796);
        var yCls = MakeClassTarget(256, 4, 8795);

        var bnCheck = new BayesianNetworkSelector<double>(nFeaturesToSelect: 8);
        var bnOut = bnCheck.FitTransform(xLarge, yCont);
        AssertSelectedColumnsMatch(xLarge, bnOut, bnCheck.SelectedIndices, expectedColumns: 8);

        RunBench("BayesianNetworkSelector(256x32)", xLarge.Rows, 8, () =>
        {
            var sel = new BayesianNetworkSelector<double>(nFeaturesToSelect: 8);
            return sel.FitTransform(xLarge, yCont);
        });

        var budgetCheck = new BudgetConstrainedFS<double>(budget: 45.0, featureCosts: costs);
        var budgetOut = budgetCheck.FitTransform(xLarge, yCont);
        var budgetSelected = budgetCheck.SelectedIndices;
        Assert.NotNull(budgetSelected);
        if (budgetSelected is not null)
        {
            Assert.True(budgetSelected.Length > 0);
            AssertSelectedColumnsMatch(xLarge, budgetOut, budgetSelected, expectedColumns: budgetSelected.Length);
            double totalCost = 0.0;
            for (int j = 0; j < budgetSelected.Length; j++)
            {
                totalCost += costs[budgetSelected[j]];
            }
            Assert.True(totalCost <= 45.0 + 1e-10);
            Assert.True(budgetCheck.UsedBudget <= 45.0 + 1e-10);
            Assert.True(Math.Abs(budgetCheck.UsedBudget - totalCost) <= 1e-10);
        }

        RunBench("BudgetConstrainedFS(256x32)", xLarge.Rows, budgetOut.Columns, () =>
        {
            var sel = new BudgetConstrainedFS<double>(budget: 45.0, featureCosts: costs);
            return sel.FitTransform(xLarge, yCont);
        });

        var csCheck = new CostSensitiveFS<double>(nFeaturesToSelect: 8, costWeight: 0.4, featureCosts: costs);
        var csOut = csCheck.FitTransform(xLarge, yCont);
        AssertSelectedColumnsMatch(xLarge, csOut, csCheck.SelectedIndices, expectedColumns: 8);

        RunBench("CostSensitiveFS(256x32)", xLarge.Rows, 8, () =>
        {
            var sel = new CostSensitiveFS<double>(nFeaturesToSelect: 8, costWeight: 0.4, featureCosts: costs);
            return sel.FitTransform(xLarge, yCont);
        });

        var fairCheck = new FairFeatureSelector<double>(nFeaturesToSelect: 8, protectedAttributeIndex: 1, fairnessWeight: 0.5);
        var fairOut = fairCheck.FitTransform(xLarge, yCont);
        AssertSelectedColumnsMatch(xLarge, fairOut, fairCheck.SelectedIndices, expectedColumns: 8);

        RunBench("FairFeatureSelector(256x32)", xLarge.Rows, 8, () =>
        {
            var sel = new FairFeatureSelector<double>(nFeaturesToSelect: 8, protectedAttributeIndex: 1, fairnessWeight: 0.5);
            return sel.FitTransform(xLarge, yCont);
        });

        var cbCheck = new ConstraintBasedSelector<double>(nFeaturesToSelect: 8, mandatoryFeatures: new[] { 2 }, forbiddenFeatures: new[] { 0 }, featureGroups: new[] { new[] { 4, 5 } });
        var cbOut = cbCheck.FitTransform(xLarge, yCont);
        AssertSelectedColumnsMatch(xLarge, cbOut, cbCheck.SelectedIndices, expectedColumns: 8);
        if (cbCheck.SelectedIndices is not null)
        {
            Assert.Contains(2, cbCheck.SelectedIndices);
            Assert.DoesNotContain(0, cbCheck.SelectedIndices);
        }

        RunBench("ConstraintBasedSelector(256x32)", xLarge.Rows, 8, () =>
        {
            var sel = new ConstraintBasedSelector<double>(nFeaturesToSelect: 8, mandatoryFeatures: new[] { 2 }, forbiddenFeatures: new[] { 0 }, featureGroups: new[] { new[] { 4, 5 } });
            return sel.FitTransform(xLarge, yCont);
        });

        var textCheck = new TextFeatureSelector<double>(nFeaturesToSelect: 8, minDocumentFrequency: 0.05, maxDocumentFrequency: 0.95, useChiSquare: true);
        var textOut = textCheck.FitTransform(xText, yCls);
        AssertSelectedColumnsMatch(xText, textOut, textCheck.SelectedIndices, expectedColumns: 8);

        RunBench("TextFeatureSelector(256x32,chi2)", xText.Rows, 8, () =>
        {
            var sel = new TextFeatureSelector<double>(nFeaturesToSelect: 8, minDocumentFrequency: 0.05, maxDocumentFrequency: 0.95, useChiSquare: true);
            return sel.FitTransform(xText, yCls);
        });
    }

    private static void AssertSelectedColumnsMatch(Matrix<double> source, Matrix<double> result, int[]? selectedIndices, int expectedColumns)
    {
        Assert.NotNull(selectedIndices);
        if (selectedIndices is null)
        {
            return;
        }

        Assert.Equal(expectedColumns, selectedIndices.Length);
        Assert.Equal(source.Rows, result.Rows);
        Assert.Equal(expectedColumns, result.Columns);
        for (int i = 0; i < result.Rows; i++)
        {
            for (int j = 0; j < result.Columns; j++)
            {
                Assert.Equal(source[i, selectedIndices[j]], result[i, j]);
            }
        }
    }

    private void RunBench(string name, int expectedRows, int expectedColumns, Func<Matrix<double>> action)
    {
        const int warmup = 2;
        const int runs = 7;
        for (int i = 0; i < warmup; i++)
        {
            var warm = action();
            Assert.Equal(expectedRows, warm.Rows);
            Assert.Equal(expectedColumns, warm.Columns);
        }

        var ms = new double[runs];
        var bytes = new long[runs];
        for (int i = 0; i < runs; i++)
        {
            long allocBefore = AllocationMeter.GetAllocatedBytes();
            long t0 = Stopwatch.GetTimestamp();
            var result = action();
            long t1 = Stopwatch.GetTimestamp();
            long allocAfter = AllocationMeter.GetAllocatedBytes();
            Assert.Equal(expectedRows, result.Rows);
            Assert.Equal(expectedColumns, result.Columns);
            ms[i] = (t1 - t0) * 1000.0 / Stopwatch.Frequency;
            bytes[i] = allocAfter - allocBefore;
            Assert.True(ms[i] >= 0.0);
            Assert.True(bytes[i] >= 0);
        }

        Array.Sort(ms);
        Array.Sort(bytes);
        _output.WriteLine($"BENCH|{name}|median_ms={ms[runs / 2]:F4}|median_bytes={bytes[runs / 2]}");
    }
}
