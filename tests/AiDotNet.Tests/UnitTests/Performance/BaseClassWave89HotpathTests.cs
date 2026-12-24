using AiDotNet.Tests.Helpers;
using System.Diagnostics;
using AiDotNet.Preprocessing.FeatureSelection.Kernel;
using AiDotNet.Preprocessing.FeatureSelection.Moment;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave89HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave89HotpathTests(ITestOutputHelper output)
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
                    double u = rng.NextDouble();
                    double skewed = Math.Pow(u, 1.0 + 0.35 * (j % 4));
                    m[i, j] = 0.5 + 0.2 * j + skewed + 0.25 * Math.Sin(2.0 * Math.PI * (j + 1) * i / rows);
                }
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
            v[i] = 1.5 * x[i, 0] - 0.8 * x[i, 1] + 0.3 * (rng.NextDouble() * 2.0 - 1.0);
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
    public void MMDBasedSelector_DirectCpuMatchesTapeFallback_DoubleAndFloat()
    {
        var x = MakeFeatureMatrix(64, 8, 8901);
        var y = MakeClassTarget(64, 3, 8911);
        var xf = ToFloatMatrix(x);
        var yf = ToFloatVector(y);

        var fastD = new MMDBasedSelector<double>(nFeaturesToSelect: 4, gamma: 0.5);
        var fastOutD = fastD.FitTransform(x, y);

        var tapeD = new MMDBasedSelector<double>(nFeaturesToSelect: 4, gamma: 0.5);
        Matrix<double> tapeOutD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(x, y);
        }

        AssertVectorClose(tapeD.MMDScores, fastD.MMDScores, 1e-10);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatrixClose(tapeOutD, fastOutD, 1e-12);

        var fastF = new MMDBasedSelector<float>(nFeaturesToSelect: 4, gamma: 0.5);
        var fastOutF = fastF.FitTransform(xf, yf);

        var tapeF = new MMDBasedSelector<float>(nFeaturesToSelect: 4, gamma: 0.5);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
        }

        AssertVectorClose(tapeF.MMDScores, fastF.MMDScores, 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatrixClose(tapeOutF, fastOutF, 1e-5f);
    }

    [Fact]
    public void PolynomialKernelSelector_DirectCpuMatchesTapeFallback_DoubleAndFloat()
    {
        var x = MakeFeatureMatrix(64, 8, 8902);
        var y = MakeContinuousTarget(x, 8912);
        var xf = ToFloatMatrix(x);
        var yf = ToFloatVector(y);

        var fastD = new PolynomialKernelSelector<double>(nFeaturesToSelect: 4, degree: 3, coef0: 1.0);
        var fastOutD = fastD.FitTransform(x, y);

        var tapeD = new PolynomialKernelSelector<double>(nFeaturesToSelect: 4, degree: 3, coef0: 1.0);
        Matrix<double> tapeOutD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(x, y);
        }

        AssertVectorClose(tapeD.KernelScores, fastD.KernelScores, 1e-8);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatrixClose(tapeOutD, fastOutD, 1e-12);

        var fastF = new PolynomialKernelSelector<float>(nFeaturesToSelect: 4, degree: 3, coef0: 1.0);
        var fastOutF = fastF.FitTransform(xf, yf);

        var tapeF = new PolynomialKernelSelector<float>(nFeaturesToSelect: 4, degree: 3, coef0: 1.0);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
        }

        AssertVectorClose(tapeF.KernelScores, fastF.KernelScores, 1e-3f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatrixClose(tapeOutF, fastOutF, 1e-5f);
    }

    [Fact]
    public void RBFKernelSelector_DirectCpuMatchesTapeFallback_DoubleAndFloat()
    {
        var x = MakeFeatureMatrix(64, 8, 8903);
        var y = MakeClassTarget(64, 3, 8913);
        var xf = ToFloatMatrix(x);
        var yf = ToFloatVector(y);

        var fastD = new RBFKernelSelector<double>(nFeaturesToSelect: 4, gamma: 0.5);
        var fastOutD = fastD.FitTransform(x, y);

        var tapeD = new RBFKernelSelector<double>(nFeaturesToSelect: 4, gamma: 0.5);
        Matrix<double> tapeOutD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(x, y);
        }

        AssertVectorClose(tapeD.KernelScores, fastD.KernelScores, 1e-10);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatrixClose(tapeOutD, fastOutD, 1e-12);

        var fastF = new RBFKernelSelector<float>(nFeaturesToSelect: 4, gamma: 0.5);
        var fastOutF = fastF.FitTransform(xf, yf);

        var tapeF = new RBFKernelSelector<float>(nFeaturesToSelect: 4, gamma: 0.5);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
        }

        AssertVectorClose(tapeF.KernelScores, fastF.KernelScores, 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatrixClose(tapeOutF, fastOutF, 1e-5f);
    }

    [Fact]
    public void CoefOfVariationSelector_DirectCpuMatchesTapeFallback_DoubleAndFloat()
    {
        var x = MakeFeatureMatrix(96, 10, 8904);
        var xf = ToFloatMatrix(x);

        foreach (bool preferHigh in new[] { true, false })
        {
            var fastD = new CoefOfVariationSelector<double>(nFeaturesToSelect: 4, preferHighCV: preferHigh);
            var fastOutD = fastD.FitTransform(x);

            var tapeD = new CoefOfVariationSelector<double>(nFeaturesToSelect: 4, preferHighCV: preferHigh);
            Matrix<double> tapeOutD;
            using (new GradientTape<double>())
            {
                tapeOutD = tapeD.FitTransform(x);
            }

            AssertVectorClose(tapeD.CVValues, fastD.CVValues, 1e-10);
            Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
            AssertMatrixClose(tapeOutD, fastOutD, 1e-12);

            var fastF = new CoefOfVariationSelector<float>(nFeaturesToSelect: 4, preferHighCV: preferHigh);
            var fastOutF = fastF.FitTransform(xf);

            var tapeF = new CoefOfVariationSelector<float>(nFeaturesToSelect: 4, preferHighCV: preferHigh);
            Matrix<float> tapeOutF;
            using (new GradientTape<float>())
            {
                tapeOutF = tapeF.FitTransform(xf);
            }

            AssertVectorClose(tapeF.CVValues, fastF.CVValues, 1e-4f);
            Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
            AssertMatrixClose(tapeOutF, fastOutF, 1e-5f);
        }
    }

    [Fact]
    public void KurtosisSelector_DirectCpuMatchesTapeFallback_DoubleAndFloat()
    {
        var x = MakeFeatureMatrix(96, 10, 8905);
        var xf = ToFloatMatrix(x);

        foreach (bool preferHigh in new[] { true, false })
        {
            var fastD = new KurtosisSelector<double>(nFeaturesToSelect: 4, preferHighKurtosis: preferHigh);
            var fastOutD = fastD.FitTransform(x);

            var tapeD = new KurtosisSelector<double>(nFeaturesToSelect: 4, preferHighKurtosis: preferHigh);
            Matrix<double> tapeOutD;
            using (new GradientTape<double>())
            {
                tapeOutD = tapeD.FitTransform(x);
            }

            AssertVectorClose(tapeD.KurtosisValues, fastD.KurtosisValues, 1e-10);
            Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
            AssertMatrixClose(tapeOutD, fastOutD, 1e-12);

            var fastF = new KurtosisSelector<float>(nFeaturesToSelect: 4, preferHighKurtosis: preferHigh);
            var fastOutF = fastF.FitTransform(xf);

            var tapeF = new KurtosisSelector<float>(nFeaturesToSelect: 4, preferHighKurtosis: preferHigh);
            Matrix<float> tapeOutF;
            using (new GradientTape<float>())
            {
                tapeOutF = tapeF.FitTransform(xf);
            }

            AssertVectorClose(tapeF.KurtosisValues, fastF.KurtosisValues, 1e-4f);
            Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
            AssertMatrixClose(tapeOutF, fastOutF, 1e-5f);
        }
    }

    [Fact]
    public void SkewnessSelector_DirectCpuMatchesTapeFallback_DoubleAndFloat()
    {
        var x = MakeFeatureMatrix(96, 10, 8906);
        var xf = ToFloatMatrix(x);

        foreach (bool preferHigh in new[] { true, false })
        {
            var fastD = new SkewnessSelector<double>(nFeaturesToSelect: 4, preferHighSkewness: preferHigh);
            var fastOutD = fastD.FitTransform(x);

            var tapeD = new SkewnessSelector<double>(nFeaturesToSelect: 4, preferHighSkewness: preferHigh);
            Matrix<double> tapeOutD;
            using (new GradientTape<double>())
            {
                tapeOutD = tapeD.FitTransform(x);
            }

            AssertVectorClose(tapeD.SkewnessValues, fastD.SkewnessValues, 1e-10);
            Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
            AssertMatrixClose(tapeOutD, fastOutD, 1e-12);

            var fastF = new SkewnessSelector<float>(nFeaturesToSelect: 4, preferHighSkewness: preferHigh);
            var fastOutF = fastF.FitTransform(xf);

            var tapeF = new SkewnessSelector<float>(nFeaturesToSelect: 4, preferHighSkewness: preferHigh);
            Matrix<float> tapeOutF;
            using (new GradientTape<float>())
            {
                tapeOutF = tapeF.FitTransform(xf);
            }

            AssertVectorClose(tapeF.SkewnessValues, fastF.SkewnessValues, 1e-4f);
            Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
            AssertMatrixClose(tapeOutF, fastOutF, 1e-5f);
        }
    }

    [Fact]
    public void Wave89_Benchmarks_RawStopwatchAndGcAllocations()
    {
        var xKernel = MakeFeatureMatrix(128, 16, 8999);
        var yKernelCls = MakeClassTarget(128, 3, 8998);
        var yKernelCont = MakeContinuousTarget(xKernel, 8997);
        var xMoment = MakeFeatureMatrix(256, 32, 8996);

        RunBench("MMDBasedSelector(128x16,3cls)", 128, 6, () =>
        {
            var sel = new MMDBasedSelector<double>(nFeaturesToSelect: 6, gamma: 0.5);
            return sel.FitTransform(xKernel, yKernelCls);
        });

        RunBench("PolynomialKernelSelector(128x16,d=3)", 128, 6, () =>
        {
            var sel = new PolynomialKernelSelector<double>(nFeaturesToSelect: 6, degree: 3, coef0: 1.0);
            return sel.FitTransform(xKernel, yKernelCont);
        });

        RunBench("RBFKernelSelector(128x16)", 128, 6, () =>
        {
            var sel = new RBFKernelSelector<double>(nFeaturesToSelect: 6, gamma: 0.5);
            return sel.FitTransform(xKernel, yKernelCls);
        });

        RunBench("CoefOfVariationSelector(256x32)", 256, 8, () =>
        {
            var sel = new CoefOfVariationSelector<double>(nFeaturesToSelect: 8, preferHighCV: true);
            return sel.FitTransform(xMoment);
        });

        RunBench("KurtosisSelector(256x32)", 256, 8, () =>
        {
            var sel = new KurtosisSelector<double>(nFeaturesToSelect: 8, preferHighKurtosis: true);
            return sel.FitTransform(xMoment);
        });

        RunBench("SkewnessSelector(256x32)", 256, 8, () =>
        {
            var sel = new SkewnessSelector<double>(nFeaturesToSelect: 8, preferHighSkewness: true);
            return sel.FitTransform(xMoment);
        });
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
