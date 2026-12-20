using System;
using System.Diagnostics;
using AiDotNet.Tests.Helpers;
using AiDotNet.Preprocessing.Encoders;
using AiDotNet.Preprocessing.Imputers;
using AiDotNet.Preprocessing.PowerTransforms;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave41HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave41HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static Matrix<double> MakeCategoricalDouble(int rows, int cols, int nCats, int seed, double unknownChance = 0.0)
    {
        var rng = new Random(seed);
        var m = new Matrix<double>(rows, cols);
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < cols; j++)
            {
                if (unknownChance > 0.0 && rng.NextDouble() < unknownChance)
                {
                    m[i, j] = 999.0 + j;
                }
                else
                {
                    m[i, j] = rng.Next(0, nCats) * 2.0 + 1.0;
                }
            }
        }
        return m;
    }

    private static Matrix<float> ToFloat(Matrix<double> d)
    {
        var f = new Matrix<float>(d.Rows, d.Columns);
        for (int i = 0; i < d.Rows; i++)
        {
            for (int j = 0; j < d.Columns; j++)
            {
                f[i, j] = (float)d[i, j];
            }
        }
        return f;
    }

    private static Vector<double> MakeTargetDouble(int rows, int seed)
    {
        var rng = new Random(seed);
        var v = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            v[i] = rng.NextDouble() * 10.0 - 3.0;
        }
        return v;
    }

    private static Vector<float> ToFloat(Vector<double> d)
    {
        var f = new Vector<float>(d.Length);
        for (int i = 0; i < d.Length; i++)
        {
            f[i] = (float)d[i];
        }
        return f;
    }

    private static Matrix<double> MakeContinuousDouble(int rows, int cols, int seed, bool positiveOnly = false, double nanChance = 0.0)
    {
        var rng = new Random(seed);
        var m = new Matrix<double>(rows, cols);
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < cols; j++)
            {
                if (nanChance > 0.0 && rng.NextDouble() < nanChance)
                {
                    m[i, j] = double.NaN;
                }
                else if (positiveOnly)
                {
                    m[i, j] = Math.Exp(rng.NextDouble() * 2.5 - 0.5) + 0.1;
                }
                else
                {
                    m[i, j] = (rng.NextDouble() * 6.0 - 3.0) * (1.0 + 0.1 * j);
                }
            }
        }
        return m;
    }

    private static void AssertMatrixClose(Matrix<double> expected, Matrix<double> actual, double tol)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        for (int i = 0; i < expected.Rows; i++)
        {
            for (int j = 0; j < expected.Columns; j++)
            {
                double e = expected[i, j];
                double a = actual[i, j];
                if (double.IsNaN(e))
                {
                    Assert.True(double.IsNaN(a), $"Expected NaN at [{i},{j}], got {a}");
                }
                else
                {
                    Assert.True(Math.Abs(e - a) <= tol, $"Mismatch at [{i},{j}]: expected {e}, actual {a}, diff {Math.Abs(e - a)}");
                }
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
                float e = expected[i, j];
                float a = actual[i, j];
                if (float.IsNaN(e))
                {
                    Assert.True(float.IsNaN(a), $"Expected NaN at [{i},{j}], got {a}");
                }
                else
                {
                    Assert.True(Math.Abs(e - a) <= tol, $"Mismatch at [{i},{j}]: expected {e}, actual {a}, diff {Math.Abs(e - a)}");
                }
            }
        }
    }

    [Fact]
    public void CatBoostEncoder_FitTransformWithTarget_Parity()
    {
        var trainD = MakeCategoricalDouble(96, 6, 8, 4101);
        var targetD = MakeTargetDouble(96, 4102);
        var testD = MakeCategoricalDouble(48, 6, 8, 4103, unknownChance: 0.15);
        int[] cols = new[] { 0, 2, 3, 5 };

        var fast = new CatBoostEncoder<double>(1.5, CatBoostHandleUnknown.UseGlobalMean, 42, cols);
        var ftFast = fast.FitTransform(trainD, targetD);
        var tFast = fast.Transform(testD);

        Matrix<double> ftRef;
        Matrix<double> tRef;
        using (new GradientTape<double>())
        {
            var slow = new CatBoostEncoder<double>(1.5, CatBoostHandleUnknown.UseGlobalMean, 42, cols);
            ftRef = slow.FitTransform(trainD, targetD);
            tRef = slow.Transform(testD);
        }
        AssertMatrixClose(ftRef, ftFast, 1e-11);
        AssertMatrixClose(tRef, tFast, 1e-11);

        var trainF = ToFloat(trainD);
        var targetF = ToFloat(targetD);
        var testF = ToFloat(testD);
        var fastF = new CatBoostEncoder<float>(1.5, CatBoostHandleUnknown.UseGlobalMean, 42, cols);
        var ftFastF = fastF.FitTransform(trainF, targetF);
        var tFastF = fastF.Transform(testF);

        Matrix<float> ftRefF;
        Matrix<float> tRefF;
        using (new GradientTape<float>())
        {
            var slowF = new CatBoostEncoder<float>(1.5, CatBoostHandleUnknown.UseGlobalMean, 42, cols);
            ftRefF = slowF.FitTransform(trainF, targetF);
            tRefF = slowF.Transform(testF);
        }
        AssertMatrixClose(ftRefF, ftFastF, 1e-4f);
        AssertMatrixClose(tRefF, tFastF, 1e-4f);
    }

    [Fact]
    public void JamesSteinEncoder_FitTransform_Parity()
    {
        var trainD = MakeCategoricalDouble(96, 6, 8, 4111);
        var targetD = MakeTargetDouble(96, 4112);
        var testD = MakeCategoricalDouble(48, 6, 8, 4113, unknownChance: 0.15);
        int[] cols = new[] { 0, 1, 4, 5 };

        var fast = new JamesSteinEncoder<double>(JamesSteinHandleUnknown.UseGlobalMean, cols);
        fast.Fit(trainD, targetD);
        var outFast = fast.Transform(testD);

        Matrix<double> outRef;
        using (new GradientTape<double>())
        {
            var slow = new JamesSteinEncoder<double>(JamesSteinHandleUnknown.UseGlobalMean, cols);
            slow.Fit(trainD, targetD);
            outRef = slow.Transform(testD);
        }
        AssertMatrixClose(outRef, outFast, 1e-10);

        var trainF = ToFloat(trainD);
        var targetF = ToFloat(targetD);
        var testF = ToFloat(testD);
        var fastF = new JamesSteinEncoder<float>(JamesSteinHandleUnknown.UseGlobalMean, cols);
        fastF.Fit(trainF, targetF);
        var outFastF = fastF.Transform(testF);

        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new JamesSteinEncoder<float>(JamesSteinHandleUnknown.UseGlobalMean, cols);
            slowF.Fit(trainF, targetF);
            outRefF = slowF.Transform(testF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-4f);
    }

    [Fact]
    public void LeaveOneOutEncoder_FitTransformWithTarget_Parity()
    {
        var trainD = MakeCategoricalDouble(96, 6, 8, 4121);
        var targetD = MakeTargetDouble(96, 4122);
        var testD = MakeCategoricalDouble(48, 6, 8, 4123, unknownChance: 0.15);
        int[] cols = new[] { 1, 2, 3, 5 };

        var fast = new LeaveOneOutEncoder<double>(2.0, LeaveOneOutHandleUnknown.UseGlobalMean, cols);
        var ftFast = fast.FitTransform(trainD, targetD);
        var tFast = fast.Transform(testD);

        Matrix<double> ftRef;
        Matrix<double> tRef;
        using (new GradientTape<double>())
        {
            var slow = new LeaveOneOutEncoder<double>(2.0, LeaveOneOutHandleUnknown.UseGlobalMean, cols);
            ftRef = slow.FitTransform(trainD, targetD);
            tRef = slow.Transform(testD);
        }
        AssertMatrixClose(ftRef, ftFast, 1e-11);
        AssertMatrixClose(tRef, tFast, 1e-11);

        var trainF = ToFloat(trainD);
        var targetF = ToFloat(targetD);
        var testF = ToFloat(testD);
        var fastF = new LeaveOneOutEncoder<float>(2.0, LeaveOneOutHandleUnknown.UseGlobalMean, cols);
        var ftFastF = fastF.FitTransform(trainF, targetF);
        var tFastF = fastF.Transform(testF);

        Matrix<float> ftRefF;
        Matrix<float> tRefF;
        using (new GradientTape<float>())
        {
            var slowF = new LeaveOneOutEncoder<float>(2.0, LeaveOneOutHandleUnknown.UseGlobalMean, cols);
            ftRefF = slowF.FitTransform(trainF, targetF);
            tRefF = slowF.Transform(testF);
        }
        AssertMatrixClose(ftRefF, ftFastF, 1e-4f);
        AssertMatrixClose(tRefF, tFastF, 1e-4f);
    }

    [Fact]
    public void PowerTransformer_FitTransformInverse_Parity()
    {
        int[] cols = new[] { 0, 2, 3 };

        // Yeo-Johnson (with negatives, zeros, and NaNs)
        var yjD = MakeContinuousDouble(96, 4, 4131, positiveOnly: false, nanChance: 0.05);
        var fastYj = new PowerTransformer<double>(PowerTransformMethod.YeoJohnson, standardize: true, cols);
        fastYj.Fit(yjD);
        var tFastYj = fastYj.Transform(yjD);
        var iFastYj = fastYj.InverseTransform(tFastYj);

        Matrix<double> tRefYj;
        Matrix<double> iRefYj;
        using (new GradientTape<double>())
        {
            var slowYj = new PowerTransformer<double>(PowerTransformMethod.YeoJohnson, standardize: true, cols);
            slowYj.Fit(yjD);
            tRefYj = slowYj.Transform(yjD);
            iRefYj = slowYj.InverseTransform(tRefYj);
        }
        AssertMatrixClose(tRefYj, tFastYj, 1e-9);
        AssertMatrixClose(iRefYj, iFastYj, 1e-8);

        // Box-Cox (strictly positive; no NaN because Engine.TensorLog clamps NaN on fallback path)
        var bcD = MakeContinuousDouble(96, 4, 4132, positiveOnly: true, nanChance: 0.0);
        var fastBc = new PowerTransformer<double>(PowerTransformMethod.BoxCox, standardize: false, cols);
        fastBc.Fit(bcD);
        var tFastBc = fastBc.Transform(bcD);
        var iFastBc = fastBc.InverseTransform(tFastBc);

        Matrix<double> tRefBc;
        Matrix<double> iRefBc;
        using (new GradientTape<double>())
        {
            var slowBc = new PowerTransformer<double>(PowerTransformMethod.BoxCox, standardize: false, cols);
            slowBc.Fit(bcD);
            tRefBc = slowBc.Transform(bcD);
            iRefBc = slowBc.InverseTransform(tRefBc);
        }
        AssertMatrixClose(tRefBc, tFastBc, 1e-9);
        AssertMatrixClose(iRefBc, iFastBc, 1e-8);

        // Float parity
        var yjF = ToFloat(yjD);
        var fastYjF = new PowerTransformer<float>(PowerTransformMethod.YeoJohnson, standardize: true, cols);
        fastYjF.Fit(yjF);
        var tFastYjF = fastYjF.Transform(yjF);
        var iFastYjF = fastYjF.InverseTransform(tFastYjF);

        Matrix<float> tRefYjF;
        Matrix<float> iRefYjF;
        using (new GradientTape<float>())
        {
            var slowYjF = new PowerTransformer<float>(PowerTransformMethod.YeoJohnson, standardize: true, cols);
            slowYjF.Fit(yjF);
            tRefYjF = slowYjF.Transform(yjF);
            iRefYjF = slowYjF.InverseTransform(tRefYjF);
        }
        AssertMatrixClose(tRefYjF, tFastYjF, 1e-4f);
        AssertMatrixClose(iRefYjF, iFastYjF, 1e-4f);
    }

    [Fact]
    public void QuantileTransformer_FitTransformInverse_Parity()
    {
        var dataD = MakeContinuousDouble(128, 6, 4141, positiveOnly: false, nanChance: 0.05);
        var testD = MakeContinuousDouble(64, 6, 4142, positiveOnly: false, nanChance: 0.05);
        int[] cols = new[] { 0, 1, 3, 5 };

        var fast = new QuantileTransformer<double>(OutputDistributionType.Uniform, nQuantiles: 50, cols);
        fast.Fit(dataD);
        var tFast = fast.Transform(testD);
        var iFast = fast.InverseTransform(tFast);

        Matrix<double> tRef;
        Matrix<double> iRef;
        using (new GradientTape<double>())
        {
            var slow = new QuantileTransformer<double>(OutputDistributionType.Uniform, nQuantiles: 50, cols);
            slow.Fit(dataD);
            tRef = slow.Transform(testD);
            iRef = slow.InverseTransform(tRef);
        }
        AssertMatrixClose(tRef, tFast, 1e-11);
        AssertMatrixClose(iRef, iFast, 1e-10);

        var dataF = ToFloat(dataD);
        var testF = ToFloat(testD);
        var fastF = new QuantileTransformer<float>(OutputDistributionType.Uniform, nQuantiles: 50, cols);
        fastF.Fit(dataF);
        var tFastF = fastF.Transform(testF);
        var iFastF = fastF.InverseTransform(tFastF);

        Matrix<float> tRefF;
        Matrix<float> iRefF;
        using (new GradientTape<float>())
        {
            var slowF = new QuantileTransformer<float>(OutputDistributionType.Uniform, nQuantiles: 50, cols);
            slowF.Fit(dataF);
            tRefF = slowF.Transform(testF);
            iRefF = slowF.InverseTransform(tRefF);
        }
        AssertMatrixClose(tRefF, tFastF, 1e-5f);
        AssertMatrixClose(iRefF, iFastF, 1e-4f);
    }

    [Fact]
    public void KNNImputer_Transform_Parity()
    {
        var trainD = MakeContinuousDouble(64, 6, 4151, positiveOnly: false, nanChance: 0.12);
        var testD = MakeContinuousDouble(32, 6, 4152, positiveOnly: false, nanChance: 0.18);
        int[] cols = new[] { 0, 2, 3, 5 };

        foreach (var w in new[] { KNNWeights.Uniform, KNNWeights.Distance })
        {
            var fast = new KNNImputer<double>(nNeighbors: 5, weights: w, missingValue: double.NaN, columnIndices: cols);
            fast.Fit(trainD);
            var outFast = fast.Transform(testD);

            Matrix<double> outRef;
            using (new GradientTape<double>())
            {
                var slow = new KNNImputer<double>(nNeighbors: 5, weights: w, missingValue: double.NaN, columnIndices: cols);
                slow.Fit(trainD);
                outRef = slow.Transform(testD);
            }
            AssertMatrixClose(outRef, outFast, 1e-11);
        }

        var trainF = ToFloat(trainD);
        var testF = ToFloat(testD);
        var fastF = new KNNImputer<float>(nNeighbors: 5, weights: KNNWeights.Distance, missingValue: double.NaN, columnIndices: cols);
        fastF.Fit(trainF);
        var outFastF = fastF.Transform(testF);

        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new KNNImputer<float>(nNeighbors: 5, weights: KNNWeights.Distance, missingValue: double.NaN, columnIndices: cols);
            slowF.Fit(trainF);
            outRefF = slowF.Transform(testF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void Wave41_Benchmarks_Report()
    {
        var catData = MakeCategoricalDouble(1024, 16, 8, 4190);
        var target = MakeTargetDouble(1024, 4191);
        var contData = MakeContinuousDouble(1024, 16, 4192, positiveOnly: false, nanChance: 0.02);
        var knnTrain = MakeContinuousDouble(128, 8, 4193, positiveOnly: false, nanChance: 0.10);
        var knnTest = MakeContinuousDouble(64, 8, 4194, positiveOnly: false, nanChance: 0.15);

        var pt = new PowerTransformer<double>(PowerTransformMethod.YeoJohnson, standardize: true);
        pt.Fit(contData);
        var ptTrans = pt.Transform(contData);

        var qt = new QuantileTransformer<double>(OutputDistributionType.Uniform, nQuantiles: 100);
        qt.Fit(contData);
        var qtTrans = qt.Transform(contData);

        var knn = new KNNImputer<double>(nNeighbors: 5, weights: KNNWeights.Distance);
        knn.Fit(knnTrain);

        Bench("CatBoostEncoder.FitTransform", () =>
        {
            var e = new CatBoostEncoder<double>(1.0, CatBoostHandleUnknown.UseGlobalMean, 42);
            return e.FitTransform(catData, target);
        });
        Bench("JamesSteinEncoder.FitTransform", () =>
        {
            var e = new JamesSteinEncoder<double>();
            return e.FitTransform(catData, target);
        });
        Bench("LeaveOneOutEncoder.FitTransform", () =>
        {
            var e = new LeaveOneOutEncoder<double>(1.0);
            return e.FitTransform(catData, target);
        });
        Bench("PowerTransformer.Transform", () => pt.Transform(contData));
        Bench("PowerTransformer.InverseTransform", () => pt.InverseTransform(ptTrans));
        Bench("QuantileTransformer.Transform", () => qt.Transform(contData));
        Bench("QuantileTransformer.InverseTransform", () => qt.InverseTransform(qtTrans));
        Bench("KNNImputer.Transform", () => knn.Transform(knnTest));
    }

    private void Bench(string name, Func<Matrix<double>> action)
    {
        for (int i = 0; i < 2; i++)
        {
            _ = action();
        }

        const int runs = 7;
        var times = new double[runs];
        var allocs = new long[runs];
        for (int i = 0; i < runs; i++)
        {
            long allocBefore = AllocationMeter.GetAllocatedBytes();
            long t0 = Stopwatch.GetTimestamp();
            var res = action();
            long t1 = Stopwatch.GetTimestamp();
            long allocAfter = AllocationMeter.GetAllocatedBytes();
            Assert.True(res.Rows > 0);
            times[i] = (t1 - t0) * 1000.0 / Stopwatch.Frequency;
            allocs[i] = allocAfter - allocBefore;
        }

        Array.Sort(times);
        Array.Sort(allocs);
        _output.WriteLine($"WAVE41_BENCH|{name}|{times[runs / 2]:F4}|{allocs[runs / 2]}");
    }
}
