using System;
using System.Diagnostics;
using AiDotNet.Tests.Helpers;
using AiDotNet.LinearAlgebra;
using AiDotNet.Preprocessing.Discretizers;
using AiDotNet.Preprocessing.Encoders;
using AiDotNet.Preprocessing.FeatureGeneration;
using AiDotNet.Tensors.Engines.Autodiff;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave38HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave38HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static Matrix<double> MakeDoubleMatrix(int rows, int cols, int seed, double scale = 10.0)
    {
        var rng = new Random(seed);
        var m = new Matrix<double>(rows, cols);
        var span = m.AsWritableSpan();
        for (int i = 0; i < span.Length; i++)
        {
            span[i] = (rng.NextDouble() * 2.0 - 1.0) * scale;
        }
        return m;
    }

    private static Matrix<float> MakeFloatMatrix(int rows, int cols, int seed, float scale = 10.0f)
    {
        var rng = new Random(seed);
        var m = new Matrix<float>(rows, cols);
        var span = m.AsWritableSpan();
        for (int i = 0; i < span.Length; i++)
        {
            span[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * scale;
        }
        return m;
    }

    private static Matrix<double> MakeCategoricalDoubleMatrix(int rows, int cols, int nCats, int seed)
    {
        var rng = new Random(seed);
        var m = new Matrix<double>(rows, cols);
        var span = m.AsWritableSpan();
        for (int i = 0; i < span.Length; i++)
        {
            span[i] = rng.Next(0, nCats);
        }
        return m;
    }

    private static Matrix<float> MakeCategoricalFloatMatrix(int rows, int cols, int nCats, int seed)
    {
        var rng = new Random(seed);
        var m = new Matrix<float>(rows, cols);
        var span = m.AsWritableSpan();
        for (int i = 0; i < span.Length; i++)
        {
            span[i] = rng.Next(0, nCats);
        }
        return m;
    }

    private static void AssertMatricesClose(Matrix<double> expected, Matrix<double> actual, double tol = 1e-11)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        var e = expected.AsSpan();
        var a = actual.AsSpan();
        for (int i = 0; i < e.Length; i++)
        {
            if (double.IsNaN(e[i]))
            {
                Assert.True(double.IsNaN(a[i]), $"Expected NaN at {i}, got {a[i]}");
            }
            else
            {
                double diff = Math.Abs(e[i] - a[i]);
                double bound = tol + tol * Math.Abs(e[i]);
                Assert.True(diff <= bound, $"Mismatch at {i}: expected={e[i]}, actual={a[i]}, diff={diff}");
            }
        }
    }

    private static void AssertMatricesClose(Matrix<float> expected, Matrix<float> actual, float tol = 1e-4f)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        var e = expected.AsSpan();
        var a = actual.AsSpan();
        for (int i = 0; i < e.Length; i++)
        {
            if (float.IsNaN(e[i]))
            {
                Assert.True(float.IsNaN(a[i]), $"Expected NaN at {i}, got {a[i]}");
            }
            else
            {
                float diff = Math.Abs(e[i] - a[i]);
                float bound = tol + tol * Math.Abs(e[i]);
                Assert.True(diff <= bound, $"Mismatch at {i}: expected={e[i]}, actual={a[i]}, diff={diff}");
            }
        }
    }

    [Fact]
    public void Binarizer_Transform_Parity()
    {
        var mD = MakeDoubleMatrix(64, 16, 3801, 5.0);
        var cols = new[] { 0, 2, 4, 8, 15 };
        var fastD = new Binarizer<double>(0.5, cols);
        var fastOutD = fastD.FitTransform(mD);
        var tapeD = new Binarizer<double>(0.5, cols);
        Matrix<double> tapeOutD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(mD);
        }
        AssertMatricesClose(tapeOutD, fastOutD, 1e-12);

        var mF = MakeFloatMatrix(64, 16, 3802, 5.0f);
        var fastF = new Binarizer<float>(0.5);
        var fastOutF = fastF.FitTransform(mF);
        var tapeF = new Binarizer<float>(0.5);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(mF);
        }
        AssertMatricesClose(tapeOutF, fastOutF, 1e-5f);
    }

    [Fact]
    public void KBinsDiscretizer_Uniform_And_Quantile_Parity()
    {
        var mD = MakeDoubleMatrix(64, 8, 3811, 10.0);
        foreach (var strat in new[] { BinningStrategy.Uniform, BinningStrategy.Quantile })
        {
            foreach (var enc in new[] { EncodeMode.Ordinal, EncodeMode.Normalized })
            {
                var fastD = new KBinsDiscretizer<double>(5, strat, enc);
                var fastOutD = fastD.FitTransform(mD);
                var fastInvD = fastD.InverseTransform(fastOutD);

                var tapeD = new KBinsDiscretizer<double>(5, strat, enc);
                Matrix<double> tapeOutD, tapeInvD;
                using (new GradientTape<double>())
                {
                    tapeOutD = tapeD.FitTransform(mD);
                    tapeInvD = tapeD.InverseTransform(tapeOutD);
                }
                AssertMatricesClose(tapeOutD, fastOutD, 1e-12);
                AssertMatricesClose(tapeInvD, fastInvD, 1e-12);
            }
        }

        var mF = MakeFloatMatrix(64, 8, 3812, 10.0f);
        var fastF = new KBinsDiscretizer<float>(5, BinningStrategy.Quantile, EncodeMode.Ordinal);
        var fastOutF = fastF.FitTransform(mF);
        var fastInvF = fastF.InverseTransform(fastOutF);
        var tapeF = new KBinsDiscretizer<float>(5, BinningStrategy.Quantile, EncodeMode.Ordinal);
        Matrix<float> tapeOutF, tapeInvF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(mF);
            tapeInvF = tapeF.InverseTransform(tapeOutF);
        }
        AssertMatricesClose(tapeOutF, fastOutF, 1e-5f);
        AssertMatricesClose(tapeInvF, fastInvF, 1e-5f);
    }

    [Fact]
    public void PolynomialFeatures_Transform_Parity()
    {
        var mD = MakeDoubleMatrix(64, 6, 3821, 3.0);
        var fastD = new PolynomialFeatures<double>(degree: 3, interactionOnly: false, includeBias: true);
        var fastOutD = fastD.FitTransform(mD);
        var tapeD = new PolynomialFeatures<double>(degree: 3, interactionOnly: false, includeBias: true);
        Matrix<double> tapeOutD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(mD);
        }
        AssertMatricesClose(tapeOutD, fastOutD, 1e-11);

        var mF = MakeFloatMatrix(64, 6, 3822, 3.0f);
        var fastF = new PolynomialFeatures<float>(degree: 2, interactionOnly: false, includeBias: true);
        var fastOutF = fastF.FitTransform(mF);
        var tapeF = new PolynomialFeatures<float>(degree: 2, interactionOnly: false, includeBias: true);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(mF);
        }
        AssertMatricesClose(tapeOutF, fastOutF, 1e-4f);
    }

    [Fact]
    public void InteractionFeatures_Transform_Parity()
    {
        var mD = MakeDoubleMatrix(64, 10, 3831, 4.0);
        foreach (var itype in new[] { InteractionType.Pairwise, InteractionType.WithSelf, InteractionType.AllPairs })
        {
            var fastD = new InteractionFeatures<double>(includeOriginal: true, interactionType: itype);
            var fastOutD = fastD.FitTransform(mD);
            var tapeD = new InteractionFeatures<double>(includeOriginal: true, interactionType: itype);
            Matrix<double> tapeOutD;
            using (new GradientTape<double>())
            {
                tapeOutD = tapeD.FitTransform(mD);
            }
            AssertMatricesClose(tapeOutD, fastOutD, 1e-12);
        }

        var mF = MakeFloatMatrix(64, 10, 3832, 4.0f);
        var fastF = new InteractionFeatures<float>(includeOriginal: true, interactionType: InteractionType.Pairwise);
        var fastOutF = fastF.FitTransform(mF);
        var tapeF = new InteractionFeatures<float>(includeOriginal: true, interactionType: InteractionType.Pairwise);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(mF);
        }
        AssertMatricesClose(tapeOutF, fastOutF, 1e-5f);
    }

    [Fact]
    public void OneHotEncoder_FitTransformInverse_Parity()
    {
        var mD = MakeCategoricalDoubleMatrix(64, 6, 5, 3841);
        foreach (bool dropFirst in new[] { false, true })
        {
            var fastD = new OneHotEncoder<double>(dropFirst: dropFirst, handleUnknown: OneHotUnknownHandling.Ignore);
            var fastOutD = fastD.FitTransform(mD);
            var fastInvD = fastD.InverseTransform(fastOutD);

            var tapeD = new OneHotEncoder<double>(dropFirst: dropFirst, handleUnknown: OneHotUnknownHandling.Ignore);
            Matrix<double> tapeOutD, tapeInvD;
            using (new GradientTape<double>())
            {
                tapeOutD = tapeD.FitTransform(mD);
                tapeInvD = tapeD.InverseTransform(tapeOutD);
            }
            AssertMatricesClose(tapeOutD, fastOutD, 1e-12);
            AssertMatricesClose(tapeInvD, fastInvD, 1e-12);
        }

        var mF = MakeCategoricalFloatMatrix(64, 6, 5, 3842);
        var fastF = new OneHotEncoder<float>(dropFirst: false, handleUnknown: OneHotUnknownHandling.Ignore);
        var fastOutF = fastF.FitTransform(mF);
        var fastInvF = fastF.InverseTransform(fastOutF);
        var tapeF = new OneHotEncoder<float>(dropFirst: false, handleUnknown: OneHotUnknownHandling.Ignore);
        Matrix<float> tapeOutF, tapeInvF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(mF);
            tapeInvF = tapeF.InverseTransform(tapeOutF);
        }
        AssertMatricesClose(tapeOutF, fastOutF, 1e-5f);
        AssertMatricesClose(tapeInvF, fastInvF, 1e-5f);
    }

    [Fact]
    public void OrdinalEncoder_FitTransformInverse_Parity()
    {
        var mD = MakeCategoricalDoubleMatrix(64, 8, 6, 3851);
        var fastD = new OrdinalEncoder<double>(handleUnknown: UnknownValueHandling.UseEncodedValue, unknownValue: -1.0);
        var fastOutD = fastD.FitTransform(mD);
        var fastInvD = fastD.InverseTransform(fastOutD);

        var tapeD = new OrdinalEncoder<double>(handleUnknown: UnknownValueHandling.UseEncodedValue, unknownValue: -1.0);
        Matrix<double> tapeOutD, tapeInvD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(mD);
            tapeInvD = tapeD.InverseTransform(tapeOutD);
        }
        AssertMatricesClose(tapeOutD, fastOutD, 1e-12);
        AssertMatricesClose(tapeInvD, fastInvD, 1e-12);

        var mF = MakeCategoricalFloatMatrix(64, 8, 6, 3852);
        var fastF = new OrdinalEncoder<float>(handleUnknown: UnknownValueHandling.UseEncodedValue, unknownValue: -1.0);
        var fastOutF = fastF.FitTransform(mF);
        var fastInvF = fastF.InverseTransform(fastOutF);
        var tapeF = new OrdinalEncoder<float>(handleUnknown: UnknownValueHandling.UseEncodedValue, unknownValue: -1.0);
        Matrix<float> tapeOutF, tapeInvF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(mF);
            tapeInvF = tapeF.InverseTransform(tapeOutF);
        }
        AssertMatricesClose(tapeOutF, fastOutF, 1e-5f);
        AssertMatricesClose(tapeInvF, fastInvF, 1e-5f);
    }

    private void Bench(string name, Action action)
    {
        const int warmups = 2;
        const int runs = 7;
        for (int i = 0; i < warmups; i++)
        {
            action();
        }

        double[] times = new double[runs];
        long[] allocs = new long[runs];
        for (int i = 0; i < runs; i++)
        {
            long beforeAlloc = AllocationMeter.GetAllocatedBytes();
            long t0 = Stopwatch.GetTimestamp();
            action();
            long t1 = Stopwatch.GetTimestamp();
            long afterAlloc = AllocationMeter.GetAllocatedBytes();
            times[i] = (t1 - t0) * 1000.0 / Stopwatch.Frequency;
            allocs[i] = afterAlloc - beforeAlloc;
        }

        Array.Sort(times);
        Array.Sort(allocs);
        _output.WriteLine($"WAVE38_BENCH|{name}|{times[runs / 2]:F4}|{allocs[runs / 2]}");
    }

    [Fact]
    public void Wave38_Benchmarks_Report()
    {
        var mat1024x64 = MakeDoubleMatrix(1024, 64, 3890, 10.0);
        var mat1024x12 = MakeDoubleMatrix(1024, 12, 3891, 3.0);
        var cat1024x16 = MakeCategoricalDoubleMatrix(1024, 16, 8, 3892);

        var bin = new Binarizer<double>(0.0);
        bin.Fit(mat1024x64);
        var kbins = new KBinsDiscretizer<double>(5, BinningStrategy.Quantile, EncodeMode.Ordinal);
        kbins.Fit(mat1024x64);
        var poly = new PolynomialFeatures<double>(degree: 2, interactionOnly: false, includeBias: true);
        poly.Fit(mat1024x12);
        var inter = new InteractionFeatures<double>(includeOriginal: true, interactionType: InteractionType.Pairwise);
        inter.Fit(mat1024x12);
        var ohe = new OneHotEncoder<double>(dropFirst: false, handleUnknown: OneHotUnknownHandling.Ignore);
        ohe.Fit(cat1024x16);
        var ord = new OrdinalEncoder<double>(handleUnknown: UnknownValueHandling.UseEncodedValue, unknownValue: -1.0);
        ord.Fit(cat1024x16);

        Bench("Binarizer.Transform_1024x64_x10", () =>
        {
            for (int i = 0; i < 10; i++) _ = bin.Transform(mat1024x64);
        });
        Bench("KBinsDiscretizer.Transform_1024x64_x5", () =>
        {
            for (int i = 0; i < 5; i++) _ = kbins.Transform(mat1024x64);
        });
        Bench("PolynomialFeatures.Deg2_1024x12_x5", () =>
        {
            for (int i = 0; i < 5; i++) _ = poly.Transform(mat1024x12);
        });
        Bench("InteractionFeatures.1024x12_x5", () =>
        {
            for (int i = 0; i < 5; i++) _ = inter.Transform(mat1024x12);
        });
        Bench("OneHotEncoder.Transform_1024x16_x5", () =>
        {
            for (int i = 0; i < 5; i++) _ = ohe.Transform(cat1024x16);
        });
        Bench("OrdinalEncoder.Transform_1024x16_x10", () =>
        {
            for (int i = 0; i < 10; i++) _ = ord.Transform(cat1024x16);
        });
    }
}
