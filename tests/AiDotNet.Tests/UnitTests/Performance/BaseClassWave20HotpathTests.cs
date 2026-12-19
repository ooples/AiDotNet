// These measure per-call allocations with GC.GetAllocatedBytesForCurrentThread, which .NET Framework 4.7.1 lacks.
#if NETCOREAPP3_0_OR_GREATER
using System;
using System.Collections.Generic;
using System.Diagnostics;
using AiDotNet.Deployment.Optimization.Quantization;
using AiDotNet.Deployment.Optimization.Quantization.Formats;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models;
using AiDotNet.Regularization;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNetTests.UnitTests.Performance;

public class BaseClassWave20HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave20HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static (double MedianMs, long AllocBytes) Measure(Action action, int warmup = 2, int runs = 7)
    {
        for (int i = 0; i < warmup; i++)
        {
            action();
        }

        var times = new double[runs];
        var allocs = new long[runs];
        double tickToMs = 1000.0 / Stopwatch.Frequency;
        for (int i = 0; i < runs; i++)
        {
            long allocBefore = GC.GetAllocatedBytesForCurrentThread();
            long start = Stopwatch.GetTimestamp();
            action();
            long elapsed = Stopwatch.GetTimestamp() - start;
            long allocAfter = GC.GetAllocatedBytesForCurrentThread();
            times[i] = elapsed * tickToMs;
            allocs[i] = allocAfter - allocBefore;
        }

        Array.Sort(times);
        Array.Sort(allocs);
        return (times[runs / 2], allocs[runs / 2]);
    }

    private static double[] MakeRandomDoubles(int count, int seed, double min = -5.0, double max = 5.0)
    {
        var rng = new Random(seed);
        var arr = new double[count];
        double span = max - min;
        for (int i = 0; i < count; i++)
        {
            arr[i] = min + rng.NextDouble() * span;
        }

        return arr;
    }

    private static float[] MakeRandomFloats(int count, int seed, float min = -5.0f, float max = 5.0f)
    {
        var rng = new Random(seed);
        var arr = new float[count];
        float span = max - min;
        for (int i = 0; i < count; i++)
        {
            arr[i] = min + (float)rng.NextDouble() * span;
        }

        return arr;
    }

    private static void AssertClose(ReadOnlySpan<double> expected, ReadOnlySpan<double> actual, double tol)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            if (double.IsNaN(expected[i]))
            {
                Assert.True(double.IsNaN(actual[i]), $"Index {i}: expected NaN, got {actual[i]}");
            }
            else if (double.IsInfinity(expected[i]))
            {
                Assert.Equal(expected[i], actual[i]);
            }
            else
            {
                double diff = Math.Abs(expected[i] - actual[i]);
                Assert.True(diff <= tol, $"Index {i}: expected {expected[i]}, actual {actual[i]}, diff {diff} > tol {tol}");
            }
        }
    }

    private static void AssertClose(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual, float tol)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            if (float.IsNaN(expected[i]))
            {
                Assert.True(float.IsNaN(actual[i]), $"Index {i}: expected NaN, got {actual[i]}");
            }
            else if (float.IsInfinity(expected[i]))
            {
                Assert.Equal(expected[i], actual[i]);
            }
            else
            {
                float diff = Math.Abs(expected[i] - actual[i]);
                Assert.True(diff <= tol, $"Index {i}: expected {expected[i]}, actual {actual[i]}, diff {diff} > tol {tol}");
            }
        }
    }

    [Fact]
    public void Float16Quantizer_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var cfg = new QuantizationConfiguration { Mode = QuantizationMode.Float16, CalibrationMethod = CalibrationMethod.None };
            var wD = MakeRandomDoubles(2048, 1001, -10.0, 10.0);
            wD[0] = 0.0;
            wD[1] = -0.0;
            wD[2] = double.NaN;
            wD[3] = double.PositiveInfinity;
            wD[4] = double.NegativeInfinity;
            wD[5] = 1e-8;
            wD[6] = 100000.0;
            var modelD = new VectorModel<double>(new Vector<double>(wD));
            var qD = new Float16Quantizer<double, Matrix<double>, Vector<double>>(cfg);

            IFullModel<double, Matrix<double>, Vector<double>> refD;
            using (new GradientTape<double>())
            {
                refD = qD.Quantize(modelD, cfg);
            }

            var fastD = qD.Quantize(modelD, cfg);
            AssertClose(
                InterfaceGuard.Parameterizable(refD).GetParameters().AsSpan(),
                InterfaceGuard.Parameterizable(fastD).GetParameters().AsSpan(),
                0.0);

            var wF = MakeRandomFloats(2048, 1002, -10.0f, 10.0f);
            wF[0] = 0.0f;
            wF[1] = float.NaN;
            wF[2] = float.PositiveInfinity;
            wF[3] = float.NegativeInfinity;
            wF[4] = 1e-8f;
            wF[5] = 100000.0f;
            var modelF = new VectorModel<float>(new Vector<float>(wF));
            var qF = new Float16Quantizer<float, Matrix<float>, Vector<float>>(cfg);

            IFullModel<float, Matrix<float>, Vector<float>> refF;
            using (new GradientTape<float>())
            {
                refF = qF.Quantize(modelF, cfg);
            }

            var fastF = qF.Quantize(modelF, cfg);
            AssertClose(
                InterfaceGuard.Parameterizable(refF).GetParameters().AsSpan(),
                InterfaceGuard.Parameterizable(fastF).GetParameters().AsSpan(),
                0.0f);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void Int4Quantizer_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var cfgCal = new QuantizationConfiguration { Mode = QuantizationMode.Int4, CalibrationMethod = CalibrationMethod.MinMax };
            var cfgNone = new QuantizationConfiguration { Mode = QuantizationMode.Int4, CalibrationMethod = CalibrationMethod.None };

            var wD = MakeRandomDoubles(4096, 2001, -3.0, 2.5);
            var modelD = new VectorModel<double>(new Vector<double>(wD));
            var calD = new[] { new Matrix<double>(1, 4096) };

            var qRefD = new Int4Quantizer<double, Matrix<double>, Vector<double>>(cfgCal);
            IFullModel<double, Matrix<double>, Vector<double>> outRefD;
            using (new GradientTape<double>())
            {
                qRefD.Calibrate(modelD, calD);
                outRefD = qRefD.Quantize(modelD, cfgCal);
            }

            var qFastD = new Int4Quantizer<double, Matrix<double>, Vector<double>>(cfgCal);
            qFastD.Calibrate(modelD, calD);
            var outFastD = qFastD.Quantize(modelD, cfgCal);
            Assert.Equal(qRefD.GetScaleFactor("global"), qFastD.GetScaleFactor("global"), 12);
            AssertClose(
                InterfaceGuard.Parameterizable(outRefD).GetParameters().AsSpan(),
                InterfaceGuard.Parameterizable(outFastD).GetParameters().AsSpan(),
                1e-12);

            // Uncalibrated weight-only path
            var qRefF = new Int4Quantizer<float, Matrix<float>, Vector<float>>(cfgNone);
            var wF = MakeRandomFloats(4096, 2002, -3.0f, 2.5f);
            var modelF = new VectorModel<float>(new Vector<float>(wF));
            IFullModel<float, Matrix<float>, Vector<float>> outRefF;
            using (new GradientTape<float>())
            {
                outRefF = qRefF.Quantize(modelF, cfgNone);
            }

            var qFastF = new Int4Quantizer<float, Matrix<float>, Vector<float>>(cfgNone);
            var outFastF = qFastF.Quantize(modelF, cfgNone);
            AssertClose(
                InterfaceGuard.Parameterizable(outRefF).GetParameters().AsSpan(),
                InterfaceGuard.Parameterizable(outFastF).GetParameters().AsSpan(),
                1e-6f);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void NF4Quantizer_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var cfg = new QuantizationConfiguration { Mode = QuantizationMode.Int4, CalibrationMethod = CalibrationMethod.None };
            var wD = MakeRandomDoubles(4111, 3001, -2.0, 2.0);
            wD[0] = 0.0;
            wD[1] = -2.0;
            wD[2] = 2.0;
            var modelD = new VectorModel<double>(new Vector<double>(wD));

            var qRefD = new NF4Quantizer<double, Matrix<double>, Vector<double>>(cfg, blockSize: 64);
            IFullModel<double, Matrix<double>, Vector<double>> outRefD;
            using (new GradientTape<double>())
            {
                outRefD = qRefD.Quantize(modelD, cfg);
            }

            var qFastD = new NF4Quantizer<double, Matrix<double>, Vector<double>>(cfg, blockSize: 64);
            var outFastD = qFastD.Quantize(modelD, cfg);
            Assert.Equal(qRefD.GetScaleFactor("block_0"), qFastD.GetScaleFactor("block_0"), 14);
            AssertClose(
                InterfaceGuard.Parameterizable(outRefD).GetParameters().AsSpan(),
                InterfaceGuard.Parameterizable(outFastD).GetParameters().AsSpan(),
                1e-12);

            var wF = MakeRandomFloats(4111, 3002, -2.0f, 2.0f);
            var modelF = new VectorModel<float>(new Vector<float>(wF));
            var qRefF = new NF4Quantizer<float, Matrix<float>, Vector<float>>(cfg, blockSize: 64);
            IFullModel<float, Matrix<float>, Vector<float>> outRefF;
            using (new GradientTape<float>())
            {
                outRefF = qRefF.Quantize(modelF, cfg);
            }

            var qFastF = new NF4Quantizer<float, Matrix<float>, Vector<float>>(cfg, blockSize: 64);
            var outFastF = qFastF.Quantize(modelF, cfg);
            AssertClose(
                InterfaceGuard.Parameterizable(outRefF).GetParameters().AsSpan(),
                InterfaceGuard.Parameterizable(outFastF).GetParameters().AsSpan(),
                1e-6f);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void MXFP4Quantizer_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var cfg = new QuantizationConfiguration { Mode = QuantizationMode.Int4, CalibrationMethod = CalibrationMethod.None };
            var wD = MakeRandomDoubles(4111, 4001, -4.0, 4.0);
            var modelD = new VectorModel<double>(new Vector<double>(wD));

            var qRefD = new MXFP4Quantizer<double, Matrix<double>, Vector<double>>(cfg, blockSize: 32);
            IFullModel<double, Matrix<double>, Vector<double>> outRefD;
            using (new GradientTape<double>())
            {
                outRefD = qRefD.Quantize(modelD, cfg);
            }

            var qFastD = new MXFP4Quantizer<double, Matrix<double>, Vector<double>>(cfg, blockSize: 32);
            var outFastD = qFastD.Quantize(modelD, cfg);
            Assert.Equal(qRefD.GetScaleFactor("block_0"), qFastD.GetScaleFactor("block_0"), 14);
            AssertClose(
                InterfaceGuard.Parameterizable(outRefD).GetParameters().AsSpan(),
                InterfaceGuard.Parameterizable(outFastD).GetParameters().AsSpan(),
                1e-12);

            var wF = MakeRandomFloats(4111, 4002, -4.0f, 4.0f);
            var modelF = new VectorModel<float>(new Vector<float>(wF));
            var qRefF = new MXFP4Quantizer<float, Matrix<float>, Vector<float>>(cfg, blockSize: 32);
            IFullModel<float, Matrix<float>, Vector<float>> outRefF;
            using (new GradientTape<float>())
            {
                outRefF = qRefF.Quantize(modelF, cfg);
            }

            var qFastF = new MXFP4Quantizer<float, Matrix<float>, Vector<float>>(cfg, blockSize: 32);
            var outFastF = qFastF.Quantize(modelF, cfg);
            AssertClose(
                InterfaceGuard.Parameterizable(outRefF).GetParameters().AsSpan(),
                InterfaceGuard.Parameterizable(outFastF).GetParameters().AsSpan(),
                1e-6f);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void L2Regularization_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            foreach (double strength in new[] { 0.01, 0.25, 1.5 })
            {
                var opts = new RegularizationOptions { Type = RegularizationType.L2, Strength = strength };
                var regT = new L2Regularization<double, Matrix<double>, Tensor<double>>(opts);
                var gArr = MakeRandomDoubles(512, 5001);
                var cArr = MakeRandomDoubles(512, 5002);
                var gV = new Vector<double>(gArr);
                var cV = new Vector<double>(cArr);
                var gT = new Tensor<double>((double[])gArr.Clone(), new[] { 16, 32 });
                var cT = new Tensor<double>((double[])cArr.Clone(), new[] { 16, 32 });
                var mat = new Matrix<double>(16, 32);
                cArr.AsSpan().CopyTo(mat.AsWritableSpan());

                Vector<double> refGV;
                Tensor<double> refGT;
                Matrix<double> refM;
                Vector<double> refV;
                using (new GradientTape<double>())
                {
                    refGV = regT.Regularize(gV, cV);
                    refGT = regT.Regularize(gT, cT);
                    refM = regT.Regularize(mat);
                    refV = regT.Regularize(cV);
                }

                AssertClose(refGV.AsSpan(), regT.Regularize(gV, cV).AsSpan(), 1e-13);
                AssertClose(refGT.AsSpan(), regT.Regularize(gT, cT).AsSpan(), 1e-13);
                AssertClose(refM.AsSpan(), regT.Regularize(mat).AsSpan(), 1e-13);
                AssertClose(refV.AsSpan(), regT.Regularize(cV).AsSpan(), 1e-13);
            }

            var regF = new L2Regularization<float, Matrix<float>, Tensor<float>>(
                new RegularizationOptions { Type = RegularizationType.L2, Strength = 0.05 });
            var gTF = new Tensor<float>(MakeRandomFloats(512, 5003), new[] { 16, 32 });
            var cTF = new Tensor<float>(MakeRandomFloats(512, 5004), new[] { 16, 32 });
            Tensor<float> refGTF;
            using (new GradientTape<float>())
            {
                refGTF = regF.Regularize(gTF, cTF);
            }

            AssertClose(refGTF.AsSpan(), regF.Regularize(gTF, cTF).AsSpan(), 1e-5f);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void L1Regularization_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var opts = new RegularizationOptions { Type = RegularizationType.L1, Strength = 0.15, L1Ratio = 1.0 };
            var regT = new L1Regularization<double, Matrix<double>, Tensor<double>>(opts);
            var gArr = MakeRandomDoubles(512, 6001);
            var cArr = MakeRandomDoubles(512, 6002, -1.0, 1.0);
            cArr[0] = 0.0;
            cArr[1] = 0.15;
            cArr[2] = -0.15;
            var gV = new Vector<double>(gArr);
            var cV = new Vector<double>(cArr);
            var gT = new Tensor<double>((double[])gArr.Clone(), new[] { 16, 32 });
            var cT = new Tensor<double>((double[])cArr.Clone(), new[] { 16, 32 });
            var mat = new Matrix<double>(16, 32);
            cArr.AsSpan().CopyTo(mat.AsWritableSpan());

            Vector<double> refGV;
            Tensor<double> refGT;
            Matrix<double> refM;
            Vector<double> refV;
            using (new GradientTape<double>())
            {
                refGV = regT.Regularize(gV, cV);
                refGT = regT.Regularize(gT, cT);
                refM = regT.Regularize(mat);
                refV = regT.Regularize(cV);
            }

            AssertClose(refGV.AsSpan(), regT.Regularize(gV, cV).AsSpan(), 1e-14);
            AssertClose(refGT.AsSpan(), regT.Regularize(gT, cT).AsSpan(), 1e-14);
            AssertClose(refM.AsSpan(), regT.Regularize(mat).AsSpan(), 1e-14);
            AssertClose(refV.AsSpan(), regT.Regularize(cV).AsSpan(), 1e-14);

            var regF = new L1Regularization<float, Matrix<float>, Tensor<float>>(opts);
            var gTF = new Tensor<float>(MakeRandomFloats(512, 6003), new[] { 16, 32 });
            var cTF = new Tensor<float>(MakeRandomFloats(512, 6004, -1.0f, 1.0f), new[] { 16, 32 });
            Tensor<float> refGTF;
            using (new GradientTape<float>())
            {
                refGTF = regF.Regularize(gTF, cTF);
            }

            AssertClose(refGTF.AsSpan(), regF.Regularize(gTF, cTF).AsSpan(), 1e-6f);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    private static double[] QuantizeBothPaths(
        Func<IQuantizer<double, Matrix<double>, Vector<double>>> make, double[] weights,
        QuantizationConfiguration cfg, string scaleKey, out double refScale, out double fastScale, out double[] fast)
    {
        var model = new VectorModel<double>(new Vector<double>(weights));
        var qRef = make();
        IFullModel<double, Matrix<double>, Vector<double>> outRef;
        using (new GradientTape<double>())
        {
            outRef = qRef.Quantize(model, cfg);
        }

        var qFast = make();
        var outFast = qFast.Quantize(model, cfg);
        refScale = qRef.GetScaleFactor(scaleKey);
        fastScale = qFast.GetScaleFactor(scaleKey);
        fast = InterfaceGuard.Parameterizable(outFast).GetParameters().AsSpan().ToArray();
        return InterfaceGuard.Parameterizable(outRef).GetParameters().AsSpan().ToArray();
    }

    [Fact]
    public void Float16Quantizer_RoundsToNearestEven_WithSubnormals_OnBothPaths()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var cfg = new QuantizationConfiguration { Mode = QuantizationMode.Float16, CalibrationMethod = CalibrationMethod.None };
            double smallestSubnormal = Math.Pow(2, -24);
            var wD = new[] { smallestSubnormal, (double)1.00075f, -0.0, 0.0, 1.5 * Math.Pow(2, -25), Math.Pow(2, -25), 65519.0, 65520.0 };
            var expected = new[] { smallestSubnormal, 1.0009765625, -0.0, 0.0, smallestSubnormal, 0.0, 65504.0, double.PositiveInfinity };
            var refD = QuantizeBothPaths(
                () => new Float16Quantizer<double, Matrix<double>, Vector<double>>(cfg), wD, cfg, "global", out _, out _, out var fastD);
            foreach (var actual in new[] { refD, fastD })
            {
                for (int i = 0; i < expected.Length; i++)
                {
                    Assert.Equal(BitConverter.DoubleToInt64Bits(expected[i]), BitConverter.DoubleToInt64Bits(actual[i]));
                }
            }

            // The legacy (no System.Half) encoder must agree bit-for-bit with System.Half on every input class.
            var rng = new Random(7);
            var probes = new List<float> { 0f, -0f, 1.00075f, 65504f, 65519.99f, 65520f, float.Epsilon, 5.9604645E-8f, 2.9802322E-8f, 6.1035156E-5f, 6.1031E-5f };
            var buf = new byte[4];
            for (int i = 0; i < 200000; i++)
            {
                rng.NextBytes(buf);
                float f = BitConverter.ToSingle(buf, 0);
                if (!float.IsNaN(f)) probes.Add(f);
            }

            foreach (float f in probes)
            {
                float viaHalf = (float)(Half)f;
                float legacy = Float16Quantizer<double, Matrix<double>, Vector<double>>.HalfBitsToFloat(
                    Float16Quantizer<double, Matrix<double>, Vector<double>>.FloatToHalfBits(f));
                Assert.True(BitConverter.SingleToInt32Bits(viaHalf) == BitConverter.SingleToInt32Bits(legacy), $"{f:R}: Half {viaHalf:R}, legacy {legacy:R}");
            }

            Assert.True(float.IsNaN(Float16Quantizer<double, Matrix<double>, Vector<double>>.HalfBitsToFloat(
                Float16Quantizer<double, Matrix<double>, Vector<double>>.FloatToHalfBits(float.NaN))));
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    // Minimal local model whose Predict returns T[], so Int4 calibration takes its activation path. A Moq proxy of
    // IFullModel that also implements IModel<T[], T[], object> is all the quantizer reads: parameters and Predict.
    private static IFullModel<double, double[], double[]> ActivationModel(double[] weights, Func<double[], double[]> predict)
    {
        var mock = new Moq.Mock<IFullModel<double, double[], double[]>>();
        mock.Setup(m => m.GetParameters()).Returns(new Vector<double>(weights));
        mock.As<IModel<double[], double[], object>>()
            .Setup(m => m.Predict(Moq.It.IsAny<double[]>()))
            .Returns(predict);
        return mock.Object;
    }

    private static double Int4ActivationScale(IFullModel<double, double[], double[]> model, double[][] samples, bool fallback)
    {
        var cfg = new QuantizationConfiguration { Mode = QuantizationMode.Int4, CalibrationMethod = CalibrationMethod.MinMax };
        var quantizer = new Int4Quantizer<double, double[], double[]>(cfg);
        if (fallback)
        {
            using (new GradientTape<double>())
                quantizer.Calibrate(model, samples);
        }
        else
        {
            quantizer.Calibrate(model, samples);
        }

        return quantizer.GetScaleFactor("global");
    }

    [Fact]
    public void Int4Quantizer_ActivationMerge_MatchesFallback_IncludingANaNMinimumInALaterSample()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var weights = new[] { -0.5, 0.25, 0.75, -1.0 };
            var samples = new[] { new[] { 0.0 }, new[] { 1.0 }, new[] { 2.0 } };

            // Finite outputs: the merged activation range must match the fallback's LINQ Min/Max over every output,
            // and it must actually move the scale away from the weight-only value.
            var finite = ActivationModel(weights, x => new[] { -3.0 + x[0], 6.0 * x[0], 0.5 });
            double fast = Int4ActivationScale(finite, samples, fallback: false);
            double reference = Int4ActivationScale(finite, samples, fallback: true);
            Assert.Equal(reference, fast, 12);
            Assert.NotEqual(1.0 / 7.0, fast, 12);

            // A NaN minimum in a later sample: Enumerable.Min returns NaN, so the fallback scale is NaN. The direct
            // path used "if (sMin < actMin)", which is false for NaN and silently dropped it.
            var withNaN = ActivationModel(weights, x => x[0] >= 2.0 ? new[] { double.NaN, 1.0 } : new[] { -1.0 - x[0], 2.0 });
            double fastNaN = Int4ActivationScale(withNaN, samples, fallback: false);
            double referenceNaN = Int4ActivationScale(withNaN, samples, fallback: true);
            Assert.True(double.IsNaN(referenceNaN), $"fallback scale was {referenceNaN:R}");
            Assert.True(double.IsNaN(fastNaN), $"direct scale was {fastNaN:R}");
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void Int4Quantizer_NaNWeights_ScaleIndependentOfPosition_OnBothPaths()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var cfgCal = new QuantizationConfiguration { Mode = QuantizationMode.Int4, CalibrationMethod = CalibrationMethod.MinMax };
            var cfgNone = new QuantizationConfiguration { Mode = QuantizationMode.Int4, CalibrationMethod = CalibrationMethod.None };
            foreach (var w in new[] { new[] { 7.0, double.NaN }, new[] { double.NaN, 7.0 }, new[] { 7.0, -3.0 } })
            {
                // Weight-only (uncalibrated) scale derivation.
                var refOut = QuantizeBothPaths(
                    () => new Int4Quantizer<double, Matrix<double>, Vector<double>>(cfgNone), w, cfgNone, "global",
                    out _, out _, out var fastOut);
                AssertClose(refOut, fastOut, 0.0);

                // Calibrated scale derivation.
                var model = new VectorModel<double>(new Vector<double>(w));
                var cal = new[] { new Matrix<double>(1, w.Length) };
                var qRef = new Int4Quantizer<double, Matrix<double>, Vector<double>>(cfgCal);
                IFullModel<double, Matrix<double>, Vector<double>> calRef;
                using (new GradientTape<double>())
                {
                    qRef.Calibrate(model, cal);
                    calRef = qRef.Quantize(model, cfgCal);
                }

                var qFast = new Int4Quantizer<double, Matrix<double>, Vector<double>>(cfgCal);
                qFast.Calibrate(model, cal);
                var calFast = qFast.Quantize(model, cfgCal);
                AssertClose(new[] { qRef.GetScaleFactor("global") }, new[] { qFast.GetScaleFactor("global") }, 0.0);
                AssertClose(
                    InterfaceGuard.Parameterizable(calRef).GetParameters().AsSpan(),
                    InterfaceGuard.Parameterizable(calFast).GetParameters().AsSpan(),
                    0.0);
                if (!double.IsNaN(w[0]) && !double.IsNaN(w[1]))
                {
                    Assert.False(double.IsNaN(qFast.GetScaleFactor("global")));
                }
                else
                {
                    Assert.True(double.IsNaN(qFast.GetScaleFactor("global")));
                }
            }
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void NF4Quantizer_NaNScaleAndCodebookBoundaries_MatchFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var cfg = new QuantizationConfiguration { Mode = QuantizationMode.Int4, CalibrationMethod = CalibrationMethod.None };

            // NaN in a block: the fallback stores scale 1 and keeps the finite weight on that scale.
            var nanRef = QuantizeBothPaths(
                () => new NF4Quantizer<double, Matrix<double>, Vector<double>>(cfg, blockSize: 2),
                new[] { 2.0, double.NaN, double.NaN, double.NaN }, cfg, "block_0", out double rs, out double fs, out var nanFast);
            Assert.Equal(1.0, rs);
            Assert.Equal(1.0, fs);
            AssertClose(nanRef, nanFast, 0.0);

            // Every split of the codebook, its exact midpoint, and a few ulps on each side, in one block of scale 1.
            double[] codes =
            {
                -1.0, -0.6961928, -0.5250730, -0.3949460, -0.2844714, -0.1828020, -0.0911346, 0.0,
                0.0796089, 0.1609563, 0.2461107, 0.3379640, 0.4407326, 0.5626170, 0.7229568, 1.0
            };
            double[] treeSplits = { -0.8480964, -0.6106329, -0.4600095, -0.3397087, -0.2336367, -0.1369683, -0.0455673, 0.03980445, 0.1202826, 0.2035335, 0.29203735, 0.3893483, 0.5016748, 0.6427869, 0.8614784 };
            var probes = new List<double> { 1.0 };
            for (int i = 0; i < 15; i++)
            {
                foreach (double centre in new[] { (codes[i] + codes[i + 1]) / 2.0, treeSplits[i] })
                {
                    double v = centre;
                    for (int s = 0; s < 4; s++) v = Math.BitDecrement(v);
                    for (int s = 0; s < 9; s++)
                    {
                        probes.Add(v);
                        v = Math.BitIncrement(v);
                    }
                }
            }

            var refOut = QuantizeBothPaths(
                () => new NF4Quantizer<double, Matrix<double>, Vector<double>>(cfg, blockSize: probes.Count),
                probes.ToArray(), cfg, "block_0", out double r1, out double f1, out var fastOut);
            Assert.Equal(1.0, r1);
            Assert.Equal(1.0, f1);
            AssertClose(refOut, fastOut, 0.0);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void MXFP4Quantizer_NaNAndCalibratedScale_MatchFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var cfg = new QuantizationConfiguration { Mode = QuantizationMode.Int4, CalibrationMethod = CalibrationMethod.None };

            // [12, NaN]: the fallback propagates NaN and stores the default scale 1; [NaN] alone maps to code 0.
            var refOut = QuantizeBothPaths(
                () => new MXFP4Quantizer<double, Matrix<double>, Vector<double>>(cfg, blockSize: 2),
                new[] { 12.0, double.NaN, double.NaN, double.NaN }, cfg, "block_0", out double rs, out double fs, out var fastOut);
            Assert.Equal(1.0, rs);
            Assert.Equal(1.0, fs);
            AssertClose(refOut, fastOut, 0.0);
            Assert.Equal(0.0, fastOut[2]);

            // Calibrated scale for [5, 0.625]: 5/6 keeps 0.625 at the 0.75 midpoint, which resolves to 0.5.
            var model = new VectorModel<double>(new Vector<double>(new[] { 5.0, 0.625 }));
            var cal = new[] { new Matrix<double>(1, 2) };
            var qRef = new MXFP4Quantizer<double, Matrix<double>, Vector<double>>(cfg, blockSize: 2);
            IFullModel<double, Matrix<double>, Vector<double>> calRef;
            using (new GradientTape<double>())
            {
                qRef.Calibrate(model, cal);
                calRef = qRef.Quantize(model, cfg);
            }

            var qFast = new MXFP4Quantizer<double, Matrix<double>, Vector<double>>(cfg, blockSize: 2);
            qFast.Calibrate(model, cal);
            var calFast = qFast.Quantize(model, cfg);
            Assert.Equal(qRef.GetScaleFactor("block_0"), qFast.GetScaleFactor("block_0"));
            var calRefP = InterfaceGuard.Parameterizable(calRef).GetParameters().AsSpan().ToArray();
            var calFastP = InterfaceGuard.Parameterizable(calFast).GetParameters().AsSpan().ToArray();
            AssertClose(calRefP, calFastP, 0.0);
            Assert.Equal(0.5 * (5.0 / 6.0), calFastP[1]);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void Benchmark_Wave20_Hotpaths()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            void Report(string name, (double MedianMs, long AllocBytes) r) =>
                _output.WriteLine($"WAVE20_BENCH | {name,-48} | {r.MedianMs,9:F4} ms | {r.AllocBytes,12:N0} B");

            var wD = MakeRandomDoubles(65536, 7001, -3.0, 3.0);
            var modelD = new VectorModel<double>(new Vector<double>(wD));
            var calD = new[] { new Matrix<double>(1, 65536) };

            // 1. Float16Quantizer
            var cfgFp16 = new QuantizationConfiguration { Mode = QuantizationMode.Float16, CalibrationMethod = CalibrationMethod.None };
            var qFp16 = new Float16Quantizer<double, Matrix<double>, Vector<double>>(cfgFp16);
            Report("Float16Quantizer.Quantize_65536_double", Measure(() =>
                _ = qFp16.Quantize(modelD, cfgFp16)));

            // 2. Int4Quantizer
            var cfgInt4 = new QuantizationConfiguration { Mode = QuantizationMode.Int4, CalibrationMethod = CalibrationMethod.MinMax };
            var qInt4 = new Int4Quantizer<double, Matrix<double>, Vector<double>>(cfgInt4);
            Report("Int4Quantizer.Calibrate_65536_double", Measure(() =>
                qInt4.Calibrate(modelD, calD)));
            qInt4.Calibrate(modelD, calD);
            Report("Int4Quantizer.Quantize_65536_double", Measure(() =>
                _ = qInt4.Quantize(modelD, cfgInt4)));

            // 3. NF4Quantizer
            var cfgNone = new QuantizationConfiguration { Mode = QuantizationMode.Int4, CalibrationMethod = CalibrationMethod.None };
            var qNf4 = new NF4Quantizer<double, Matrix<double>, Vector<double>>(cfgNone, blockSize: 64);
            Report("NF4Quantizer.Quantize_65536_double", Measure(() =>
                _ = qNf4.Quantize(modelD, cfgNone)));

            // 4. MXFP4Quantizer
            var qMxfp4 = new MXFP4Quantizer<double, Matrix<double>, Vector<double>>(cfgNone, blockSize: 32);
            Report("MXFP4Quantizer.Quantize_65536_double", Measure(() =>
                _ = qMxfp4.Quantize(modelD, cfgNone)));

            // 5. L2Regularization
            var l2 = new L2Regularization<float, Matrix<float>, Tensor<float>>(
                new RegularizationOptions { Type = RegularizationType.L2, Strength = 0.01 });
            var gTF = new Tensor<float>(MakeRandomFloats(262144, 7002), new[] { 512, 512 });
            var cTF = new Tensor<float>(MakeRandomFloats(262144, 7003), new[] { 512, 512 });
            Report("L2Reg.RegularizeTensor_262144_float_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = l2.Regularize(gTF, cTF);
                    TensorAllocator.Return(r);
                }
            }));
            var gVF = new Vector<float>(MakeRandomFloats(262144, 7004));
            var cVF = new Vector<float>(MakeRandomFloats(262144, 7005));
            Report("L2Reg.RegularizeGradVec_262144_float_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = l2.Regularize(gVF, cVF);
            }));

            // 6. L1Regularization
            var l1 = new L1Regularization<float, Matrix<float>, Tensor<float>>(
                new RegularizationOptions { Type = RegularizationType.L1, Strength = 0.05, L1Ratio = 1.0 });
            Report("L1Reg.RegularizeTensor_262144_float_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = l1.Regularize(gTF, cTF);
                    TensorAllocator.Return(r);
                }
            }));
            Report("L1Reg.RegularizeGradVec_262144_float_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = l1.Regularize(gVF, cVF);
            }));
            var matD = new Matrix<double>(256, 256);
            wD.AsSpan().CopyTo(matD.AsWritableSpan());
            var l1D = new L1Regularization<double, Matrix<double>, Tensor<double>>(
                new RegularizationOptions { Type = RegularizationType.L1, Strength = 0.05, L1Ratio = 1.0 });
            Report("L1Reg.RegularizeMatrix_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = l1D.Regularize(matD);
            }));
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void L2Regularization_DirectCpu_FloatShrinkFactor_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            // L2: a strength just below 1 rounds to 1f, so the float shrink factor is exactly zero on both paths.
            double nearOne = 1.0 - Math.Pow(2, -25);
            var l2F = new L2Regularization<float, Matrix<float>, Tensor<float>>(
                new RegularizationOptions { Type = RegularizationType.L2, Strength = nearOne });
            var onesF = new Matrix<float>(2, 2);
            onesF.AsWritableSpan().Fill(1f);
            Matrix<float> l2Ref;
            using (new GradientTape<float>())
            {
                l2Ref = l2F.Regularize(onesF);
            }

            var l2Act = l2F.Regularize(onesF);
            AssertClose(l2Ref.AsSpan(), l2Act.AsSpan(), 0f);
            Assert.Equal(0f, l2Act[0, 0]);

        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }
}
#endif
