// These measure per-call allocations with GC.GetAllocatedBytesForCurrentThread, which .NET Framework 4.7.1 lacks.
#if NETCOREAPP3_0_OR_GREATER
using System;
using System.Diagnostics;
using AiDotNet.ComputerVision.Detection.Backbones;
using AiDotNet.Deployment.Optimization.Quantization;
using AiDotNet.Deployment.Optimization.Quantization.Calibration;
using AiDotNet.Deployment.Optimization.Quantization.Formats;
using AiDotNet.Deployment.Optimization.Quantization.Strategies;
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

public class BaseClassWave21HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave21HotpathTests(ITestOutputHelper output)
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
    public void QTIPTrellisQuantizer_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var cfg = new QuantizationConfiguration { Mode = QuantizationMode.Int8, Strategy = QuantizationStrategy.QTIPTrellis, TargetBitWidth = 2 };
            var wD = new Vector<double>(MakeRandomDoubles(530, 1001, -1.0, 1.0));
            var qD = new QTIPTrellisQuantizer<double, Matrix<double>, Vector<double>>(cfg, groupSize: 64);

            Vector<double> refD;
            using (new GradientTape<double>())
            {
                refD = qD.QuantizeParameters(wD, 2);
            }

            var fastD = qD.QuantizeParameters(wD, 2);
            AssertClose(refD.AsSpan(), fastD.AsSpan(), 1e-12);

            var wF = new Vector<float>(MakeRandomFloats(530, 1002, -1.0f, 1.0f));
            var qF = new QTIPTrellisQuantizer<float, Matrix<float>, Vector<float>>(cfg, groupSize: 64);
            Vector<float> refF;
            using (new GradientTape<float>())
            {
                refF = qF.QuantizeParameters(wF, 2);
            }

            var fastF = qF.QuantizeParameters(wF, 2);
            AssertClose(refF.AsSpan(), fastF.AsSpan(), 1e-6f);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void QuIPSharpQuantizer_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var cfg = new QuantizationConfiguration { Mode = QuantizationMode.Int8, Strategy = QuantizationStrategy.QuIPSharp, TargetBitWidth = 2 };
            var wD = MakeRandomDoubles(1037, 2001, -2.0, 2.0);
            var modelD = new VectorModel<double>(new Vector<double>(wD));

            var qRefD = new QuIPSharpQuantizer<double, Matrix<double>, Vector<double>>(cfg, groupSize: 8);
            IFullModel<double, Matrix<double>, Vector<double>> outRefD;
            using (new GradientTape<double>())
            {
                outRefD = qRefD.Quantize(modelD, cfg);
            }

            var qFastD = new QuIPSharpQuantizer<double, Matrix<double>, Vector<double>>(cfg, groupSize: 8);
            var outFastD = qFastD.Quantize(modelD, cfg);
            Assert.Equal(qRefD.GetScaleFactor("group_0"), qFastD.GetScaleFactor("group_0"), 12);
            AssertClose(
                InterfaceGuard.Parameterizable(outRefD).GetParameters().AsSpan(),
                InterfaceGuard.Parameterizable(outFastD).GetParameters().AsSpan(),
                1e-12);

            var wF = MakeRandomFloats(1037, 2002, -2.0f, 2.0f);
            var modelF = new VectorModel<float>(new Vector<float>(wF));
            var qRefF = new QuIPSharpQuantizer<float, Matrix<float>, Vector<float>>(cfg, groupSize: 16);
            IFullModel<float, Matrix<float>, Vector<float>> outRefF;
            using (new GradientTape<float>())
            {
                outRefF = qRefF.Quantize(modelF, cfg);
            }

            var qFastF = new QuIPSharpQuantizer<float, Matrix<float>, Vector<float>>(cfg, groupSize: 16);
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
    public void FP8Quantizer_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var cfg = new QuantizationConfiguration { Mode = QuantizationMode.Float16, CalibrationMethod = CalibrationMethod.None };
            var wD = MakeRandomDoubles(2048, 3001, -5.0, 5.0);
            wD[0] = 0.0;
            wD[1] = 1e-9;
            wD[2] = -1e-9;
            var modelD = new VectorModel<double>(new Vector<double>(wD));

            foreach (var fmt in new[] { FP8Format.E4M3, FP8Format.E5M2 })
            {
                var qRefD = new FP8Quantizer<double, Matrix<double>, Vector<double>>(fmt, cfg);
                IFullModel<double, Matrix<double>, Vector<double>> outRefD;
                using (new GradientTape<double>())
                {
                    outRefD = qRefD.Quantize(modelD, cfg);
                }

                var qFastD = new FP8Quantizer<double, Matrix<double>, Vector<double>>(fmt, cfg);
                var outFastD = qFastD.Quantize(modelD, cfg);
                Assert.Equal(qRefD.GetScaleFactor("global"), qFastD.GetScaleFactor("global"), 12);
                AssertClose(
                    InterfaceGuard.Parameterizable(outRefD).GetParameters().AsSpan(),
                    InterfaceGuard.Parameterizable(outFastD).GetParameters().AsSpan(),
                    1e-12);
            }

            var wF = MakeRandomFloats(2048, 3002, -5.0f, 5.0f);
            var modelF = new VectorModel<float>(new Vector<float>(wF));
            var qRefF = new FP8Quantizer<float, Matrix<float>, Vector<float>>(FP8Format.E4M3, cfg);
            IFullModel<float, Matrix<float>, Vector<float>> outRefF;
            using (new GradientTape<float>())
            {
                outRefF = qRefF.Quantize(modelF, cfg);
            }

            var qFastF = new FP8Quantizer<float, Matrix<float>, Vector<float>>(FP8Format.E4M3, cfg);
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
    public void ActivationStatistics_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var t1 = new Tensor<double>(MakeRandomDoubles(1024, 4001), new[] { 32, 32 });
            var t2 = new Tensor<double>(MakeRandomDoubles(1024, 4002), new[] { 32, 32 });

            var refStats = new LayerActivationStats<double> { LayerName = "l1" };
            using (new GradientTape<double>())
            {
                refStats.Update(t1);
                refStats.Update(t2);
            }

            var fastStats = new LayerActivationStats<double> { LayerName = "l1" };
            fastStats.Update(t1);
            fastStats.Update(t2);

            Assert.Equal(refStats.SampleCount, fastStats.SampleCount);
            Assert.Equal(refStats.MinValue, fastStats.MinValue, 14);
            Assert.Equal(refStats.MaxValue, fastStats.MaxValue, 14);
            Assert.Equal(refStats.MaxAbsValue, fastStats.MaxAbsValue, 14);
            Assert.Equal(refStats.Mean, fastStats.Mean, 12);
            Assert.Equal(refStats.Variance, fastStats.Variance, 10);
            Assert.NotNull(refStats.PerChannelMaxAbs);
            Assert.NotNull(fastStats.PerChannelMaxAbs);
            if (refStats.PerChannelMaxAbs is not null && fastStats.PerChannelMaxAbs is not null)
            {
                AssertClose(refStats.PerChannelMaxAbs, fastStats.PerChannelMaxAbs, 1e-14);
            }
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void ElasticRegularization_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var opts = new RegularizationOptions { Type = RegularizationType.ElasticNet, Strength = 0.2, L1Ratio = 0.4 };
            var reg = new ElasticNetRegularization<double, Matrix<double>, Tensor<double>>(opts);
            var gArr = MakeRandomDoubles(512, 5001);
            var cArr = MakeRandomDoubles(512, 5002, -1.0, 1.0);
            cArr[0] = 0.0;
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
                refGV = reg.Regularize(gV, cV);
                refGT = reg.Regularize(gT, cT);
                refM = reg.Regularize(mat);
                refV = reg.Regularize(cV);
            }

            AssertClose(refGV.AsSpan(), reg.Regularize(gV, cV).AsSpan(), 1e-14);
            AssertClose(refGT.AsSpan(), reg.Regularize(gT, cT).AsSpan(), 1e-14);
            AssertClose(refM.AsSpan(), reg.Regularize(mat).AsSpan(), 1e-14);
            AssertClose(refV.AsSpan(), reg.Regularize(cV).AsSpan(), 1e-14);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void BackboneOps_AddResidual_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        var engine = new CpuEngine();
        AiDotNetEngine.Current = engine;
        try
        {
            var aF = new Tensor<float>(MakeRandomFloats(1024, 6001), new[] { 2, 16, 4, 8 });
            var bF = new Tensor<float>(MakeRandomFloats(1024, 6002), new[] { 2, 16, 4, 8 });
            Tensor<float> refF;
            using (var tape = new GradientTape<float>())
            {
                refF = BackboneOps<float>.AddResidual(aF, bF);
                var loss = engine.ReduceSum(refF, new[] { 0, 1, 2, 3 }, keepDims: false);
                var grads = tape.ComputeGradients(loss, new[] { aF });
                Assert.True(grads.TryGetValue(aF, out var gA) && gA is not null);
                Assert.Equal(1.0f, gA.AsSpan()[0], 5);
            }

            var fastF = BackboneOps<float>.AddResidual(aF, bF);
            AssertClose(refF.AsSpan(), fastF.AsSpan(), 0.0f);
            TensorAllocator.Return(fastF);

            var aD = new Tensor<double>(MakeRandomDoubles(512, 6003), new[] { 8, 64 });
            var bD = new Tensor<double>(MakeRandomDoubles(512, 6004), new[] { 8, 64 });
            Tensor<double> refD;
            using (new GradientTape<double>())
            {
                refD = BackboneOps<double>.AddResidual(aD, bD);
            }

            var fastD = BackboneOps<double>.AddResidual(aD, bD);
            AssertClose(refD.AsSpan(), fastD.AsSpan(), 0.0);
            TensorAllocator.Return(fastD);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void QTIPTrellisQuantizer_AllZeroHugeGroup_SkipsTrellisBuffers()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            // group (2^21) x numStates (2^10 at 4 bits) = 2^31 overflows int; an all-zero model never runs the trellis.
            int n = 1 << 21;
            var cfg = new QuantizationConfiguration { Mode = QuantizationMode.Int8, Strategy = QuantizationStrategy.QTIPTrellis, TargetBitWidth = 4 };
            var q = new QTIPTrellisQuantizer<double, Matrix<double>, Vector<double>>(cfg, groupSize: n);
            var result = q.QuantizeParameters(new Vector<double>(new double[n]), 4);
            Assert.Equal(n, result.Length);
            var span = result.AsSpan();
            for (int i = 0; i < n; i++)
            {
                Assert.True(span[i] == 0.0, $"Index {i}: {span[i]}");
            }
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void QuIPSharpQuantizer_EdgeCases_MatchFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var cfg = new QuantizationConfiguration { Mode = QuantizationMode.Int8, Strategy = QuantizationStrategy.QuIPSharp, TargetBitWidth = 2 };
            var cases = new (double[] Weights, int GroupSize)[]
            {
                // Transform contains -0.6665, whose rounded distances pick -0.333 in the fallback.
                (new[] { 0.16675, 0.8332500000000002, 0.0, 0.0 }, 4),
                // Hadamard of [inf, inf, 0, 0] contains NaN; the fallback scale is 1.
                (new[] { double.PositiveInfinity, double.PositiveInfinity, 0.0, 0.0 }, 4),
                // A configured group far larger than the input must not size the scratch from the configuration.
                (new[] { 0.5, -0.25, 1.0, 0.75 }, (1 << 30) + 1),
            };

            foreach (var (w, groupSize) in cases)
            {
                var model = new VectorModel<double>(new Vector<double>(w));
                var qRef = new QuIPSharpQuantizer<double, Matrix<double>, Vector<double>>(cfg, groupSize: groupSize);
                IFullModel<double, Matrix<double>, Vector<double>> outRef;
                using (new GradientTape<double>())
                {
                    outRef = qRef.Quantize(model, cfg);
                }

                var qFast = new QuIPSharpQuantizer<double, Matrix<double>, Vector<double>>(cfg, groupSize: groupSize);
                var outFast = qFast.Quantize(model, cfg);
                AssertClose(new[] { qRef.GetScaleFactor("group_0") }, new[] { qFast.GetScaleFactor("group_0") }, 0.0);
                AssertClose(
                    InterfaceGuard.Parameterizable(outRef).GetParameters().AsSpan(),
                    InterfaceGuard.Parameterizable(outFast).GetParameters().AsSpan(),
                    0.0);
            }
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void FP8Quantizer_NaNScale_DivisionAndBinadeCarry_MatchFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var cfg = new QuantizationConfiguration { Mode = QuantizationMode.Float16, CalibrationMethod = CalibrationMethod.None };
            foreach (var fmt in new[] { FP8Format.E4M3, FP8Format.E5M2 })
            {
                var inputs = new[]
                {
                    new[] { 1.0, double.NaN },
                    new[] { double.MaxValue },
                    new[] { 448.0, 7.999999999999999, 1.95 },
                };

                foreach (var w in inputs)
                {
                    var model = new VectorModel<double>(new Vector<double>(w));
                    var qRef = new FP8Quantizer<double, Matrix<double>, Vector<double>>(fmt, cfg);
                    IFullModel<double, Matrix<double>, Vector<double>> outRef;
                    using (new GradientTape<double>())
                    {
                        outRef = qRef.Quantize(model, cfg);
                    }

                    var qFast = new FP8Quantizer<double, Matrix<double>, Vector<double>>(fmt, cfg);
                    var outFast = qFast.Quantize(model, cfg);
                    AssertClose(new[] { qRef.GetScaleFactor("global") }, new[] { qFast.GetScaleFactor("global") }, 0.0);
                    var r = InterfaceGuard.Parameterizable(outRef).GetParameters().AsSpan().ToArray();
                    var f = InterfaceGuard.Parameterizable(outFast).GetParameters().AsSpan().ToArray();
                    AssertClose(r, f, 0.0);

                    if (w.Length == 1)
                    {
                        // Multiplying by a rounded reciprocal of the scale overflowed this to infinity.
                        Assert.False(double.IsInfinity(f[0]), $"{fmt}: {f[0]}");
                    }
                    else if (w.Length == 3)
                    {
                        // Rounded mantissas carry into the next binade instead of clamping one binade low.
                        Assert.Equal(448.0, f[0]);
                        Assert.Equal(8.0, f[1]);
                        Assert.Equal(2.0, f[2]);
                    }
                    else
                    {
                        Assert.Equal(1.0, qFast.GetScaleFactor("global"));
                    }
                }
            }
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void ActivationStatistics_NaN_PropagatesLikeFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var t = new Tensor<double>(new[] { 2.0, double.NaN }, new[] { 2, 1 });
            var refStats = new LayerActivationStats<double> { LayerName = "l1" };
            using (new GradientTape<double>())
            {
                refStats.Update(t);
            }

            var fastStats = new LayerActivationStats<double> { LayerName = "l1" };
            fastStats.Update(t);

            AssertClose(
                new[] { refStats.MinValue, refStats.MaxValue, refStats.MaxAbsValue },
                new[] { fastStats.MinValue, fastStats.MaxValue, fastStats.MaxAbsValue },
                0.0);
            Assert.True(double.IsNaN(fastStats.MaxAbsValue));
            Assert.NotNull(refStats.PerChannelMaxAbs);
            Assert.NotNull(fastStats.PerChannelMaxAbs);
            if (refStats.PerChannelMaxAbs is not null && fastStats.PerChannelMaxAbs is not null)
            {
                AssertClose(refStats.PerChannelMaxAbs, fastStats.PerChannelMaxAbs, 0.0);
            }
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void Benchmark_Wave21_Hotpaths()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            void Report(string name, (double MedianMs, long AllocBytes) r) =>
                _output.WriteLine($"WAVE21_BENCH | {name,-48} | {r.MedianMs,9:F4} ms | {r.AllocBytes,12:N0} B");

            // 1. QTIPTrellisQuantizer
            var cfgQtip = new QuantizationConfiguration { Mode = QuantizationMode.Int8, Strategy = QuantizationStrategy.QTIPTrellis, TargetBitWidth = 2 };
            var qtip = new QTIPTrellisQuantizer<double, Matrix<double>, Vector<double>>(cfgQtip, groupSize: 256);
            var wQtip = new Vector<double>(MakeRandomDoubles(4096, 7001, -1.0, 1.0));
            Report("QTIP.QuantizeParameters_4096_k2_double", Measure(() =>
                _ = qtip.QuantizeParameters(wQtip, 2)));

            // 2. QuIPSharpQuantizer
            var w64k = MakeRandomDoubles(65536, 7002, -2.0, 2.0);
            var model64k = new VectorModel<double>(new Vector<double>(w64k));
            var cfgQuip = new QuantizationConfiguration { Mode = QuantizationMode.Int8, Strategy = QuantizationStrategy.QuIPSharp, TargetBitWidth = 2 };
            var quip = new QuIPSharpQuantizer<double, Matrix<double>, Vector<double>>(cfgQuip, groupSize: 8);
            Report("QuIPSharp.Quantize_65536_g8_double", Measure(() =>
                _ = quip.Quantize(model64k, cfgQuip)));

            // 3. FP8Quantizer
            var cfgFp8 = new QuantizationConfiguration { Mode = QuantizationMode.Float16, CalibrationMethod = CalibrationMethod.None };
            var fp8 = new FP8Quantizer<double, Matrix<double>, Vector<double>>(FP8Format.E4M3, cfgFp8);
            Report("FP8Quantizer.Quantize_65536_E4M3_double", Measure(() =>
                _ = fp8.Quantize(model64k, cfgFp8)));

            // 4. ActivationStatistics
            var actT = new Tensor<float>(MakeRandomFloats(262144, 7003), new[] { 512, 512 });
            var actStats = new LayerActivationStats<float> { LayerName = "bench" };
            Report("LayerActivationStats.Update_512x512_float_x5", Measure(() =>
            {
                for (int i = 0; i < 5; i++) actStats.Update(actT);
            }));

            // 5. ElasticRegularization
            var el = new ElasticNetRegularization<float, Matrix<float>, Tensor<float>>(
                new RegularizationOptions { Type = RegularizationType.ElasticNet, Strength = 0.05, L1Ratio = 0.5 });
            var gTF = new Tensor<float>(MakeRandomFloats(262144, 7004), new[] { 512, 512 });
            var cTF = new Tensor<float>(MakeRandomFloats(262144, 7005), new[] { 512, 512 });
            Report("ElasticReg.RegularizeTensor_262144_float_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = el.Regularize(gTF, cTF);
                    TensorAllocator.Return(r);
                }
            }));
            var gVF = new Vector<float>(MakeRandomFloats(262144, 7006));
            var cVF = new Vector<float>(MakeRandomFloats(262144, 7007));
            Report("ElasticReg.RegularizeGradVec_262144_float_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = el.Regularize(gVF, cVF);
            }));

            // 6. BackboneOps
            Report("BackboneOps.AddResidual_262144_float_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = BackboneOps<float>.AddResidual(gTF, cTF);
                    TensorAllocator.Return(r);
                }
            }));
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void ElasticRegularization_DirectCpu_FloatShrinkFactor_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            double nearOne = 1.0 - Math.Pow(2, -25);
            var regF = new ElasticNetRegularization<float, Matrix<float>, Tensor<float>>(
                new RegularizationOptions { Type = RegularizationType.ElasticNet, Strength = nearOne, L1Ratio = 0.0 });
            var mF = new Matrix<float>(2, 2);
            mF.AsWritableSpan().Fill(1f);
            var vF = new Vector<float>(new[] { 1f, -1f });
            Matrix<float> refM;
            Vector<float> refV;
            using (new GradientTape<float>())
            {
                refM = regF.Regularize(mF);
                refV = regF.Regularize(vF);
            }

            AssertClose(refM.AsSpan(), regF.Regularize(mF).AsSpan(), 0f);
            AssertClose(refV.AsSpan(), regF.Regularize(vF).AsSpan(), 0f);
            Assert.Equal(0f, regF.Regularize(mF)[0, 0]);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }
}
#endif
