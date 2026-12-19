using System;
using System.Collections.Generic;
using System.Diagnostics;
using AiDotNet.Deployment.Optimization.Quantization;
using AiDotNet.Deployment.Optimization.Quantization.Calibration;
using AiDotNet.Deployment.Optimization.Quantization.Strategies;
using AiDotNet.Deployment.Optimization.Quantization.Training;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNetTests.UnitTests.Performance;

public class BaseClassWave22HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave22HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    // GC.GetAllocatedBytesForCurrentThread is absent from the net471 reference assembly; there the
    // allocation column reads 0 (unavailable) while timings and the parity tests still run.
    private static long GetThreadAllocatedBytes()
    {
#if NET5_0_OR_GREATER
        return GC.GetAllocatedBytesForCurrentThread();
#else
        return 0;
#endif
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
            long allocBefore = GetThreadAllocatedBytes();
            long start = Stopwatch.GetTimestamp();
            action();
            long elapsed = Stopwatch.GetTimestamp() - start;
            long allocAfter = GetThreadAllocatedBytes();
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
            double diff = Math.Abs(expected[i] - actual[i]);
            Assert.True(diff <= tol, $"Index {i}: expected {expected[i]}, actual {actual[i]}, diff {diff} > tol {tol}");
        }
    }

    private static void AssertClose(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual, float tol)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            float diff = Math.Abs(expected[i] - actual[i]);
            Assert.True(diff <= tol, $"Index {i}: expected {expected[i]}, actual {actual[i]}, diff {diff} > tol {tol}");
        }
    }

    [Fact]
    public void AWQQuantizer_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var wD = MakeRandomDoubles(2048, 1001, -2.0, 2.0);
            var modelD = new VectorModel<double>(new Vector<double>(wD));
            var cfgSym = new QuantizationConfiguration
            {
                Mode = QuantizationMode.Int4,
                Strategy = QuantizationStrategy.AWQ,
                CalibrationMethod = CalibrationMethod.None,
                Granularity = QuantizationGranularity.PerGroup,
                GroupSize = 128,
                UseSymmetricQuantization = true
            };

            var qRef = new AWQQuantizer<double, Matrix<double>, Vector<double>>(cfgSym);
            IFullModel<double, Matrix<double>, Vector<double>> outRef;
            using (new GradientTape<double>())
            {
                outRef = qRef.Quantize(modelD, cfgSym);
            }

            var qFast = new AWQQuantizer<double, Matrix<double>, Vector<double>>(cfgSym);
            var outFast = qFast.Quantize(modelD, cfgSym);
            Assert.Equal(qRef.GetScaleFactor("global"), qFast.GetScaleFactor("global"), 12);
            AssertClose(
                InterfaceGuard.Parameterizable(outRef).GetParameters().AsSpan(),
                InterfaceGuard.Parameterizable(outFast).GetParameters().AsSpan(),
                1e-12);

            var cfgAsym = new QuantizationConfiguration
            {
                Mode = QuantizationMode.Int4,
                Strategy = QuantizationStrategy.AWQ,
                CalibrationMethod = CalibrationMethod.None,
                Granularity = QuantizationGranularity.PerGroup,
                GroupSize = 128,
                UseSymmetricQuantization = false
            };
            var wF = MakeRandomFloats(2048, 1002, -2.0f, 2.0f);
            var modelF = new VectorModel<float>(new Vector<float>(wF));
            var qRefF = new AWQQuantizer<float, Matrix<float>, Vector<float>>(cfgAsym);
            IFullModel<float, Matrix<float>, Vector<float>> outRefF;
            using (new GradientTape<float>())
            {
                outRefF = qRefF.Quantize(modelF, cfgAsym);
            }

            var qFastF = new AWQQuantizer<float, Matrix<float>, Vector<float>>(cfgAsym);
            var outFastF = qFastF.Quantize(modelF, cfgAsym);
            AssertClose(
                InterfaceGuard.Parameterizable(outRefF).GetParameters().AsSpan(),
                InterfaceGuard.Parameterizable(outFastF).GetParameters().AsSpan(),
                1e-5f);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void SmoothQuantQuantizer_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var wD = new Vector<double>(MakeRandomDoubles(2048, 2001, -2.0, 2.0));
            foreach (var gran in new[] { QuantizationGranularity.PerTensor, QuantizationGranularity.PerChannel, QuantizationGranularity.PerGroup })
            {
                var cfg = new QuantizationConfiguration
                {
                    Mode = QuantizationMode.Int8,
                    Strategy = QuantizationStrategy.SmoothQuant,
                    CalibrationMethod = CalibrationMethod.None,
                    Granularity = gran,
                    GroupSize = 128,
                    UseSymmetricQuantization = gran != QuantizationGranularity.PerGroup
                };

                var qRef = new SmoothQuantQuantizer<double, Matrix<double>, Vector<double>>(cfg);
                Vector<double> outRef;
                using (new GradientTape<double>())
                {
                    outRef = qRef.QuantizeWithSmoothQuant(wD, cfg);
                }

                var qFast = new SmoothQuantQuantizer<double, Matrix<double>, Vector<double>>(cfg);
                var outFast = qFast.QuantizeWithSmoothQuant(wD, cfg);
                AssertClose(outRef.AsSpan(), outFast.AsSpan(), 1e-12);
            }
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void ActivationScaleFloor_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var vals = MakeRandomDoubles(1025, 3001, 0.0, 10.0);
            vals[0] = double.NaN;
            vals[1] = double.PositiveInfinity;
            vals[2] = 0.0;
            vals[3] = 1e-9;

            double medRef;
            double[] appRef;
            using (new GradientTape<double>())
            {
                medRef = ActivationScaleFloor.Median(vals);
                appRef = ActivationScaleFloor.Apply(vals, 0.1);
            }

            Assert.Equal(medRef, ActivationScaleFloor.Median(vals), 14);
            var appFast = ActivationScaleFloor.Apply(vals, 0.1);
            for (int i = 0; i < appRef.Length; i++)
            {
                if (double.IsNaN(appRef[i])) Assert.True(double.IsNaN(appFast[i]));
                else Assert.Equal(appRef[i], appFast[i]);
            }

            // Even count
            var even = MakeRandomDoubles(1024, 3002, 0.0, 10.0);
            double medEvenRef;
            using (new GradientTape<double>())
            {
                medEvenRef = ActivationScaleFloor.Median(even);
            }

            Assert.Equal(medEvenRef, ActivationScaleFloor.Median(even), 14);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void QATTrainingHook_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var cfg = new QuantizationConfiguration { Mode = QuantizationMode.Int8, QATWarmupEpochs = 0 };
            var wD = new Vector<double>(MakeRandomDoubles(4096, 4001, -2.0, 2.0));
            var gD = new Vector<double>(MakeRandomDoubles(4096, 4002, -1.0, 1.0));

            var hRef = new QATTrainingHook<double>(cfg);
            Vector<double> fqRef;
            Vector<double> steRef;
            using (new GradientTape<double>())
            {
                fqRef = hRef.ApplyFakeQuantization(wD, "w0");
                steRef = hRef.ApplyTrustRegionSteStep(wD, gD, "w0", 0.01);
            }

            var hFast = new QATTrainingHook<double>(cfg);
            var fqFast = hFast.ApplyFakeQuantization(wD, "w0");
            var steFast = hFast.ApplyTrustRegionSteStep(wD, gD, "w0", 0.01);
            AssertClose(fqRef.AsSpan(), fqFast.AsSpan(), 1e-12);
            AssertClose(steRef.AsSpan(), steFast.AsSpan(), 1e-12);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void EfficientQATOptimizer_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var cfg = new QuantizationConfiguration { Mode = QuantizationMode.Int4, GroupSize = 128 };
            var wD = new Vector<double>(MakeRandomDoubles(4096, 5001, -2.0, 2.0));
            var gD = new Vector<double>(MakeRandomDoubles(4096, 5002, -1.0, 1.0));

            var oRef = new EfficientQATOptimizer<double>(cfg);
            Vector<double> qRef;
            Vector<double> gradRef;
            using (new GradientTape<double>())
            {
                qRef = oRef.ApplyBlockWiseQuantization(wD, "w0");
                gradRef = oRef.ComputeQuantizationAwareGradient(gD, wD, "w0");
                oRef.UpdateBlockScales(wD, "w0", 0.01);
            }

            var oFast = new EfficientQATOptimizer<double>(cfg);
            var qFast = oFast.ApplyBlockWiseQuantization(wD, "w0");
            var gradFast = oFast.ComputeQuantizationAwareGradient(gD, wD, "w0");
            oFast.UpdateBlockScales(wD, "w0", 0.01);
            AssertClose(qRef.AsSpan(), qFast.AsSpan(), 1e-12);
            AssertClose(gradRef.AsSpan(), gradFast.AsSpan(), 1e-12);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void LayerSensitivityProfiler_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var cfg = new QuantizationConfiguration { Mode = QuantizationMode.Int4, TargetBitWidth = 4 };
            var wD = MakeRandomDoubles(4096, 6001, -2.0, 2.0);
            var modelD = new VectorModel<double>(new Vector<double>(wD));
            var profiler = new LayerSensitivityProfiler<double>(cfg);

            IReadOnlyList<LayerSensitivityScore> sRef;
            using (new GradientTape<double>())
            {
                sRef = profiler.ProfileModel<Matrix<double>, Vector<double>>(modelD, null);
            }

            var sFast = profiler.ProfileModel<Matrix<double>, Vector<double>>(modelD, null);
            Assert.Equal(sRef.Count, sFast.Count);
            for (int i = 0; i < sRef.Count; i++)
            {
                Assert.Equal(sRef[i].LayerName, sFast[i].LayerName);
                Assert.Equal(sRef[i].Sensitivity, sFast[i].Sensitivity, 12);
            }
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void Benchmark_Wave22_Hotpaths()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            void Report(string name, (double MedianMs, long AllocBytes) r) =>
                _output.WriteLine($"WAVE22_BENCH | {name,-48} | {r.MedianMs,9:F4} ms | {r.AllocBytes,12:N0} B");

            var w32k = MakeRandomDoubles(32768, 7001, -2.0, 2.0);
            var v32k = new Vector<double>(w32k);
            var g32k = new Vector<double>(MakeRandomDoubles(32768, 7002, -1.0, 1.0));
            var model32k = new VectorModel<double>(v32k);

            // 1. AWQQuantizer
            var cfgAwq = new QuantizationConfiguration
            {
                Mode = QuantizationMode.Int4,
                Strategy = QuantizationStrategy.AWQ,
                CalibrationMethod = CalibrationMethod.None,
                Granularity = QuantizationGranularity.PerGroup,
                GroupSize = 128
            };
            var awq = new AWQQuantizer<double, Matrix<double>, Vector<double>>(cfgAwq);
            Report("AWQQuantizer.Quantize_32768_g128_double", Measure(() =>
                _ = awq.Quantize(model32k, cfgAwq)));

            // 2. SmoothQuantQuantizer
            var cfgSq = new QuantizationConfiguration
            {
                Mode = QuantizationMode.Int8,
                Strategy = QuantizationStrategy.SmoothQuant,
                CalibrationMethod = CalibrationMethod.None,
                Granularity = QuantizationGranularity.PerTensor
            };
            var sq = new SmoothQuantQuantizer<double, Matrix<double>, Vector<double>>(cfgSq);
            Report("SmoothQuant.Quantize_32768_PerTensor_double", Measure(() =>
                _ = sq.QuantizeWithSmoothQuant(v32k, cfgSq)));

            // 3. ActivationScaleFloor
            var sf = MakeRandomDoubles(65536, 7003, 0.0, 10.0);
            Report("ActivationScaleFloor.Median_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = ActivationScaleFloor.Median(sf);
            }));

            // 4. QATTrainingHook
            var cfgQat = new QuantizationConfiguration { Mode = QuantizationMode.Int8, QATWarmupEpochs = 0 };
            var hook = new QATTrainingHook<double>(cfgQat);
            _ = hook.ApplyFakeQuantization(v32k, "w0");
            Report("QATTrainingHook.FakeQuantize_32768_double_x5", Measure(() =>
            {
                for (int i = 0; i < 5; i++) _ = hook.ApplyFakeQuantization(v32k, "w0");
            }));
            Report("QATTrainingHook.TrustRegionSte_32768_double_x5", Measure(() =>
            {
                for (int i = 0; i < 5; i++) _ = hook.ApplyTrustRegionSteStep(v32k, g32k, "w0", 0.01);
            }));

            // 5. EfficientQATOptimizer
            var cfgEq = new QuantizationConfiguration { Mode = QuantizationMode.Int4, GroupSize = 128 };
            var eq = new EfficientQATOptimizer<double>(cfgEq);
            _ = eq.ApplyBlockWiseQuantization(v32k, "w0");
            Report("EfficientQAT.ApplyBlockQuant_32768_double_x5", Measure(() =>
            {
                for (int i = 0; i < 5; i++) _ = eq.ApplyBlockWiseQuantization(v32k, "w0");
            }));
            Report("EfficientQAT.ComputeGrad_32768_double_x5", Measure(() =>
            {
                for (int i = 0; i < 5; i++) _ = eq.ComputeQuantizationAwareGradient(g32k, v32k, "w0");
            }));
            Report("EfficientQAT.UpdateBlockScales_32768_double_x5", Measure(() =>
            {
                for (int i = 0; i < 5; i++) eq.UpdateBlockScales(v32k, "w0", 0.01);
            }));

            // 6. LayerSensitivityProfiler
            var cfgLsp = new QuantizationConfiguration { Mode = QuantizationMode.Int4, TargetBitWidth = 4 };
            var lsp = new LayerSensitivityProfiler<double>(cfgLsp);
            Report("LayerSensitivityProfiler.Profile_32768_double", Measure(() =>
                _ = lsp.ProfileModel<Matrix<double>, Vector<double>>(model32k, null)));
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }
}
