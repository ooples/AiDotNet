using System;
using System.Diagnostics;
using AiDotNet.Deployment.Optimization.Quantization;
using AiDotNet.Deployment.Optimization.Quantization.Calibration;
using AiDotNet.Deployment.Optimization.Quantization.Strategies;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.KnowledgeDistillation.Strategies;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNetTests.UnitTests.Performance;

public class BaseClassWave23HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave23HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private sealed class TestAdaptiveStrategy<T> : ConfidenceBasedAdaptiveStrategy<T>
    {
        public double CallComputeEntropy(Vector<T> probs) => ComputeEntropy(probs);
        public double CallGetMaxConfidence(Vector<T> probs) => GetMaxConfidence(probs);
        public double CallComputePerformance(Vector<T> logits) => ComputePerformance(logits, null);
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

    [Fact]
    public void SpinQuantQuantizer_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var cfg = new QuantizationConfiguration { Mode = QuantizationMode.Int8, Strategy = QuantizationStrategy.SpinQuant };
            var wD = MakeRandomDoubles(128, 1001, -2.0, 2.0);
            var modelD = new VectorModel<double>(new Vector<double>(wD));

            var qRef = new SpinQuantQuantizer<double, Matrix<double>, Vector<double>>(cfg, numIterations: 2, learningRate: 0.01, blockSize: 12);
            IFullModel<double, Matrix<double>, Vector<double>> outRef;
            using (new GradientTape<double>())
            {
                outRef = qRef.Quantize(modelD, cfg);
            }

            var qFast = new SpinQuantQuantizer<double, Matrix<double>, Vector<double>>(cfg, numIterations: 2, learningRate: 0.01, blockSize: 12);
            var outFast = qFast.Quantize(modelD, cfg);
            AssertClose(
                InterfaceGuard.Parameterizable(outRef).GetParameters().AsSpan(),
                InterfaceGuard.Parameterizable(outFast).GetParameters().AsSpan(),
                1e-10);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    /// <summary>
    /// The direct path keeps master's zero-scale guard: all-zero and subnormal weights quantize as the engine path does
    /// (scale one, so tiny values round to zero) instead of dividing by zero. float matches too.
    /// </summary>
    [Theory]
    [InlineData(0.0)]
    [InlineData(1e-310)]
    public void SpinQuantQuantizer_DirectCpu_MatchesFallback_ForDegenerateScales(double magnitude)
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var cfg = new QuantizationConfiguration { Mode = QuantizationMode.Int8, Strategy = QuantizationStrategy.SpinQuant };
            var w = MakeRandomDoubles(40, 1011, -1.0, 1.0).Select(v => v * magnitude).ToArray();
            var model = new VectorModel<double>(new Vector<double>(w));

            IFullModel<double, Matrix<double>, Vector<double>> outRef;
            using (new GradientTape<double>())
            {
                outRef = new SpinQuantQuantizer<double, Matrix<double>, Vector<double>>(cfg, numIterations: 2, learningRate: 0.01, blockSize: 8)
                    .Quantize(model, cfg);
            }

            var outFast = new SpinQuantQuantizer<double, Matrix<double>, Vector<double>>(cfg, numIterations: 2, learningRate: 0.01, blockSize: 8)
                .Quantize(model, cfg);
            var fast = InterfaceGuard.Parameterizable(outFast).GetParameters();
            Assert.All(fast.ToArray(), v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
            AssertClose(InterfaceGuard.Parameterizable(outRef).GetParameters().AsSpan(), fast.AsSpan(), 1e-12);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void SpinQuantQuantizer_DirectCpu_MatchesFallback_Float()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var cfg = new QuantizationConfiguration { Mode = QuantizationMode.Int8, Strategy = QuantizationStrategy.SpinQuant };
            var w = MakeRandomDoubles(64, 1021, -2.0, 2.0).Select(v => (float)v).ToArray();
            var model = new VectorModel<float>(new Vector<float>(w));

            IFullModel<float, Matrix<float>, Vector<float>> outRef;
            using (new GradientTape<float>())
            {
                outRef = new SpinQuantQuantizer<float, Matrix<float>, Vector<float>>(cfg, numIterations: 1, learningRate: 0.01, blockSize: 8)
                    .Quantize(model, cfg);
            }

            var outFast = new SpinQuantQuantizer<float, Matrix<float>, Vector<float>>(cfg, numIterations: 1, learningRate: 0.01, blockSize: 8)
                .Quantize(model, cfg);
            var expected = InterfaceGuard.Parameterizable(outRef).GetParameters().ToArray();
            var actual = InterfaceGuard.Parameterizable(outFast).GetParameters().ToArray();
            Assert.Equal(expected.Length, actual.Length);
            // One quantization step of the largest weight bounds the float difference between the two paths.
            float step = expected.Max(Math.Abs) / 127f;
            for (int i = 0; i < expected.Length; i++) Assert.True(Math.Abs(expected[i] - actual[i]) <= step + 1e-5f, $"index {i}");
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void CalibrationHelper_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var cfg = new QuantizationConfiguration { Mode = QuantizationMode.Int8, NumCalibrationSamples = 2 };
            var wD = MakeRandomDoubles(1024, 2001, -2.0, 2.0);
            var modelD = new VectorModel<double>(new Vector<double>(wD));
            var cal = new[] { new Matrix<double>(2, 1024), new Matrix<double>(2, 1024) };

            var helper = new CalibrationHelper<double, Matrix<double>, Vector<double>>(cfg);
            ActivationStatistics<double> sRef;
            using (new GradientTape<double>())
            {
                sRef = helper.CollectActivationStatistics(modelD, cal);
            }

            var sFast = helper.CollectActivationStatistics(modelD, cal);
            Assert.NotNull(sRef.GlobalActivationMagnitudes);
            Assert.NotNull(sFast.GlobalActivationMagnitudes);
            Assert.NotNull(sRef.GlobalMaxAbsActivations);
            Assert.NotNull(sFast.GlobalMaxAbsActivations);
            if (sRef.GlobalActivationMagnitudes is not null && sFast.GlobalActivationMagnitudes is not null)
            {
                AssertClose(sRef.GlobalActivationMagnitudes, sFast.GlobalActivationMagnitudes, 1e-12);
            }

            if (sRef.GlobalMaxAbsActivations is not null && sFast.GlobalMaxAbsActivations is not null)
            {
                AssertClose(sRef.GlobalMaxAbsActivations, sFast.GlobalMaxAbsActivations, 1e-12);
            }
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void AdaptiveDistillationStrategyBase_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var strat = new TestAdaptiveStrategy<double>();
            var logits = new Vector<double>(MakeRandomDoubles(512, 3001, -4.0, 4.0));
            var raw = MakeRandomDoubles(512, 3002, 0.0, 1.0);
            raw[0] = 0.0;
            raw[1] = 1e-15;
            double sum = 0.0;
            for (int i = 0; i < raw.Length; i++) sum += raw[i];
            for (int i = 0; i < raw.Length; i++) raw[i] /= sum;
            var probs = new Vector<double>(raw);

            double eRef;
            double cRef;
            double pRef;
            using (new GradientTape<double>())
            {
                eRef = strat.CallComputeEntropy(probs);
                cRef = strat.CallGetMaxConfidence(probs);
                pRef = strat.CallComputePerformance(logits);
            }

            Assert.Equal(eRef, strat.CallComputeEntropy(probs), 12);
            Assert.Equal(cRef, strat.CallGetMaxConfidence(probs), 14);
            Assert.Equal(pRef, strat.CallComputePerformance(logits), 12);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void FocalLoss_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var loss = new FocalLoss<double>(gamma: 2.0, alpha: 0.25);
            var pArr = MakeRandomDoubles(1024, 4001, 0.01, 0.99);
            var yArr = MakeRandomDoubles(1024, 4002, 0.0, 1.0);
            for (int i = 0; i < yArr.Length; i++) yArr[i] = yArr[i] > 0.5 ? 1.0 : 0.0;
            var pV = new Vector<double>(pArr);
            var yV = new Vector<double>(yArr);
            var pT = new Tensor<double>((double[])pArr.Clone(), new[] { 32, 32 });
            var yT = new Tensor<double>((double[])yArr.Clone(), new[] { 32, 32 });

            double refS;
            Tensor<double> refT;
            using (new GradientTape<double>())
            {
                refS = loss.CalculateLoss(pV, yV);
                refT = loss.ComputeTapeLoss(pT, yT);
            }

            _output.WriteLine($"FocalLoss ComputeTapeLoss shape: [{string.Join(",", refT.Shape.ToArray())}]");
            Assert.Equal(refS, loss.CalculateLoss(pV, yV), 12);
            var fastT = loss.ComputeTapeLoss(pT, yT);
            Assert.Equal(refT.Shape.ToArray(), fastT.Shape.ToArray());
            Assert.Equal(refT.AsSpan()[0], fastT.AsSpan()[0], 12);
            TensorAllocator.Return(fastT);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void BinaryCrossEntropyLoss_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var loss = new BinaryCrossEntropyLoss<double>();
            var pArr = MakeRandomDoubles(1024, 5001, 0.01, 0.99);
            var yArr = MakeRandomDoubles(1024, 5002, 0.0, 1.0);
            var pV = new Vector<double>(pArr);
            var yV = new Vector<double>(yArr);
            var pT = new Tensor<double>((double[])pArr.Clone(), new[] { 32, 32 });
            var yT = new Tensor<double>((double[])yArr.Clone(), new[] { 32, 32 });

            double refS;
            Tensor<double> refT;
            using (new GradientTape<double>())
            {
                refS = loss.CalculateLoss(pV, yV);
                refT = loss.ComputeTapeLoss(pT, yT);
            }

            _output.WriteLine($"BCELoss ComputeTapeLoss shape: [{string.Join(",", refT.Shape.ToArray())}]");
            Assert.Equal(refS, loss.CalculateLoss(pV, yV), 12);
            var fastT = loss.ComputeTapeLoss(pT, yT);
            Assert.Equal(refT.Shape.ToArray(), fastT.Shape.ToArray());
            Assert.Equal(refT.AsSpan()[0], fastT.AsSpan()[0], 12);
            TensorAllocator.Return(fastT);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void CrossEntropyWithLogitsLoss_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var loss = new CrossEntropyWithLogitsLoss<double>();
            var lArr = MakeRandomDoubles(1024, 6001, -5.0, 5.0);
            var tArr = MakeRandomDoubles(1024, 6002, 0.0, 1.0);
            double sum = 0.0;
            for (int i = 0; i < tArr.Length; i++) sum += tArr[i];
            for (int i = 0; i < tArr.Length; i++) tArr[i] /= sum;
            var lV = new Vector<double>(lArr);
            var tV = new Vector<double>(tArr);

            double refS;
            using (new GradientTape<double>())
            {
                refS = loss.CalculateLoss(lV, tV);
            }

            Assert.Equal(refS, loss.CalculateLoss(lV, tV), 12);

            // Class-index last-axis ComputeTapeLoss
            var logitsT = new Tensor<double>(MakeRandomDoubles(64 * 128, 6003, -4.0, 4.0), new[] { 64, 128 });
            var rng = new Random(6004);
            var idxArr = new double[64];
            for (int i = 0; i < 64; i++) idxArr[i] = i == 0 ? -1.0 : rng.Next(0, 128);
            var idxT = new Tensor<double>(idxArr, new[] { 64 });

            Tensor<double> refT;
            using (new GradientTape<double>())
            {
                refT = loss.ComputeTapeLoss(logitsT, idxT);
            }

            _output.WriteLine($"CEWithLogits ComputeTapeLoss shape: [{string.Join(",", refT.Shape.ToArray())}]");
            var fastT = loss.ComputeTapeLoss(logitsT, idxT);
            Assert.Equal(refT.Shape.ToArray(), fastT.Shape.ToArray());
            Assert.Equal(refT.AsSpan()[0], fastT.AsSpan()[0], 11);
            TensorAllocator.Return(fastT);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void Benchmark_Wave23_Hotpaths()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            void Report(string name, (double MedianMs, long AllocBytes) r) =>
                _output.WriteLine($"WAVE23_BENCH | {name,-48} | {r.MedianMs,9:F4} ms | {r.AllocBytes,12:N0} B");

            // 1. SpinQuantQuantizer
            var cfgSq = new QuantizationConfiguration { Mode = QuantizationMode.Int8, Strategy = QuantizationStrategy.SpinQuant };
            var wSq = new VectorModel<double>(new Vector<double>(MakeRandomDoubles(1024, 7001, -2.0, 2.0)));
            var spin = new SpinQuantQuantizer<double, Matrix<double>, Vector<double>>(cfgSq, numIterations: 2, learningRate: 0.01, blockSize: 16);
            Report("SpinQuant.Quantize_1024_b16_it2_double", Measure(() =>
                _ = spin.Quantize(wSq, cfgSq)));

            // 2. CalibrationHelper
            var cfgCal = new QuantizationConfiguration { Mode = QuantizationMode.Int8, NumCalibrationSamples = 2 };
            var wCal = new VectorModel<double>(new Vector<double>(MakeRandomDoubles(16384, 7002, -2.0, 2.0)));
            var calData = new[] { new Matrix<double>(1, 16384) };
            var calHelper = new CalibrationHelper<double, Matrix<double>, Vector<double>>(cfgCal);
            Report("CalibrationHelper.Collect_16384_double", Measure(() =>
                _ = calHelper.CollectActivationStatistics(wCal, calData)));

            // 3. AdaptiveDistillationStrategyBase
            var strat = new TestAdaptiveStrategy<double>();
            var logitsD = new Vector<double>(MakeRandomDoubles(65536, 7003, -4.0, 4.0));
            var probsArr = MakeRandomDoubles(65536, 7004, 1e-6, 1.0);
            var probsD = new Vector<double>(probsArr);
            Report("AdaptiveKD.ComputeEntropy_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = strat.CallComputeEntropy(probsD);
            }));
            Report("AdaptiveKD.ComputePerformance_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = strat.CallComputePerformance(logitsD);
            }));

            // 4. FocalLoss
            var focal = new FocalLoss<double>(gamma: 2.0, alpha: 0.25);
            var pV = new Vector<double>(MakeRandomDoubles(65536, 7005, 0.01, 0.99));
            var yArr = MakeRandomDoubles(65536, 7006, 0.0, 1.0);
            for (int i = 0; i < yArr.Length; i++) yArr[i] = yArr[i] > 0.5 ? 1.0 : 0.0;
            var yV = new Vector<double>(yArr);
            Report("FocalLoss.CalculateLoss_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = focal.CalculateLoss(pV, yV);
            }));

            // 5. BinaryCrossEntropyLoss
            var bce = new BinaryCrossEntropyLoss<double>();
            Report("BCELoss.CalculateLoss_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = bce.CalculateLoss(pV, yV);
            }));

            // 6. CrossEntropyWithLogitsLoss
            var ce = new CrossEntropyWithLogitsLoss<double>();
            Report("CEWithLogits.CalculateLoss_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = ce.CalculateLoss(logitsD, yV);
            }));
            var ceLogitsT = new Tensor<double>(MakeRandomDoubles(128 * 1024, 7007, -4.0, 4.0), new[] { 128, 1024 });
            var rng = new Random(7008);
            var ceIdx = new double[128];
            for (int i = 0; i < 128; i++) ceIdx[i] = rng.Next(0, 1024);
            var ceIdxT = new Tensor<double>(ceIdx, new[] { 128 });
            Report("CEWithLogits.TapeLoss_128x1024_idx_double_x5", Measure(() =>
            {
                for (int i = 0; i < 5; i++)
                {
                    var r = ce.ComputeTapeLoss(ceLogitsT, ceIdxT);
                    TensorAllocator.Return(r);
                }
            }));
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }
}
