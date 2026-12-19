// These measure per-call allocations with GC.GetAllocatedBytesForCurrentThread, which .NET Framework 4.7.1 lacks.
#if NETCOREAPP3_0_OR_GREATER
using System;
using System.Collections.Generic;
using System.Diagnostics;
using AiDotNet.Deployment.Optimization.Quantization;
using AiDotNet.Deployment.Optimization.Quantization.Strategies;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNetTests.UnitTests.Performance;

public class BaseClassWave19HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave19HotpathTests(ITestOutputHelper output)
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

    private static double[] MakeSpdHessian(int n, int seed, double diagBoost = 1.0)
    {
        var a = MakeRandomDoubles(n * n, seed, -0.5, 0.5);
        var h = new double[n * n];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j <= i; j++)
            {
                double sum = 0.0;
                for (int k = 0; k < n; k++)
                {
                    sum += a[k * n + i] * a[k * n + j];
                }

                if (i == j) sum += diagBoost;
                h[i * n + j] = sum;
                h[j * n + i] = sum;
            }
        }

        return h;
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
    public void FastFourierTransform_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var fftD = new FastFourierTransform<double>();
            foreach (int n in new[] { 1, 2, 3, 15, 16, 100, 128, 400, 1024 })
            {
                var input = new Vector<double>(MakeRandomDoubles(n, 1000 + n));
                Vector<Complex<double>> fwdRef;
                using (new GradientTape<double>())
                {
                    fwdRef = fftD.Forward(input);
                }

                var fwdFast = fftD.Forward(input);
                Assert.Equal(fwdRef.Length, fwdFast.Length);
                for (int i = 0; i < n; i++)
                {
                    Assert.True(Math.Abs(fwdRef[i].Real - fwdFast[i].Real) <= 1e-9,
                        $"D Forward n={n} i={i} Re: ref={fwdRef[i].Real} fast={fwdFast[i].Real}");
                    Assert.True(Math.Abs(fwdRef[i].Imaginary - fwdFast[i].Imaginary) <= 1e-9,
                        $"D Forward n={n} i={i} Im: ref={fwdRef[i].Imaginary} fast={fwdFast[i].Imaginary}");
                }

                Vector<double> invRef;
                using (new GradientTape<double>())
                {
                    invRef = fftD.Inverse(fwdRef);
                }

                var invFast = fftD.Inverse(fwdFast);
                AssertClose(invRef.AsSpan(), invFast.AsSpan(), 1e-9);
                AssertClose(input.AsSpan(), invFast.AsSpan(), 1e-9);
            }

            var fftF = new FastFourierTransform<float>();
            foreach (int n in new[] { 1, 2, 15, 16, 128, 400 })
            {
                var input = new Vector<float>(MakeRandomFloats(n, 2000 + n));
                Vector<Complex<float>> fwdRef;
                using (new GradientTape<float>())
                {
                    fwdRef = fftF.Forward(input);
                }

                var fwdFast = fftF.Forward(input);
                Assert.Equal(fwdRef.Length, fwdFast.Length);
                for (int i = 0; i < n; i++)
                {
                    Assert.True(Math.Abs(fwdRef[i].Real - fwdFast[i].Real) <= 5e-3f,
                        $"F Forward n={n} i={i} Re: ref={fwdRef[i].Real} fast={fwdFast[i].Real}");
                    Assert.True(Math.Abs(fwdRef[i].Imaginary - fwdFast[i].Imaginary) <= 5e-3f,
                        $"F Forward n={n} i={i} Im: ref={fwdRef[i].Imaginary} fast={fwdFast[i].Imaginary}");
                }

                var invFast = fftF.Inverse(fwdFast);
                AssertClose(input.AsSpan(), invFast.AsSpan(), 1e-3f);
            }
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void GptqBlockCoder_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            int rows = 32;
            int cols = 48;
            var weights = MakeRandomDoubles(rows * cols, 3001, -1.0, 1.0);
            var hessian = MakeSpdHessian(cols, 3002, 2.0);
            var diagH = MakeRandomDoubles(cols, 3003, 0.1, 5.0);

            var configs = new (double[]? Full, double[]? Diag, GptqCoderOptions Opts)[]
            {
                (null, null, new GptqCoderOptions { Bits = 4, GroupSize = 16, Symmetric = true, ActOrder = false, BlockSize = 16 }),
                (null, diagH, new GptqCoderOptions { Bits = 4, GroupSize = 16, Symmetric = false, ActOrder = true, BlockSize = 16 }),
                (hessian, null, new GptqCoderOptions { Bits = 4, GroupSize = 16, Symmetric = true, ActOrder = true, BlockSize = 16 }),
                (hessian, null, new GptqCoderOptions { Bits = 3, GroupSize = 24, Symmetric = false, ActOrder = false, BlockSize = 12 }),
            };

            foreach (var (full, diag, opts) in configs)
            {
                GptqCodes resRef;
                using (new GradientTape<double>())
                {
                    resRef = GptqBlockCoder.Quantize(weights, rows, cols, full, diag, opts);
                }

                var resFast = GptqBlockCoder.Quantize(weights, rows, cols, full, diag, opts);
                Assert.Equal(resRef.Codes, resFast.Codes);
                Assert.Equal(resRef.GroupIndex, resFast.GroupIndex);
                Assert.Equal(resRef.Permutation, resFast.Permutation);
                AssertClose(resRef.Scales, resFast.Scales, 1e-12);
                AssertClose(resRef.Zeros, resFast.Zeros, 1e-12);
                AssertClose(resRef.Dequantized, resFast.Dequantized, 1e-11);
                AssertClose(resFast.Dequantized, resFast.Decode(), 1e-15);
            }

            // Dead column check
            var deadH = (double[])hessian.Clone();
            deadH[5 * cols + 5] = 0.0;
            for (int k = 0; k < cols; k++)
            {
                deadH[5 * cols + k] = 0.0;
                deadH[k * cols + 5] = 0.0;
            }
            var deadOpts = new GptqCoderOptions { Bits = 4, GroupSize = 16, Symmetric = true, ZeroDeadColumns = true, BlockSize = 16 };
            GptqCodes deadRef;
            using (new GradientTape<double>())
            {
                deadRef = GptqBlockCoder.Quantize(weights, rows, cols, deadH, null, deadOpts);
            }
            var deadFast = GptqBlockCoder.Quantize(weights, rows, cols, deadH, null, deadOpts);
            Assert.Equal(deadRef.Codes, deadFast.Codes);
            AssertClose(deadRef.Dequantized, deadFast.Dequantized, 1e-11);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void GptqBlockCoder_HalfScale_DividesBeforeRounding_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            // absMax / 7 rounds to the Half 1.0029296875; absMax * (1/7) lands on the midpoint and rounds down.
            var weights = new[] { 7.017089843750001, 0.50122 };
            foreach (bool symmetric in new[] { true, false })
            {
                var opts = new GptqCoderOptions { Bits = 4, GroupSize = 2, Symmetric = symmetric, ActOrder = false, BlockSize = 2 };
                GptqCodes resRef;
                using (new GradientTape<double>())
                {
                    resRef = GptqBlockCoder.Quantize(weights, 1, 2, null, null, opts);
                }

                var resFast = GptqBlockCoder.Quantize(weights, 1, 2, null, null, opts);
                Assert.Equal(resRef.Codes, resFast.Codes);
                AssertClose(resRef.Scales, resFast.Scales, 0.0);
                AssertClose(resRef.Zeros, resFast.Zeros, 0.0);
                AssertClose(resRef.Dequantized, resFast.Dequantized, 0.0);
                if (symmetric)
                {
                    Assert.Equal(1.0029296875, resFast.Scales[0]);
                }
            }
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void Int8Quantizer_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var weightsD = MakeRandomDoubles(4096, 4001, -2.5, 3.0);
            var modelD = new VectorModel<double>(new Vector<double>(weightsD));
            var calD = new[] { new Matrix<double>(1, 4096) };
            var cfg = new QuantizationConfiguration { Mode = QuantizationMode.Int8, CalibrationMethod = CalibrationMethod.MinMax };

            var qRefD = new Int8Quantizer<double, Matrix<double>, Vector<double>>(cfg);
            IFullModel<double, Matrix<double>, Vector<double>> outRefD;
            using (new GradientTape<double>())
            {
                qRefD.Calibrate(modelD, calD);
                outRefD = qRefD.Quantize(modelD, cfg);
            }

            var qFastD = new Int8Quantizer<double, Matrix<double>, Vector<double>>(cfg);
            qFastD.Calibrate(modelD, calD);
            var outFastD = qFastD.Quantize(modelD, cfg);

            Assert.Equal(qRefD.GetScaleFactor("global"), qFastD.GetScaleFactor("global"), 12);
            Assert.Equal(qRefD.GetZeroPoint("global"), qFastD.GetZeroPoint("global"));
            var pRefD = InterfaceGuard.Parameterizable(outRefD).GetParameters();
            var pFastD = InterfaceGuard.Parameterizable(outFastD).GetParameters();
            AssertClose(pRefD.AsSpan(), pFastD.AsSpan(), 1e-12);

            var weightsF = MakeRandomFloats(4096, 4002, -2.5f, 3.0f);
            var modelF = new VectorModel<float>(new Vector<float>(weightsF));
            var calF = new[] { new Matrix<float>(1, 4096) };

            var qRefF = new Int8Quantizer<float, Matrix<float>, Vector<float>>(cfg);
            IFullModel<float, Matrix<float>, Vector<float>> outRefF;
            using (new GradientTape<float>())
            {
                qRefF.Calibrate(modelF, calF);
                outRefF = qRefF.Quantize(modelF, cfg);
            }

            var qFastF = new Int8Quantizer<float, Matrix<float>, Vector<float>>(cfg);
            qFastF.Calibrate(modelF, calF);
            var outFastF = qFastF.Quantize(modelF, cfg);

            Assert.Equal(qRefF.GetScaleFactor("global"), qFastF.GetScaleFactor("global"), 10);
            var pRefF = InterfaceGuard.Parameterizable(outRefF).GetParameters();
            var pFastF = InterfaceGuard.Parameterizable(outFastF).GetParameters();
            AssertClose(pRefF.AsSpan(), pFastF.AsSpan(), 1e-6f);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void NanToNumHelper_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        var engine = new CpuEngine();
        AiDotNetEngine.Current = engine;
        try
        {
            var dataD = MakeRandomDoubles(257, 5001, -10.0, 10.0);
            dataD[0] = double.NaN;
            dataD[1] = double.PositiveInfinity;
            dataD[2] = double.NegativeInfinity;
            dataD[128] = double.NaN;
            dataD[256] = double.PositiveInfinity;
            var tD = new Tensor<double>(dataD, new[] { 257 });

            Tensor<double> refDefD;
            Tensor<double> refCusD;
            using (new GradientTape<double>())
            {
                refDefD = NanToNumHelper.Apply(engine, tD);
                refCusD = NanToNumHelper.Apply(engine, tD, nan: -1.5, posinf: 99.0, neginf: -99.0);
            }

            var fastDefD = NanToNumHelper.Apply(engine, tD);
            var fastCusD = NanToNumHelper.Apply(engine, tD, nan: -1.5, posinf: 99.0, neginf: -99.0);
            AssertClose(refDefD.AsSpan(), fastDefD.AsSpan(), 0.0);
            AssertClose(refCusD.AsSpan(), fastCusD.AsSpan(), 0.0);

            var ipD = new Tensor<double>((double[])dataD.Clone(), new[] { 257 });
            NanToNumHelper.ApplyInPlace(engine, ipD, nan: -1.5, posinf: 99.0, neginf: -99.0);
            AssertClose(refCusD.AsSpan(), ipD.AsSpan(), 0.0);

            var dataF = MakeRandomFloats(257, 5002, -10.0f, 10.0f);
            dataF[0] = float.NaN;
            dataF[3] = float.PositiveInfinity;
            dataF[7] = float.NegativeInfinity;
            var tF = new Tensor<float>(dataF, new[] { 257 });

            Tensor<float> refDefF;
            Tensor<float> refCusF;
            using (new GradientTape<float>())
            {
                refDefF = NanToNumHelper.Apply(engine, tF);
                refCusF = NanToNumHelper.Apply(engine, tF, nan: 2.25, posinf: 50.0, neginf: -50.0);
            }

            AssertClose(refDefF.AsSpan(), NanToNumHelper.Apply(engine, tF).AsSpan(), 0.0f);
            AssertClose(refCusF.AsSpan(), NanToNumHelper.Apply(engine, tF, nan: 2.25, posinf: 50.0, neginf: -50.0).AsSpan(), 0.0f);

            var ipF = new Tensor<float>((float[])dataF.Clone(), new[] { 257 });
            NanToNumHelper.ApplyInPlace(engine, ipF, nan: 2.25, posinf: 50.0, neginf: -50.0);
            AssertClose(refCusF.AsSpan(), ipF.AsSpan(), 0.0f);

#if NET5_0_OR_GREATER
            var dataH = new Half[257];
            for (int i = 0; i < dataH.Length; i++) dataH[i] = (Half)dataF[i];
            var tH = new Tensor<Half>(dataH, new[] { 257 });
            Tensor<Half> refDefH;
            Tensor<Half> refCusH;
            using (new GradientTape<Half>())
            {
                refDefH = NanToNumHelper.Apply(engine, tH);
                refCusH = NanToNumHelper.Apply(engine, tH, nan: 2.25, posinf: 50.0, neginf: -50.0);
            }
            var fastDefH = NanToNumHelper.Apply(engine, tH);
            var fastCusH = NanToNumHelper.Apply(engine, tH, nan: 2.25, posinf: 50.0, neginf: -50.0);
            for (int i = 0; i < dataH.Length; i++)
            {
                Assert.Equal(refDefH.AsSpan()[i], fastDefH.AsSpan()[i]);
                Assert.Equal(refCusH.AsSpan()[i], fastCusH.AsSpan()[i]);
            }

            var ipH = new Tensor<Half>((Half[])dataH.Clone(), new[] { 257 });
            NanToNumHelper.ApplyInPlace(engine, ipH, nan: 2.25, posinf: 50.0, neginf: -50.0);
            for (int i = 0; i < dataH.Length; i++)
            {
                Assert.Equal(refCusH.AsSpan()[i], ipH.AsSpan()[i]);
            }
#endif
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void TensorTapeOps_DirectCpu_MatchesFallback_AndRecordsGradients()
    {
        var previous = AiDotNetEngine.Current;
        var engine = new CpuEngine();
        AiDotNetEngine.Current = engine;
        try
        {
            var tD = new Tensor<double>(MakeRandomDoubles(513, 6001), new[] { 3, 171 });
            Tensor<double> mulRefD;
            Tensor<double> addRefD;
            using (var tape = new GradientTape<double>())
            {
                mulRefD = TensorTapeOps.TapeMultiplyScalar(engine, tD, 2.75);
                var lossM = engine.ReduceSum(mulRefD, new[] { 0, 1 }, keepDims: false);
                var gradsM = tape.ComputeGradients(lossM, new[] { tD });
                Assert.True(gradsM.TryGetValue(tD, out var gM) && gM is not null);
                Assert.Equal(2.75, gM.AsSpan()[0], 12);
            }

            using (var tape = new GradientTape<double>())
            {
                addRefD = TensorTapeOps.TapeAddScalar(engine, tD, -1.25);
                var lossA = engine.ReduceSum(addRefD, new[] { 0, 1 }, keepDims: false);
                var gradsA = tape.ComputeGradients(lossA, new[] { tD });
                Assert.True(gradsA.TryGetValue(tD, out var gA) && gA is not null);
                Assert.Equal(1.0, gA.AsSpan()[0], 12);
            }

            AssertClose(mulRefD.AsSpan(), TensorTapeOps.TapeMultiplyScalar(engine, tD, 2.75).AsSpan(), 1e-14);
            AssertClose(addRefD.AsSpan(), TensorTapeOps.TapeAddScalar(engine, tD, -1.25).AsSpan(), 1e-14);

            var tF = new Tensor<float>(MakeRandomFloats(513, 6002), new[] { 3, 171 });
            Tensor<float> mulRefF;
            Tensor<float> addRefF;
            using (new GradientTape<float>())
            {
                mulRefF = TensorTapeOps.TapeMultiplyScalar(engine, tF, 2.75f);
                addRefF = TensorTapeOps.TapeAddScalar(engine, tF, -1.25f);
            }

            AssertClose(mulRefF.AsSpan(), TensorTapeOps.TapeMultiplyScalar(engine, tF, 2.75f).AsSpan(), 1e-6f);
            AssertClose(addRefF.AsSpan(), TensorTapeOps.TapeAddScalar(engine, tF, -1.25f).AsSpan(), 1e-6f);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void TensorCopyHelper_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        var engine = new CpuEngine();
        AiDotNetEngine.Current = engine;
        try
        {
            var tD = new Tensor<double>(MakeRandomDoubles(512, 7001), new[] { 16, 32 });
            var tF = new Tensor<float>(MakeRandomFloats(512, 7002), new[] { 16, 32 });

            Tensor<float> refD2F;
            Tensor<double> refF2D;
            Tensor<double> refD2D;
            using (new GradientTape<double>())
            {
                refD2F = TensorCopyHelper.CastLogical<double, float>(tD);
                refD2D = TensorCopyHelper.CastLogical<double, double>(tD);
            }
            using (new GradientTape<float>())
            {
                refF2D = TensorCopyHelper.CastLogical<float, double>(tF);
            }

            AssertClose(refD2F.AsSpan(), TensorCopyHelper.CastLogical<double, float>(tD).AsSpan(), 0.0f);
            AssertClose(refF2D.AsSpan(), TensorCopyHelper.CastLogical<float, double>(tF).AsSpan(), 0.0);
            AssertClose(refD2D.AsSpan(), TensorCopyHelper.CastLogical<double, double>(tD).AsSpan(), 0.0);

            // Non-contiguous slice/view logical order
            var sliced = tD.GetSlice(3);
            Tensor<float> refSlice;
            using (new GradientTape<double>())
            {
                refSlice = TensorCopyHelper.CastLogical<double, float>(sliced);
            }
            AssertClose(refSlice.AsSpan(), TensorCopyHelper.CastLogical<double, float>(sliced).AsSpan(), 0.0f);

            // CreateEmptyBatchLike zero-init even after returning a dirty tensor
            var dirty = TensorCopyHelper.CreateEmptyBatchLike(tF, 4);
            dirty.AsWritableSpan().Fill(99.0f);
            TensorAllocator.Return(dirty);
            var clean = TensorCopyHelper.CreateEmptyBatchLike(tF, 4);
            Assert.Equal(new[] { 4, 32 }, clean.Shape.ToArray());
            for (int i = 0; i < clean.Length; i++)
            {
                Assert.Equal(0.0f, clean.AsSpan()[i]);
            }
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void Benchmark_Wave19_Hotpaths()
    {
        var previous = AiDotNetEngine.Current;
        var engine = new CpuEngine();
        AiDotNetEngine.Current = engine;
        try
        {
            void Report(string name, (double MedianMs, long AllocBytes) r) =>
                _output.WriteLine($"WAVE19_BENCH | {name,-48} | {r.MedianMs,9:F4} ms | {r.AllocBytes,12:N0} B");

            // 1. FastFourierTransform
            var fftD = new FastFourierTransform<double>();
            var sig1024 = new Vector<double>(MakeRandomDoubles(1024, 8001));
            Report("FFT.Forward_1024_double_x20", Measure(() =>
            {
                for (int i = 0; i < 20; i++) _ = fftD.Forward(sig1024);
            }));
            var spec1024 = fftD.Forward(sig1024);
            Report("FFT.Inverse_1024_double_x20", Measure(() =>
            {
                for (int i = 0; i < 20; i++) _ = fftD.Inverse(spec1024);
            }));
            var sig400 = new Vector<double>(MakeRandomDoubles(400, 8002));
            Report("FFT.Forward_400_Bluestein_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = fftD.Forward(sig400);
            }));

            // 2. GptqBlockCoder
            int gRows = 128;
            int gCols = 128;
            var gW = MakeRandomDoubles(gRows * gCols, 8003, -1.0, 1.0);
            var gH = MakeSpdHessian(gCols, 8004, 2.0);
            var gOpts = new GptqCoderOptions { Bits = 4, GroupSize = 64, Symmetric = true, ActOrder = true, BlockSize = 32 };
            Report("GptqBlockCoder.Quantize_128x128_FullH_ActOrder", Measure(() =>
                _ = GptqBlockCoder.Quantize(gW, gRows, gCols, gH, null, gOpts)));

            // 3. Int8Quantizer
            var qW = MakeRandomDoubles(65536, 8005, -2.0, 2.0);
            var qModel = new VectorModel<double>(new Vector<double>(qW));
            var qCal = new[] { new Matrix<double>(1, 65536) };
            var qCfg = new QuantizationConfiguration { Mode = QuantizationMode.Int8, CalibrationMethod = CalibrationMethod.MinMax };
            var qInst = new Int8Quantizer<double, Matrix<double>, Vector<double>>(qCfg);
            Report("Int8Quantizer.Calibrate_65536_double", Measure(() =>
                qInst.Calibrate(qModel, qCal)));
            qInst.Calibrate(qModel, qCal);
            Report("Int8Quantizer.Quantize_65536_double", Measure(() =>
                _ = qInst.Quantize(qModel, qCfg)));

            // 4. NanToNumHelper
            var nDataF = MakeRandomFloats(262144, 8006, -10.0f, 10.0f);
            nDataF[100] = float.NaN;
            nDataF[200] = float.PositiveInfinity;
            nDataF[300] = float.NegativeInfinity;
            var nTF = new Tensor<float>(nDataF, new[] { 262144 });
            Report("NanToNum.Apply_262144_float_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = NanToNumHelper.Apply(engine, nTF);
                    TensorAllocator.Return(r);
                }
            }));
#if NET5_0_OR_GREATER
            var nDataH = new Half[65536];
            for (int i = 0; i < nDataH.Length; i++) nDataH[i] = (Half)nDataF[i];
            var nTH = new Tensor<Half>(nDataH, new[] { 65536 });
            Report("NanToNum.Apply_65536_Half_x5", Measure(() =>
            {
                for (int i = 0; i < 5; i++)
                {
                    var r = NanToNumHelper.Apply(engine, nTH);
                    TensorAllocator.Return(r);
                }
            }));
#endif

            // 5. TensorTapeOps
            Report("TensorTapeOps.MultiplyScalar_262144_float_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = TensorTapeOps.TapeMultiplyScalar(engine, nTF, 2.5f);
                    TensorAllocator.Return(r);
                }
            }));
            Report("TensorTapeOps.AddScalar_262144_float_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = TensorTapeOps.TapeAddScalar(engine, nTF, -1.5f);
                    TensorAllocator.Return(r);
                }
            }));

            // 6. TensorCopyHelper
            var cTD = new Tensor<double>(MakeRandomDoubles(131072, 8007), new[] { 512, 256 });
            Report("TensorCopyHelper.CastLogical_131072_d2f_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = TensorCopyHelper.CastLogical<double, float>(cTD);
                    TensorAllocator.Return(r);
                }
            }));
            Report("TensorCopyHelper.CreateEmptyBatchLike_131072_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = TensorCopyHelper.CreateEmptyBatchLike(cTD, 512);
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
    public void NanToNumHelper_ApplyInPlace_AdvancesTensorVersion()
    {
        var previous = AiDotNetEngine.Current;
        var engine = new CpuEngine();
        AiDotNetEngine.Current = engine;
        try
        {
            var tD = new Tensor<double>(new[] { 1.0, double.NaN, double.PositiveInfinity }, new[] { 3 });
            long vD = tD.Version;
            NanToNumHelper.ApplyInPlace(engine, tD);
            Assert.True(tD.Version > vD);
            Assert.Equal(0.0, tD[1]);

            var tF = new Tensor<float>(new[] { 1.0f, float.NaN, float.NegativeInfinity }, new[] { 3 });
            long vF = tF.Version;
            NanToNumHelper.ApplyInPlace(engine, tF);
            Assert.True(tF.Version > vF);
            Assert.Equal(0.0f, tF[1]);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void SSMQuantization_ExactMidpoint_RoundsToEvenLevel()
    {
        // 2-bit min-max over [0, 474]: 237 / 474 * 3 = 1.5 rounds to even level 2, dequantized to 316.
        // Multiplying by precomputed reciprocals gave 1.4999999999999998, level 1 and 158.
        var block = new AiDotNet.NeuralNetworks.Layers.SSM.MambaBlock<double>(4, 32, 8);
        var values = new double[block.GetParameters().Length];
        for (int i = 0; i < values.Length; i++) values[i] = 474.0;
        values[0] = 0.0;
        values[1] = 237.0;
        block.SetParameters(new Vector<double>(values));

        AiDotNet.NeuralNetworks.Layers.SSM.SSMQuantizationHelper<double>.QuantizeSSMLayer(
            block, new QuantizationConfiguration { TargetBitWidth = 2 }, protectDParameter: false);

        Assert.Equal(316.0, block.GetParameters()[1], 9);
    }

    [Fact]
    public void SSMQuantization_ComputeQuantizationError_32bit_NonfiniteWeight_IsNaN()
    {
        // The 32-bit no-op leaves the weights unchanged; |inf - inf| is NaN, as on the tape path, not zero.
        var block = new AiDotNet.NeuralNetworks.Layers.SSM.MambaBlock<double>(4, 32, 8);
        var values = block.GetParameters().Clone();
        values[0] = double.PositiveInfinity;
        block.SetParameters(values);

        Assert.True(double.IsNaN(AiDotNet.NeuralNetworks.Layers.SSM.SSMQuantizationHelper<double>.ComputeQuantizationError(block, 32)));

        var finite = new AiDotNet.NeuralNetworks.Layers.SSM.MambaBlock<double>(4, 32, 8);
        Assert.Equal(0.0, AiDotNet.NeuralNetworks.Layers.SSM.SSMQuantizationHelper<double>.ComputeQuantizationError(finite, 32));
    }
}
#endif
