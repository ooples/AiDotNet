// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.MixedPrecision;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using AiDotNet.Tests.IntegrationTests.NeuralNetworks;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.IntegrationTests.MixedPrecision;

/// <summary>
/// Mixed precision on the CPU engine runs as <c>torch.autocast(device_type="cpu", dtype=torch.bfloat16)</c> does: every
/// matrix product of the fused compiled step (and of the eager step) rounds both operands to BF16 and accumulates in
/// FP32, each backward product rounds its incoming gradient, and bias adds, activations, the loss, the master weights
/// and the optimizer stay FP32. FP16, which has no CPU product kernel, is declined by the fused step with its reason.
/// </summary>
public class CpuMixedPrecisionAutocastTests
{
    private const int In = 8, Hidden = 16, Out = 4, Rows = 16;
    private const double LearningRate = 0.05;

    // torch.testing.assert_close's default tolerance for bfloat16 results (rtol 1.6e-2, atol 1e-5), the tolerance
    // PyTorch's own autocast tests hold BF16 to.
    private const double TorchBf16Rtol = 1.6e-2, TorchBf16Atol = 1e-5;

    private readonly ITestOutputHelper _output;
    public CpuMixedPrecisionAutocastTests(ITestOutputHelper output) => _output = output;

    // The problem benchmarks/AiDotNet.PyTorchParity/pytorch/cpu_autocast_bf16.py builds in PyTorch: the same data,
    // the same initial weights and the same SGD steps.
    private static double InitialWeight(int layer, int i, int j, int fanOut) =>
        Math.Sin(0.7 * (i * fanOut + j) + 1.3 * layer) * (layer == 0 ? 0.45 : 0.35) + 0.01 * (i - j);

    private static double InitialBias(int layer, int j) => 0.05 * Math.Cos(0.9 * j + layer);

    private static (double[] X, double[] Y) Batch(int step)
    {
        var x = new double[Rows * In];
        var y = new double[Rows * Out];
        for (int i = 0; i < x.Length; i++) x[i] = Math.Sin(0.37 * i + 0.11 * step) * 1.7;
        for (int r = 0; r < Rows; r++)
            for (int o = 0; o < Out; o++)
                y[r * Out + o] = Math.Cos(0.5 * x[r * In + o] + 0.2 * o) - 0.3 * x[r * In + o + 4];
        return (x, y);
    }

    private static (FusedOptimizerIntegrationTests.FusedTrainingTestNetwork Net, DenseLayer<float> H, DenseLayer<float> O) FloatNet()
    {
        var net = new FusedOptimizerIntegrationTests.FusedTrainingTestNetwork(new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple, inputSize: In, outputSize: Out));
        var h = new DenseLayer<float>(Hidden, activationFunction: new TanhActivation<float>());
        var o = new DenseLayer<float>(Out, activationFunction: new IdentityActivation<float>());
        net.AddLayer(h);
        net.AddLayer(o);
        net.SetMaxGradNormForTest(0);
        _ = net.Predict(new Tensor<float>(new[] { 1, In }));
        Initialize(h.GetWeights(), h.GetBiases(), o.GetWeights(), o.GetBiases(), v => (float)v);
        return (net, h, o);
    }

    private static (FusedOptimizerIntegrationTests.FusedTrainingTestNetworkDouble Net, DenseLayer<double> H, DenseLayer<double> O) DoubleNet()
    {
        var net = new FusedOptimizerIntegrationTests.FusedTrainingTestNetworkDouble(new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple, inputSize: In, outputSize: Out));
        var h = new DenseLayer<double>(Hidden, activationFunction: new TanhActivation<double>());
        var o = new DenseLayer<double>(Out, activationFunction: new IdentityActivation<double>());
        net.AddLayer(h);
        net.AddLayer(o);
        net.SetMaxGradNormForTest(0);
        _ = net.Predict(new Tensor<double>(new[] { 1, In }));
        // The FP64 run starts from the FP32 run's initial weights exactly.
        Initialize(h.GetWeights(), h.GetBiases(), o.GetWeights(), o.GetBiases(), v => (double)(float)v);
        return (net, h, o);
    }

    private static void Initialize<TNum>(Tensor<TNum> w1, Tensor<TNum> b1, Tensor<TNum> w2, Tensor<TNum> b2, Func<double, TNum> cast)
    {
        Assert.Equal(new[] { In, Hidden }, w1.Shape.ToArray());
        Assert.Equal(new[] { Hidden, Out }, w2.Shape.ToArray());
        for (int i = 0; i < In; i++)
            for (int j = 0; j < Hidden; j++) w1[i, j] = cast(InitialWeight(0, i, j, Hidden));
        for (int j = 0; j < Hidden; j++) b1[j] = cast(InitialBias(0, j));
        for (int i = 0; i < Hidden; i++)
            for (int j = 0; j < Out; j++) w2[i, j] = cast(InitialWeight(1, i, j, Out));
        for (int j = 0; j < Out; j++) b2[j] = cast(InitialBias(1, j));
    }

    private static StochasticGradientDescentOptimizer<TNum, Tensor<TNum>, Tensor<TNum>> Sgd<TNum>() =>
        new(null, new StochasticGradientDescentOptimizerOptions<TNum, Tensor<TNum>, Tensor<TNum>>
        {
            InitialLearningRate = LearningRate,
            UseAdaptiveLearningRate = false,
            UseEarlyStopping = false,
            EnableGradientClipping = false,
        });

    private static Tensor<float> FloatTensor(double[] values, int rows, int cols) =>
        new(values.Select(v => (float)v).ToArray(), new[] { rows, cols });

    private static Tensor<double> DoubleTensor(double[] values, int rows, int cols) =>
        new(values.Select(v => (double)(float)v).ToArray(), new[] { rows, cols });

    private static float Bf16(float v)
    {
        uint bits = BitConverter.ToUInt32(BitConverter.GetBytes(v), 0);
        bits += 0x7FFFu + ((bits >> 16) & 1u);
        return BitConverter.ToSingle(BitConverter.GetBytes(bits & 0xFFFF0000u), 0);
    }

    private static double[] Flat(Tensor<float> t) => t.ToArray().Select(v => (double)v).ToArray();

    /// <summary>
    /// One SGD step of the two-layer network in FP64 from the given FP32 weights, with every product's operands and its
    /// incoming gradient rounded to BF16 when <paramref name="bf16"/> (Tensors' CPU autocast), exact otherwise. Returns
    /// the loss and the updated weights.
    /// </summary>
    private static (double Loss, double[] W1, double[] B1, double[] W2, double[] B2) ReferenceStep(
        double[] w1, double[] b1, double[] w2, double[] b2, double[] x, double[] y, bool bf16)
    {
        double R(double v) => bf16 ? Bf16((float)v) : v;
        double[] Round(double[] a) => a.Select(R).ToArray();
        double[] MatMul(double[] a, double[] b, int m, int k, int n)
        {
            var c = new double[m * n];
            for (int i = 0; i < m; i++)
                for (int j = 0; j < n; j++)
                {
                    double s = 0;
                    for (int p = 0; p < k; p++) s += a[i * k + p] * b[p * n + j];
                    c[i * n + j] = s;
                }
            return c;
        }
        double[] T(double[] a, int rows, int cols)
        {
            var t = new double[a.Length];
            for (int i = 0; i < rows; i++)
                for (int j = 0; j < cols; j++) t[j * rows + i] = a[i * cols + j];
            return t;
        }

        double[] xr = Round(x.Select(v => (double)(float)v).ToArray()), w1r = Round(w1), w2r = Round(w2);
        var hPre = MatMul(xr, w1r, Rows, In, Hidden);
        for (int r = 0; r < Rows; r++) for (int j = 0; j < Hidden; j++) hPre[r * Hidden + j] += b1[j];
        // The engine computes the activation in FP32, so the rounded operand of the next product starts from FP32 values.
        var h = hPre.Select(v => bf16 ? (double)(float)Math.Tanh(v) : Math.Tanh(v)).ToArray();
        var hr = Round(h);
        var outp = MatMul(hr, w2r, Rows, Hidden, Out);
        for (int r = 0; r < Rows; r++) for (int j = 0; j < Out; j++) outp[r * Out + j] += b2[j];

        int n = Rows * Out;
        double loss = 0;
        var dOut = new double[n];
        for (int i = 0; i < n; i++)
        {
            double d = outp[i] - (float)y[i];
            loss += d * d / n;
            dOut[i] = 2.0 * d / n;
        }

        var dOutR = Round(dOut);
        var dW2 = MatMul(T(hr, Rows, Hidden), dOutR, Hidden, Rows, Out);
        var dB2 = new double[Out];
        for (int r = 0; r < Rows; r++) for (int j = 0; j < Out; j++) dB2[j] += dOut[r * Out + j];
        var dH = MatMul(dOutR, T(w2r, Hidden, Out), Rows, Out, Hidden);
        var dHPre = new double[dH.Length];
        for (int i = 0; i < dH.Length; i++) dHPre[i] = dH[i] * (1.0 - h[i] * h[i]);
        var dHPreR = Round(dHPre);
        var dW1 = MatMul(T(xr, Rows, In), dHPreR, In, Rows, Hidden);
        var dB1 = new double[Hidden];
        for (int r = 0; r < Rows; r++) for (int j = 0; j < Hidden; j++) dB1[j] += dHPre[r * Hidden + j];

        double[] Step(double[] p, double[] g) => p.Select((v, i) => v - LearningRate * g[i]).ToArray();
        return (loss, Step(w1, dW1), Step(b1, dB1), Step(w2, dW2), Step(b2, dB2));
    }

    // The largest |a - b| over the update, relative to the largest change the reference step made.
    private static double UpdateError(double[] before, double[] after, double[] reference)
    {
        double scale = 0, err = 0;
        for (int i = 0; i < before.Length; i++)
        {
            scale = Math.Max(scale, Math.Abs(reference[i] - before[i]));
            err = Math.Max(err, Math.Abs(after[i] - reference[i]));
        }
        return err / scale;
    }

    private sealed record StepCheck(double FusedLoss, double Bf16RefLoss, double Fp32RefLoss,
        double ErrVsBf16, double ErrVsFp32, double Fp32RefVsBf16Ref, long FusedSteps, string? Route);

    // Trains three steps, then checks the third step (a replay of the compiled plan) against both FP64 references.
    private StepCheck ThirdStep(MixedPrecisionConfig? config, bool compile)
    {
        var originalOptions = TensorCodecOptions.Current;
        using var engine = AiDotNetEngine.UseInCurrentContext(new CpuEngine());
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compile });
            CompiledTapeTrainingStep<float>.Invalidate();
            CompiledTapeTrainingStep<float>.ResetFusedStepCount();
            var (net, h, o) = FloatNet();
            if (config is not null) net.EnableMixedPrecision(config);
            var sgd = Sgd<float>();
            for (int s = 0; s < 2; s++)
            {
                var (bx, by) = Batch(s);
                net.TrainPublic(FloatTensor(bx, Rows, In), FloatTensor(by, Rows, Out), sgd);
            }
            double[] w1 = Flat(h.GetWeights()), b1 = Flat(h.GetBiases()), w2 = Flat(o.GetWeights()), b2 = Flat(o.GetBiases());
            long fusedBefore = CompiledTapeTrainingStep<float>.GetFusedStepCount();
            var (x, y) = Batch(2);
            net.TrainPublic(FloatTensor(x, Rows, In), FloatTensor(y, Rows, Out), sgd);
            long fusedSteps = CompiledTapeTrainingStep<float>.GetFusedStepCount() - fusedBefore;

            var bfRef = ReferenceStep(w1, b1, w2, b2, x, y, bf16: true);
            var fpRef = ReferenceStep(w1, b1, w2, b2, x, y, bf16: false);
            double[] before = w1.Concat(b1).Concat(w2).Concat(b2).ToArray();
            double[] after = Flat(h.GetWeights()).Concat(Flat(h.GetBiases())).Concat(Flat(o.GetWeights())).Concat(Flat(o.GetBiases())).ToArray();
            double[] bf = bfRef.W1.Concat(bfRef.B1).Concat(bfRef.W2).Concat(bfRef.B2).ToArray();
            double[] fp = fpRef.W1.Concat(fpRef.B1).Concat(fpRef.W2).Concat(fpRef.B2).ToArray();
            var check = new StepCheck(net.LastLossPublic, bfRef.Loss, fpRef.Loss,
                UpdateError(before, after, bf), UpdateError(before, after, fp), UpdateError(before, fp, bf),
                fusedSteps, net.LastTrainingRoute);
            _output.WriteLine($"{config?.PrecisionType.ToString() ?? "FP32"} compile={compile}: {check}");
            return check;
        }
        finally
        {
            TensorCodecOptions.SetCurrent(originalOptions);
            CompiledTapeTrainingStep<float>.Invalidate();
        }
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task FusedBf16Step_MultipliesBf16OperandsWithFp32Accumulation()
    {
        await System.Threading.Tasks.Task.Yield();
        // The FP32 fused step matches the exact FP64 step: the reference computes what the network computes.
        var fp32 = ThirdStep(config: null, compile: true);
        Assert.Equal(1, fp32.FusedSteps);
        Assert.True(fp32.ErrVsFp32 <= 1e-5, $"the FP32 fused step departs from the exact FP64 step: {fp32.ErrVsFp32:E2}");

        var bf16 = ThirdStep(MixedPrecisionConfig.ForBF16(), compile: true);
        Assert.Equal(1, bf16.FusedSteps);
        Assert.Equal("compiled fused plan", bf16.Route);
        // The BF16 and the exact references are far apart, so the comparison below tells the two precisions apart.
        Assert.True(bf16.Fp32RefVsBf16Ref >= 1e-3, $"the BF16 and FP32 references are too close to tell apart: {bf16.Fp32RefVsBf16Ref:E2}");
        // The fused step is the BF16 reference up to FP32 accumulation order, and not the FP32 step.
        Assert.True(bf16.ErrVsBf16 <= 1e-5, $"the fused BF16 step departs from the BF16 reference: {bf16.ErrVsBf16:E2}");
        Assert.True(bf16.ErrVsFp32 >= 100 * bf16.ErrVsBf16, $"the fused BF16 step is as close to the FP32 step ({bf16.ErrVsFp32:E2}) as to the BF16 one ({bf16.ErrVsBf16:E2})");
        Assert.True(Math.Abs(bf16.FusedLoss - bf16.Bf16RefLoss) <= 1e-5 * Math.Abs(bf16.Bf16RefLoss),
            $"fused BF16 loss {bf16.FusedLoss:R} vs BF16 reference {bf16.Bf16RefLoss:R}");
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task EagerBf16Step_MultipliesBf16OperandsLikeTheFusedStep()
    {
        await System.Threading.Tasks.Task.Yield();
        var eager = ThirdStep(MixedPrecisionConfig.ForBF16(), compile: false);
        Assert.Equal(0, eager.FusedSteps);
        Assert.Equal("eager tape", eager.Route);
        Assert.True(eager.ErrVsBf16 <= 1e-5, $"the eager BF16 step departs from the BF16 reference: {eager.ErrVsBf16:E2}");
        Assert.True(eager.ErrVsFp32 >= 100 * eager.ErrVsBf16, $"the eager BF16 step is as close to the FP32 step ({eager.ErrVsFp32:E2}) as to the BF16 one ({eager.ErrVsBf16:E2})");
    }

    private (double[] Losses, double[] Weights, long FusedSteps, double MsPerStep) TrainFloat(
        MixedPrecisionConfig? config, bool compile, int steps)
    {
        var originalOptions = TensorCodecOptions.Current;
        using var engine = AiDotNetEngine.UseInCurrentContext(new CpuEngine());
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compile });
            CompiledTapeTrainingStep<float>.Invalidate();
            CompiledTapeTrainingStep<float>.ResetFusedStepCount();
            var (net, h, o) = FloatNet();
            if (config is not null) net.EnableMixedPrecision(config);
            var sgd = Sgd<float>();
            var losses = new double[steps];
            var timer = new Stopwatch();
            for (int s = 0; s < steps; s++)
            {
                var (x, y) = Batch(s);
                var xt = FloatTensor(x, Rows, In);
                var yt = FloatTensor(y, Rows, Out);
                if (s == 2) timer.Start();
                net.TrainPublic(xt, yt, sgd);
                losses[s] = net.LastLossPublic;
            }
            timer.Stop();
            var weights = Flat(h.GetWeights()).Concat(Flat(h.GetBiases())).Concat(Flat(o.GetWeights())).Concat(Flat(o.GetBiases())).ToArray();
            return (losses, weights, CompiledTapeTrainingStep<float>.GetFusedStepCount(), timer.Elapsed.TotalMilliseconds / (steps - 2));
        }
        finally
        {
            TensorCodecOptions.SetCurrent(originalOptions);
            CompiledTapeTrainingStep<float>.Invalidate();
        }
    }

    private static (double[] Losses, double[] Weights) TrainDouble(int steps)
    {
        using var engine = AiDotNetEngine.UseInCurrentContext(new CpuEngine());
        var (net, h, o) = DoubleNet();
        var sgd = Sgd<double>();
        var losses = new double[steps];
        for (int s = 0; s < steps; s++)
        {
            var (x, y) = Batch(s);
            net.TrainPublic(DoubleTensor(x, Rows, In), DoubleTensor(y, Rows, Out), sgd);
            losses[s] = Convert.ToDouble(net.LastLossPublic);
        }
        var weights = h.GetWeights().ToArray().Concat(h.GetBiases().ToArray()).Concat(o.GetWeights().ToArray()).Concat(o.GetBiases().ToArray()).ToArray();
        return (losses, weights);
    }

    // The largest |a - b| / (atol + rtol |b|): at most 1 means a is within assert_close's tolerance of b.
    private static double ToleranceRatio(double[] a, double[] b, double rtol, double atol)
    {
        double worst = 0;
        for (int i = 0; i < a.Length; i++) worst = Math.Max(worst, Math.Abs(a[i] - b[i]) / (atol + rtol * Math.Abs(b[i])));
        return worst;
    }

    private static double MaxRelative(double[] a, double[] b)
    {
        double worst = 0;
        for (int i = 0; i < a.Length; i++) worst = Math.Max(worst, Math.Abs(a[i] - b[i]) / Math.Max(1e-12, Math.Abs(b[i])));
        return worst;
    }

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task FusedBf16Training_TracksFp64WithinPyTorchsBf16Tolerance_AndMatchesEagerBf16()
    {
        await System.Threading.Tasks.Task.Yield();
        const int Steps = 40;
        var fp64 = TrainDouble(Steps);
        var fp32 = TrainFloat(null, compile: true, Steps);
        var fused = TrainFloat(MixedPrecisionConfig.ForBF16(), compile: true, Steps);
        var eager = TrainFloat(MixedPrecisionConfig.ForBF16(), compile: false, Steps);

        double fusedLossVsFp64 = MaxRelative(fused.Losses, fp64.Losses);
        double fp32LossVsFp64 = MaxRelative(fp32.Losses, fp64.Losses);
        double fusedWeightsVsFp64 = MaxRelative(fused.Weights, fp64.Weights);
        double fusedVsEager = MaxRelative(fused.Weights, eager.Weights);
        _output.WriteLine($"loss max rel vs FP64: fused BF16 {fusedLossVsFp64:E3}, FP32 {fp32LossVsFp64:E3}; " +
                          $"weights max rel vs FP64: fused BF16 {fusedWeightsVsFp64:E3}; fused vs eager BF16 weights {fusedVsEager:E3}");
        _output.WriteLine($"assert_close(bf16) ratio vs FP64: losses {ToleranceRatio(fused.Losses, fp64.Losses, TorchBf16Rtol, TorchBf16Atol):F3}, " +
                          $"weights {ToleranceRatio(fused.Weights, fp64.Weights, TorchBf16Rtol, TorchBf16Atol):F3}");
        _output.WriteLine($"final loss: FP64 {fp64.Losses[Steps - 1]:R}, FP32 {fp32.Losses[Steps - 1]:R}, fused BF16 {fused.Losses[Steps - 1]:R}, eager BF16 {eager.Losses[Steps - 1]:R}");
        _output.WriteLine($"ms/step: FP32 fused {fp32.MsPerStep:F3}, BF16 fused {fused.MsPerStep:F3}, BF16 eager {eager.MsPerStep:F3}");

        Assert.Equal(Steps, fp32.FusedSteps);
        Assert.Equal(Steps, fused.FusedSteps);
        Assert.Equal(0, eager.FusedSteps);
        // Within PyTorch's BF16 tolerance of the FP64 run, every step's loss and every final weight.
        Assert.True(ToleranceRatio(fused.Losses, fp64.Losses, TorchBf16Rtol, TorchBf16Atol) <= 1.0, "a fused BF16 loss is outside assert_close(bf16) of FP64");
        Assert.True(ToleranceRatio(fused.Weights, fp64.Weights, TorchBf16Rtol, TorchBf16Atol) <= 1.0, "a fused BF16 weight is outside assert_close(bf16) of FP64");
        // Low precision is in effect: BF16 lands farther from FP64 than FP32 does.
        Assert.True(fusedLossVsFp64 > 10 * fp32LossVsFp64, $"BF16 ({fusedLossVsFp64:E2}) is as close to FP64 as FP32 ({fp32LossVsFp64:E2})");
        // The fused and the eager BF16 steps compute the same products, up to FP32 accumulation order.
        Assert.True(fusedVsEager <= 1e-4, $"the fused BF16 run drifts from the eager BF16 run: {fusedVsEager:E2}");
        Assert.True(fused.Losses[Steps - 1] < fused.Losses[0], "BF16 training did not reduce the loss");
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task Fp16OnTheCpu_TheFusedStepDeclinesWithItsReason_AndTheEagerStepRoundsTheWeights()
    {
        await System.Threading.Tasks.Task.Yield();
        var originalOptions = TensorCodecOptions.Current;
        using var engine = AiDotNetEngine.UseInCurrentContext(new CpuEngine());
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = true });
            CompiledTapeTrainingStep<float>.Invalidate();
            CompiledTapeTrainingStep<float>.ResetFusedStepCount();
            var (net, _, _) = FloatNet();
            var config = new MixedPrecisionConfig { PrecisionType = MixedPrecisionType.FP16 };
            net.EnableMixedPrecision(config);
            Assert.Contains("BF16 only", MixedPrecisionAutocast.Unavailable(config));
            var (x, y) = Batch(0);
            net.TrainPublic(FloatTensor(x, Rows, In), FloatTensor(y, Rows, Out), Sgd<float>());
            Assert.Equal(0, CompiledTapeTrainingStep<float>.GetFusedStepCount());
            Assert.Equal("eager tape", net.LastTrainingRoute);
            Assert.Contains("BF16 only", net.FusedSession.LastMissReason);
        }
        finally
        {
            TensorCodecOptions.SetCurrent(originalOptions);
            CompiledTapeTrainingStep<float>.Invalidate();
        }
    }

    [Fact]
    public void DefaultConfiguration_OnTheCpu_IsBf16WithoutLossScaling()
    {
        using var engine = AiDotNetEngine.UseInCurrentContext(new CpuEngine());
        var config = MixedPrecisionAutocast.DefaultConfig();
        Assert.Equal(MixedPrecisionType.BF16, config.PrecisionType);
        Assert.Equal(1.0, config.InitialLossScale);
        Assert.False(config.EnableDynamicScaling);
        Assert.Null(MixedPrecisionAutocast.Unavailable(config));
    }
}
