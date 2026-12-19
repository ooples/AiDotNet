using System;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Deployment.Optimization.Quantization;
using AiDotNet.Deployment.Optimization.Quantization.Calibration;
using AiDotNet.Deployment.Optimization.Quantization.Training;
using AiDotNet.Enums;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNetTests.UnitTests.Performance;

/// <summary>
/// Inputs at the edges of the waves 22-34 direct CPU kernels: subclass overrides, values near a series or range
/// limit, and annealing factors. Each direct result must match the engine (reference) path or the exact value.
/// </summary>
public class BaseClassWave22To34EdgeCaseTests
{
    private sealed class TripledLeakyReLU : LeakyReLUActivation<double>
    {
        public override double Activate(double input) => 3.0 * input;
    }

    private sealed class TripledSwish : SwishActivation<double>
    {
        public override double Activate(double x) => 3.0 * x;
    }

    private static Tensor<double> ShiftByOne(Tensor<double> input)
        => new(input.ToArray().Select(v => v + 1.0).ToArray(), input.Shape.ToArray());

    /// <summary>A sigmoid evaluated at x + 1 through its tensor override.</summary>
    private sealed class ShiftedSigmoid : SigmoidActivation<double>
    {
        public override Tensor<double> Activate(Tensor<double> input) => base.Activate(ShiftByOne(input));
    }

    /// <summary>A tanh evaluated at x + 1 through its tensor override.</summary>
    private sealed class ShiftedTanh : TanhActivation<double>
    {
        public override Tensor<double> Activate(Tensor<double> input) => base.Activate(ShiftByOne(input));
    }

    private static void WithCpuEngine(Action body)
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            body();
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void VectorActivate_HonorsScalarOverrides_OfSubclasses() => WithCpuEngine(() =>
    {
        var input = new Vector<double>(new[] { -2.0, 1.0, 2.0 });

        var leaky = new TripledLeakyReLU().Activate(input);
        var swish = new TripledSwish().Activate(input);

        for (int i = 0; i < input.Length; i++)
        {
            Assert.Equal(3.0 * input[i], leaky[i]);
            Assert.Equal(3.0 * input[i], swish[i]);
        }
    });

    [Fact]
    public void TensorDerivative_UsesTheOverriddenTensorActivation_OfSubclasses() => WithCpuEngine(() =>
    {
        var input = new Tensor<double>(new[] { 0.0 }, new[] { 1 });

        double s = 1.0 / (1.0 + Math.Exp(-1.0));
        double t = Math.Tanh(1.0);
        Assert.Equal(s * (1.0 - s), new ShiftedSigmoid().Derivative(input).ToArray()[0], 12);
        Assert.Equal(1.0 - t * t, new ShiftedTanh().Derivative(input).ToArray()[0], 12);
    });

    [Fact]
    public void ExactGELU_NearTheSeriesLimit_MatchesErfc() => WithCpuEngine(() =>
    {
        // z = 3.4999 is just below the switch to the continued fraction; erfc(3.4999) = 7.436385040413918e-7.
        double x = -Math.Sqrt(2.0) * 3.4999;
        double expected = 0.5 * x * 7.436385040413918e-7;

        var result = new ExactGELUActivation<double>().Activate(new Tensor<double>(new[] { x }, new[] { 1 }));

        Assert.True(Math.Abs(result.ToArray()[0] - expected) <= 1e-15 * Math.Abs(x), $"got {result.ToArray()[0]:R}, expected {expected:R}");
    });

    [Fact]
    public void LogSoftmin_OfHugeEqualLogits_IsMinusLogTwo() => WithCpuEngine(() =>
    {
        var d = new LogSoftminActivation<double>().Activate(new Tensor<double>(new[] { 1e20, 1e20 }, new[] { 1, 2 }));
        var f = new LogSoftminActivation<float>().Activate(new Tensor<float>(new[] { 1e20f, 1e20f }, new[] { 1, 2 }));

        foreach (double v in d.ToArray()) Assert.Equal(-Math.Log(2.0), v, 12);
        foreach (float v in f.ToArray()) Assert.Equal(-(float)Math.Log(2.0), v, 6);
    });

    [Fact]
    public void TaylorSoftmax_OfALargeSingleLogit_DoesNotOverflow() => WithCpuEngine(() =>
    {
        var activation = new TaylorSoftmaxActivation<double>(order: 2);

        var input = new Tensor<double>(new[] { 1.5e154 }, new[] { 1, 1 });
        Tensor<double> reference;
        using (new GradientTape<double>())
        {
            reference = activation.Activate(input);
        }

        var tensor = activation.Activate(input);
        var vector = activation.Activate(new Vector<double>(new[] { 1.5e154 }));

        Assert.Equal(1.0, reference.ToArray()[0], 15);
        Assert.Equal(1.0, tensor.ToArray()[0], 15);
        Assert.Equal(1.0, vector[0], 15);
    });

    [Fact]
    public void Calibration_WithASubnormalMaximum_NormalizesByDivision() => WithCpuEngine(() =>
    {
        var cfg = new QuantizationConfiguration { Mode = QuantizationMode.Int8, NumCalibrationSamples = 2 };
        var model = new VectorModel<double>(new Vector<double>(new[] { 0.0, 1e-320 }));
        var cal = new[] { new Matrix<double>(2, 2), new Matrix<double>(2, 2) };
        var helper = new CalibrationHelper<double, Matrix<double>, Vector<double>>(cfg);

        ActivationStatistics<double> reference;
        using (new GradientTape<double>())
        {
            reference = helper.CollectActivationStatistics(model, cal);
        }

        var fast = helper.CollectActivationStatistics(model, cal);

        Assert.NotNull(reference.GlobalActivationMagnitudes);
        Assert.NotNull(fast.GlobalActivationMagnitudes);
        Assert.Equal(reference.GlobalActivationMagnitudes, fast.GlobalActivationMagnitudes);
        var magnitudes = fast.GlobalActivationMagnitudes!;
        Assert.Equal(0.0, magnitudes[0]);
        Assert.Equal(1.0, magnitudes[1]);
        Assert.All(magnitudes, m => Assert.True(m >= 0.0 && m <= 1.0));
    });

    [Fact]
    public void EfficientQAT_PartialAnnealing_BlendsLikeTheReferencePath() => WithCpuEngine(() =>
    {
        var cfg = new QuantizationConfiguration { Mode = QuantizationMode.Int4, GroupSize = 4 };
        var w = new Vector<double>(new[] { -0.73, -0.21, 0.14, 0.47, 0.73, -0.05, 0.31, 0.9 });

        var hardOpt = new EfficientQATOptimizer<double>(cfg);
        hardOpt.SetAnnealingAlpha(1.0);
        var hard = hardOpt.ApplyBlockWiseQuantization(w, "w0");

        var refOpt = new EfficientQATOptimizer<double>(cfg);
        refOpt.SetAnnealingAlpha(0.35);
        Vector<double> reference;
        using (new GradientTape<double>())
        {
            reference = refOpt.ApplyBlockWiseQuantization(w, "w0");
        }

        var fastOpt = new EfficientQATOptimizer<double>(cfg);
        fastOpt.SetAnnealingAlpha(0.35);
        var fast = fastOpt.ApplyBlockWiseQuantization(w, "w0");

        for (int i = 0; i < w.Length; i++)
        {
            Assert.Equal(reference[i], fast[i], 12);
            Assert.Equal(0.65 * w[i] + 0.35 * hard[i], fast[i], 12);
        }
    });

    [Fact]
    public void BinaryCrossEntropy_SaturatedPrediction_ClampsTheComplementLikeTheReferencePath() => WithCpuEngine(() =>
    {
        var lossD = new BinaryCrossEntropyLoss<double>();
        var pD = new Vector<double>(new[] { 1.0, 0.0 });
        var yD = new Vector<double>(new[] { 0.0, 1.0 });
        double refD;
        using (new GradientTape<double>())
        {
            refD = lossD.CalculateLoss(pD, yD);
        }

        double fastD = lossD.CalculateLoss(pD, yD);
        Assert.Equal(refD, fastD, 10);

        var lossF = new BinaryCrossEntropyLoss<float>();
        var pF = new Vector<float>(new[] { 1.0f, 0.0f });
        var yF = new Vector<float>(new[] { 0.0f, 1.0f });
        float refF;
        using (new GradientTape<float>())
        {
            refF = lossF.CalculateLoss(pF, yF);
        }

        float fastF = lossF.CalculateLoss(pF, yF);
        Assert.True(Math.Abs(refF - fastF) <= 1e-5f * Math.Abs(refF), $"reference {refF:R}, direct {fastF:R}");
    });

    [Fact]
    public void CrossEntropyWithLogits_ClassIndexTargetsOfTheWrongLength_AreRejected() => WithCpuEngine(() =>
    {
        var loss = new CrossEntropyWithLogitsLoss<double>();
        var logits = new Tensor<double>(new[] { 0.1, 0.2, 0.3, 0.4 }, new[] { 2, 2 });
        var tooShort = new Tensor<double>(new[] { 1.0 }, new[] { 1 });
        var tooLong = new Tensor<double>(new[] { 1.0, 0.0, 1.0 }, new[] { 3 });

        Assert.Throws<ArgumentException>(() => loss.ComputeTapeLoss(logits, tooShort));
        Assert.Throws<ArgumentException>(() => loss.ComputeTapeLoss(logits, tooLong));
        using (new GradientTape<double>())
        {
            Assert.Throws<ArgumentException>(() => loss.ComputeTapeLoss(logits, tooShort));
        }
    });
}
