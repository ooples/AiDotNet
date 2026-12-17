using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Deployment.Optimization.Quantization;
using AiDotNet.Deployment.Optimization.Quantization.Training;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Quantization;

/// <summary>
/// INT8 post-training quantization must honor the configured granularity and symmetry, and the QAT observers
/// must use the torch.ao MinMax observer math (issue #2938).
/// </summary>
public class Int8QuantizerAndQatObserverTests
{
    // Dense 4 -> 3: 12 weights stored [in, out] row-major, then 3 biases.
    private static readonly double[] W =
        { 0.9, -0.05, 0.02, 0.4, -2.5, 0.01, 0.3, 0.12, 0.07, -0.33, 0.0125, 0.6, 0.25, -0.75, 0.5 };

    private static NeuralNetwork<double> Net()
    {
        var arch = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            inputSize: 4, outputSize: 3,
            layers: new List<ILayer<double>> { new DenseLayer<double>(3, (IActivationFunction<double>)new IdentityActivation<double>()) });
        var net = new NeuralNetwork<double>(arch);
        net.SetParameters(new Vector<double>(W));
        return net;
    }

    private static double[] Quantized(QuantizationConfiguration config, out Int8Quantizer<double, Tensor<double>, Tensor<double>> quantizer)
    {
        var net = Net();
        quantizer = new Int8Quantizer<double, Tensor<double>, Tensor<double>>(config);
        var calibration = new[] { new Tensor<double>(new[] { 1, 4 }, new Vector<double>(new[] { 0.1, 0.2, 0.3, 0.4 })) };
        quantizer.Calibrate(net, calibration);
        return quantizer.Quantize(net, config).GetParameters().ToArray();
    }

    private static double FakeQuant(double v, double scale, int zp, int qMin, int qMax) =>
        (Math.Max(qMin, Math.Min(qMax, Math.Round(v / scale, MidpointRounding.ToEven) + zp)) - zp) * scale;

    [Fact]
    public void PerTensorAsymmetric_MatchesTorchMinMaxObserver()
    {
        var config = new QuantizationConfiguration
        {
            Granularity = QuantizationGranularity.PerTensor,
            UseSymmetricQuantization = false,
        };
        var q = Quantized(config, out var quantizer);

        // torch MinMaxObserver(quint8, per_tensor_affine): scale (0.9 + 2.5) / 255, zero point 188.
        double scale = 3.4 / 255;
        Assert.Equal(scale, quantizer.GetScaleFactor("global"), 12);
        Assert.Equal(188, quantizer.GetZeroPoint("global"));
        for (int i = 0; i < W.Length; i++) Assert.Equal(FakeQuant(W[i], scale, 188, 0, 255), q[i], 12);
    }

    [Fact]
    public void PerChannelSymmetric_GivesEachOutputUnitItsOwnScale()
    {
        var config = new QuantizationConfiguration(); // default: PerChannel, symmetric
        Assert.Equal(QuantizationGranularity.PerChannel, config.Granularity);
        var q = Quantized(config, out _);

        // Weight column o (output unit o) is W[o], W[3 + o], W[6 + o], W[9 + o]; the bias is its own block.
        for (int o = 0; o < 3; o++)
        {
            var column = Enumerable.Range(0, 4).Select(i => i * 3 + o).ToArray();
            double scale = column.Max(i => Math.Abs(W[i])) / 127;
            foreach (int i in column) Assert.Equal(FakeQuant(W[i], scale, 0, -128, 127), q[i], 12);
        }
        double biasScale = Enumerable.Range(12, 3).Max(i => Math.Abs(W[i])) / 127;
        for (int i = 12; i < 15; i++) Assert.Equal(FakeQuant(W[i], biasScale, 0, -128, 127), q[i], 12);

        // Column 2 (|w| <= 0.6) keeps its own resolution instead of the -2.5 outlier's per-tensor scale.
        Assert.Equal(FakeQuant(0.01, 0.6 / 127, 0, -128, 127), q[5], 12);
        Assert.NotEqual(FakeQuant(0.01, 2.5 / 127, 0, -128, 127), q[5], 6);
    }

    [Fact]
    public void QatSymmetricActivations_UseTheFullSymmetricRange()
    {
        var hook = new QATTrainingHook<double>(new QuantizationConfiguration { UseSymmetricQuantization = true, QATWarmupEpochs = 0 });
        var act = new Vector<double>(Enumerable.Range(0, 11).Select(i => i / 10.0).ToArray());

        var q = hook.ApplyFakeQuantizationToActivations(act, "L1").ToArray();

        // scale = max(|min|, |max|) / 127; nothing above half the range is clipped (was 0.498 for 0.5..1.0).
        for (int i = 0; i < act.Length; i++) Assert.Equal(FakeQuant(act[i], 1.0 / 127, 0, -128, 127), q[i], 12);
        Assert.Equal(1.0, q[10], 12);
    }

    [Fact]
    public void QatAsymmetric_RangeAlwaysContainsZero_SoZeroIsExact()
    {
        var hook = new QATTrainingHook<double>(new QuantizationConfiguration { UseSymmetricQuantization = false, QATWarmupEpochs = 0 });
        hook.ApplyFakeQuantization(new Vector<double>(new[] { 0.5, 0.7, 1.5, 0.9, 1.1, 0.55 }), "L2");

        var q = hook.ApplyFakeQuantization(new Vector<double>(new[] { 0.0, 0.5, 1.5 }), "L2").ToArray();

        // torch: range [0, 1.5], scale 1.5 / 255, zero point 0 (was zero point -128, and 0.0 -> 0.502).
        Assert.Equal(0.0, q[0], 12);
        Assert.Equal(FakeQuant(0.5, 1.5 / 255, 0, 0, 255), q[1], 12);
        Assert.Equal(1.5, q[2], 12);
    }
}
