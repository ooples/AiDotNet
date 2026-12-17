using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.NeuralNetworks;

/// <summary>
/// Issue #3019 item 6: CycleGAN's reported cycle loss is the pre-step error |F(G(a)) - a| + |G(F(b)) - b|, with the
/// pre-step generators. The expected value is a float64 torch replica with the same weights
/// (w(k, 0.5) = 0.5·sin(0.7548776662466927k + 0.3), dense weights [in, out] then the bias).
/// </summary>
public class CycleGanIssue3019Tests
{
    private static double W(int k, double a) => a * Math.Sin(0.7548776662466927 * k + 0.3);

    private static NeuralNetworkArchitecture<double> Mlp(NeuralNetworkTaskType task, int output) => new(
        inputType: InputType.OneDimensional, taskType: task, inputSize: 3, outputSize: output,
        layers: new List<ILayer<double>>
        {
            new DenseLayer<double>(4, (IActivationFunction<double>)new TanhActivation<double>()),
            new DenseLayer<double>(output, (IActivationFunction<double>)new IdentityActivation<double>()),
        });

    private static AdamOptimizer<double, Tensor<double>, Tensor<double>> Adam() => new(null,
        new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.1, Beta1 = 0.5 });

    private static void Pin(NeuralNetworkBase<double> network)
    {
        network.Predict(new Tensor<double>(new[] { 1, 3 }));
        int count = network.GetParameters().Length;
        var values = new double[count];
        for (int k = 0; k < count; k++) values[k] = W(k, 0.5);
        network.SetParameters(new Vector<double>(values));
    }

    private static Tensor<double> Data(int offset)
    {
        var values = new double[9];
        for (int i = 0; i < 9; i++) values[i] = W(offset + i, 1.0);
        return new Tensor<double>(new[] { 3, 3 }, new Vector<double>(values));
    }

    [Fact(Timeout = 120000)]
    public async Task ReportedCycleLoss_IsThePreStepCycleError()
    {
        await Task.Yield();
        var cycleGan = new CycleGAN<double>(
            Mlp(NeuralNetworkTaskType.Generative, 3), Mlp(NeuralNetworkTaskType.Generative, 3),
            Mlp(NeuralNetworkTaskType.BinaryClassification, 1), Mlp(NeuralNetworkTaskType.BinaryClassification, 1),
            InputType.OneDimensional,
            generatorAtoBOptimizer: Adam(), generatorBtoAOptimizer: Adam(),
            discriminatorAOptimizer: Adam(), discriminatorBOptimizer: Adam());
        Pin(cycleGan.GeneratorAtoB);
        Pin(cycleGan.GeneratorBtoA);
        Pin(cycleGan.DiscriminatorA);
        Pin(cycleGan.DiscriminatorB);

        var (_, _, cycleLoss) = cycleGan.TrainStep(Data(5000), Data(6000));

        // torch: (F(G(a)) - a).abs().mean() + (G(F(b)) - b).abs().mean() before any step. At learning rate 0.1 the
        // post-step generators reported a different number.
        Assert.Equal(1.3982247886319756, cycleLoss, 10);
    }
}
