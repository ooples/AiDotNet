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
/// Issue #3019 items 1 and 2: the plain GAN's generator loss and its optimizers. Expected values come from a float64
/// torch replica (nn.Linear, torch.optim.Adam(betas=(0.5, 0.999), eps=1e-8)) with the same weights:
/// w(k, a) = a·sin(0.7548776662466927k + 0.3), dense weights laid out [in, out] then the bias.
/// </summary>
public class GenerativeAdversarialIssue3019Tests
{
    private static double W(int k, double a) => a * Math.Sin(0.7548776662466927 * k + 0.3);

    private static GenerativeAdversarialNetwork<double> Build(IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>? generatorOptimizer)
    {
        var generator = new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Generative, inputSize: 4, outputSize: 3,
            layers: new List<ILayer<double>> { new DenseLayer<double>(3, (IActivationFunction<double>)new TanhActivation<double>()) });
        var discriminator = new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.BinaryClassification, inputSize: 3, outputSize: 1,
            layers: new List<ILayer<double>> { new DenseLayer<double>(1, (IActivationFunction<double>)new SigmoidActivation<double>()) });
        var gan = new GenerativeAdversarialNetwork<double>(generator, discriminator, InputType.OneDimensional,
            generatorOptimizer: generatorOptimizer);
        gan.Generator.Predict(new Tensor<double>(new[] { 1, 4 }));
        gan.Discriminator.Predict(new Tensor<double>(new[] { 1, 3 }));
        gan.Generator.SetParameters(Formula(15, 0.2));
        gan.Discriminator.SetParameters(Formula(4, 0.5));
        return gan;
    }

    private static Vector<double> Formula(int count, double scale)
    {
        var values = new double[count];
        for (int k = 0; k < count; k++) values[k] = W(k, scale);
        return new Vector<double>(values);
    }

    private static Tensor<double> Data(int rows, int cols, int offset)
    {
        var values = new double[rows * cols];
        for (int i = 0; i < values.Length; i++) values[i] = W(offset + i, 1.0);
        return new Tensor<double>(new[] { rows, cols }, new Vector<double>(values));
    }

    // torch: Adam(D, lr 2e-4) on BCE([real; fake], [1; 0]), then -mean log D(G(z)) and Adam(G) on it.
    private const double TorchGeneratorLoss = 0.6327768964279086;

    private static readonly double[] TorchDeltaDefault =
    {
        -0.00019999703604411945, -0.00019999831657097067, -0.00019999936150894015, 0.00019999914514017003,
        0.0001999997304299242, 0.0001999996982803287, 0.00019999951014351702, 0.00019999983327353976,
        0.00019999984360857814, 0.0001999994456671761, 0.00019999980109483562, 0.0001999998333384878,
        0.00019999997105988286, 0.0001999999900363092, 0.00019999999087511044,
    };

    private static readonly double[] TorchDeltaLr005 =
    {
        -0.049999259011029105, -0.049999579142742195, -0.04999984037723418, 0.0499997862850438,
        0.04999993260748057, 0.049999924570085216, 0.04999987753588178, 0.04999995831838264,
        0.04999996090214468, 0.04999986141679538, 0.049999950273709515, 0.049999958334625144,
        0.04999999276497072, 0.04999999750907655, 0.049999997718775196,
    };

    [Fact(Timeout = 120000)]
    public async Task GeneratorLoss_IsMinusMeanLogProbability_AndDefaultGanAdamDrivesTheStep()
    {
        await Task.Yield();
        var gan = Build(generatorOptimizer: null);
        var before = gan.Generator.GetParameters();

        var (_, generatorLoss) = gan.TrainStep(Data(4, 3, 6000), Data(4, 4, 5000));

        // softplus(-p) of the Sigmoid output gave a different value: the loss must be -mean log D(G(z)).
        Assert.Equal(TorchGeneratorLoss, generatorLoss, 6);
        var after = gan.Generator.GetParameters();
        for (int k = 0; k < before.Length; k++)
            Assert.True(Math.Abs(after[k] - before[k] - TorchDeltaDefault[k]) < 1e-7,
                $"param {k}: moved {after[k] - before[k]:G9}, torch GAN Adam (lr 2e-4, beta1 0.5) moves {TorchDeltaDefault[k]:G9}.");
    }

    [Fact(Timeout = 120000)]
    public async Task PassedGeneratorOptimizer_DrivesTheGeneratorStep()
    {
        await Task.Yield();
        var optimizer = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.05, Beta1 = 0.5, Beta2 = 0.999 });
        var gan = Build(optimizer);
        var before = gan.Generator.GetParameters();

        gan.TrainStep(Data(4, 3, 6000), Data(4, 4, 5000));

        var after = gan.Generator.GetParameters();
        for (int k = 0; k < before.Length; k++)
            Assert.True(Math.Abs(after[k] - before[k] - TorchDeltaLr005[k]) < 1e-6,
                $"param {k}: moved {after[k] - before[k]:G9}, torch Adam lr 0.05 moves {TorchDeltaLr005[k]:G9}.");
    }
}
