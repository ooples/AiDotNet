using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.SyntheticData;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.NeuralNetworks;

/// <summary>What a network's own training step must respect: the optimizer set on it, and dropout that varies.</summary>
[Collection("TrainingDiagnosticsSequential")]
public class OwnTrainingStepTests
{
    // With weights that practically stand still, the loss of a repeated batch changes only through the dropped units.
    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task A_recurrent_network_drops_other_units_at_every_training_step(bool gru)
    {
        await Task.Yield();
        await OnCpu(() =>
        {
            var architecture = new NeuralNetworkArchitecture<double>(InputType.TwoDimensional, NeuralNetworkTaskType.Regression,
                NetworkComplexity.Simple, inputHeight: 6, inputWidth: 4, outputSize: 2,
                layers: new System.Collections.Generic.List<ILayer<double>>
                {
                    new AiDotNet.NeuralNetworks.Layers.GRULayer<double>(16, returnSequences: false,
                        new AiDotNet.ActivationFunctions.TanhActivation<double>() as IActivationFunction<double>,
                        new AiDotNet.ActivationFunctions.SigmoidActivation<double>()),
                    new AiDotNet.NeuralNetworks.Layers.DropoutLayer<double>(0.5),
                    new AiDotNet.NeuralNetworks.Layers.DenseLayer<double>(2,
                        new AiDotNet.ActivationFunctions.IdentityActivation<double>() as IActivationFunction<double>),
                }) { RandomSeed = 7 };
            NeuralNetworkBase<double> model = gru
                ? new GRUNeuralNetwork<double>(architecture) : new RecurrentNeuralNetwork<double>(architecture);
            var x = Repeated(1, new[] { 6, 4 }, 0.0);
            var y = Repeated(1, new[] { 2 }, 0.4);
            model.Predict(x);
            model.SetBaseTrainOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(model,
                new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 1e-14, Seed = 5 }));
            var losses = Enumerable.Range(0, 6).Select(_ =>
            {
                model.Train(x, y);
                return Math.Round(model.GetLastLoss(), 9);
            }).ToList();
            Assert.True(losses.Distinct().Count() > 3, $"the same units were dropped: {string.Join(", ", losses)}");
            return Task.CompletedTask;
        });
    }

    // The first step may move weights that a rule projects onto its constraints, so the second one is compared.
    [Theory(Timeout = 120000)]
    [InlineData("GOGGLE")]
    [InlineData("TVAE")]
    [InlineData("MisGAN")]
    [InlineData("OCTGAN")]
    [InlineData("PATEGAN")]
    public async Task A_tabular_generator_steps_with_the_optimizer_set_on_it(string name)
    {
        await Task.Yield();
        await OnCpu(() =>
        {
            double Moved(bool frozen)
            {
                var architecture = new NeuralNetworkArchitecture<double>(
                    InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 6, outputSize: 6) { RandomSeed = 7 };
                NeuralNetworkBase<double> model = name switch
                {
                    "GOGGLE" => new GOGGLEGenerator<double>(architecture, new GOGGLEOptions<double> { Seed = 7 }),
                    "TVAE" => new TVAEGenerator<double>(architecture, new TVAEOptions<double> { Seed = 7 }),
                    "MisGAN" => new MisGANGenerator<double>(architecture, new MisGANOptions<double> { Seed = 7 }),
                    "OCTGAN" => new OCTGANGenerator<double>(architecture, new OCTGANOptions<double> { Seed = 7 }),
                    _ => new PATEGANGenerator<double>(architecture, new PATEGANOptions<double> { Seed = 7 }),
                };
                // MisGAN's networks read one row at a time.
                int rows = name == "MisGAN" ? 1 : 4;
                var x = Repeated(rows, new[] { 6 }, 0.0);
                var y = Repeated(rows, new[] { model.Predict(x).Length / rows }, 0.4);
                if (frozen)
                    model.SetBaseTrainOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(model,
                        new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 1e-14 }));
                model.Train(x, y);
                var before = Weights(model);
                model.Train(x, y);
                var after = Weights(model);
                return Enumerable.Range(0, before.Length).Max(i => Math.Abs(after[i] - before[i]));
            }

            double usual = Moved(frozen: false), standing = Moved(frozen: true);
            Assert.True(usual > 1e-6, $"the rule trained nothing: {usual:E2}");
            Assert.True(standing < 1e-10, $"the rule ignored the optimizer set on the model: {standing:E2}");
            return Task.CompletedTask;
        });
    }

    // GetParameters also holds batch norm running statistics, which move with the data and not with the optimizer.
    private static double[] Weights(NeuralNetworkBase<double> model)
        => model.CollectTrainableParameters().SelectMany(tensor => tensor.ToVector().ToArray()).ToArray();

    private static Tensor<double> Repeated(int rows, int[] example, double shift)
    {
        var data = new Tensor<double>(new[] { rows }.Concat(example).ToArray());
        int length = data.Length / rows;
        for (int i = 0; i < data.Length; i++) data[i] = 0.5 + 0.3 * Math.Sin(0.7 * (i % length) + shift) + 0.05 * Math.Cos(2.3 * (i % length));
        return data;
    }

    private static async Task OnCpu(Func<Task> test)
    {
        var previousEngine = AiDotNetEngine.Current;
        try
        {
            AiDotNetEngine.ResetToCpu();
            await test();
        }
        finally
        {
            AiDotNetEngine.Current = previousEngine;
        }
    }
}
