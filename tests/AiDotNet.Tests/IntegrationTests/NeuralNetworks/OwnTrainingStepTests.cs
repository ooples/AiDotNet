using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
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
