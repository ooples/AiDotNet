// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.NeuralNetworks;

/// <summary>
/// The facade trains a neural network batch by batch through the network's OWN training step with the configured
/// optimizer (GradientBasedOptimizerBase.TryModelOwnStep) instead of the flat round trip - tape gradients scattered
/// into a host vector, clipped on the host, copied back into host tensors, updated and re-uploaded. Both paths apply
/// the same optimizer Step, so they must train to the same parameters; the model step only removes the round trip.
/// </summary>
[Collection("TrainingDiagnosticsSequential")]
public class FacadeModelOwnStepTests
{
    // 96 samples leave 67 in the facade's training split: batches of 32, 32 and 3, so every epoch ends on a short
    // batch - a batch-shape change the compiled step has to survive without restarting the optimizer.
    private const int Inputs = 12, Hidden = 24, Outputs = 3, Samples = 96, Batch = 32, Epochs = 3;

    private static (Tensor<float> X, Tensor<float> Y) Data()
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(20260927);
        var x = new Tensor<float>(new[] { Samples, Inputs });
        var y = new Tensor<float>(new[] { Samples, Outputs });
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        for (int r = 0; r < Samples; r++)
            for (int o = 0; o < Outputs; o++)
            {
                float s = 0;
                for (int i = 0; i < Inputs; i++) s += x[r, i] * (float)Math.Sin(0.7 * (i + 1) * (o + 1));
                y[r, o] = s / Inputs;
            }
        return (x, y);
    }

    // Both runs start from the SAME weights: the first network's materialized initial parameters are loaded into every
    // later one (there is no global seed; DenseLayer initializes lazily on the first forward).
    private static Vector<float>? _initialParameters;

    private static NeuralNetwork<float> Network(Tensor<float> sample)
    {
        var layers = new List<ILayer<float>>
        {
            new DenseLayer<float>(Hidden, (IActivationFunction<float>)new ReLUActivation<float>()),
            new DenseLayer<float>(Outputs, (IActivationFunction<float>?)null),
        };
        var network = new NeuralNetwork<float>(new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
            inputSize: Inputs, outputSize: Outputs, layers: layers));
        network.Predict(sample);   // materialize the lazily initialized weights
        if (_initialParameters is null) _initialParameters = network.GetParameters();
        else network.SetParameters(_initialParameters);
        return network;
    }

    private static async Task<(float[] Parameters, double Mse, int ModelSteps, string? Declined, bool Fused)> TrainAsync(bool modelStep)
    {
        var previous = Environment.GetEnvironmentVariable("AIDOTNET_FACADE_MODEL_STEP");
        Environment.SetEnvironmentVariable("AIDOTNET_FACADE_MODEL_STEP", modelStep ? null : "0");
        try
        {
            var (x, y) = Data();
            var network = Network(x);
            var optimizer = new AdamOptimizer<float, Tensor<float>, Tensor<float>>(network,
                new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
                {
                    MaxIterations = Epochs, BatchSize = Batch, UseEarlyStopping = false, InitialLearningRate = 1e-2,
                    // Both runs must see the same batches: without a seed every epoch is shuffled from a secure
                    // random source, so the two paths stepped different batch orders and differed by up to 3e-4
                    // run to run (the epoch-offset shuffle is reproducible once a seed is set).
                    Seed = 20260927,
                    // Explicit, so both paths apply it: the model's own step applies only a regularization the
                    // caller chose (the implicit default L2 is the flat path's alone), and this compares the paths
                    // under the same optimizer - including the regularization reaching the fused step.
                    Regularization = new AiDotNet.Regularization.L2Regularization<float, Tensor<float>, Tensor<float>>(),
                });
            var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                .ConfigureModel(network)
                .ConfigureOptimizer(optimizer)
                .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
                .BuildAsync();
            var predicted = result.Predict(x);
            double mse = 0;
            for (int i = 0; i < y.Length; i++) { double d = predicted[i] - y[i]; mse += d * d; }
            bool fused = network.FusedSession.IsCommitted;
            return (network.GetParameters().ToArray(), mse / y.Length, optimizer.ModelOwnStepCount, optimizer.LastModelStepDeclineReason, fused);
        }
        finally
        {
            Environment.SetEnvironmentVariable("AIDOTNET_FACADE_MODEL_STEP", previous);
        }
    }

    // The network's norm, the optimizer's ("off", a norm, or null when left alone) and the norm the step must have; a
    // null result is the unclipped gradient. If both are set the smaller applies, and a side that is off sets no limit.
    [Theory(Timeout = 300000)]
    [InlineData(5.0, "3", 3.0)]
    [InlineData(3.0, "5", 3.0)]
    [InlineData(5.0, "off", 5.0)]
    [InlineData(0.0, "5", 5.0)]
    [InlineData(5.0, null, 5.0)]
    [InlineData(null, "off", null)]
    [InlineData(0.0, "off", null)]
    public async Task Both_paths_clip_at_the_norm_that_was_set(double? network, string? optimizer, double? expected)
    {
        await Task.Yield();
        foreach (bool modelStep in new[] { false, true })
        {
            double unclipped = await FirstStepNormAsync(0.0, "off", modelStep);
            Assert.True(unclipped > 50.0, $"the raw gradient norm {unclipped} is too small for the clips to bind");

            double actual = await FirstStepNormAsync(network, optimizer, modelStep);

            double wanted = expected ?? unclipped;
            Assert.True(Math.Abs(actual - wanted) <= 1e-5 * wanted,
                $"model step {modelStep}: the step's gradient norm is {actual}, expected {wanted}");
        }
    }

    /// <summary>The norm of the gradient that one SGD step through the builder applied: weight change / rate.</summary>
    private static async Task<double> FirstStepNormAsync(double? networkClip, string? optimizerClip, bool modelStep)
    {
        const double Rate = 1e-6;
        var previous = Environment.GetEnvironmentVariable("AIDOTNET_FACADE_MODEL_STEP");
        Environment.SetEnvironmentVariable("AIDOTNET_FACADE_MODEL_STEP", modelStep ? null : "0");
        try
        {
            var x = new Tensor<double>(new[] { 20, 2 });
            var y = new Tensor<double>(new[] { 20, 1 });
            for (int i = 0; i < 20; i++)
            {
                x[i, 0] = 1.0 + i;
                x[i, 1] = 0.5 * i - 3.0;
                y[i, 0] = 1000.0;
            }

            var settings = new AiDotNet.NeuralNetworks.Options.FeedForwardNeuralNetworkOptions { Seed = 11 };
            if (networkClip is { } norm) settings.MaxGradNorm = norm;
            var network = new FeedForwardNeuralNetwork<double>(
                new NeuralNetworkArchitecture<double>(
                    inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 1,
                    layers: new List<ILayer<double>> { new DenseLayer<double>(1, (IActivationFunction<double>?)null) }),
                lossFunction: new AiDotNet.LossFunctions.MeanSquaredErrorLoss<double>(), options: settings);
            network.Predict(x);
            var before = network.GetParameters();

            var options = new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                MaxIterations = 1, BatchSize = 64, UseEarlyStopping = false, InitialLearningRate = Rate,
                UseAdaptiveLearningRate = false, UseAdaptiveMomentum = false, InitialMomentum = 0.0, Seed = 20260927,
                Regularization = new AiDotNet.Regularization.NoRegularization<double, Tensor<double>, Tensor<double>>(),
            };
            if (optimizerClip == "off") options.EnableGradientClipping = false;
            else if (optimizerClip is not null)
                options.MaxGradientNorm = double.Parse(optimizerClip, System.Globalization.CultureInfo.InvariantCulture);
            var sgd = new StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(network, options);
            await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
                .ConfigureModel(network)
                .ConfigureOptimizer(sgd)
                .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
                .BuildAsync();

            Assert.True(sgd.ModelOwnStepCount == (modelStep ? 1 : 0), $"declined: {sgd.LastModelStepDeclineReason}");
            var after = network.GetParameters();
            double sum = 0.0;
            for (int i = 0; i < before.Length; i++)
            {
                double change = (before[i] - after[i]) / Rate;
                sum += change * change;
            }

            return Math.Sqrt(sum);
        }
        finally
        {
            Environment.SetEnvironmentVariable("AIDOTNET_FACADE_MODEL_STEP", previous);
        }
    }

    [Fact(Timeout = 300000)]
    public async Task The_model_step_trains_to_the_same_parameters_as_the_flat_path()
    {
        // Yield first so the xUnit timeout covers the synchronous training work below.
        await Task.Yield();
        var previousEngine = AiDotNetEngine.Current;
        try
        {
            AiDotNetEngine.ResetToCpu();
            var flat = await TrainAsync(modelStep: false);
            var model = await TrainAsync(modelStep: true);
            // Without this the comparison could pass vacuously: a model step that silently declined would leave both
            // runs on the flat path.
            const int batchesPerEpoch = 3;   // 67 training rows in batches of 32: 32, 32, 3
            int batches = Epochs * batchesPerEpoch;
            Assert.Equal(0, flat.ModelSteps);
            Assert.True(model.ModelSteps == batches, $"model step ran {model.ModelSteps}/{batches} batches; declined: {model.Declined}");
            // The model step must run the compiled fused step (optimizer state inside the plan), not the eager tape:
            // that is the path whose optimizer state has to survive the short batch.
            Assert.True(model.Fused, "the model step never committed to the fused compiled path");

            Assert.Equal(flat.Parameters.Length, model.Parameters.Length);
            double diff = 0, norm = 0;
            for (int i = 0; i < flat.Parameters.Length; i++)
            {
                double d = flat.Parameters[i] - model.Parameters[i];
                diff += d * d; norm += (double)flat.Parameters[i] * flat.Parameters[i];
            }
            Assert.True(Math.Sqrt(diff) <= 1e-4 * Math.Sqrt(norm),
                $"model step diverged from the flat path: |dtheta| = {Math.Sqrt(diff):G4}, |theta| = {Math.Sqrt(norm):G4}");
            Assert.True(Math.Abs(flat.Mse - model.Mse) <= 1e-4 * (1 + flat.Mse), $"mse flat={flat.Mse} model={model.Mse}");
        }
        finally
        {
            AiDotNetEngine.Current = previousEngine;
        }
    }

    [Fact(Timeout = 300000)]
    public async Task The_model_step_trains_with_the_facade_optimizer_over_the_networks_own()
    {
        // A network can hold an explicitly configured optimizer of its own - Transformer installs its Noam-scheduled
        // default through SetBaseTrainOptimizer in its constructor. Optimize on a DIFFERENT optimizer trains with that
        // optimizer on the flat path, so the model step must too. It trained with the network's own instead: the
        // ByteLM V=256 fixture stayed 0.06 nats off uniform where the flat path converged (#1380's test).
        await Task.Yield();
        var previousEngine = AiDotNetEngine.Current;
        try
        {
            AiDotNetEngine.ResetToCpu();
            var flat = Optimize(modelStep: false);
            var model = Optimize(modelStep: true);
            Assert.Equal(0, flat.ModelSteps);
            Assert.True(model.ModelSteps > 0, $"the model step never ran; declined: {model.Declined}");

            double diff = 0, norm = 0;
            for (int i = 0; i < flat.Parameters.Length; i++)
            {
                double d = flat.Parameters[i] - model.Parameters[i];
                diff += d * d; norm += (double)flat.Parameters[i] * flat.Parameters[i];
            }
            Assert.True(Math.Sqrt(diff) <= 1e-4 * Math.Sqrt(norm),
                $"model step diverged from the flat path: |dtheta| = {Math.Sqrt(diff):G4}, |theta| = {Math.Sqrt(norm):G4}");
        }
        finally
        {
            AiDotNetEngine.Current = previousEngine;
        }

        static (float[] Parameters, int ModelSteps, string? Declined) Optimize(bool modelStep)
        {
            var previous = Environment.GetEnvironmentVariable("AIDOTNET_FACADE_MODEL_STEP");
            Environment.SetEnvironmentVariable("AIDOTNET_FACADE_MODEL_STEP", modelStep ? null : "0");
            try
            {
                var (x, y) = Data();
                var network = Network(x);
                // The network's own optimizer: a learning rate 100x below the facade's, so training with it is visible.
                network.SetBaseTrainOptimizer(new AdamOptimizer<float, Tensor<float>, Tensor<float>>(null,
                    new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>> { InitialLearningRate = 1e-4 }));
                var optimizer = new AdamOptimizer<float, Tensor<float>, Tensor<float>>(network,
                    new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
                    {
                        MaxIterations = Epochs, BatchSize = Batch, UseEarlyStopping = false, InitialLearningRate = 1e-2,
                        Seed = 20260927,   // the same batch order on both paths (see TrainAsync)
                        Regularization = new AiDotNet.Regularization.NoRegularization<float, Tensor<float>, Tensor<float>>(),
                    });
                optimizer.Optimize(new AiDotNet.Models.Inputs.OptimizationInputData<float, Tensor<float>, Tensor<float>>
                {
                    XTrain = x, YTrain = y, XValidation = x, YValidation = y, XTest = x, YTest = y,
                });
                return (network.GetParameters().ToArray(), optimizer.ModelOwnStepCount, optimizer.LastModelStepDeclineReason);
            }
            finally
            {
                Environment.SetEnvironmentVariable("AIDOTNET_FACADE_MODEL_STEP", previous);
            }
        }
    }
}
