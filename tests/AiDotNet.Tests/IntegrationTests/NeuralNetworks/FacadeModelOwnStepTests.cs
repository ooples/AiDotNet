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

    private static GradientBasedOptimizerBase<float, Tensor<float>, Tensor<float>> Optimizer(string name, NeuralNetwork<float> network)
    {
        T With<T>(T options) where T : GradientBasedOptimizerOptions<float, Tensor<float>, Tensor<float>>
        {
            options.MaxIterations = Epochs;
            options.UseEarlyStopping = false;
            options.InitialLearningRate = name switch { "AdaDelta" => 1.0, "MiniBatchGradientDescent" => 5e-2, _ => 1e-2 };
            options.Seed = 20260927;   // the same batch order in every run (see TrainAsync)
            return options;
        }

        // Everything else stays at its default, momentum included.
        return name switch
        {
            "GradientDescent" => new GradientDescentOptimizer<float, Tensor<float>, Tensor<float>>(network,
                With(new GradientDescentOptimizerOptions<float, Tensor<float>, Tensor<float>> { BatchSize = Batch })),
            "StochasticGradientDescent" => new StochasticGradientDescentOptimizer<float, Tensor<float>, Tensor<float>>(network,
                With(new StochasticGradientDescentOptimizerOptions<float, Tensor<float>, Tensor<float>> { BatchSize = Batch })),
            "MiniBatchGradientDescent" => new MiniBatchGradientDescentOptimizer<float, Tensor<float>, Tensor<float>>(network,
                With(new MiniBatchGradientDescentOptions<float, Tensor<float>, Tensor<float>> { BatchSize = Batch })),
            "NesterovAcceleratedGradient" => new NesterovAcceleratedGradientOptimizer<float, Tensor<float>, Tensor<float>>(network,
                With(new NesterovAcceleratedGradientOptimizerOptions<float, Tensor<float>, Tensor<float>> { BatchSize = Batch })),
            "Momentum" => new MomentumOptimizer<float, Tensor<float>, Tensor<float>>(network,
                With(new MomentumOptimizerOptions<float, Tensor<float>, Tensor<float>> { BatchSize = Batch })),
            "AMSGrad" => new AMSGradOptimizer<float, Tensor<float>, Tensor<float>>(network,
                With(new AMSGradOptimizerOptions<float, Tensor<float>, Tensor<float>> { BatchSize = Batch })),
            "RootMeanSquarePropagation" => new RootMeanSquarePropagationOptimizer<float, Tensor<float>, Tensor<float>>(network,
                With(new RootMeanSquarePropagationOptimizerOptions<float, Tensor<float>, Tensor<float>> { BatchSize = Batch })),
            "AdaDelta" => new AdaDeltaOptimizer<float, Tensor<float>, Tensor<float>>(network,
                With(new AdaDeltaOptimizerOptions<float, Tensor<float>, Tensor<float>> { BatchSize = Batch })),
            _ => throw new ArgumentOutOfRangeException(nameof(name)),
        };
    }

    // Trains through the optimizer's own loop: the flat path, the network's step on the eager tape, or its compiled step.
    private static (float[] Parameters, int ModelSteps, string? Declined, bool Compiled) Run(string name, bool modelStep, bool compile)
    {
        var previousSwitch = Environment.GetEnvironmentVariable("AIDOTNET_FACADE_MODEL_STEP");
        var previousCodec = AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.Current;
        Environment.SetEnvironmentVariable("AIDOTNET_FACADE_MODEL_STEP", modelStep ? null : "0");
        AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.SetCurrent(
            new AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions { EnableCompilation = compile });
        try
        {
            var (x, y) = Data();
            var network = Network(x);
            var optimizer = Optimizer(name, network);
            optimizer.Optimize(new AiDotNet.Models.Inputs.OptimizationInputData<float, Tensor<float>, Tensor<float>>
            {
                XTrain = x, YTrain = y, XValidation = x, YValidation = y, XTest = x, YTest = y,
            });
            return (network.GetParameters().ToArray(), optimizer.ModelOwnStepCount, optimizer.LastModelStepDeclineReason,
                network.FusedSession.IsCommitted);
        }
        finally
        {
            Environment.SetEnvironmentVariable("AIDOTNET_FACADE_MODEL_STEP", previousSwitch);
            AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.SetCurrent(previousCodec);
        }
    }

    private static double RelativeDistance(float[] actual, float[] expected)
    {
        Assert.Equal(expected.Length, actual.Length);
        double diff = 0, norm = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = (double)actual[i] - expected[i];
            diff += d * d;
            norm += (double)expected[i] * expected[i];
        }
        return Math.Sqrt(diff / norm);
    }

    [Theory(Timeout = 300000)]
    [InlineData("GradientDescent")]
    [InlineData("StochasticGradientDescent")]
    [InlineData("MiniBatchGradientDescent")]
    [InlineData("NesterovAcceleratedGradient")]   // its momentum changes every epoch, as Momentum's does
    [InlineData("Momentum")]
    [InlineData("AMSGrad")]   // the paper's form, without bias correction
    [InlineData("RootMeanSquarePropagation")]
    [InlineData("AdaDelta")]   // its rho changes every epoch
    public async Task The_model_step_matches_the_flat_path_with_default_settings(string name)
    {
        await Task.Yield();
        var previousEngine = AiDotNetEngine.Current;
        try
        {
            AiDotNetEngine.Current = new CpuEngine();
            var flat = Run(name, modelStep: false, compile: true);
            var eager = Run(name, modelStep: true, compile: false);
            var compiled = Run(name, modelStep: true, compile: true);

            int batches = Epochs * ((Samples + Batch - 1) / Batch);
            Assert.Equal(0, flat.ModelSteps);
            Assert.False(eager.Compiled);
            Assert.True(eager.ModelSteps == batches, $"{eager.ModelSteps}/{batches} model steps; declined: {eager.Declined}");
            Assert.True(compiled.ModelSteps == batches, $"{compiled.ModelSteps}/{batches} model steps; declined: {compiled.Declined}");
            Assert.True(compiled.Compiled, "the network's step never ran compiled");

            double moved = RelativeDistance(flat.Parameters, (_initialParameters ?? throw new InvalidOperationException()).ToArray());
            Assert.True(moved > 1e-2, $"training barely moved the parameters ({moved:G3})");
            double eagerDistance = RelativeDistance(eager.Parameters, flat.Parameters);
            double compiledDistance = RelativeDistance(compiled.Parameters, flat.Parameters);
            Assert.True(eagerDistance <= 1e-5, $"eager model step differs from the flat path by {eagerDistance:G4}");
            Assert.True(compiledDistance <= 1e-5, $"compiled model step differs from the flat path by {compiledDistance:G4}");
        }
        finally
        {
            AiDotNetEngine.Current = previousEngine;
        }
    }

    [Fact(Timeout = 300000)]
    public async Task A_plain_step_before_and_after_the_loop_takes_no_momentum_from_it()
    {
        await Task.Yield();
        var previousEngine = AiDotNetEngine.Current;
        try
        {
            AiDotNetEngine.Current = new CpuEngine();
            var (x, y) = Data();
            var network = Network(x);
            var optimizer = Optimizer("StochasticGradientDescent", network);
            network.SetBaseTrainOptimizer(optimizer);
            for (int i = 0; i < 3; i++) Assert.True(network.TryTrainStepWithOptimizer(x, y, optimizer, out _));
            optimizer.Optimize(new AiDotNet.Models.Inputs.OptimizationInputData<float, Tensor<float>, Tensor<float>>
            {
                XTrain = x, YTrain = y, XValidation = x, YValidation = y, XTest = x, YTest = y,
            });
            var before = network.GetParameters().ToArray();
            Assert.True(network.TryTrainStepWithOptimizer(x, y, optimizer, out _));
            var after = network.GetParameters().ToArray();

            // The same step from the same weights with an optimizer that never ran a loop.
            var fresh = Network(x);
            fresh.SetParameters(new Vector<float>(before));
            Assert.True(fresh.TryTrainStepWithOptimizer(x, y, Optimizer("StochasticGradientDescent", fresh), out _));
            Assert.True(RelativeDistance(after, before) > 0);
            Assert.True(RelativeDistance(after, fresh.GetParameters().ToArray()) <= 1e-6);
        }
        finally
        {
            AiDotNetEngine.Current = previousEngine;
        }
    }
}
