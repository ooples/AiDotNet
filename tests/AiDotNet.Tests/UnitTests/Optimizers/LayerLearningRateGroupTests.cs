using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LoRA;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Layers.SSM;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

/// <summary>
/// Per-layer learning rates (PyTorch's param_groups): a layer's update is its own rate's, exactly, and the
/// rest of the model is untouched.
/// </summary>
[Collection("FusedTrainingSerial")]
public class LayerLearningRateGroupTests
{
    private static NeuralNetwork<double> Network()
    {
        var layers = new List<ILayer<double>>
        {
            new DenseLayer<double>(6, (IActivationFunction<double>)new TanhActivation<double>()),
            new DenseLayer<double>(2, (IActivationFunction<double>)new IdentityActivation<double>()),
        };
        var arch = new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, NetworkComplexity.Simple,
            inputSize: 4, outputSize: 2, layers: layers) { RandomSeed = 7 };
        return new NeuralNetwork<double>(arch);
    }

    private static (Tensor<double> X, Tensor<double> Y) Data()
    {
        var x = new Tensor<double>(new[] { 3, 4 });
        var y = new Tensor<double>(new[] { 3, 2 });
        for (int i = 0; i < x.Length; i++) x[i] = Math.Sin(i + 1.0);
        for (int i = 0; i < y.Length; i++) y[i] = Math.Cos(i + 1.0);
        return (x, y);
    }

    private static double[][] Params(NeuralNetwork<double> n) =>
        n.Layers.OfType<LayerBase<double>>().Select(l => l.GetParameters().ToArray()).ToArray();

    [Fact]
    public void A_layer_scale_scales_exactly_that_layers_update_and_nothing_else()
    {
        var (x, y) = Data();
        // Built twice rather than copied (a DeepCopy shares the source's optimizer), then given the same weights.
        var reference = Network();
        var scaled = Network();
        reference.Predict(x);
        scaled.Predict(x);
        scaled.SetParameters(reference.GetParameters()); // same start, separate optimizers

        // Both take a step with parameter groups: a policy whose factor is 1 on the reference, 0.5 on the other.
        ((LayerBase<double>)reference.Layers[0]).MaxLearningRate = 1e9;
        ((LayerBase<double>)scaled.Layers[0]).LearningRateScale = 0.5;

        var start = Params(reference);
        Assert.Equal(start.SelectMany(p => p), Params(scaled).SelectMany(p => p));

        reference.Train(x, y);
        scaled.Train(x, y);
        var afterReference = Params(reference);
        var afterScaled = Params(scaled);

        double moved = 0;
        for (int i = 0; i < start[0].Length; i++)
        {
            double full = afterReference[0][i] - start[0][i];
            double half = afterScaled[0][i] - start[0][i];
            moved += Math.Abs(full);
            Assert.Equal(0.5 * full, half, 12);
        }
        Assert.True(moved > 0, "the reference step did not move the scaled layer at all");
        Assert.Equal(afterReference[1], afterScaled[1]); // the other layer takes the base-rate step either way
    }

    [Fact]
    public void A_cap_limits_the_rate_and_invalid_policies_are_refused()
    {
        var layer = new DenseLayer<double>(2, (IActivationFunction<double>)new IdentityActivation<double>());
        Assert.Throws<ArgumentOutOfRangeException>(() => layer.LearningRateScale = 0);
        Assert.Throws<ArgumentOutOfRangeException>(() => layer.MaxLearningRate = -1e-3);
        layer.MaxLearningRate = 1e-3;
        Assert.Equal(1e-3, layer.MaxLearningRate);
    }

    private const double Rate = 1e-2;

    /// <summary>A network with the named optimizer; the middle layer is a LoRA layer, whose two factors are one layer's tensors.</summary>
    private static NeuralNetwork<T> Network<T>(string kind, bool warmup = false) => Network<T>(kind, warmup, out _);

    private static NeuralNetwork<T> Network<T>(string kind, bool warmup, out IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var layers = new List<ILayer<T>>
        {
            new DenseLayer<T>(6, (IActivationFunction<T>)new TanhActivation<T>()),
            new LoRALayer<T>(6, 5, 2, 4),
            new DenseLayer<T>(2, (IActivationFunction<T>)new IdentityActivation<T>()),
        };
        var architecture = new NeuralNetworkArchitecture<T>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, NetworkComplexity.Simple,
            inputSize: 4, outputSize: 2, layers: layers) { RandomSeed = 7 };
        optimizer = Optimizer<T>(kind, warmup ? new LinearWarmupScheduler(Rate, warmupSteps: 4, warmupInitLr: Rate / 10) : null);
        var network = new NeuralNetwork<T>(architecture, optimizer, new MeanSquaredErrorLoss<T>());
        network.Predict(Batch<T>().X);
        var start = network.GetParameters();
        for (int i = 0; i < start.Length; i++) start[i] = numOps.FromDouble(0.4 * Math.Sin(1.7 * i + 0.3));
        network.SetParameters(start);
        return network;
    }

    private static IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> Optimizer<T>(string kind, ILearningRateScheduler? schedule) => kind switch
    {
        "sgd" => new StochasticGradientDescentOptimizer<T, Tensor<T>, Tensor<T>>(null, new()
            { InitialLearningRate = Rate, LearningRateScheduler = schedule, SchedulerStepMode = SchedulerStepMode.StepPerBatch }),
        "adam" => new AdamOptimizer<T, Tensor<T>, Tensor<T>>(null, new()
            { InitialLearningRate = Rate, LearningRateScheduler = schedule, SchedulerStepMode = SchedulerStepMode.StepPerBatch }),
        "adamw" => new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(null, new()
            { InitialLearningRate = Rate, WeightDecay = 0.1, LearningRateScheduler = schedule, SchedulerStepMode = SchedulerStepMode.StepPerBatch }),
        _ => throw new ArgumentOutOfRangeException(nameof(kind)),
    };

    private static (Tensor<T> X, Tensor<T> Y) Batch<T>()
    {
        var (x, y) = Data();
        return (x.Cast<T>(), y.Cast<T>());
    }

    /// <summary>Scales the first layer, and LoRA's factor B within a scaled layer; optionally caps the last layer.</summary>
    private static void Declare<T>(NeuralNetwork<T> network, bool cap = false)
    {
        ((LayerBase<T>)network.Layers[0]).LearningRateScale = 0.1;
        ((LayerBase<T>)network.Layers[1]).LearningRateScale = 0.5;
        ((LoRALayer<T>)network.Layers[1]).FactorBLearningRateScale = 4;
        if (cap) ((LayerBase<T>)network.Layers[2]).MaxLearningRate = Rate / 2;
    }

    /// <summary>Trains and returns the parameters, checking which of the two step paths ran.</summary>
    private static double[] Train<T>(NeuralNetwork<T> network, int steps, bool compiled)
    {
        var (x, y) = Batch<T>();
        var saved = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compiled });
            for (int i = 0; i < steps; i++) network.Train(x, y);
        }
        finally
        {
            TensorCodecOptions.SetCurrent(saved);
        }

        Assert.True(network.FusedSession.IsCommitted == compiled, "the step took the other path: " + network.LastFusedGateMissReason);
        return network.GetParameters().ToArray().Select(value => Convert.ToDouble(value)).ToArray();
    }

    /// <summary>before + f * (after - before) in the arithmetic of T, with each value's own f.</summary>
    private static double[] Rescaled<T>(NeuralNetwork<T> network, double[] before, double[] after)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        int first = (int)network.Layers[0].ParameterCount, lora = (int)network.Layers[1].ParameterCount;
        int factorA = 6 * 2;
        return before.Select((value, i) =>
        {
            double factor = i < first ? 0.1 : i < first + factorA ? 0.5 : i < first + lora ? 0.5 * 4 : 1.0;
            T start = numOps.FromDouble(value);
            if (factor == 1.0) return after[i];
            T change = numOps.Multiply(numOps.Subtract(numOps.FromDouble(after[i]), start), numOps.FromDouble(factor));
            return numOps.ToDouble(numOps.Add(start, change));
        }).ToArray();
    }

    [Theory]
    [InlineData("sgd")]
    [InlineData("adam")]
    [InlineData("adamw")]
    public void The_ordinary_step_is_bit_for_bit_the_rescaled_base_step(string optimizer)
    {
        Check<double>();
        Check<float>();

        void Check<T>()
        {
            var plain = Network<T>(optimizer);
            var grouped = Network<T>(optimizer);
            Declare(grouped);
            var before = plain.GetParameters().ToArray().Select(value => Convert.ToDouble(value)).ToArray();
            Assert.Equal(6 * 2 + 2 * 5, (int)plain.Layers[1].ParameterCount);

            var after = Train(plain, 1, compiled: false);
            var actual = Train(grouped, 1, compiled: false);

            Assert.NotEqual(before, after);
            Assert.Equal(Rescaled(plain, before, after), actual);
        }
    }

    [Theory]
    [InlineData("sgd", false)]
    [InlineData("adam", false)]
    [InlineData("adamw", false)]
    [InlineData("sgd", true)]
    [InlineData("adam", true)]
    [InlineData("adamw", true)]
    public void The_compiled_step_takes_the_same_rates_as_the_ordinary_step(string optimizer, bool warmup)
    {
        // With the warmup the cap starts to hold in the middle of the run.
        Check<double>(1e-12);
        Check<float>(2e-6);

        void Check<T>(double tolerance)
        {
            var ordinary = Network<T>(optimizer, warmup);
            var compiled = Network<T>(optimizer, warmup);
            Declare(ordinary, cap: true);
            Declare(compiled, cap: true);
            var start = ordinary.GetParameters().ToArray().Select(value => Convert.ToDouble(value)).ToArray();

            var expected = Train(ordinary, 6, compiled: false);
            var actual = Train(compiled, 6, compiled: true);

            Assert.True(start.Zip(expected, (a, b) => Math.Abs(a - b)).Max() > 100 * tolerance, "training did not move the parameters");
            for (int i = 0; i < expected.Length; i++) Assert.InRange(actual[i], expected[i] - tolerance, expected[i] + tolerance);
        }
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void A_loaded_optimizer_continues_at_the_rates_of_the_model_it_is_loaded_into(bool compiledBefore)
    {
        var uninterrupted = Network<double>("adamw", warmup: true);
        Declare(uninterrupted, cap: true);
        var expected = Train(uninterrupted, 7, compiled: true);

        var source = Network<double>("adamw", warmup: true, out var sourceOptimizer);
        Declare(source, cap: true);
        Train(source, 3, compiledBefore);
        var resumed = Network<double>("adamw", warmup: true, out var resumedOptimizer);
        Declare(resumed, cap: true);
        resumed.SetParameters(source.GetParameters());
        resumedOptimizer.Deserialize(sourceOptimizer.Serialize());

        var actual = Train(resumed, 4, compiled: true);
        for (int i = 0; i < expected.Length; i++) Assert.InRange(actual[i], expected[i] - 1e-12, expected[i] + 1e-12);
    }

    /// <summary>A dense layer whose bias has a rate limit of its own, inside the layer's parameter vector.</summary>
    private sealed class CappedBiasLayer(int size)
        : DenseLayer<double>(size, (IActivationFunction<double>)new IdentityActivation<double>())
    {
        internal override IReadOnlyList<(int Offset, int Length, double MaxLearningRate)>? OwnParameterMaxLearningRates
        {
            get
            {
                var tensors = GetTrainableParameters();
                if (tensors.Count == 0) return null; // not sized yet
                int bias = tensors[tensors.Count - 1].Length;
                return [((int)ParameterCount - bias, bias, Rate / 10)];
            }
        }
    }

    // Trains one layer on a [3, 8, 4] batch and returns its parameters before and after, and the loss of every step.
    private static (double[] Before, double[] After, double[] Losses, bool Compiled) TrainLayer(LayerBase<double> layer, string optimizer, bool compiled, int steps)
    {
        const int length = 8, width = 4;
        var network = new NeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
            InputType.TwoDimensional, NeuralNetworkTaskType.Regression, NetworkComplexity.Simple,
            inputHeight: length, inputWidth: width,
            // A dense layer declares only its last axis.
            outputSize: layer is DenseLayer<double> ? width : length * width, layers: new List<ILayer<double>> { layer }) { RandomSeed = 7 },
            Optimizer<double>(optimizer, null), new MeanSquaredErrorLoss<double>());
        var x = Wave(3, length, width);
        var saved = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compiled });
            network.Predict(x);
            layer.SetParameters(new Vector<double>(
                Enumerable.Range(0, (int)layer.ParameterCount).Select(i => 0.4 * Math.Sin(1.7 * i + 0.3)).ToArray()));
            var before = layer.GetParameters().ToArray();
            var losses = new double[steps];
            for (int step = 0; step < steps; step++)
            {
                network.Train(x, Wave(3, length, width, 0.7));
                losses[step] = network.GetLastLoss();
            }

            return (before, layer.GetParameters().ToArray(), losses, network.FusedSession.IsCommitted);
        }
        finally
        {
            TensorCodecOptions.SetCurrent(saved);
        }
    }

    [Theory]
    [InlineData("sgd")]
    [InlineData("adam")]
    public void A_limit_on_part_of_a_layers_parameters_holds_compiled_as_it_does_eager(string optimizer)
    {
        var eager = TrainLayer(new CappedBiasLayer(4), optimizer, compiled: false, steps: 12);
        var compiled = TrainLayer(new CappedBiasLayer(4), optimizer, compiled: true, steps: 12);
        Assert.False(eager.Compiled);
        Assert.True(compiled.Compiled);
        for (int i = 0; i < eager.After.Length; i++) Assert.InRange(compiled.After[i], eager.After[i] - 1e-9, eager.After[i] + 1e-9);

        // One step from the same weights: the bias moves a tenth as far as without the limit, the weights just as far.
        var free = TrainLayer(new DenseLayer<double>(4, (IActivationFunction<double>)new IdentityActivation<double>()), optimizer, compiled: true, steps: 1);
        var limited = TrainLayer(new CappedBiasLayer(4), optimizer, compiled: true, steps: 1);
        Assert.Equal(free.Before, limited.Before);
        for (int i = 0; i < free.After.Length; i++)
        {
            double move = free.After[i] - free.Before[i];
            Assert.NotEqual(0.0, move);
            Assert.Equal(i < free.After.Length - 4 ? move : move / 10, limited.After[i] - limited.Before[i], 12);
        }
    }

    [Theory]
    [InlineData(S4Discretization.Bilinear)]
    [InlineData(S4Discretization.ZOH)]
    public void An_S4_layer_trains_on_the_ordinary_step_when_compilation_is_on(S4Discretization discretization)
    {
        S4Layer<double> Layer() => new(8, 4, 4, discretizationMethod: discretization, stateSpaceMaxLearningRate: Rate / 10);
        var eager = TrainLayer(Layer(), "adam", compiled: false, steps: 5);
        var requested = TrainLayer(Layer(), "adam", compiled: true, steps: 5);
        Assert.False(requested.Compiled);
        Assert.NotEqual(requested.Before, requested.After);
        Assert.All(requested.Losses, value => Assert.False(double.IsNaN(value) || double.IsInfinity(value)));
        Assert.Equal(eager.Losses, requested.Losses);
        Assert.All(requested.After, value => Assert.False(double.IsNaN(value) || double.IsInfinity(value)));
        Assert.Equal(eager.After, requested.After);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void A_layer_outside_the_layer_list_trains_at_its_own_rate(bool compiled)
    {
        var (x, y) = Data();
        double[][] Run(double scale)
        {
            var network = new WithExtraHead(Optimizer<double>("sgd", null));
            network.Predict(x);
            foreach (var layer in new LayerBase<double>[] { (LayerBase<double>)network.Layers[0], network.Head })
                layer.SetParameters(new Vector<double>(Enumerable.Range(0, (int)layer.ParameterCount).Select(i => 0.4 * Math.Sin(1.7 * i + 0.3)).ToArray()));
            network.Head.LearningRateScale = scale;
            var before = network.Head.GetParameters().ToArray();
            Train(network, 1, compiled);
            return [before, network.Head.GetParameters().ToArray(), ((LayerBase<double>)network.Layers[0]).GetParameters().ToArray()];
        }

        var full = Run(1.0);
        var half = Run(0.5);
        Assert.NotEqual(full[0], full[1]);
        for (int i = 0; i < full[0].Length; i++) Assert.Equal(0.5 * (full[1][i] - full[0][i]), half[1][i] - half[0][i], 12);
        Assert.Equal(full[2], half[2]);
    }

    private static Tensor<double> Wave(int batch, int length, int width, double frequency = 1.3)
    {
        var values = new Tensor<double>(new[] { batch, length, width });
        for (int i = 0; i < values.Length; i++) values[i] = Math.Sin(frequency * i + 0.2);
        return values;
    }

    /// <summary>A network whose output layer is kept in a field of its own.</summary>
    private sealed class WithExtraHead : NeuralNetwork<double>
    {
        internal WithExtraHead(IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>> optimizer)
            : base(new NeuralNetworkArchitecture<double>(
                InputType.OneDimensional, NeuralNetworkTaskType.Regression, NetworkComplexity.Simple, inputSize: 4, outputSize: 3,
                layers: new List<ILayer<double>> { new DenseLayer<double>(3, (IActivationFunction<double>)new TanhActivation<double>()) }),
                optimizer, new MeanSquaredErrorLoss<double>())
        {
        }

        internal FullyConnectedLayer<double> Head { get; } = new(3, 2, new IdentityActivation<double>());

        protected override IEnumerable<LayerBase<double>?> GetExtraTrainableLayers()
        {
            foreach (var layer in base.GetExtraTrainableLayers()) yield return layer;
            yield return Head;
        }

        public override Tensor<double> ForwardForTraining(Tensor<double> input) => Head.Forward(base.ForwardForTraining(input));
    }

    [Fact]
    public void A_rate_changed_after_compiled_training_started_is_refused()
    {
        var network = Network<double>("adam");
        Declare(network);
        Train(network, 2, compiled: true);
        ((LayerBase<double>)network.Layers[2]).LearningRateScale = 0.5;
        Assert.Contains("learning rate", Assert.ThrowsAny<InvalidOperationException>(() => Train(network, 1, compiled: true)).ToString());
    }
}
