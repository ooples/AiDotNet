using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;
using Adam = AiDotNet.Optimizers.AdamOptimizer<float, AiDotNet.Tensors.LinearAlgebra.Tensor<float>, AiDotNet.Tensors.LinearAlgebra.Tensor<float>>;
using AdamOptions = AiDotNet.Models.Options.AdamOptimizerOptions<float, AiDotNet.Tensors.LinearAlgebra.Tensor<float>, AiDotNet.Tensors.LinearAlgebra.Tensor<float>>;
using Builder = AiDotNet.AiModelBuilder<float, AiDotNet.Tensors.LinearAlgebra.Tensor<float>, AiDotNet.Tensors.LinearAlgebra.Tensor<float>>;
using Result = AiDotNet.Models.Results.AiModelResult<float, AiDotNet.Tensors.LinearAlgebra.Tensor<float>, AiDotNet.Tensors.LinearAlgebra.Tensor<float>>;

namespace AiDotNetTests.IntegrationTests.Training;

/// <summary>
/// The best epoch is put back by writing its weights and buffers into the trained network. It used to load the whole
/// network from its saved form, which rebuilds every layer: a layer that cannot be made from its saved form failed the
/// build after training had finished.
/// </summary>
public sealed class BestEpochRestoreTests
{
    private const int Inputs = 3;
    private const int Hidden = 6;
    private const int Rows = 40;
    private const int Epochs = 6;
    private const int GoodEpochs = 3;

    /// <summary>A layer over tensors that its caller made, so nothing can build it again from a file.</summary>
    private class GivenWeightsLayer : DenseLayer<float>
    {
        public GivenWeightsLayer(Tensor<float> weights, Tensor<float> bias)
            : base(weights.Shape[1], (AiDotNet.Interfaces.IActivationFunction<float>)new TanhActivation<float>(),
                AiDotNet.Initialization.InitializationStrategies<float>.Eager)
        {
            _ = Forward(new Tensor<float>(new[] { 1, weights.Shape[0] }));
            SetTrainableParameters(new[] { weights, bias });
        }
    }

    private sealed class CarriedStateLayer(Tensor<float> weights, Tensor<float> bias) : GivenWeightsLayer(weights, bias)
    {
        public void Carry(Tensor<float> tensor)
            => RegisterBuffer(tensor, "carry", stateRole: AiDotNet.Models.Parameters.ParameterSlotRole.InputSizedState);
    }

    [Fact]
    public void Restore_RepairsOrdinaryStateBeforeParameterDependentHelpers()
    {
        using var network = Network();
        var declarations = network.TrainedStateDeclarations;
        float value = 3, derived = 0, final = 0;
        var visits = new List<string>();
        declarations.DeclareScalar("source", () => value, v => value = v);
        declarations.DeclareAfterParameterRestore("final", () => { visits.Add("parameters"); final = derived + 1; });
        declarations.DeclareAfterRestore("derived", () => { visits.Add("state"); derived = 2 * value; });
        var copy = new TrainedStateCopy<float>(network);
        copy.Capture();
        Assert.Empty(visits);

        value = 10;
        derived = 20;
        copy.Restore();

        Assert.Equal(3f, value);
        Assert.Equal(6f, derived);
        Assert.Equal(7f, final);
        Assert.Equal(new[] { "state", "parameters" }, visits);
    }

    [Fact]
    public void Restore_RejectsAChangedDeclaredAliasBeforeWritingWeights()
    {
        var layer = new GivenWeightsLayer(Filled(1, 0.1, Hidden, Hidden), Filled(2, 0.1, Hidden));
        using var network = Network(layer);
        var weight = layer.GetTrainableParameters()[0];
        Tensor<float>? alias = weight;
        network.TrainedStateDeclarations.Declare("shared", () => alias, value => alias = value);
        var copy = new TrainedStateCopy<float>(network);
        copy.Capture();
        alias = Filled(3, 0.1, Hidden, Hidden);
        weight[0] = 123f;
        var error = Assert.Throws<InvalidOperationException>(copy.Restore);
        Assert.Contains("shared", error.Message);
        Assert.Equal(123f, weight[0]);
    }

    [Fact]
    public void Restore_RejectsNewlySharedDeclarationsBeforeAnyWrite()
    {
        var layer = new GivenWeightsLayer(Filled(1, 0.1, Hidden, Hidden), Filled(2, 0.1, Hidden));
        using var network = Network(layer);
        var weight = layer.GetTrainableParameters()[0];
        Tensor<float>? first = new Tensor<float>(new[] { 1f }, new[] { 1 });
        Tensor<float>? second = new Tensor<float>(new[] { 2f }, new[] { 1 });
        network.TrainedStateDeclarations.Declare("first", () => first, value => first = value);
        network.TrainedStateDeclarations.Declare("second", () => second, value => second = value);
        var copy = new TrainedStateCopy<float>(network);
        copy.Capture();

        second = first;
        first[0] = 9f;
        weight[0] = 123f;
        var error = Assert.Throws<InvalidOperationException>(copy.Restore);
        Assert.Contains("second", error.Message);
        Assert.Equal(9f, first[0]);
        Assert.Equal(123f, weight[0]);
    }

    [Fact]
    public void Restore_RebuildsAResizedListKeepingLayerAndListAliases()
    {
        var layer = new GivenWeightsLayer(Filled(1, 0.1, Hidden, Hidden), Filled(2, 0.1, Hidden));
        using var network = Network(layer);
        var weight = layer.GetTrainableParameters()[0];
        var initial = weight[0];
        var shared = new Tensor<float>(new[] { 7f }, new[] { 1 });
        List<Tensor<float>>? state = new() { weight, shared, shared, Filled(3, 0.1, 2) };
        var last = state[3].ToArray();
        network.TrainedStateDeclarations.Declare("list", () => state, value => state = value);
        var copy = new TrainedStateCopy<float>(network);
        copy.Capture();

        weight[0] = 123f;
        shared[0] = 9f;
        state[3] = Filled(4, 0.1, 3);
        copy.Restore();
        Assert.NotNull(state);
        Assert.Same(weight, state[0]);
        Assert.Equal(initial, state[0][0]);
        Assert.Same(shared, state[1]);
        Assert.Same(state[1], state[2]);
        Assert.Equal(7f, state[2][0]);
        Assert.Equal(last, state[3].ToArray());
    }

    [Fact]
    public void Restore_WritesInputSizedStateIntoItsReplacement()
    {
        var layer = new CarriedStateLayer(Filled(1, 0.1, Hidden, Hidden), Filled(2, 0.1, Hidden));
        using var network = Network(layer);
        var carry = Filled(3, 1, 2, Hidden);
        layer.Carry(carry);
        var copy = new TrainedStateCopy<float>(network);
        copy.Capture();
        var replacement = Filled(4, 1, 2, Hidden);
        layer.Carry(replacement);

        copy.Restore();

        Assert.Equal(carry.AsSpan().ToArray(), replacement.AsSpan().ToArray());
    }

    /// <summary>A layer that reports a value it does not register, and refuses to take its values back.</summary>
    private sealed class ReadOnlyWeightsLayer(Tensor<float> weights, Tensor<float> bias) : GivenWeightsLayer(weights, bias)
    {
        public override long ParameterCount => base.ParameterCount + 1;

        public override Vector<float> GetParameters()
            => new(base.GetParameters().ToArray().Append(1f).ToArray());

        public override void SetParameters(Vector<float> parameters)
            => throw new NotSupportedException("These weights are read-only.");
    }

    private static Tensor<float> Filled(int seed, double scale, params int[] shape)
    {
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var tensor = new Tensor<float>(shape);
        var values = tensor.AsWritableSpan();
        for (int i = 0; i < values.Length; i++) values[i] = (float)((random.NextDouble() * 2 - 1) * scale);
        return tensor;
    }

    private static NeuralNetwork<float> Network(params ILayer<float>[] middle)
    {
        var layers = new List<ILayer<float>> { new DenseLayer<float>(Hidden, activationFunction: new TanhActivation<float>()) };
        layers.AddRange(middle);
        layers.Add(new DenseLayer<float>(1, activationFunction: new IdentityActivation<float>()));
        return new NeuralNetwork<float>(
            new NeuralNetworkArchitecture<float>(
                InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: Inputs, outputSize: 1, layers: layers),
            lossFunction: new MeanSquaredErrorLoss<float>());
    }

    /// <summary>The rate jumps after <see cref="GoodEpochs"/> epochs, which ruins the model.</summary>
    private static Adam DivergingOptimizer() => new(null, new AdamOptions
    {
        InitialLearningRate = 0.02,
        BatchSize = 7,
        MaxIterations = Epochs,
        UseAdaptiveLearningRate = false,
        UseEarlyStopping = false,
        LearningRateScheduler = new LambdaLRScheduler(0.02, epoch => epoch < GoodEpochs ? 1.0 : 250.0),
        SchedulerStepMode = SchedulerStepMode.StepPerEpoch,
    });

    private static (Tensor<float> X, Tensor<float> Y) Data(int seed)
    {
        var x = Filled(seed, 1.0, Rows, Inputs);
        var y = new Tensor<float>(new[] { Rows, 1 });
        for (int r = 0; r < Rows; r++) y[r, 0] = 0.5f * x[r, 0] - 0.3f * x[r, 1] + 0.1f;
        return (x, y);
    }

    private static StreamingDataLoader<float, Tensor<float>, Tensor<float>> Stream(int seed)
    {
        var (x, y) = Data(seed);
        return new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(Rows, (i, _) =>
        {
            var input = new Tensor<float>(new[] { Inputs });
            for (int d = 0; d < Inputs; d++) input[d] = x[i, d];
            var target = new Tensor<float>(new[] { 1 });
            target[0] = y[i, 0];
            return Task.FromResult((input, target));
        }, batchSize: 8);
    }

    private static Task<Result> Train(NeuralNetwork<float> network, Func<bool> endOfEpoch, bool streaming)
    {
        var builder = ((Builder)new Builder().ConfigureModel(network).ConfigureOptimizer(DivergingOptimizer()))
            .ConfigureTrainingCallback(_ => endOfEpoch());
        if (streaming)
        {
            return builder.ConfigureDataLoader(Stream(1), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
            {
                Seed = 5,
                ValidationLoader = Stream(2),
            }).BuildAsync();
        }

        var (x, y) = Data(1);
        return builder.ConfigureDataLoader(DataLoaders.FromTensors(x, y)).BuildAsync();
    }

    private static float[] Outputs(NeuralNetwork<float> network)
    {
        bool training = network.IsTrainingMode;
        network.SetTrainingMode(false);
        float[] outputs = network.Predict(Data(3).X).ToArray();
        network.SetTrainingMode(training);
        return outputs;
    }

    [Theory(Timeout = 120000)]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public async Task SharedWeightsOfLayersThatCannotBeRebuilt_AreThoseOfTheBestEpoch(bool streaming, bool batchNorm)
    {
        var weights = Filled(11, 0.4, Hidden, Hidden);
        var bias = Filled(12, 0.1, Hidden);
        var first = new GivenWeightsLayer(weights, bias);
        var second = new GivenWeightsLayer(weights, bias);
        var network = batchNorm
            ? Network(first, new BatchNormalizationLayer<float>(Hidden), second)
            : Network(first, second);
        var layers = network.Layers.ToArray();
        var outputs = new List<float[]>();
        var kept = new List<float[]>();
        var tensors = new List<Tensor<float>[]>();

        var result = await Train(network, () =>
        {
            outputs.Add(Outputs(network));
            kept.Add(first.GetTrainableParameters()[0].ToArray());
            tensors.Add(layers.OfType<LayerBase<float>>().SelectMany(layer => layer.GetTrainableParameters()).ToArray());
            return true;
        }, streaming);

        Assert.Equal(Epochs, outputs.Count);
        int returned = result.ReturnedEpoch ?? 0;
        Assert.InRange(returned, 1, GoodEpochs);
        Assert.Equal(outputs[returned - 1], Outputs(network));
        Assert.NotEqual(outputs[Epochs - 1], Outputs(network));
        Assert.Equal(kept[returned - 1], first.GetTrainableParameters()[0].ToArray());

        // The same layers, still over one tensor, which is the one the optimizer trained.
        Assert.Equal(layers.Length, network.Layers.Count);
        for (int i = 0; i < layers.Length; i++) Assert.Same(layers[i], network.Layers[i]);
        Assert.Same(first.GetTrainableParameters()[0], second.GetTrainableParameters()[0]);
        Assert.Same(first.GetTrainableParameters()[1], second.GetTrainableParameters()[1]);
        var now = layers.OfType<LayerBase<float>>().SelectMany(layer => layer.GetTrainableParameters()).ToArray();
        Assert.Equal(tensors[Epochs - 1].Length, now.Length);
        for (int i = 0; i < now.Length; i++) Assert.Same(tensors[Epochs - 1][i], now[i]);
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task WeightsThatCannotBePutBack_AreRefusedBeforeTraining(bool streaming)
    {
        var network = Network(new ReadOnlyWeightsLayer(Filled(11, 0.4, Hidden, Hidden), Filled(12, 0.1, Hidden)));
        int epochs = 0;

        var error = await Assert.ThrowsAsync<InvalidOperationException>(() => Train(network, () =>
        {
            epochs++;
            return true;
        }, streaming));

        Assert.Equal(0, epochs);
        Assert.Contains(nameof(ReadOnlyWeightsLayer), error.Message);
        Assert.Contains("RestoreBestModel", error.Message);
        Assert.IsType<NotSupportedException>(error.InnerException);
    }

    /// <summary>A later copy takes the place of the earlier one, and predictions made in between leave no old weights behind.</summary>
    [Fact]
    public void TheLastCopyIsPutBack_WithItsRunningStatistics()
    {
        var weights = Filled(11, 0.4, Hidden, Hidden);
        var norm = new BatchNormalizationLayer<float>(Hidden);
        using var network = Network(new GivenWeightsLayer(weights, Filled(12, 0.1, Hidden)), norm);
        var (x, y) = Data(1);
        network.Train(x, y);
        var copy = new TrainedStateCopy<float>(network);
        Assert.Throws<InvalidOperationException>(copy.Restore);
        copy.Capture();
        float[] earlier = Outputs(network);

        network.Train(x, y);
        copy.Capture();
        float[] expected = Outputs(network);
        float[] mean = norm.GetRunningMean().ToArray();
        Assert.NotEqual(earlier, expected);

        for (int i = 0; i < 3; i++) network.Train(x, y);
        Assert.NotEqual(expected, Outputs(network));
        Assert.NotEqual(mean, norm.GetRunningMean().ToArray());

        copy.Restore();
        Assert.Equal(expected, Outputs(network));
        Assert.Equal(mean, norm.GetRunningMean().ToArray());
        Assert.Same(weights, ((LayerBase<float>)network.Layers[1]).GetTrainableParameters()[0]);
    }

    /// <summary>State a layer carries from one forward to the next is put back too, also after a batch of another size.</summary>
    [Theory]
    [InlineData(2)]
    [InlineData(3)]
    public void CarriedState_IsPutBack(int laterBatch)
    {
        var block = new AiDotNet.NeuralNetworks.Layers.SSM.RWKV7Block<float>(4, 8, 2);
        block.SetTrainingMode(false);
        _ = block.Forward(Filled(21, 1.0, 2, 4, 8));
        var kept = block.CopyInputSizedBuffers();
        Assert.NotEmpty(kept);

        _ = block.Forward(Filled(22, 1.0, laterBatch, 4, 8));
        Assert.NotEqual(kept[0].Values, block.CopyInputSizedBuffers()[0].Values);

        block.RestoreInputSizedBuffers(kept);
        var restored = block.CopyInputSizedBuffers();
        Assert.Equal(kept.Count, restored.Count);
        for (int i = 0; i < kept.Count; i++)
        {
            Assert.Equal(kept[i].Name, restored[i].Name);
            Assert.Equal(kept[i].Shape, restored[i].Shape);
            Assert.Equal(kept[i].Values, restored[i].Values);
        }
    }
}
