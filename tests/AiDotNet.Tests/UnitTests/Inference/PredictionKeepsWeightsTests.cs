using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.Attributes;
using AiDotNet.Configuration;
using AiDotNet.Enums;
using AiDotNet.Exceptions;
using AiDotNet.Inference;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.SyntheticData;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Inference;

/// <summary>
/// A model that sizes its layers on its first input must keep its weights from then on: neither compiling it, which runs
/// it on inputs of other sizes, nor an input of another width may replace them with random ones.
/// </summary>
public class PredictionKeepsWeightsTests
{
    public static TheoryData<string> SizedByInput => new()
    {
        "AutoDiffTabGenerator", "GOGGLEGenerator", "MedGANGenerator", "TVAEGenerator", "TabTransformerGenGenerator",
        "TabMNetwork", "TabNetNetwork", "NODENetwork", "SAINTNetwork",
    };

    [Theory]
    [MemberData(nameof(SizedByInput))]
    public void ResultPrediction_OfOneRow_KeepsWeightsAndAnswer(string model) => Run(nameof(KeepsWeightsAndAnswer), model);

    [Theory]
    [MemberData(nameof(SizedByInput))]
    public void AnotherWidth_IsRefusedOnceTheWeightsAreInUse(string model) => Run(nameof(RefusesAnotherWidth), model);

    [Theory]
    [MemberData(nameof(SizedByInput))]
    public void UnusedModel_StillSizesItselfOnItsFirstInput(string model) => Run(nameof(SizesItselfOnce), model);

    // SAINT is not here: its rows attend to each other.
    [Theory]
    [InlineData("AutoDiffTabGenerator")]
    [InlineData("CTABGANPlusGenerator")]
    [InlineData("CausalGANGenerator")]
    [InlineData("CopulaGANGenerator")]
    [InlineData("DPCTGANGenerator")]
    [InlineData("FinDiffGenerator")]
    [InlineData("GOGGLEGenerator")]
    [InlineData("MedGANGenerator")]
    [InlineData("MisGANGenerator")]
    [InlineData("OCTGANGenerator")]
    [InlineData("PATEGANGenerator")]
    [InlineData("REaLTabFormerGenerator")]
    [InlineData("TVAEGenerator")]
    [InlineData("TabDDPMGenerator")]
    [InlineData("TabFlowGenerator")]
    [InlineData("TabLLMGenGenerator")]
    [InlineData("TabSynGenerator")]
    [InlineData("TabTransformerGenGenerator")]
    [InlineData("TimeGANGenerator")]
    [InlineData("TabMNetwork")]
    [InlineData("TabNetNetwork")]
    [InlineData("NODENetwork")]
    [InlineData("MambularNetwork")]
    public void EveryRowOfABatch_GetsItsOwnAnswer(string model) => Run(nameof(AnswersRowByRow), model);

    [Theory]
    [InlineData("MedGANGenerator", 1)]
    [InlineData("MedGANGenerator", 16)]
    [InlineData("TabMNetwork", 16)]
    [InlineData("TVAEGenerator", 16)]
    public void ModelTrainedByTheBuilder_KeepsItsWeights(string model, int rows) => Run(nameof(BuilderKeepsWeights), model, rows);

    // GOGGLE is not here: it has most of its layers only after its first input, so nobody can give it all its weights before.
    [Theory]
    [InlineData("AutoDiffTabGenerator")]
    [InlineData("MedGANGenerator")]
    [InlineData("TVAEGenerator")]
    [InlineData("TabTransformerGenGenerator")]
    [InlineData("TabMNetwork")]
    [InlineData("TabNetNetwork")]
    [InlineData("NODENetwork")]
    [InlineData("SAINTNetwork")]
    public void AnotherWidth_IsRefusedOnceWeightsWereGiven(string model) => Run(nameof(KeepsGivenWeights), model);

    /// <summary>
    /// An encoder can be trained before it is handed to the generator. The generator has no width yet, so the first input
    /// sets it; the encoder is not built again for it.
    /// </summary>
    [Fact]
    public void SuppliedEncoderInUse_TakesItsFirstWidth_AndKeepsItsWeights()
    {
        var encoder = new DenseLayer<float>(6, (IActivationFunction<float>)new AiDotNet.ActivationFunctions.ReLUActivation<float>());
        encoder.Forward(Input<float>(1, 2, 5));
        var given = encoder.GetParameters().ToArray();
        using var network = new AiDotNet.NeuralNetworks.SyntheticData.TVAEGenerator<float>(
            new NeuralNetworkArchitecture<float>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, NetworkComplexity.Simple,
                inputSize: 5, outputSize: 5, layers: new() { encoder }),
            new TVAEOptions<float> { LatentDimension = 4, DecoderDimensions = new[] { 6 } });
        network.SetTrainingMode(false);
        var input = Input<float>(2, 1, 5);

        var answer = network.Predict(input).ToArray();
        Assert.Equal(5, answer.Length);
        Assert.Equal(given, encoder.GetParameters().ToArray());

        Assert.Throws<TensorShapeMismatchException>(() => network.Predict(Input<float>(3, 1, 7)));
        Assert.Equal(given, encoder.GetParameters().ToArray());
        AssertClose(answer, network.Predict(input).ToArray());
    }

    /// <summary>A layer a network trains outside its own list keeps its given weights like the others.</summary>
    [Fact]
    public void GivenWeights_AreInUse_InLayersOutsideTheList()
    {
        using var network = new HasAnExtraLayer(new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, NetworkComplexity.Simple, inputSize: 4, outputSize: 1));
        network.Extra.ResolveShapesOnly(new[] { 1, 4 });
        Assert.False(network.Extra.WeightsInUse);

        network.SetParameters(network.GetParameters());

        Assert.True(network.Extra.WeightsInUse);
    }

    [Fact]
    public void LayerThatDrawsNewWeightsForAnotherWidth_GetsItsOwnBack()
    {
        using var network = new TakesAnyWidth(new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, NetworkComplexity.Simple, inputSize: 4, outputSize: 1,
            layers: new() { new RedrawsForEveryWidth() }));
        network.SetTrainingMode(false);
        var input = Input<float>(1, 4);
        var expected = network.Predict(input).ToArray();
        int draws = RedrawsForEveryWidth.Draws;
        var weights = Weights(network);

        var predictor = new CompiledNeuralPredictor<float>(network, JitCompilationConfig.Default);
        for (int i = 0; i < 3; i++) AssertClose(expected, predictor.Predict([input])[0].ToArray());

        Assert.True(RedrawsForEveryWidth.Draws > draws, "The tracer tried no other width, so this test shows nothing.");
        Assert.Equal(weights, Weights(network));
        Assert.Equal(expected, network.Predict(input).ToArray());
    }

    private static void KeepsWeightsAndAnswer<T>(string model)
    {
        var (_, network, width) = Create<T>(model);
        using var owned = network;
        var input = Input<T>(1, width);
        network.SetTrainingMode(false);
        network.Predict(input);
        var expected = network.Predict(input).ToArray();
        var weights = Weights(network);

        var result = new AiModelResult<T, Tensor<T>, Tensor<T>>(new AiModelResultOptions<T, Tensor<T>, Tensor<T>>
        {
            OptimizationResult = new OptimizationResult<T, Tensor<T>, Tensor<T>> { BestSolution = network },
            JitCompilationConfig = JitCompilationConfig.Default,
        });
        for (int i = 0; i < 2; i++) AssertClose(expected, result.Predict(input).ToArray());

        Assert.Equal(weights, Weights(network));
        Assert.Equal(expected, network.Predict(input).ToArray());
    }

    private static void RefusesAnotherWidth<T>(string model)
    {
        var (fixture, network, width) = Create<T>(model);
        using var owned = network;
        var input = Input<T>(1, width);
        network.SetTrainingMode(false);
        network.Predict(input);
        var expected = network.Predict(input).ToArray();
        var wider = Input<T>(2, width + 1);

        Assert.Throws<TensorShapeMismatchException>(() => network.Predict(wider));
        Assert.Equal(expected, network.Predict(input).ToArray());

        using var copy = (NeuralNetworkBase<T>)network.DeepCopy();
        Assert.Throws<TensorShapeMismatchException>(() => copy.Predict(wider));
        AssertClose(expected, copy.Predict(input).ToArray());

        using var loaded = (NeuralNetworkBase<T>)Call(fixture, "CreateNetwork");
        loaded.Deserialize(network.Serialize());
        loaded.SetTrainingMode(false);
        Assert.Throws<TensorShapeMismatchException>(() => loaded.Predict(wider));
        AssertClose(expected, loaded.Predict(input).ToArray());
    }

    // Given weights are in use although the model never predicted.
    private static void KeepsGivenWeights<T>(string model)
    {
        var (_, network, _) = Create<T>(model);
        using var owned = network;
        network.SetTrainingMode(false);
        // Values no layer draws itself, so new weights cannot pass for the given ones.
        network.SetParameters(new Vector<T>(Enumerable.Range(0, network.GetParameters().Length)
            .Select(i => (T)Convert.ChangeType(0.001 * (i % 97 + 1), typeof(T))).ToArray()));
        var weights = Weights(network);
        Assert.NotEmpty(weights.SelectMany(tensor => tensor));

        // The width the constructor made the layers for.
        int own = network.Architecture.CalculatedInputSize;
        Assert.Throws<TensorShapeMismatchException>(() => network.Predict(Input<T>(1, own + 3)));
        Assert.Equal(weights, Weights(network));
        Assert.NotEmpty(network.Predict(Input<T>(1, own)).ToArray());
        // The first input can add tensors that did not exist yet; the given ones stay, in their order.
        int kept = 0;
        foreach (var tensor in Weights(network))
            if (kept < weights.Length && tensor.SequenceEqual(weights[kept])) kept++;
        Assert.Equal(weights.Length, kept);
    }

    private static void AnswersRowByRow<T>(string model)
    {
        var (_, network, width) = Create<T>(model);
        using var owned = network;
        network.SetTrainingMode(false);
        var all = Input<T>(5, 64, width).ToArray();
        T[] Row(int row) => all.Skip(row * width).Take(width).ToArray();
        T[] Alone(int row) => network.Predict(new Tensor<T>(new[] { 1, width }, new Vector<T>(Row(row)))).ToArray();

        var alone = Enumerable.Range(0, 64).Select(Alone).ToArray();
        var weights = Weights(network);
        AssertClose(alone[0], network.Predict(new Tensor<T>(new[] { width }, new Vector<T>(Row(0)))).ToArray());
        foreach (int rows in new[] { 1, 7, 64 })
        {
            var batch = new Tensor<T>(new[] { rows, width }, new Vector<T>(all.Take(rows * width).ToArray()));
            var answer = network.Predict(batch);
            Assert.Equal(rows, answer.Shape[0]);
            AssertClose(alone.Take(rows).SelectMany(value => value).ToArray(), answer.ToArray());
        }

        Assert.Equal(weights, Weights(network));
    }

    private static void BuilderKeepsWeights<T>(string model, int rows)
    {
        foreach (var compilation in new[] { JitCompilationConfig.Default, JitCompilationConfig.Disabled })
        {
            var (_, network, width) = Create<T>(model);
            if (network.ResolveTrainingOptimizer() is IOptimizer<T, Tensor<T>, Tensor<T>> optimizer) optimizer.GetOptions().MaxIterations = 2;
            if (network is ISyntheticTabularGenerator<T>)
            {
                // The builder fits a generator by its own Fit, which must know what the columns hold.
                var options = Assert.IsAssignableFrom<SyntheticDataGeneratorOptions<T>>(network.GetOptions());
                options.Columns = Enumerable.Range(0, width).Select(i => new ColumnMetadata($"c{i}", ColumnDataType.Continuous, columnIndex: i)).ToArray();
                options.GetType().GetProperty("Epochs")?.SetValue(options, 2);
            }
            var (_, other, _) = Create<T>(model);
            int outputs = other.Predict(Input<T>(1, 1, width)).Shape[1];
            other.Dispose();
            var result = new AiModelBuilder<T, Tensor<T>, Tensor<T>>()
                .ConfigureDataLoader(AiDotNet.Data.Loaders.DataLoaders.FromTensors(Input<T>(1, rows, width), Input<T>(2, rows, outputs)))
                .ConfigureModel(network)
                .ConfigureJitCompilation(compilation)
                .BuildAsync().GetAwaiter().GetResult();
            var trained = Assert.IsAssignableFrom<NeuralNetworkBase<T>>(result.Model);
            var weights = Weights(trained);
            if (trained is ISyntheticTabularGenerator<T>)
            {
                // A fitted generator reads the columns as it encoded them. Rows of the table resized its layers or failed inside one.
                Assert.Throws<TensorShapeMismatchException>(() => result.Predict(Input<T>(3, 1, width)));
                Assert.Equal(weights, Weights(trained));
                int encoded = trained.Layers[0].GetInputShape()[^1];
                Assert.NotEqual(width, encoded);
                foreach (var shape in new[] { new[] { encoded }, new[] { 1, encoded }, new[] { 7, encoded } })
                {
                    Assert.NotEmpty(trained.Predict(Input<T>(3, shape)).ToArray());
                    Assert.Equal(weights, Weights(trained));
                }

                continue;
            }

            foreach (var shape in new[] { new[] { width }, new[] { 1, width }, new[] { 7, width } })
            {
                Assert.NotEmpty(result.Predict(Input<T>(3, shape)).ToArray());
                Assert.Equal(weights, Weights(trained));
            }
        }
    }

    private static void SizesItselfOnce<T>(string model)
    {
        var (_, network, width) = Create<T>(model);
        using var owned = network;
        using var copy = (NeuralNetworkBase<T>)network.DeepCopy();
        foreach (var unused in new[] { network, copy })
        {
            // Counting and reading the parameters is not using them.
            _ = unused.GetParameters();
            Assert.NotEmpty(unused.Predict(Input<T>(1, width + 3)).ToArray());
        }
    }

    // The small network of the model's own generated family test, whose number type is the test's.
    private static void Run(string check, string model, params object[] more)
    {
        var type = Fixture(model).BaseType;
        while (type is not null && !(type.IsGenericType && type.Name.StartsWith("NeuralNetworkModelTestBase", StringComparison.Ordinal))) type = type.BaseType;
        var method = typeof(PredictionKeepsWeightsTests).GetMethod(check, BindingFlags.Static | BindingFlags.NonPublic)
            ?? throw new MissingMethodException(check);
        try
        {
            method.MakeGenericMethod(Assert.IsAssignableFrom<Type>(type).GetGenericArguments()[0]).Invoke(null, new object[] { model }.Concat(more).ToArray());
        }
        catch (TargetInvocationException ex) when (ex.InnerException is not null)
        {
            System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(ex.InnerException).Throw();
        }
    }

    private static Type Fixture(string model) => typeof(PredictionKeepsWeightsTests).Assembly.GetTypes()
        .Single(type => type.Name == model + "Tests" && type.Namespace?.Contains("ModelFamilyTests") == true && !type.IsAbstract);

    private static (object Fixture, NeuralNetworkBase<T> Network, int Width) Create<T>(string model)
    {
        var fixture = Activator.CreateInstance(Fixture(model)) ?? throw new InvalidOperationException(model);
        PropertyInfo? shape = null;
        for (var type = fixture.GetType(); shape is null && type is not null; type = type.BaseType)
            shape = type.GetProperty("EffectiveInputShape", BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.DeclaredOnly);
        var input = Assert.IsType<int[]>(shape?.GetValue(fixture));
        return (fixture, (NeuralNetworkBase<T>)Call(fixture, "CreateNetwork"), input[input.Length - 1]);
    }

    private static object Call(object target, string method)
        => target.GetType().GetMethod(method, BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public)?.Invoke(target, null)
            ?? throw new MissingMethodException(target.GetType().Name, method);

    private static Tensor<T> Input<T>(int seed, params int[] shape)
    {
        var random = new Random(seed);
        var values = Enumerable.Range(0, shape.Aggregate(1, (a, b) => a * b)).Select(_ => (T)Convert.ChangeType(random.NextDouble(), typeof(T)));
        return new Tensor<T>(shape, new Vector<T>(values.ToArray()));
    }

    private static T[][] Weights<T>(NeuralNetworkBase<T> network)
        => network.GetParameterStateChunks().Select(chunk => chunk.Tensor.ToArray())
            .Concat(network.CollectRegisteredBuffers().Select(buffer => buffer.ToArray())).ToArray();

    private static void AssertClose<T>(T[] expected, T[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            // Rounding of single precision, which depends on how many rows are multiplied at once.
            double value = Convert.ToDouble(expected[i]);
            Assert.InRange(Convert.ToDouble(actual[i]), value - 1e-5 * Math.Max(1, Math.Abs(value)), value + 1e-5 * Math.Max(1, Math.Abs(value)));
        }
    }

    // A plain feed-forward network refuses another width before its layers see it.
    private sealed class TakesAnyWidth(NeuralNetworkArchitecture<float> architecture) : FeedForwardNeuralNetwork<float>(architecture)
    {
        protected override Tensor<float> PredictCore(Tensor<float> input) => Layers[0].Forward(input);
    }

    private sealed class HasAnExtraLayer(NeuralNetworkArchitecture<float> architecture) : FeedForwardNeuralNetwork<float>(architecture)
    {
        internal DenseLayer<float> Extra { get; } = new(3, (IActivationFunction<float>)new AiDotNet.ActivationFunctions.ReLUActivation<float>());

        protected override IEnumerable<LayerBase<float>?> GetExtraTrainableLayers() => base.GetExtraTrainableLayers().Append(Extra);
    }

    // A layer as someone could write it outside the library: it builds itself again for every new width.
    [TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
    [TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
    private sealed class RedrawsForEveryWidth : LayerBase<float>, IShapeContract
    {
        public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => inputRank != 2 ? null :
        [
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(1)),
        ];

        internal static int Draws { get; private set; }

        private readonly Random _random = new(7);
        private Tensor<float> _weights = new(new[] { 0, 1 });

        internal RedrawsForEveryWidth() : base(new[] { 4 }, new[] { 1 }) => Draw(4);

        public override bool SupportsTraining => true;

        private void Draw(int width)
        {
            Draws++;
            if (_weights.Length > 0) UnregisterTrainableParameter(_weights);
            _weights = new Tensor<float>(new[] { width, 1 },
                new Vector<float>(Enumerable.Range(0, width).Select(_ => (float)_random.NextDouble()).ToArray()));
            RegisterTrainableParameter(_weights, PersistentTensorRole.Weights);
        }

        protected override Tensor<float> ForwardTraced(Tensor<float> input)
        {
            int width = input.Shape[input.Rank - 1];
            if (width != _weights.Shape[0]) Draw(width);
            return Engine.TensorMatMul(Engine.Reshape(input, new[] { input.Length / width, width }), _weights);
        }

        public override void UpdateParameters(float learningRate) { }

        public override void ResetState() { }
    }
}
