using System;
using System.Collections.Generic;
using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Configuration;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Inference;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.NeuralNetworks;

/// <summary>
/// Predict answers many rows in batches when the rows can't influence each other, and in one pass otherwise.
/// </summary>
public class PredictInBatchesByDefaultTests
{
    private const int Rows = 70, Side = 8, Classes = 3;

    private static Tensor<float> Values(int seed, params int[] shape)
    {
        var random = new Random(seed);
        var tensor = new Tensor<float>(shape);
        for (int i = 0; i < tensor.Length; i++) tensor[i] = (float)(random.NextDouble() * 2 - 1);
        return tensor;
    }

    private static ConvolutionalNeuralNetwork<float> PictureNetwork()
    {
        var layers = new List<ILayer<float>>
        {
            new ConvolutionalLayer<float>(outputDepth: 4, kernelSize: 3, padding: 1,
                activationFunction: new ReLUActivation<float>() as IActivationFunction<float>),
            new MaxPoolingLayer<float>(2, 2),
            new FlattenLayer<float>(),
            new DenseLayer<float>(Classes, new IdentityActivation<float>() as IActivationFunction<float>),
        };
        return new ConvolutionalNeuralNetwork<float>(new NeuralNetworkArchitecture<float>(
            inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.Regression,
            inputDepth: 1, inputHeight: Side, inputWidth: Side, outputSize: Classes, layers: layers) { RandomSeed = 7 });
    }

    private static NeuralNetworkArchitecture<float> Flat(int inputs, params ILayer<float>[] layers)
        => new(inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
            inputSize: inputs, outputSize: 2, layers: new List<ILayer<float>>(layers)) { RandomSeed = 5 };

    private static void AssertClose(Tensor<float> expected, Tensor<float> actual, float tolerance)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance, $"value {i}: {expected[i]} and {actual[i]}");
    }

    [Fact(Timeout = 120000)]
    public async Task BuiltPictureNetwork_PredictsInBatches_TheSameAsInOnePass()
    {
        var pictures = Values(1, Rows, 1, Side, Side);
        var targets = Values(2, Rows, Classes);
        var options = new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
        {
            InitialLearningRate = 0.001,
            MaxIterations = 2,
            BatchSize = 16,
        };
        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(PictureNetwork())
            .ConfigureOptimizer(new AdamOptimizer<float, Tensor<float>, Tensor<float>>(null, options))
            .ConfigureDataLoader(DataLoaders.FromTensors(pictures, targets))
            .BuildAsync();

        var network = Assert.IsType<ConvolutionalNeuralNetwork<float>>(result.Model);
        Assert.NotNull(network.PredictionBatchRows(pictures));
        var onePass = network.PredictAsOneBatch(pictures).Clone();

        AssertClose(onePass, network.Predict(pictures), 1e-5f);
        AssertClose(onePass, result.Predict(pictures), 1e-5f);
    }

    // Records how many rows reach the forward at once.
    private sealed class RowCountingNetwork : NeuralNetwork<float>
    {
        internal readonly List<int> Batches = new();

        internal RowCountingNetwork(NeuralNetworkArchitecture<float> architecture) : base(architecture) { }

        private protected override bool RowsPredictIndependently(int sampleRank) => LayersKeepRowsApart(sampleRank);

        protected override Tensor<float> PredictCore(Tensor<float> input)
        {
            Batches.Add(input.Shape[0]);
            return base.PredictCore(input);
        }
    }

    [Fact]
    public void Predict_NeverHandsTheLayersMoreThanOneBatch()
    {
        var network = new RowCountingNetwork(Flat(6,
            new DenseLayer<float>(5, new ReLUActivation<float>() as IActivationFunction<float>),
            new DenseLayer<float>(2, new IdentityActivation<float>() as IActivationFunction<float>)));
        var input = Values(3, Rows, 6);
        network.Predict(Values(4, 2, 6)); // the first prediction also validates the layer chain
        network.Batches.Clear();

        var batched = network.Predict(input);
        Assert.Equal(new[] { 32, 32, 6 }, network.Batches);

        network.Batches.Clear();
        var onePass = network.PredictAsOneBatch(input);
        Assert.Equal(new[] { Rows }, network.Batches);
        AssertClose(onePass, batched, 1e-5f);

        // A caller's own batch size is kept.
        network.Batches.Clear();
        network.PredictInBatches(input, 50);
        Assert.Equal(new[] { 50, 20 }, network.Batches);
    }

    [Fact]
    public void RowsThatCanInfluenceEachOther_KeepOnePass()
    {
        var input = Values(6, Rows, 8);

        // Attention over [rows, features] reads the rows as the tokens of one sequence.
        var attention = new NeuralNetwork<float>(Flat(8,
            new MultiHeadAttentionLayer<float>(2, 4),
            new DenseLayer<float>(2, new IdentityActivation<float>() as IActivationFunction<float>)));
        Assert.Null(attention.PredictionBatchRows(input));

        // The same dense layers without it are split.
        var dense = new NeuralNetwork<float>(Flat(8,
            new DenseLayer<float>(2, new IdentityActivation<float>() as IActivationFunction<float>)));
        Assert.Equal(NeuralNetworkBase<float>.DefaultPredictionBatchSize, dense.PredictionBatchRows(input));
        Assert.Null(dense.PredictionBatchRows(Values(8, 32, 8)));
    }

    /// <summary>
    /// The compiled prediction gives every row the answer it gets alone: from a plan, from a model that never uses one,
    /// and from a model whose plan a later batch proves wrong.
    /// </summary>
    [Theory]
    [InlineData(false, false)]
    [InlineData(true, true)]
    [InlineData(true, false)]
    public void CompiledPrediction_InBatches_EqualsRowByRow(bool readsValues, bool declaresIt)
    {
        var network = new RowScalingNetwork(readsValues, declaresIt);
        var input = Values(8, Rows, 6);
        var expected = RowByRow(network, input);
        var predictor = new CompiledNeuralPredictor<float>(network, JitCompilationConfig.Default);
        // A model that declares its choices keeps one pass, the others are split.
        Assert.Equal(declaresIt, network.PredictionBatchRows(input) is null);

        for (int repeat = 0; repeat < 2; repeat++)
        {
            var actual = predictor.Predict(new[] { input })[0];
            Assert.Equal(new[] { Rows, 2 }, actual.Shape.ToArray());
            for (int row = 0; row < Rows; row++)
                for (int column = 0; column < 2; column++)
                    Assert.Equal(expected[row][column], actual[row, column], 4);
        }

        // Only the model without choices of its own still has a plan.
        Assert.Equal(!readsValues, predictor.Export(example: null) is not null);
    }

    /// <summary>
    /// The longest row sets the length of the whole answer, so batches would come out at different lengths.
    /// </summary>
    [Fact]
    public void AnswerWhoseLengthDependsOnTheInput_EqualsRowByRow()
    {
        var network = new RepeatingNetwork();
        var input = new Tensor<float>(new[] { Rows, 2 });
        for (int row = 0; row < Rows; row++)
        {
            input[row, 0] = 1 + (row / 10); // how often the row's value is repeated
            input[row, 1] = row;
        }

        var expected = RowByRow(network, input);
        Assert.Equal(1, expected[0].Length);
        Assert.Equal(7, expected[Rows - 1].Length);
        var predictor = new CompiledNeuralPredictor<float>(network, JitCompilationConfig.Default);

        foreach (var actual in new[] { network.Predict(input), predictor.Predict(new[] { input })[0] })
        {
            Assert.Equal(new[] { Rows, 7 }, actual.Shape.ToArray());
            for (int row = 0; row < Rows; row++)
                for (int column = 0; column < 7; column++)
                    Assert.Equal(column < expected[row].Length ? expected[row][column] : 0f, actual[row, column]);
        }
    }

    /// <summary>Each batch's answer is copied into the whole one, so none may stay behind, also when a later batch fails.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void PredictBatches_ReleasesEveryBatchOutput(bool lastFails)
    {
        var outputs = new List<Tensor<float>>();
        Tensor<float> Predict(Tensor<float> batch)
        {
            if (lastFails && batch.Shape[0] < 32) throw new InvalidOperationException("the last batch");
            outputs.Add(batch.Clone());
            return outputs[outputs.Count - 1];
        }

        var input = Values(9, Rows, 4);
        if (lastFails)
            Assert.Throws<InvalidOperationException>(() => NeuralNetworkBase<float>.PredictBatches(input, 32, Predict));
        else
            AssertClose(input, NeuralNetworkBase<float>.PredictBatches(input, 32, Predict), 0f);

        Assert.Equal(lastFails ? 2 : 3, outputs.Count);
        Assert.All(outputs, output => Assert.True(IsDisposed(output)));
    }

    // Keeps what it answered, to see what became of it.
    private sealed class RemembersAnswers(NeuralNetworkArchitecture<float> architecture) : NeuralNetwork<float>(architecture)
    {
        internal readonly List<Tensor<float>> Answers = new();

        internal bool FailsOnTheLast;

        public override Tensor<float> Predict(Tensor<float> input)
        {
            if (FailsOnTheLast && input.Shape[0] < 32) throw new InvalidOperationException("the last batch");
            Answers.Add(input.Clone());
            return Answers[Answers.Count - 1];
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void PredictInBatches_ReleasesEveryBatchOutput(bool lastFails)
    {
        var network = new RemembersAnswers(Flat(6, new DenseLayer<float>(2, new IdentityActivation<float>() as IActivationFunction<float>)))
        {
            FailsOnTheLast = lastFails,
        };
        var input = Values(9, Rows, 6);
        Assert.False(network.ReleasesPredictResults);

        if (lastFails)
            Assert.Throws<InvalidOperationException>(() => network.PredictInBatches(input, 32));
        else
            AssertClose(input, network.PredictInBatches(input, 32), 0f);

        Assert.Equal(lastFails ? 2 : 3, network.Answers.Count);
        Assert.All(network.Answers, output => Assert.True(IsDisposed(output)));
    }

    private static bool IsDisposed(Tensor<float> tensor)
    {
        for (var type = tensor.GetType(); type is not null; type = type.BaseType)
            if (type.GetField("_disposed", BindingFlags.Instance | BindingFlags.NonPublic) is { } field)
                return Assert.IsType<bool>(field.GetValue(tensor));
        throw new InvalidOperationException("A tensor no longer records its disposal in a field named _disposed.");
    }

    // Splits by hand and predicts through Predict, as an override may.
    private sealed class OwnBatchesNetwork : NeuralNetwork<float>
    {
        internal int Calls;

        internal OwnBatchesNetwork() : base(Flat(6, new DenseLayer<float>(2, new IdentityActivation<float>() as IActivationFunction<float>))) { }

        public override Tensor<float> PredictInBatches(Tensor<float> input, int batchSize)
        {
            if (++Calls > 1) throw new InvalidOperationException("Predict split the input again.");
            return Predict(input);
        }
    }

    [Fact]
    public void AnOverrideOfPredictInBatches_MayCallPredict()
    {
        var network = new OwnBatchesNetwork();
        var input = Values(10, Rows, 6);

        AssertClose(network.PredictAsOneBatch(input).Clone(), network.Predict(input), 1e-5f);
        Assert.Equal(1, network.Calls);
    }

    private sealed class FailingTrainingNetwork : NeuralNetwork<float>
    {
        internal bool Fails;

        internal FailingTrainingNetwork() : base(Flat(6, new DenseLayer<float>(2, new IdentityActivation<float>() as IActivationFunction<float>))) { }

        public override Tensor<float> ForwardForTraining(Tensor<float> input)
            => Fails ? throw new InvalidOperationException("no memory") : base.ForwardForTraining(input);
    }

    /// <summary>Only a batch that trained shows that its size fits.</summary>
    [Fact]
    public void ATrainingStepThatFails_DoesNotRaiseThePredictionBatch()
    {
        var network = new FailingTrainingNetwork { Fails = true };
        var input = Values(11, Rows, 6);
        var batch = Values(12, 40, 6);
        var target = Values(13, 40, 2);

        Assert.ThrowsAny<Exception>(() => network.Train(batch, target));
        Assert.Equal(32, network.PredictionBatchRows(input));

        network.Fails = false;
        network.Train(batch, target);
        Assert.Equal(40, network.PredictionBatchRows(input));
    }

    private static TransformerArchitecture<float> SmallTransformer() => new(
        inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.SequenceClassification,
        numEncoderLayers: 1, numDecoderLayers: 0, numHeads: 2, modelDimension: 8, feedForwardDimension: 16,
        inputSize: 4, outputSize: 5, dropoutRate: 0.0, maxSequenceLength: 4, vocabularySize: 5,
        sequencePooling: SequencePoolingMode.MeanPool);

    // Its rows influence each other, which the layers do not show.
    private sealed class RowMixingTransformer : Transformer<float>
    {
        internal RowMixingTransformer() : base(SmallTransformer()) { }

        protected override Tensor<float> PredictEager(Tensor<float> input)
        {
            var output = base.PredictEager(input);
            return Engine.TensorMultiplyScalar(output, input.Shape[0]);
        }
    }

    [Fact]
    public void ATransformerWithAForwardOfItsOwn_KeepsOnePass()
    {
        var tokens = new Tensor<float>(new[] { Rows, 4 });
        for (int i = 0; i < tokens.Length; i++) tokens[i] = i % 5;

        Assert.Equal(32, new Transformer<float>(SmallTransformer()).PredictionBatchRows(tokens));
        Assert.Null(new RowMixingTransformer().PredictionBatchRows(tokens));
    }

    private static float[][] RowByRow(NeuralNetworkBase<float> network, Tensor<float> input)
    {
        var answers = new float[input.Shape[0]][];
        for (int row = 0; row < answers.Length; row++)
        {
            var single = new Tensor<float>(new[] { 1, input.Shape[1] });
            for (int i = 0; i < input.Shape[1]; i++) single[0, i] = input[row, i];
            answers[row] = network.Predict(single).ToArray();
        }

        return answers;
    }

    // Optionally scales each row by a factor read from its values, which a traced plan holds as a constant.
    private sealed class RowScalingNetwork : NeuralNetwork<float>
    {
        private readonly bool _readsValues, _declaresIt;

        internal RowScalingNetwork(bool readsValues, bool declaresIt)
            : base(Flat(6,
                new DenseLayer<float>(5, new ReLUActivation<float>() as IActivationFunction<float>),
                new DenseLayer<float>(2, new IdentityActivation<float>() as IActivationFunction<float>)))
            => (_readsValues, _declaresIt) = (readsValues, declaresIt);

        internal override bool ChoosesNextStepWhilePredicting => _declaresIt;

        private protected override bool RowsPredictIndependently(int sampleRank) => LayersKeepRowsApart(sampleRank);

        protected override Tensor<float> PredictCore(Tensor<float> input)
        {
            var output = base.PredictCore(input);
            if (!_readsValues) return output;
            var factors = new Tensor<float>(new[] { input.Shape[0], 2 });
            for (int row = 0; row < input.Shape[0]; row++) factors[row, 0] = factors[row, 1] = input[row, 0] > 0 ? 2 : -1;
            return Engine.TensorMultiply(output, factors);
        }
    }

    // Repeats each row's second value as often as its first says, padded to the longest row, as speech models do.
    private sealed class RepeatingNetwork : NeuralNetwork<float>
    {
        internal RepeatingNetwork()
            : base(Flat(2, new DenseLayer<float>(2, new IdentityActivation<float>() as IActivationFunction<float>))) { }

        internal override bool ChoosesNextStepWhilePredicting => true;

        private protected override bool RowsPredictIndependently(int sampleRank) => true;

        protected override Tensor<float> PredictCore(Tensor<float> input)
        {
            int longest = 0;
            for (int row = 0; row < input.Shape[0]; row++) longest = Math.Max(longest, (int)input[row, 0]);
            var output = new Tensor<float>(new[] { input.Shape[0], longest });
            for (int row = 0; row < input.Shape[0]; row++)
                for (int column = 0; column < (int)input[row, 0]; column++) output[row, column] = input[row, 1];
            return output;
        }
    }
}

/// <summary>
/// The scratch path answers from one buffer per layer, so a batch's answer must be kept before the next batch runs.
/// </summary>
/// <remarks>Serial: both switches are process-wide.</remarks>
[Collection("NonParallelIntegration")]
public sealed class PredictInBatchesWithScratchBuffersTests
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void EveryBatchKeepsItsOwnAnswer(bool compiledHelper)
    {
        var network = new NeuralNetwork<float>(new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression, inputSize: 3, outputSize: 2,
            layers: new List<ILayer<float>> { new FeedForwardLayer<float>(2) }) { RandomSeed = 5 });
        var input = new Tensor<float>(new[] { 64, 3 });
        for (int i = 0; i < input.Length; i++) input[i] = i;
        var expected = network.PredictAsOneBatch(input).ToArray();

        bool? gate = ForwardScratchGate.Override;
        bool arena = InferenceArenaSettings.Enabled;
        try
        {
            ForwardScratchGate.Override = true;
            InferenceArenaSettings.Enabled = false;
            var actual = compiledHelper
                ? NeuralNetworkBase<float>.PredictBatches(input, 32, network.PredictAsOneBatch)
                : network.PredictInBatches(input, 32);

            Assert.Equal(new[] { 64, 2 }, actual.Shape.ToArray());
            for (int i = 0; i < expected.Length; i++)
                Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-3f * (1 + Math.Abs(expected[i])), $"value {i}: {expected[i]} and {actual[i]}");
        }
        finally
        {
            ForwardScratchGate.Override = gate;
            InferenceArenaSettings.Enabled = arena;
        }
    }
}
