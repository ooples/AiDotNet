using System;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.Configuration;
using AiDotNet.Enums;
using AiDotNet.Inference;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Inference;

/// <summary>
/// A compiled plan repeats the operations of the input it was traced on. A model that picks its next token from computed
/// values must therefore predict uncompiled, and a plan that answers a new input wrongly must be dropped.
/// </summary>
public class CompiledPredictorStaleChoiceTests
{
    [Theory(Timeout = 300000)]
    [InlineData("CosyVoice")]
    [InlineData("CosyVoiceClone")]
    [InlineData("CosyVoice2")]
    [InlineData("CosyVoice3")]
    [InlineData("Chatterbox")]
    public async Task SpeechFromChosenTokens_MatchesNormalPrediction(string model)
    {
        await Task.Yield();
        using var network = Create(model);
        network.SetTrainingMode(false);
        var predictor = new CompiledNeuralPredictor<float>(network, JitCompilationConfig.Default);

        for (int seed = 1; seed <= 4; seed++)
        {
            var text = Text(seed);
            var expected = network.Predict(text).ToArray();
            Assert.Equal(expected, predictor.Predict(new[] { text })[0].ToArray());
        }

        Assert.True(network.ChoosesNextStepWhilePredicting);
        Assert.Null(predictor.Export(example: null));
    }

    [Fact]
    public void PlanThatOnlyAgreesOnTheReversedInput_IsDropped()
    {
        using var network = new ReadsItsInput();
        var predictor = new CompiledNeuralPredictor<float>(network, JitCompilationConfig.Default);

        for (int seed = 1; seed <= 4; seed++)
        {
            var input = Row(seed);
            var expected = network.Predict(input).ToArray();
            var answer = predictor.Predict(new[] { input })[0].ToArray();
            for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], answer[i], 4);
        }

        Assert.Null(predictor.Export(example: null));
    }

    [Fact]
    public void OrdinaryNetwork_KeepsItsPlan_ForOneExtraPrediction()
    {
        using var network = new CountsItsForwards();
        var predictor = new CompiledNeuralPredictor<float>(network, JitCompilationConfig.Default);
        var expected = Enumerable.Range(1, 8).Select(seed => network.Predict(Row(seed)).ToArray()).ToArray();

        predictor.Predict(new[] { Row(1) });
        predictor.Predict(new[] { Row(1) });
        int traced = network.Forwards;
        predictor.Predict(new[] { Row(2) });
        Assert.Equal(traced + 1, network.Forwards);

        for (int seed = 1; seed <= 8; seed++)
        {
            var answer = predictor.Predict(new[] { Row(seed) })[0].ToArray();
            for (int i = 0; i < answer.Length; i++) Assert.Equal(expected[seed - 1][i], answer[i], 4);
        }

        Assert.Equal(traced + 1, network.Forwards);
        Assert.NotNull(predictor.Export(example: null));
    }

    // The small network of the model's own generated family test.
    private static NeuralNetworkBase<float> Create(string model)
    {
        var fixture = typeof(CompiledPredictorStaleChoiceTests).Assembly.GetTypes()
            .Single(type => type.Name == model + "Tests" && type.Namespace?.Contains("ModelFamilyTests") == true && !type.IsAbstract);
        var create = fixture.GetMethod("CreateNetwork", BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public)
            ?? throw new MissingMethodException(fixture.Name, "CreateNetwork");
        return Assert.IsAssignableFrom<NeuralNetworkBase<float>>(create.Invoke(Activator.CreateInstance(fixture), null));
    }

    private static Tensor<float> Text(int seed)
    {
        var random = new Random(seed);
        return new Tensor<float>(new[] { 8 }, new Vector<float>(Enumerable.Range(0, 8).Select(_ => (float)random.Next(1, 14)).ToArray()));
    }

    private static Tensor<float> Row(int seed)
    {
        var random = new Random(seed);
        return new Tensor<float>(new[] { 1, 4 }, new Vector<float>(Enumerable.Range(0, 4).Select(_ => (float)random.NextDouble()).ToArray()));
    }

    private static NeuralNetworkArchitecture<float> Architecture() => new(
        InputType.OneDimensional, NeuralNetworkTaskType.Regression, NetworkComplexity.Simple, inputSize: 4, outputSize: 2);

    // Reversing a row keeps its sum, so the check on the reversed input cannot see that the plan holds the first sum.
    private sealed class ReadsItsInput : FeedForwardNeuralNetwork<float>
    {
        internal ReadsItsInput() : base(Architecture()) { }

        protected override Tensor<float> PredictCore(Tensor<float> input)
        {
            float sum = (float)Math.Round(input.ToArray().Sum(value => (double)value), 4);
            return Engine.TensorMultiplyScalar(base.PredictCore(input), 1 + sum);
        }
    }

    private sealed class CountsItsForwards : FeedForwardNeuralNetwork<float>
    {
        internal CountsItsForwards() : base(Architecture()) { }

        internal int Forwards { get; private set; }

        protected override Tensor<float> PredictCore(Tensor<float> input)
        {
            Forwards++;
            return base.PredictCore(input);
        }
    }
}
