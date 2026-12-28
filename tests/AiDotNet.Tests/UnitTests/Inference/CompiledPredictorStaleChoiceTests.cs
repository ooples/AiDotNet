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

    // The padding mask and the box distances are read from the input's values, so a plan has to read them again.
    [Theory(Timeout = 300000)]
    [InlineData("LayoutLM", 0, false)]
    [InlineData("LayoutLMv2", 0, false)]
    [InlineData("LayoutLMv3", 1, false)]
    [InlineData("LayoutXLM", 1, false)]
    [InlineData("LayoutLM", 0, true)]
    [InlineData("LayoutLMv2", 0, true)]
    [InlineData("LayoutLMv3", 1, true)]
    [InlineData("LayoutXLM", 1, true)]
    public async Task LayoutModels_StayCompiled_ForOtherPaddingAndBoxes(string model, int padId, bool boxes)
    {
        await Task.Yield();
        using var network = Create(model);
        network.SetTrainingMode(false);
        var predictor = new CompiledNeuralPredictor<float>(network, JitCompilationConfig.Default);
        var rows = Enumerable.Range(0, 6).Select(padding => LayoutRows(padding + 1, padding, padId, boxes)).ToArray();
        var expected = rows.Select(row => network.Predict(row).ToArray()).ToArray();

        using var trace = new CompiledTrace();
        for (int k = 0; k < rows.Length; k++)
        {
            int compiled = predictor.CompiledPredictionCount;
            var answer = predictor.Predict(new[] { rows[k] })[0].ToArray();
            // The first two inputs may still be answered uncompiled, to check the plan. No warning says so when more are.
            if (k >= 2) Assert.Equal(compiled + 1, predictor.CompiledPredictionCount);
            Assert.Equal(expected[k].Length, answer.Length);
            for (int i = 0; i < answer.Length; i++) Assert.InRange(answer[i], expected[k][i] - 5e-5f, expected[k][i] + 5e-5f);
        }

        // Joined, so that a failure shows the whole reason.
        string uncompiled = string.Join("\n", trace.Lines.Where(line => line.Contains("JIT disabled for ") || line.Contains("JIT fallback for ")).Distinct());
        Assert.True(uncompiled.Length == 0, uncompiled);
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

    // The reversed input is refused, and the second input shares the value that the plan holds.
    [Fact]
    public void PlanWhoseReversedInputIsRefused_IsComparedWhereverAnInputDiffers()
        => AssertAnswersLikeTheNetwork(new ReadsRisingValues(values => values[0]),
            new[] { 1f, 2, 3, 4 }, new[] { 1f, 3, 4, 5 }, new[] { 1f, 4, 5, 6 }, new[] { 2f, 3, 4, 5 }, new[] { 3f, 4, 5, 6 });

    [Fact]
    public void ACheckedPositionDoesNotCoverAnotherValueAtThatPosition()
        => AssertAnswersLikeTheNetwork(new ReadsRisingValues(values => 1 + (values[0] - 1) * (values[0] - 2)),
            new[] { 1f, 2, 3, 10 }, new[] { 2f, 2, 3, 10 }, new[] { 3f, 2, 3, 10 });

    [Fact]
    public void AgreementOnAReversalAndOneNewRowDoesNotConfirmAllFutureRows()
    {
        // The first two rows and their reversals have the same sum. A borrowed
        // answer for the third must also go through the ordinary validation path.
        using var network = new ReadsItsInput();
        var predictor = new CompiledNeuralPredictor<float>(network, JitCompilationConfig.Default);
        foreach (var row in new[] { new[] { 1f, 2, 3, 4 }, new[] { 2f, 1, 4, 3 }, new[] { 3f, 2, 3, 4 } })
        {
            var input = new Tensor<float>(new[] { 1, 4 }, new Vector<float>(row));
            var expected = network.Predict(input).ToArray();
            predictor.PredictWithScopedOutput(input, answer =>
            {
                var actual = answer.ToArray();
                Assert.Equal(expected.Length, actual.Length);
                for (int i = 0; i < expected.Length; i++)
                    Assert.InRange(Math.Abs(expected[i] - actual[i]), 0f, 5e-5f);
            });
        }
    }

    // Each position alone leaves the value that the plan holds as it was; two together change it.
    [Fact]
    public void PlanWhoseReversedInputIsRefused_IsComparedForPositionsThatChangeTogether()
        => AssertAnswersLikeTheNetwork(new ReadsRisingValues(values => 1 + (values[0] - 1) * (values[1] - 2)),
            new[] { 1f, 2, 3, 10 }, new[] { 2f, 2, 3, 10 }, new[] { 1f, 3, 3, 10 }, new[] { 1f, 2, 4, 10 }, new[] { 1f, 2, 3, 11 },
            new[] { 2f, 3, 3, 10 }, new[] { 3f, 4, 5, 11 });

    private static void AssertAnswersLikeTheNetwork(NeuralNetworkBase<float> created, params float[][] rows)
    {
        using var network = created;
        var predictor = new CompiledNeuralPredictor<float>(network, JitCompilationConfig.Default);
        foreach (var row in rows)
        {
            var input = new Tensor<float>(new[] { 1, 4 }, new Vector<float>(row));
            var expected = network.Predict(input).ToArray();
            var answer = predictor.Predict(new[] { input })[0].ToArray();
            for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], answer[i], 4);
        }
    }

    [Fact]
    public void LargeOutputsCannotHideErrorsInSmallerAnswers()
    {
        static Tensor<float> Pair(float value) =>
            new Tensor<float>(new[] { 1, 2 }, new Vector<float>(new[] { 1e6f, value }));

        Assert.False(CompiledNeuralPredictor<float>.Agrees(Pair(9f), Pair(1f)));
        Assert.False(CompiledNeuralPredictor<float>.Agrees(Pair(1e-8f), Pair(0f)));
        Assert.False(CompiledNeuralPredictor<float>.Agrees(Pair(float.NaN), Pair(float.NaN)));
        Assert.True(CompiledNeuralPredictor<float>.Agrees(Pair(1.000001f), Pair(1f)));
    }

    [Fact]
    public void OrdinaryNetwork_KeepsItsPlanAndOnlyRechecksChangedRows()
    {
        using var network = new CountsItsForwards();
        var predictor = new CompiledNeuralPredictor<float>(network, JitCompilationConfig.Default);
        var expected = Enumerable.Range(1, 8).Select(seed => network.Predict(Row(seed)).ToArray()).ToArray();

        predictor.Predict(new[] { Row(1) });
        predictor.Predict(new[] { Row(1) });
        int traced = network.Forwards;
        predictor.Predict(new[] { Row(2) });
        Assert.Equal(traced + 1, network.Forwards);
        predictor.Predict(new[] { Row(2) });
        Assert.Equal(traced + 1, network.Forwards);

        for (int seed = 1; seed <= 8; seed++)
        {
            var answer = predictor.Predict(new[] { Row(seed) })[0].ToArray();
            for (int i = 0; i < answer.Length; i++) Assert.Equal(expected[seed - 1][i], answer[i], 4);
        }

        Assert.Equal(traced + 1 + expected.Length, network.Forwards);
        Assert.NotNull(predictor.Export(example: null));
    }

    // MemFlow runs its batch normalizations through fields of its own. Folded into the convolutions before them, they
    // would be applied twice.
    [Fact(Timeout = 300000)]
    public async Task NetworkWithItsOwnForward_KeepsItsAnswers_WhenOptimizedForInference()
    {
        await Task.Yield();
        using var network = Create("MemFlow");
        network.SetTrainingMode(false);
        var random = new Random(1);
        var frames = new Tensor<float>(new[] { 1, 6, 64, 64 },
            new Vector<float>(Enumerable.Range(0, 6 * 64 * 64).Select(_ => (float)random.NextDouble()).ToArray()));
        network.Predict(frames);
        var norms = network.Layers.OfType<AiDotNet.NeuralNetworks.Layers.BatchNormalizationLayer<float>>().ToArray();
        Assert.NotEmpty(norms);
        foreach (var norm in norms) norm.GetGamma().Fill(1.5f);
        var expected = network.Predict(frames).ToArray();

        var (optimized, _) = new InferenceOptimizer<float>().OptimizeForInference(network);
        var answer = optimized.Predict(frames).ToArray();
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], answer[i], 4);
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

    // Sixteen tokens, the last `padding` of them pad tokens; with boxes, rows of (id, x0, y0, x1, y1).
    private static Tensor<float> LayoutRows(int seed, int padding, int padId, bool boxes)
    {
        var random = new Random(seed);
        int width = boxes ? 5 : 1;
        var values = new float[16 * width];
        for (int t = 0; t < 16; t++)
        {
            bool pad = t >= 16 - padding;
            values[t * width] = pad ? padId : random.Next(2, 100);
            for (int edge = 1; edge < width && !pad; edge++) values[t * width + edge] = random.Next(0, 400) + (edge > 2 ? 400 : 0);
        }

        return new Tensor<float>(boxes ? new[] { 16, 5 } : new[] { 16 }, new Vector<float>(values));
    }

    private sealed class CompiledTrace : System.Diagnostics.TraceListener
    {
        internal CompiledTrace() => System.Diagnostics.Trace.Listeners.Add(this);

        internal System.Collections.Concurrent.ConcurrentQueue<string> Lines { get; } = new();

        public override void Write(string? message) { }

        // Other tests predict at the same time; this one stays on its thread.
        public override void WriteLine(string? message)
        {
            if (Environment.CurrentManagedThreadId == _thread) Lines.Enqueue(message ?? string.Empty);
        }

        private readonly int _thread = Environment.CurrentManagedThreadId;

        protected override void Dispose(bool disposing)
        {
            System.Diagnostics.Trace.Listeners.Remove(this);
            base.Dispose(disposing);
        }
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

    // Takes rising values only, as a box takes its left edge before its right one.
    private sealed class ReadsRisingValues : FeedForwardNeuralNetwork<float>
    {
        private readonly Func<float[], float> _scale;

        internal ReadsRisingValues(Func<float[], float> scale) : base(Architecture()) => _scale = scale;

        protected override Tensor<float> PredictCore(Tensor<float> input)
        {
            var values = input.ToArray();
            if (values[0] > values[3]) throw new InputContractViolationException("The values must rise.");
            return Engine.TensorMultiplyScalar(base.PredictCore(input), _scale(values));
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
