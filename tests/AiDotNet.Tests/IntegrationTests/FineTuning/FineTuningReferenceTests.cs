using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.FineTuning;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.FineTuning;

/// <summary>
/// Compares the fine-tuning losses, their gradients and two whole DPO updates with PyTorch
/// (tools/reference-data/fine_tuning_reference.py).
/// </summary>
public class FineTuningReferenceTests
{
    private const int Vocabulary = 5, Length = 6;

    private static readonly Lazy<JsonElement> Data = new(() => JsonDocument.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "IntegrationTests", "FineTuning", "ReferenceData", "fine_tuning_reference.json"))).RootElement.Clone());

    [Theory(Timeout = 60000)]
    [InlineData("SFT")]
    [InlineData("DPO")]
    [InlineData("RDPO")]
    [InlineData("IPO")]
    [InlineData("SimPO")]
    [InlineData("CPO")]
    [InlineData("ORPO")]
    [InlineData("RSO")]
    [InlineData("SPIN")]
    [InlineData("KTO")]
    [InlineData("PRO")]
    [InlineData("RRHF")]
    public async Task LossAndGradient_MatchPyTorch(string method)
    {
        await Task.Yield();
        var c = Data.Value.GetProperty("cases").GetProperty(method);
        var reference = Values(c.GetProperty("reference"));
        int next = 0;
        var examples = c.GetProperty("questions").EnumerateArray().Zip(c.GetProperty("answers").EnumerateArray(), (question, answers) =>
        {
            var example = new AnswerExample<double>(Tokens(question), answers.EnumerateArray().Select(Tokens).ToArray());
            example.Reference = example.Answers.Select(_ => reference[next++]).ToArray();
            return example;
        }).ToArray();
        if (method == "KTO") examples[1].Desirable = examples[3].Desirable = false;

        // Everything else is the method's default.
        var type = (FineTuningMethodType)Enum.Parse(typeof(FineTuningMethodType), method);
        var options = new FineTuningOptions<double> { MethodType = type, LabelSmoothing = method == "DPO" ? 0.1 : method == "RDPO" ? 0.2 : 0 };
        var instance = FineTuningMethodsTrainTests.Create(options);
        var loss = instance.GetType().GetMethod("Loss", BindingFlags.Instance | BindingFlags.NonPublic) ?? throw new MissingMethodException("Loss");
        var model = Model();
        var batch = Batch(model, examples);
        AssertLoss(c, Logits(c), logits => (Tensor<double>)(loss.Invoke(instance, new object[] { new ExampleScores<double>(model.Score(logits, batch), examples) })
            ?? throw new InvalidOperationException("No loss.")));
    }

    [Fact(Timeout = 60000)]
    public async Task ReinforcementLosses_MatchPyTorch()
    {
        await Task.Yield();
        var c = Data.Value.GetProperty("rl");
        var pairs = Data.Value.GetProperty("cases").GetProperty("DPO");
        var examples = pairs.GetProperty("questions").EnumerateArray().Zip(pairs.GetProperty("answers").EnumerateArray(),
            (question, answers) => new AnswerExample<double>(Tokens(question), answers.EnumerateArray().Select(Tokens).ToArray())).ToArray();
        var model = Model();
        var batch = Batch(model, examples);
        var scores = Values(c.GetProperty("scores"));
        var normalized = new[] { scores.Take(2), scores.Skip(2) }.SelectMany(group => FineTuningObjectives<double>.Advantages(group.ToArray())).ToArray();
        AssertClose(Values(c.GetProperty("normalized")), normalized, "advantages of a group");

        Tensor<double> old = Table(c, "old"), start = Table(c, "start"), advantages = Table(c, "advantages");
        AssertLoss(c.GetProperty("grpo"), Logits(c), logits =>
            FineTuningObjectives<double>.GroupRelative(model.Score(logits, batch), old, start, normalized, 0.2, 0.04));
        AssertLoss(c.GetProperty("ppo"), Logits(c), logits =>
            FineTuningObjectives<double>.ClippedPolicy(model.Score(logits, batch), old, advantages, 0.2));
        AssertLoss(c.GetProperty("critic"), Table(c.GetProperty("critic"), "predicted"), values =>
            FineTuningObjectives<double>.ClippedValue(values, Table(c, "values"), Table(c, "returns"), batch, 0.2));

        var ppo = new ReinforcementLearningHumanFeedback<double, Tensor<double>, Tensor<double>>(new FineTuningOptions<double>());
        var estimate = ppo.GetType().GetMethod("Estimate", BindingFlags.Instance | BindingFlags.NonPublic) ?? throw new MissingMethodException("Estimate");
        var ratio = old.ToArray().Zip(start.ToArray(), (a, b) => a - b).ToArray();
        var (returns, estimated) = ((Tensor<double>, Tensor<double>))(estimate.Invoke(ppo, new object[] { scores, ratio, Table(c, "values").ToArray(), batch })
            ?? throw new InvalidOperationException("No estimate."));
        AssertClose(Table(c, "returns").ToArray(), returns.ToArray(), "returns");
        AssertClose(advantages.ToArray(), estimated.ToArray(), "advantages");
    }

    [Theory(Timeout = 60000)]
    [InlineData(1)]
    [InlineData(2)]   // two batches of two questions for each update: the same gradient
    public async Task TwoUpdates_MatchPyTorch(int accumulate)
    {
        var c = Data.Value.GetProperty("step");
        var network = new FeedForwardNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.MultiClassClassification, NetworkComplexity.Simple, inputSize: 4, outputSize: 3,
            layers: new List<ILayer<double>> { new DenseLayer<double>(3) }));
        var x = c.GetProperty("inputs").EnumerateArray().Select(row => new Tensor<double>(Values(row), new[] { 4 })).ToArray();
        network.Predict(new Tensor<double>(x[0].ToArray(), new[] { 1, 4 }));   // creates the weights
        network.SetParameters(new Vector<double>(Weights(c, "weight", "bias")));
        var data = new FineTuningData<double, Tensor<double>, Tensor<double>> { Inputs = x, ChosenOutputs = Classes(c, "chosen"), RejectedOutputs = Classes(c, "rejected") };

        var tuned = await new DirectPreferenceOptimization<double, Tensor<double>, Tensor<double>>(new FineTuningOptions<double>
        {
            LearningRate = 0.01, Epochs = 2, BatchSize = 4 / accumulate, GradientAccumulationSteps = accumulate, WarmupRatio = 0, Seed = 1,
        }).FineTuneAsync(network, data);

        AssertClose(Weights(c, "weight_after", "bias_after"), tuned.GetParameters().ToArray(), "weights after two updates");
    }

    private static AnswerModel<double> Model() => AnswerModel<double>.Create(
        FineTuningMethodsTrainTests.LanguageModel(Vocabulary), new Tensor<double>(new[] { 1.0, 2.0 }, new[] { 2 }), "test", Length);

    private static AnswerBatch<double> Batch(AnswerModel<double> model, AnswerExample<double>[] examples) => model.Prepare(
        examples.SelectMany(example => example.Answers.Select(_ => example.Question)).ToArray(), examples.SelectMany(example => example.Answers).ToArray());

    private static void AssertLoss(JsonElement expected, Tensor<double> source, Func<Tensor<double>, Tensor<double>> loss)
    {
        using var tape = new GradientTape<double>();
        var value = loss(source);
        var gradient = tape.ComputeGradients(value, sources: new[] { source })[source];
        AssertClose(new[] { expected.GetProperty("loss").GetDouble() }, value.ToArray(), "loss");
        AssertClose(Values(expected.GetProperty("gradient")), gradient.ToArray(), "gradient");
    }

    private static void AssertClose(double[] expected, double[] actual, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        double largest = expected.Zip(actual, (a, b) => Math.Abs(a - b)).Max();
        Assert.True(largest < 1e-9, $"{what}: largest difference {largest:R}");
    }

    private static Tensor<double> Logits(JsonElement c)
    {
        var values = Values(c.GetProperty("logits"));
        return new Tensor<double>(values, new[] { values.Length / (Length * Vocabulary), Length, Vocabulary });
    }

    private static Tensor<double> Table(JsonElement c, string name) => new(Values(c.GetProperty(name)), new[] { c.GetProperty(name).GetArrayLength(), Length });

    private static Tensor<double> Tokens(JsonElement ids) => new(Values(ids), new[] { ids.GetArrayLength() });

    private static Tensor<double>[] Classes(JsonElement c, string name) =>
        Values(c.GetProperty(name)).Select(label => new Tensor<double>(new[] { label }, new[] { 1 })).ToArray();

    private static double[] Weights(JsonElement c, string weight, string bias) => Values(c.GetProperty(weight)).Concat(Values(c.GetProperty(bias))).ToArray();

    private static double[] Values(JsonElement e) => e.ValueKind == JsonValueKind.Array ? e.EnumerateArray().SelectMany(Values).ToArray() : new[] { e.GetDouble() };
}
