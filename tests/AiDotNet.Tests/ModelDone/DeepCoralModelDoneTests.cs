using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.TransferLearning.DomainAdaptation;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.ModelDone;

/// <summary>
/// Deep CORAL against its paper's objective (Sun and Saenko 2016), differentiated by torch autograd in
/// tools/reference-data/deep_coral_reference.py, and through <c>AiModelBuilder</c>.
/// </summary>
[Trait("Category", "ModelDone")]
public class DeepCoralModelDoneTests
{
    private const string Fixture = "tests/AiDotNet.Tests/TransferLearning/ReferenceData/deep_coral_reference.json";

    [Fact(Timeout = 120000)]
    [Covers(typeof(DeepCoralClassifier<>), nameof(DeepCoralClassifier<double>.ComputeCoralLoss))]
    public async Task TrainingStep_MatchesThePapersObjective()
    {
        await Task.Yield();
        var f = Reference();
        var (x, y, target) = Data(f);
        var before = Values(f, "initial_weights");
        double rate = Number(f, "config", "learning_rate");

        var first = Trained(f, 1);
        var weights = Weights(first);
        // The momentum buffer starts empty, so the first update is exactly -rate * gradient, at each tensor's own rate.
        double last = Number(f, "config", "output_learning_rate_multiplier"), bias = Number(f, "config", "bias_learning_rate_multiplier");
        int hidden = (int)Number(f, "config", "hidden_units"), hiddenWeights = x.Columns * hidden, outputs = before.Length - hiddenWeights - hidden;
        int outputWeights = outputs * hidden / (hidden + 1);
        double Rate(int i) => rate * (i < hiddenWeights ? 1 : i < hiddenWeights + hidden ? bias : i < hiddenWeights + hidden + outputWeights ? last : last * bias);
        var gradients = before.Select((w, i) => (w - weights[i]) / Rate(i)).ToArray();
        double alignment = first.ComputeCoralLoss(x, target);
        double loss = CrossEntropy(first.PredictProbabilities(x), y) + Number(f, "config", "adaptation_weight") * alignment;

        var evidence = new ModelDoneEvidence(GetType(), typeof(DeepCoralClassifier<>), ModelDonePoint.TrainingStep, ModelReferenceKind.Paper, Fixture);
        evidence.Compare("gradients", Values(f, "first_gradients"), gradients);
        evidence.Compare("weights", Values(f, "weights_after_first_step"), weights);
        evidence.Compare("weights", Values(f, "weights_after_last_step"), Weights(Trained(f, (int)Number(f, "config", "max_iterations"))));
        evidence.Compare("loss", new[] { Number(f, "loss_after_first_step") }, new[] { loss });
        evidence.Compare("loss", new[] { Number(f, "coral_after_first_step") }, new[] { alignment });
        evidence.Complete();
    }

    [Fact(Timeout = 120000)]
    public async Task Probabilities_MatchThePapersNetwork()
    {
        await Task.Yield();
        var f = Reference();
        var (_, _, target) = Data(f);
        var probabilities = Trained(f, (int)Number(f, "config", "max_iterations")).PredictProbabilities(target);
        var evidence = new ModelDoneEvidence(GetType(), typeof(DeepCoralClassifier<>), ModelDonePoint.Output, ModelReferenceKind.Paper, Fixture);
        evidence.Compare("output", Flat(Rows(f, "target_probabilities")), Flat(probabilities));
        evidence.Complete();
    }

    /// <summary>The defaults are the authors' settings: the paper's, and their published configuration's where the paper is silent.</summary>
    [Fact(Timeout = 120000)]
    public async Task Defaults_AreTheAuthorsSettings()
    {
        await Task.Yield();
        var options = new DeepCoralClassifierOptions<double>();
        var official = Assert.IsType<JObject>(Token(Reference(), "official"));
        Assert.Equal(12, official.Count);
        foreach (var setting in official.Properties())
        {
            var option = typeof(DeepCoralClassifierOptions<double>).GetProperty(setting.Name);
            Assert.NotNull(option);
            Assert.Equal(setting.Value.Value<double>(), Convert.ToDouble(option.GetValue(options), System.Globalization.CultureInfo.InvariantCulture));
        }

        Assert.True(options.Epochs >= options.MaxIterations, "The default number of epochs must not end the training before the authors' iterations.");
    }

    [Fact(Timeout = 120000)]
    public async Task Weights_StartAsTheAuthorsState()
    {
        await Task.Yield();
        var (x, y, _) = Data(Reference());
        // Fit draws the weights, so one update at a rate too small to move them shows the start.
        IReadOnlyList<Tensor<double>> Start(int seed)
        {
            var model = new DeepCoralClassifier<double>(new DeepCoralClassifierOptions<double> { Seed = seed, MaxIterations = 1, LearningRate = 1e-300 });
            model.Train(x, y);
            return Tensors(model);
        }

        // The fixture stores each weight in the model's own layout.
        ModelDoneEvidence.Start(GetType(), typeof(DeepCoralClassifier<>), Fixture, Start,
            tags => Start(1).Zip(new[] { "hidden.weight", "hidden.bias", "output.weight", "output.bias" }, (weights, name) =>
                new Tensor<double>(tags(name) ?? throw new InvalidDataException($"The fixture does not state the start of {name}."),
                    weights.Shape.ToArray())).ToList());
    }

    [Fact(Timeout = 120000)]
    public async Task Builder_TrainsPredictsSavesLoadsAndClones()
    {
        await Task.Yield();
        var (x, y) = Blobs();
        var result = await Build(x, y);
        var evidence = new ModelDoneEvidence(GetType(), typeof(DeepCoralClassifier<>), ModelDonePoint.Builder);

        var predictions = result.Predict(x);
        int correct = Enumerable.Range(0, y.Length).Count(i => predictions[i] == y[i]);
        Assert.True(correct >= 0.9 * y.Length, $"Only {correct} of {y.Length} rows of three separate groups are classified correctly.");
        evidence.RequireIdentical("train", Weights(Model(result)), Weights(Model(await Build(x, y))));
        evidence.RequireIdentical("predict", Flat(Model(result).PredictProbabilities(x)), Flat(Model(result).PredictProbabilities(x)));
        evidence.RequireIdentical("predict", Values(Model(result).Predict(x)), Values(predictions));

        string path = Path.Combine(Path.GetTempPath(), $"deep-coral-{Guid.NewGuid():N}.model");
        AiModelResult<double, Matrix<double>, Vector<double>> loaded;
        try
        {
            using (ModelPersistenceGuard.InternalOperation())
            {
                result.SaveModel(path);
                loaded = AiModelResult<double, Matrix<double>, Vector<double>>.LoadModel(path, _ => new DeepCoralClassifier<double>());
            }
        }
        finally
        {
            File.Delete(path);
        }

        evidence.RequireIdentical("saveLoad", Values(predictions), Values(loaded.Predict(x)));
        evidence.RequireIdentical("saveLoad", Flat(Model(result).PredictProbabilities(x)), Flat(Model(loaded).PredictProbabilities(x)));

        var clone = Assert.IsType<AiModelResult<double, Matrix<double>, Vector<double>>>(result.Clone());
        evidence.RequireIdentical("clone", Values(predictions), Values(clone.Predict(x)));
        evidence.RequireIdentical("clone", Flat(Model(result).PredictProbabilities(x)), Flat(Model(clone).PredictProbabilities(x)));

        // Training again needs the options and the seed, not only the weights.
        var again = new[] { Model(result), Model(loaded), Model(clone) };
        foreach (var model in again) model.Train(x, y);
        evidence.RequireIdentical("trainAfterLoad", Weights(again[0]), Weights(again[1]));
        evidence.RequireIdentical("trainAfterLoad", Weights(again[0]), Weights(again[2]));
        evidence.Complete();
    }

    private static Task<AiModelResult<double, Matrix<double>, Vector<double>>> Build(Matrix<double> x, Vector<double> y) =>
        new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureDataLoader(DataLoaders.FromMatrixVector(x, y))
            .ConfigureModel(new DeepCoralClassifier<double>(new DeepCoralClassifierOptions<double>
            {
                Seed = 3, HiddenUnits = 8, Epochs = 40, BatchSize = 16, LearningRate = 0.05,
            }))
            .BuildAsync();

    private static DeepCoralClassifier<double> Model(AiModelResult<double, Matrix<double>, Vector<double>> result) =>
        Assert.IsType<DeepCoralClassifier<double>>(result.Model);

    /// <summary>The fixture's network after some full-batch steps from its initial weights.</summary>
    private static DeepCoralClassifier<double> Trained(JObject f, int steps)
    {
        var (x, y, target) = Data(f);
        var model = new DeepCoralClassifier<double>(new DeepCoralClassifierOptions<double>
        {
            Seed = (int)Number(f, "config", "seed"),
            HiddenUnits = (int)Number(f, "config", "hidden_units"),
            LearningRate = Number(f, "config", "learning_rate"),
            Momentum = Number(f, "config", "momentum"),
            WeightDecay = Number(f, "config", "weight_decay"),
            AdaptationWeight = Number(f, "config", "adaptation_weight"),
            MaxIterations = steps,
            BatchSize = (int)Number(f, "config", "batch_size"),
            HiddenDropoutRate = Number(f, "config", "hidden_dropout_rate"),
            HiddenInitialDeviation = Number(f, "config", "hidden_initial_deviation"),
            OutputInitialDeviation = Number(f, "config", "output_initial_deviation"),
            OutputLearningRateMultiplier = Number(f, "config", "output_learning_rate_multiplier"),
            BiasLearningRateMultiplier = Number(f, "config", "bias_learning_rate_multiplier"),
            LearningRateDecayFactor = Number(f, "config", "learning_rate_decay_factor"),
            LearningRateDecayInterval = (int)Number(f, "config", "learning_rate_decay_interval"),
        });
        model.TrainWithTargetDomain(x, y, target);
        return model;
    }

    /// <summary>Hidden weights, hidden biases, output weights and output biases, in the fixture's order.</summary>
    private static IReadOnlyList<Tensor<double>> Tensors(DeepCoralClassifier<double> model) =>
        new[] { "_hiddenWeights", "_hiddenBias", "_outputWeights", "_outputBias" }.Select(name =>
        {
            var field = typeof(DomainAdaptationClassifierBase<double>).GetField(name, BindingFlags.Instance | BindingFlags.NonPublic);
            return Assert.IsType<Tensor<double>>(field?.GetValue(model));
        }).ToList();

    private static double[] Weights(DeepCoralClassifier<double> model) => Tensors(model).SelectMany(t => t.ToArray()).ToArray();

    private static double CrossEntropy(Matrix<double> probabilities, Vector<double> labels) =>
        -Enumerable.Range(0, labels.Length).Average(i => Math.Log(probabilities[i, (int)labels[i]]));

    private static (Matrix<double> X, Vector<double> Y) Blobs()
    {
        var x = new Matrix<double>(60, 2);
        var y = new Vector<double>(60);
        for (int i = 0; i < 60; i++)
        {
            int label = i % 3;
            y[i] = label;
            x[i, 0] = (label == 1 ? 3.0 : 0.0) + 0.4 * Math.Sin(1.7 * i);
            x[i, 1] = (label == 2 ? 3.0 : 0.0) + 0.4 * Math.Cos(2.3 * i);
        }

        return (x, y);
    }

    private static JObject Reference()
    {
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            string path = Path.Combine(dir.FullName, Fixture.Replace('/', Path.DirectorySeparatorChar));
            if (File.Exists(path)) return JObject.Parse(File.ReadAllText(path));
        }

        throw new FileNotFoundException(Fixture);
    }

    private static (Matrix<double> X, Vector<double> Y, Matrix<double> Target) Data(JObject f) =>
        (Rows(f, "x"), new Vector<double>(Values(f, "labels")), Rows(f, "target"));

    private static JToken Token(JObject f, params string[] path)
    {
        JToken token = f;
        foreach (string name in path) token = token[name] ?? throw new InvalidDataException($"The fixture has no {string.Join(".", path)}.");
        return token;
    }

    private static double Number(JObject f, params string[] path) => Token(f, path).Value<double>();

    private static double[] Values(JObject f, string name) => Token(f, name).Select(v => v.Value<double>()).ToArray();

    private static double[] Values(Vector<double> vector) => Enumerable.Range(0, vector.Length).Select(i => vector[i]).ToArray();

    private static Matrix<double> Rows(JObject f, string name)
    {
        var rows = Token(f, name).Select(r => r.Select(v => v.Value<double>()).ToArray()).ToArray();
        var matrix = new Matrix<double>(rows.Length, rows[0].Length);
        for (int i = 0; i < rows.Length; i++)
            for (int j = 0; j < rows[i].Length; j++) matrix[i, j] = rows[i][j];
        return matrix;
    }

    private static IReadOnlyList<double> Flat(Matrix<double> matrix) =>
        Enumerable.Range(0, matrix.Rows).SelectMany(i => Enumerable.Range(0, matrix.Columns).Select(j => matrix[i, j])).ToArray();
}
