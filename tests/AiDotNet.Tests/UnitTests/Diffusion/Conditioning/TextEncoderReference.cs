using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using AiDotNet.Diffusion.Conditioning;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tokenization.Algorithms;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;
using AiDotNet.Tokenization.Vocabulary;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Conditioning;

/// <summary>
/// The Hugging Face references of tools/reference-data/text_conditioner_reference.py, each written as a published
/// checkpoint: a directory with config.json and a double-precision model.safetensors.
/// </summary>
internal sealed class TextEncoderReference : IDisposable
{
    private const double Tolerance = 1e-10;
    private static readonly Lazy<JObject> Cases = new(() => JObject.Parse(File.ReadAllText(FixturePath("text_conditioner_reference.json"))));
    private static readonly Lazy<JObject> DecoderCases = new(() => JObject.Parse(File.ReadAllText(FixturePath("language_decoder_reference.json"))));
    private static readonly Lazy<JObject> VideoCases = new(() => JObject.Parse(File.ReadAllText(FixturePath("videollama2_reference.json"))));
    private readonly string _root = Path.Combine(Path.GetTempPath(), "aidn_text_encoder_" + Guid.NewGuid().ToString("N"));

    public TextEncoderReference(string name)
    {
        Case = DecoderCases.Value[name] as JObject ?? VideoCases.Value[name] as JObject ?? Required<JObject>(Cases.Value, name);
        var shape = Values(Case, "shape").Select(v => (int)v).ToArray();
        Ids = new Tensor<double>(shape, new Vector<double>(Values(Case, "ids")));
        Mask = new Tensor<double>(shape, new Vector<double>(Values(Case, "mask")));
    }

    public JObject Case { get; }
    public Tensor<double> Ids { get; }
    public Tensor<double> Mask { get; }

    public static string FixturePath(string name)
    {
        string relative = Path.Combine("NeuralNetworks", "ReferenceData", name);
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        if (File.Exists(path)) return path;
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
        return Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
    }

    /// <summary>Sixteen tokens, the fixtures' vocabulary.</summary>
    public static ITokenizer Tokenizer()
    {
        var words = new[] { "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "a", "cat", "dog", "on", "the", "mat", "sun", "sea", "red", "blue", "sky" };
        return new WordPieceTokenizer(
            new Vocabulary(words.Select((word, id) => (word, id)).ToDictionary(p => p.word, p => p.id), "[UNK]"), SpecialTokens.Bert());
    }

    /// <summary>A reference that combines several of the models.</summary>
    public static JObject Combination(string name) => Required<JObject>(Cases.Value, name);

    public static T Required<T>(JObject parent, string name) where T : JToken =>
        parent[name] as T ?? throw new InvalidDataException($"The fixture has no '{name}'.");

    public static double[] Values(JObject parent, string name) => Required<JArray>(parent, name).Select(v => (double)v).ToArray();

    /// <summary>Writes the tensors <paramref name="set"/> (state, gradients or updated) as a checkpoint directory.</summary>
    public PretrainedSource Checkpoint(string set = "state", Func<string, string?>? rename = null, Action<JObject>? config = null)
    {
        string directory = Path.Combine(_root, Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        var json = (JObject)Required<JObject>(Case, "config").DeepClone();
        config?.Invoke(json);
        File.WriteAllText(Path.Combine(directory, "config.json"), json.ToString());

        var shapes = Required<JObject>(Case, "shapes");
        var header = new JObject();
        var tensors = new List<double[]>();
        long offset = 0;
        var values = Required<JObject>(Case, set);
        foreach (var property in values.Properties())
        {
            string? name = rename is null ? property.Name : rename(property.Name);
            if (name is null) continue;
            var data = Values(values, property.Name);
            header[name] = new JObject
            {
                ["dtype"] = "F64",
                ["shape"] = shapes[property.Name],
                ["data_offsets"] = new JArray(offset, offset + 8L * data.Length),
            };
            offset += 8L * data.Length;
            tensors.Add(data);
        }
        string text = header.ToString(Formatting.None);
        var bytes = System.Text.Encoding.UTF8.GetBytes(text.PadRight((text.Length + 7) / 8 * 8));
        using (var writer = new BinaryWriter(File.Create(Path.Combine(directory, "model.safetensors"))))
        {
            writer.Write((ulong)bytes.Length);
            writer.Write(bytes);
            foreach (var tensor in tensors)
                foreach (double value in tensor) writer.Write(value);
        }
        return PretrainedSource.Safetensors(directory);
    }

    public static void Same(double[] expected, Tensor<double> actual, string what, double tolerance = Tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        var values = actual.ToArray();
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - values[i]) < tolerance, $"{what}[{i}]: expected {expected[i]:R}, got {values[i]:R}");
    }

    /// <summary>Every trainable tensor once, in the model's order; the pooling head is outside its layer list.</summary>
    private static List<Tensor<double>> Parameters(NeuralNetworkBase<double> model)
    {
        var result = new List<Tensor<double>>();
        foreach (var tensor in AiDotNet.Training.TapeTrainingStep<double>.CollectParameters(
            CopyOnWriteCloneHelper.CollectTrainableLayers<double>(model).OfType<ILayer<double>>()))
            if (!result.Any(seen => ReferenceEquals(seen, tensor))) result.Add(tensor);
        return result;
    }

    /// <summary>
    /// The outputs without and with a mask, the pooled output, and one SGD step: loss, gradients, updated weights and the
    /// loss after it, all against the reference.
    /// </summary>
    public void CheckAgainst<TModel>(Func<PretrainedSource, TModel> create) where TModel : TextConditioningBase<double>
    {
        var engine = AiDotNetEngine.Current;
        var model = create(Checkpoint());
        Same(Values(Case, "output"), model.EncodeText(Ids), "output");
        Same(Values(Case, "output"), model.Encode(Ids), "compiled output");
        var masked = model.EncodeText(Ids, Mask);
        if (IsDecoder)
        {
            // A decoder's output at padding is never read, and the fixture holds zeros there.
            masked = engine.TensorMultiply(masked, engine.Reshape(Mask, new[] { Mask.Shape[0], Mask.Shape[1], 1 }));
        }
        Same(Values(Case, "masked"), masked, "masked output");
        bool pools = Case["pooled"] is not null;
        if (pools) Same(Values(Case, "pooled"), model.GetPooledEmbedding(model.EncodeText(Ids)), "pooled");

        CheckStep(source => create(source), model, () => model.EncodeText(Ids), pools ? output => model.GetPooledEmbedding(output) : null);
    }

    private bool IsDecoder => ReferenceEquals(Case.Root, DecoderCases.Value);

    /// <summary>One SGD step on the reference's loss: the loss, every gradient, every updated weight and the loss after.</summary>
    public void CheckStep(Func<PretrainedSource, NeuralNetworkBase<double>> create, NeuralNetworkBase<double> model,
        Func<Tensor<double>> forward, Func<Tensor<double>, Tensor<double>>? pool)
    {
        var engine = AiDotNetEngine.Current;
        var target = Values(Case, "target");
        Tensor<double> Loss()
        {
            var output = forward();
            var difference = engine.TensorSubtract(output, new Tensor<double>(output._shape, new Vector<double>(target)));
            var loss = engine.ReduceMean(engine.TensorMultiply(difference, difference), new[] { 0, 1, 2 }, false);
            if (pool is null) return loss;
            var pooled = pool(output);
            return engine.TensorAdd(loss, engine.ReduceMean(engine.TensorMultiply(pooled, pooled), new[] { 0, 1 }, false));
        }

        var parameters = Parameters(model);
        var expectedGradients = Parameters(create(Checkpoint("gradients")));
        var expectedWeights = Parameters(create(Checkpoint("updated")));
        // ChatGLM stores q, k and v in one tensor, and the gate with the value path in another.
        var stored = Required<JObject>(Case, "gradients");
        int split = stored.Properties().Sum(p => p.Name.Contains("query_key_value") ? 2 : p.Name.Contains("dense_h_to_4h") ? 1 : 0);
        Assert.Equal(stored.Count + split, parameters.Count);
        // Loading a Gemma norm adds one to what is stored, here to its gradient.
        bool normAddsOne = (string?)Required<JObject>(Case, "config")["model_type"] == "gemma";
        Assert.Equal(parameters.Count, expectedGradients.Count);
        using (var tape = new GradientTape<double>())
        {
            var loss = Loss();
            var gradients = tape.ComputeGradients(loss, sources: parameters);
            Assert.True(Math.Abs((double)Required<JValue>(Case, "loss") - loss[0]) < Tolerance, $"loss {loss[0]:R}");
            for (int p = 0; p < parameters.Count; p++)
            {
                Assert.True(gradients.TryGetValue(parameters[p], out var gradient), $"parameter {p} has no gradient");
                if (gradient is null) continue;
                double offset = normAddsOne && parameters[p].Rank == 1 ? 1.0 : 0.0;
                Same(expectedGradients[p].ToArray().Select(v => v - offset).ToArray(), gradient, $"gradient {p}");
                for (int i = 0; i < gradient.Length; i++) parameters[p][i] -= 0.05 * gradient[i];
                engine.InvalidatePersistentTensor(parameters[p]);
                Same(expectedWeights[p].ToArray(), parameters[p], $"updated weight {p}");
            }
        }
        using (new NoGradScope<double>())
            Assert.True(Math.Abs((double)Required<JValue>(Case, "loss_after") - Loss()[0]) < Tolerance, "loss after the step");
    }

    public void Dispose()
    {
        if (Directory.Exists(_root)) Directory.Delete(_root, recursive: true);
    }
}
