using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using AiDotNet.Diffusion.Conditioning;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.UnitTests.Diffusion.Conditioning;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Transformers;

/// <summary>
/// The diffusers references of tools/reference-data/diffusion_transformer_reference.py, each written as a published
/// transformer folder with double-precision weights.
/// </summary>
internal sealed class DiffusionTransformerReference : IDisposable
{
    private const double Tolerance = 1e-10;
    private static readonly Lazy<JObject> Cases = new(() =>
        JObject.Parse(File.ReadAllText(TextEncoderReference.FixturePath("diffusion_transformer_reference.json"))));

    private readonly string _root = Path.Combine(Path.GetTempPath(), "aidn_transformer_" + Guid.NewGuid().ToString("N"));
    private readonly JObject _case;

    public DiffusionTransformerReference(string name)
    {
        _case = TextEncoderReference.Required<JObject>(Cases.Value, name);
    }

    public double[] Output => TextEncoderReference.Values(_case, "output");
    /// <summary>FLUX.1 [dev]'s output at guidance scale 1.5 instead of 3.5.</summary>
    public double[] OutputAtOtherScale => TextEncoderReference.Values(_case, "output_at_scale_1_5");
    public double[] OutputAt300 => TextEncoderReference.Values(_case, "output_at_300");

    public Tensor<double> Input(string name)
    {
        var input = TextEncoderReference.Required<JObject>(TextEncoderReference.Required<JObject>(_case, "inputs"), name);
        return new Tensor<double>(TextEncoderReference.Values(input, "values"), TextEncoderReference.Values(input, "shape").Select(v => (int)v).ToArray());
    }

    /// <summary>
    /// Writes the tensors <paramref name="set"/> (state or gradients) as a checkpoint folder. <paramref name="rename"/> drops a
    /// tensor by returning null; <paramref name="change"/> edits a tensor's values.
    /// </summary>
    public PretrainedSource Checkpoint(string set = "state", Func<string, string?>? rename = null, Action<string, double[]>? change = null)
    {
        string directory = Path.Combine(_root, Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        var shapes = TextEncoderReference.Required<JObject>(_case, "shapes");
        var values = TextEncoderReference.Required<JObject>(_case, set);
        var header = new JObject();
        var tensors = new List<double[]>();
        long offset = 0;
        foreach (var property in values.Properties())
        {
            string? name = rename is null ? property.Name : rename(property.Name);
            if (name is null) continue;
            var data = TextEncoderReference.Values(values, property.Name);
            change?.Invoke(property.Name, data);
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
        using (var writer = new BinaryWriter(File.Create(Path.Combine(directory, "diffusion_pytorch_model.safetensors"))))
        {
            writer.Write((ulong)bytes.Length);
            writer.Write(bytes);
            foreach (var tensor in tensors)
                foreach (double value in tensor) writer.Write(value);
        }
        return PretrainedSource.Safetensors(directory);
    }

    /// <summary>
    /// The prediction, and one step of gradient descent on the mean squared error: the loss, every gradient and the loss after
    /// the step.
    /// </summary>
    /// <param name="create">Builds the network from a checkpoint.</param>
    /// <param name="predict">Runs the network on the reference's inputs, each sample at its own timestep.</param>
    /// <param name="extraParameters">How many tensors more this network has because the reference stores several as one.</param>
    public void CheckAgainst<TPredictor>(
        Func<PretrainedSource, TPredictor> create, Func<TPredictor, Tensor<double>> predict, int extraParameters = 0)
        where TPredictor : NoisePredictorBase<double>
    {
        var engine = AiDotNetEngine.Current;
        using var model = create(Checkpoint());
        Same(Output, predict(model), "output");

        var target = TextEncoderReference.Values(_case, "target");
        double learningRate = (double)TextEncoderReference.Required<JValue>(_case, "learning_rate");
        Tensor<double> Loss()
        {
            var output = predict(model);
            var difference = engine.TensorSubtract(output, new Tensor<double>(target, output.Shape.ToArray()));
            return engine.ReduceMean(engine.TensorMultiply(difference, difference), new[] { 0, 1, 2, 3 }, false);
        }

        // Loading the gradients like weights puts each where its parameter is, transposed the same way.
        using var gradientModel = create(Checkpoint("gradients"));
        var parameters = model.GetParameterChunks().ToArray();
        var expected = gradientModel.GetParameterChunks().ToArray();
        Assert.Equal(TextEncoderReference.Required<JObject>(_case, "gradients").Count + extraParameters, parameters.Length);
        Assert.Equal(parameters.Length, expected.Length);
        using (var tape = new GradientTape<double>())
        {
            var loss = Loss();
            Near((double)TextEncoderReference.Required<JValue>(_case, "loss"), loss[0], "loss");
            var gradients = tape.ComputeGradients(loss, sources: parameters);
            for (int p = 0; p < parameters.Length; p++)
            {
                if (!gradients.TryGetValue(parameters[p], out var gradient) || gradient is null)
                {
                    // The last block's text queries: the published network stores them and nothing reads their output.
                    Assert.All(expected[p].ToArray(), value => Assert.True(value == 0, $"parameter {p} has no gradient"));
                    continue;
                }
                Same(expected[p].ToArray(), gradient, $"gradient {p}");
                for (int i = 0; i < gradient.Length; i++) parameters[p][i] -= learningRate * gradient[i];
                engine.InvalidatePersistentTensor(parameters[p]);
            }
        }
        using (new NoGradScope<double>())
            Near((double)TextEncoderReference.Required<JValue>(_case, "loss_after"), Loss()[0], "loss after the step");
    }

    public static void Same(double[] expected, Tensor<double> actual, string what) => TextEncoderReference.Same(expected, actual, what, Tolerance);

    /// <summary>
    /// Requires that a batch whose images have different timesteps gives each image what it gets alone, and that each image reads
    /// its own timestep: exchanging the two changes both.
    /// </summary>
    public void CheckEachImageAlone(NoisePredictorBase<double> model)
    {
        Assert.True(model.SupportsBatchedTimeEmbedding);
        var sample = Input("sample");
        var text = Input("text");
        var pooled = _case["inputs"]?["pooled"] is null ? null : Input("pooled");
        var steps = Input("timesteps").ToArray();
        int batch = steps.Length;
        Assert.Equal(batch, steps.Distinct().Count());

        Tensor<double> Predict(Tensor<double> image, double[] timesteps, Tensor<double> states, Tensor<double>? pooledText)
        {
            if (pooledText is not null) PooledText<double>.Attach(states, pooledText);
            return model.PredictNoiseWithEmbedding(
                image, model.GetTimestepEmbedding(new Tensor<double>(timesteps, new[] { timesteps.Length })), states);
        }

        var together = Predict(sample, steps, text, pooled).ToArray();
        int width = together.Length / batch;
        var exchanged = Predict(sample, steps.AsEnumerable().Reverse().ToArray(), text, pooled).ToArray();
        for (int b = 0; b < batch; b++)
        {
            var image = together.Skip(b * width).Take(width).ToArray();
            Same(image, Predict(Row(sample, b), new[] { steps[b] }, Row(text, b), pooled is null ? null : Row(pooled, b)), $"image {b} alone");
            Assert.True(image.Zip(exchanged.Skip(b * width), (x, y) => Math.Abs(x - y)).Max() > 1e-6, $"image {b} ignores its timestep");
        }
    }

    private static Tensor<double> Row(Tensor<double> batch, int index)
    {
        var shape = batch.Shape.ToArray();
        int width = batch.Length / shape[0];
        shape[0] = 1;
        return new Tensor<double>(batch.ToArray().Skip(index * width).Take(width).ToArray(), shape);
    }

    private static void Near(double expected, double actual, string what) =>
        Assert.True(Math.Abs(expected - actual) < Tolerance, $"{what}: expected {expected:R}, got {actual:R}");

    public void Dispose()
    {
        if (Directory.Exists(_root)) Directory.Delete(_root, recursive: true);
    }
}
