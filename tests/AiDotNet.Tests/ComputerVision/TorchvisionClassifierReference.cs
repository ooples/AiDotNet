using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using AiDotNet.Enums;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// Compares an image classifier with torchvision's (tools/reference-data/torchvision_classifiers_reference.py). The full
/// networks are too large to store, so both sides fill the weights and images from the same hash of name and index.
/// </summary>
internal static class TorchvisionClassifierReference
{
    internal const int Classes = 10;
    internal const int Size = 64;

    internal static JsonElement Load(string name = "torchvision_classifiers_reference.json") => SegmentationReferenceData.Load(name).Root;

    internal static NeuralNetworkArchitecture<T> Architecture<T>(int size = Size, int classes = Classes) =>
        new(inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: size, inputWidth: size, inputDepth: 3, outputSize: classes);

    // The generator's uniform().
    internal static double Uniform(uint seed, long index)
    {
        uint h = unchecked((uint)index * 2654435761u + seed);
        h = unchecked((h ^ (h >> 15)) * 2246822519u);
        h = unchecked((h ^ (h >> 13)) * 3266489917u);
        h ^= h >> 16;
        return h / 2147483648.0 - 1.0;
    }

    internal static uint Seed(string name) => name.Aggregate(2166136261u, (seed, c) => unchecked((seed ^ c) * 16777619u));

    // The generator's values().
    internal static void Fill(string name, int[] shape, long offset, Span<double> values)
    {
        uint seed = Seed(name);
        double scale = shape.Length > 1 ? Math.Sqrt(6.0 / shape.Skip(1).Aggregate(1L, (a, b) => a * b)) : 0;
        for (int i = 0; i < values.Length; i++)
        {
            double u = Uniform(seed, offset + i);
            values[i] = shape.Length > 1 ? u * scale
                : name.EndsWith("running_var", StringComparison.Ordinal) ? 1 + 0.5 * u
                : name.EndsWith("weight", StringComparison.Ordinal) ? 1 + 0.2 * u
                : 0.1 * u;
        }
    }

    internal static Tensor<double> Images()
    {
        var images = new Tensor<double>(new[] { 2, 3, Size, Size });
        uint seed = Seed("images");
        for (int i = 0; i < images.Length; i++) images[i] = Uniform(seed, i);
        return images;
    }

    internal static Tensor<double> Targets()
    {
        var targets = new Tensor<double>(new[] { 2, Classes });
        targets[0, 1] = 1;
        targets[1, 3] = 1;
        return targets;
    }

    private static void Close(double expected, double actual, double tolerance, string what) =>
        Assert.True(Math.Abs(expected - actual) <= tolerance * Math.Max(1, Math.Abs(expected)), $"{what}: {expected} expected, {actual} found");

    private static void Close(JsonElement expected, Tensor<double> actual, double tolerance, string what)
    {
        var values = SegmentationReferenceData.Values(expected);
        Assert.Equal(values.Length, actual.Length);
        for (int i = 0; i < values.Length; i++) Close(values[i], actual[i], tolerance, $"{what}[{i}]");
    }

    private static Tensor<double> Loss(Tensor<double> logits, Tensor<double> targets, double smoothing = 0)
    {
        var engine = AiDotNetEngine.Current;
        var smooth = engine.TensorAddScalar(engine.TensorMultiplyScalar(targets, 1 - smoothing), smoothing / Classes);
        return engine.TensorMultiplyScalar(engine.ReduceSum(engine.TensorMultiply(engine.TensorLogSoftmax(logits, 1), smooth), new[] { 0, 1 }, false), -0.5);
    }

    private static IEnumerable<BatchNormalizationLayer<double>> Norms(IEnumerable<ILayer<double>> layers) => layers.SelectMany(layer =>
        layer is BatchNormalizationLayer<double> norm ? new[] { norm }
        : layer is LayerBase<double> parent ? Norms(parent.GetSubLayers()) : Array.Empty<BatchNormalizationLayer<double>>());

    /// <summary>Output, loss, gradients, running statistics, one SGD step, and one step of the default recipe.</summary>
    /// <param name="build">Builds the network with its default optimizer and loss, and no dropout.</param>
    /// <param name="name">The fixture's case.</param>
    /// <param name="smoothing">The label smoothing of the default recipe.</param>
    internal static void Matches(Func<ImageClassifierNetworkBase<double>> build, string name, double smoothing = 0.1)
    {
        var expected = Load().GetProperty("cases").GetProperty(name);
        var images = Images();
        var targets = Targets();

        var net = build();
        net.LoadTorchWeights(TorchTensorSource.Generated(Fill));
        Close(expected.GetProperty("logits"), net.Predict(images), 1e-9, "logits");

        net.SetTrainingMode(true);
        var parameters = net.CollectModelTrainableTensors();
        Dictionary<Tensor<double>, Tensor<double>> gradients;
        using (var tape = new GradientTape<double>())
        {
            var loss = Loss(net.Forward(images), targets);
            gradients = tape.ComputeGradients(loss, sources: parameters);
            Close(expected.GetProperty("loss").GetDouble(), loss[0], 1e-9, "loss");
        }
        var norms = Norms(net.Layers).ToList();
        if (norms.Count > 0)
        {
            Close(expected.GetProperty("first_running_mean"), norms[0].GetRunningMean(), 1e-10, "first running mean");
            Close(expected.GetProperty("first_running_var"), norms[0].GetRunningVariance(), 1e-10, "first running variance");
            Close(expected.GetProperty("last_running_mean"), norms[^1].GetRunningMean(), 1e-10, "last running mean");
            Close(expected.GetProperty("last_running_var"), norms[^1].GetRunningVariance(), 1e-10, "last running variance");
        }
        else Assert.False(expected.TryGetProperty("first_running_mean", out _));

        // One norm per parameter, in size order: the two sides list the parameters in different orders.
        var wanted = expected.GetProperty("gradient_norms").EnumerateObject().OrderBy(p => p.Value.GetDouble()).ToList();
        var found = parameters.Select(p => Math.Sqrt(gradients[p].ToArray().Sum(v => v * v))).OrderBy(v => v).ToList();
        Assert.Equal(wanted.Count, found.Count);
        for (int i = 0; i < found.Count; i++) Close(wanted[i].Value.GetDouble(), found[i], 1e-8, "gradient of " + wanted[i].Name);

        double rate = expected.GetProperty("sgd_rate").GetDouble();
        foreach (var p in parameters)
        {
            var g = gradients[p];
            for (int i = 0; i < p.Length; i++) p[i] -= rate * g[i];
            AiDotNetEngine.Current.InvalidatePersistentTensor(p);
        }
        Close(expected.GetProperty("loss_after_sgd").GetDouble(), TrainingLoss(net, images, targets, 0), 1e-8, "loss after one SGD step");

        var trained = build();
        trained.LoadTorchWeights(TorchTensorSource.Generated(Fill));
        trained.Train(images, targets);
        Close(expected.GetProperty("loss_after_recipe_step").GetDouble(), TrainingLoss(trained, images, targets, smoothing), 1e-7,
            "loss after one step of the published recipe");
    }

    private static double TrainingLoss(ImageClassifierNetworkBase<double> net, Tensor<double> images, Tensor<double> targets, double smoothing)
    {
        foreach (var layer in net.Layers) layer.SetTrainingMode(true);
        using var _ = new NoGradScope<double>();
        return Loss(net.Forward(images), targets, smoothing)[0];
    }

    internal static long TrainableCount<T>(ImageClassifierNetworkBase<T> net) =>
        net.CollectModelTrainableTensors().Sum(p => (long)p.Length);

    /// <summary>Records the state dict that a network asks for, as a safetensors file.</summary>
    internal static void WriteCheckpoint(ImageClassifierNetworkBase<float> net, string path, Func<string, string>? rename = null)
    {
        var header = new Dictionary<string, object>();
        var payload = new List<byte>();
        net.LoadTorchWeights(TorchTensorSource.From((name, shape) =>
        {
            var values = new double[shape.Aggregate(1, (a, b) => a * b)];
            Fill(name, shape, 0, values);
            int start = payload.Count;
            foreach (double v in values) payload.AddRange(BitConverter.GetBytes((float)v));
            header[rename is null ? name : rename(name)] = new { dtype = "F32", shape, data_offsets = new[] { start, payload.Count } };
            return values;
        }));
        byte[] json = Encoding.UTF8.GetBytes(JsonConvert.SerializeObject(header));
        using var file = File.Create(path);
        file.Write(BitConverter.GetBytes((long)json.Length), 0, 8);
        file.Write(json, 0, json.Length);
        file.Write(payload.ToArray(), 0, payload.Count);
    }

    /// <summary>The checkpoint option: all weights, all but the final layer, and a checkpoint of another network.</summary>
    internal static void LoadsCheckpoints(Func<string?, bool, int, ImageClassifierNetworkBase<float>> build, Func<string, ImageClassifierNetworkBase<float>> other)
    {
        string path = Path.Combine(Path.GetTempPath(), $"classifier_{Guid.NewGuid():N}.safetensors");
        try
        {
            var written = build(null, true, Classes);
            WriteCheckpoint(written, path);
            var image = new Tensor<float>(new[] { 1, 3, 32, 32 });
            for (int i = 0; i < image.Length; i++) image[i] = (float)Math.Sin(i);

            var loaded = build(path, true, Classes);
            var expected = written.Predict(image).ToArray();
            Assert.Equal(expected, loaded.Predict(image).ToArray());

            // Another class count: only the final layer is new.
            var retrained = build(path, false, 4);
            Assert.Equal(4, retrained.Predict(image).Length);
            var a = AiDotNet.Training.TapeTrainingStep<float>.CollectParameters(loaded.Layers);
            var b = AiDotNet.Training.TapeTrainingStep<float>.CollectParameters(retrained.Layers);
            Assert.Equal(a.Count, b.Count);
            for (int i = 0; i < a.Count - 2; i++) Assert.Equal(a[i].ToArray(), b[i].ToArray());

            Assert.ThrowsAny<Exception>(() => build(path, true, 4));
            Assert.ThrowsAny<Exception>(() => other(path));

            // The weights are the network's own from here on: a copy and a saved network work without the file.
            File.Delete(path);
            Assert.Equal(expected, ((ImageClassifierNetworkBase<float>)loaded.Clone()).Predict(image).ToArray());
            var restored = build(null, true, Classes);
            restored.Deserialize(loaded.Serialize());
            Assert.Equal(expected, restored.Predict(image).ToArray());
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    /// <summary>Trains through the builder, then saves, loads and copies: every copy predicts the same.</summary>
    internal static async System.Threading.Tasks.Task RunsThroughTheBuilder(ImageClassifierNetworkBase<double> model, ImageClassifierNetworkBase<double> empty)
    {
        var x = new Tensor<double>(new[] { 4, 3, 32, 32 });
        var y = new Tensor<double>(new[] { 4, Classes });
        for (int i = 0; i < x.Length; i++) x[i] = Math.Sin(0.37 * i);
        for (int n = 0; n < 4; n++) y[n, n] = 1;
        var before = model.GetParameters().ToArray();
        var result = await new AiDotNet.AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureDataLoader(new AiDotNet.Data.Loaders.InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(x, y))
            .BuildAsync();
        var trained = Assert.IsAssignableFrom<ImageClassifierNetworkBase<double>>(result.Model);
        Assert.NotEqual(before, trained.GetParameters().ToArray());
        var expected = trained.Predict(x).ToArray();
        Assert.All(expected, v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
        Assert.Equal(expected, ((ImageClassifierNetworkBase<double>)trained.Clone()).Predict(x).ToArray());
        empty.Deserialize(trained.Serialize());
        Assert.Equal(expected, empty.Predict(x).ToArray());
    }

    /// <summary>A file that release 0.236.1 saved predicts what it predicted there.</summary>
    /// <param name="network">A network with the same settings.</param>
    /// <param name="name">The file's name in the fixture.</param>
    /// <param name="probabilities">Whether that release predicted probabilities where the network now gives logits.</param>
    internal static void LoadsAnOldFile(ImageClassifierNetworkBase<double> network, string name, bool probabilities = false)
    {
        var stored = Load("image_classifiers_0.236.1.json").GetProperty(name);
        using var packed = new MemoryStream(Convert.FromBase64String(stored.GetProperty("file").GetString() ?? throw new InvalidDataException(name)));
        using var zip = new System.IO.Compression.GZipStream(packed, System.IO.Compression.CompressionMode.Decompress);
        using var bytes = new MemoryStream();
        zip.CopyTo(bytes);
        network.Deserialize(bytes.ToArray());
        var input = new Tensor<double>(new[] { 1, 3, 8, 8 });
        for (int i = 0; i < input.Length; i++) input[i] = Math.Sin(0.7 * i);
        var output = network.Predict(input);
        if (probabilities) output = AiDotNetEngine.Current.Softmax(output, -1);
        Close(stored.GetProperty("output"), output, 1e-12, "prediction");
    }
}
