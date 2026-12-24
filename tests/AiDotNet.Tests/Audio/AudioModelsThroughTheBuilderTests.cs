using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>The rebuilt audio models, trained and used through <see cref="AiModelBuilder{T, TInput, TOutput}"/>.</summary>
public class AudioModelsThroughTheBuilderTests
{
    private static NeuralNetworkBase<double> Create(string model, int seed) => model switch
    {
        "AudioSep" => AudioSepPaperTests.Create(("Seed", seed)),
        "PyAnnote" => PyAnnotePaperTests.Create(("Seed", seed)),
        "WebRTCVad" => WebRTCVadPaperTests.Create(("Seed", seed)),
        "Tempogram" => TempogramPaperTests.Create(("Seed", seed)),
        "NeuralFP" => NeuralFPPaperTests.Create(("Seed", seed)),
        "GraFPrint" => GraFPrintPaperTests.Create(("Seed", seed)),
        "AudioSuperResolution" => AudioSuperResolutionPaperTests.Create(("Seed", seed)),
        "CRNNEventDetector" => CRNNEventDetectorPaperTests.Create(("Seed", seed)),
        _ => throw new ArgumentException(model),
    };

    private static Tensor<double> Filled(int[] shape, Func<int, double> value)
    {
        var x = new Tensor<double>(shape);
        for (int i = 0; i < x.Length; i++) x.SetFlat(i, value(i));
        return x;
    }

    [Theory(Timeout = 300000)]
    [InlineData("AudioSep", new[] { 75 })]
    [InlineData("PyAnnote", new[] { 8000 })]
    [InlineData("WebRTCVad", new[] { 480 })]
    [InlineData("Tempogram", new[] { 3000 })]
    [InlineData("NeuralFP", new[] { 32, 32 })]
    [InlineData("GraFPrint", new[] { 1, 16, 8 })]
    [InlineData("AudioSuperResolution", new[] { 32 })]
    [InlineData("CRNNEventDetector", new[] { 6, 20 })]
    public async Task Model_TrainsPredictsAndCarriesItsStateOver(string name, int[] clip)
    {
        await Task.Yield();
        const int clips = 12;
        using var model = Create(name, 4);
        var x = Filled(new[] { clips }.Concat(clip).ToArray(), i => (0.3 * Math.Sin(0.13 * i)) + (0.2 * Math.Cos((0.37 * i) + (0.001 * i * (i % 7)))));
        var untrained = model.Predict(x);
        // PyAnnote's labels say who of three talks; the other models learn an output of their own shape.
        var y = name == "PyAnnote"
            ? Filled(new[] { clips, untrained.Shape[1], 3 }, i => i % 3 == 0 ? 1 : 0)
            : Filled(untrained.Shape.ToArray(), i => i % 2);
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>();
        var result = await builder
            .ConfigureModel(model)
            .ConfigureDataLoader(AiDotNet.Data.Loaders.DataLoaders.FromTensors(x, y))
            .ConfigureOptimizer(new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(model,
                new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 1e-2, MaxIterations = 3, BatchSize = 4 }))
            .BuildAsync();
        var trained = result.Predict(x);
        Assert.Equal(untrained.Shape.ToArray(), trained.Shape.ToArray());
        Assert.All(trained.ToArray(), v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
        Assert.NotEqual(untrained.ToArray(), trained.ToArray());

        var built = Assert.IsAssignableFrom<NeuralNetworkBase<double>>(result.Model);
        // The builder's result predicts through a compiled graph with merged layers, which may round the last digits differently.
        var direct = built.Predict(x);
        for (int i = 0; i < direct.Length; i++) Assert.Equal(direct.GetFlat(i), trained.GetFlat(i), 10);
        using var restored = Create(name, 9);
        restored.Deserialize(built.Serialize());
        Assert.Equal(direct.ToArray(), restored.Predict(x).ToArray());
        using var clone = (NeuralNetworkBase<double>)built.DeepCopy();
        Assert.Equal(direct.ToArray(), clone.Predict(x).ToArray());

        string path = System.IO.Path.Combine(System.IO.Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".aimodel");
        try
        {
            result.SaveModel(path);
            var fromFactory = AiModelResult<double, Tensor<double>, Tensor<double>>.LoadModel(path, _ => Create(name, 9));
            AssertSame(trained, fromFactory.Predict(x));

            var alone = new AiModelResult<double, Tensor<double>, Tensor<double>>();
            alone.LoadFromFile(path);
            Assert.IsType(built.GetType(), alone.Model);
            AssertSame(trained, alone.Predict(x));

            // Earlier releases described the network itself where its type is named now.
            var file = Newtonsoft.Json.Linq.JObject.Parse(System.Text.Encoding.UTF8.GetString(
                AiDotNet.Helpers.CompressionHelper.DecompressIfNeeded(System.IO.File.ReadAllBytes(path))));
            var best = Assert.IsType<Newtonsoft.Json.Linq.JObject>(file.SelectToken("OptimizationResult.BestSolution"));
            Assert.Contains("SavedNetworkReference", best["$type"]?.ToString() ?? string.Empty, StringComparison.Ordinal);
            best.Replace(new Newtonsoft.Json.Linq.JObject
            {
                ["$type"] = $"{built.GetType().FullName}, {built.GetType().Assembly.GetName().Name}",
                ["SupportsTraining"] = true,
            });
            System.IO.File.WriteAllText(path, file.ToString());
            AssertSame(trained, AiModelResult<double, Tensor<double>, Tensor<double>>.LoadModel(path, _ => Create(name, 9)).Predict(x));

            new AiModelBuilder<double, Tensor<double>, Tensor<double>>().SaveModel(result, path);
            AssertSame(direct, new AiModelBuilder<double, Tensor<double>, Tensor<double>>().LoadModel(path).Predict(x));

            // The builder that trained the model must not restore the file over it: the result still predicts with it.
            Assert.NotSame(built, builder.LoadModel(path).Model);

            using var configured = Create(name, 9);
            var intoConfigured = new AiModelBuilder<double, Tensor<double>, Tensor<double>>().ConfigureModel(configured).LoadModel(path);
            Assert.Same(configured, intoConfigured.Model);
            AssertSame(direct, intoConfigured.Predict(x));
        }
        finally
        {
            System.IO.File.Delete(path);
        }
    }

    private static void AssertSame(Tensor<double> expected, Tensor<double> actual)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected.GetFlat(i), actual.GetFlat(i), 10);
    }
}
