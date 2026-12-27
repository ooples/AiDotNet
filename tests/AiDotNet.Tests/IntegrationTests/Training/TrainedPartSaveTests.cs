using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using AiDotNet;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Builder = AiDotNet.AiModelBuilder<float, AiDotNet.Tensors.LinearAlgebra.Tensor<float>, AiDotNet.Tensors.LinearAlgebra.Tensor<float>>;
using Result = AiDotNet.Models.Results.AiModelResult<float, AiDotNet.Tensors.LinearAlgebra.Tensor<float>, AiDotNet.Tensors.LinearAlgebra.Tensor<float>>;

namespace AiDotNetTests.IntegrationTests.Training;

/// <summary>
/// A result that trained only the last layer of a published network is saved without the published weights, and is opened
/// only with exactly the files it was trained from.
/// </summary>
public sealed class TrainedPartSaveTests : IDisposable
{
    private const string Architecture = "TrainedPartSaveTestsNetwork";
    private const int Inputs = 3;
    private const int Hidden = 4000;
    private const int Classes = 3;
    private const int Rows = 20;
    private const int BodyBytes = (Inputs + 1) * Hidden * sizeof(float);

    private readonly string _root = Path.Combine(Path.GetTempPath(), "adn_trained_part_" + Guid.NewGuid().ToString("N"));

    static TrainedPartSaveTests()
        => PretrainedArchitectures<float>.Register(Architecture, (config, weights) =>
        {
            var network = Network(config.OutputClasses ?? 5);
            network.Predict(Data().X); // sizes the layers
            network.Layers[0].SetParameters(new Vector<float>(weights.ReadAsDouble("body").Select(value => (float)value).ToArray()));
            return network;
        });

    public void Dispose()
    {
        if (Directory.Exists(_root)) Directory.Delete(_root, recursive: true);
    }

    [Fact(Timeout = 120000)]
    public async Task LastLayerOfAPublishedNetwork_IsSavedWithoutTheRest_AndAnswersTheSame()
    {
        string directory = Checkpoint("published", 0f);
        byte[] published = File.ReadAllBytes(Path.Combine(directory, "model.safetensors"));
        var result = await Train(directory, TrainedLayerScope.LastLayer);
        var x = Data().X;
        var predicted = result.Predict(x).ToArray();

        byte[] full = result.Serialize(new ModelSaveOptions { IncludePretrainedWeights = true });
        Assert.Null(result.PublishedWeights);
        int fullNetwork = result.SerializedModelData.Length;
        byte[] part = result.Serialize();

        var reference = Assert.IsType<PublishedReference>(result.PublishedWeights);
        Assert.Contains(reference.Files, file => file.Name == "model.safetensors" && file.Sha256.Length == 64);
        Assert.True(fullNetwork - result.SerializedModelData.Length >= BodyBytes);
        Assert.True(full.Length - part.Length >= BodyBytes);
        Assert.Contains(result.TrainingNotices, notice => notice.Contains("model.safetensors"));
        var opened = new Builder().DeserializeModel(part);
        AssertSameState(result, opened);
        Assert.Equal(predicted, opened.Predict(x).ToArray());
        Assert.Equal(published, File.ReadAllBytes(Path.Combine(directory, "model.safetensors")));
    }

    // A copy that forgot where its weights came from would be saved in full.
    [Fact(Timeout = 120000)]
    public async Task CopiesAndReopenedResults_AreSavedTheSameWay()
    {
        var result = await Train(Checkpoint("published", 0f), TrainedLayerScope.LastLayer);
        var x = Data().X;
        var copy = Assert.IsType<Result>(result.DeepCopy());
        var opened = new Builder().DeserializeModel(copy.Serialize());

        var again = new Builder().DeserializeModel(opened.Serialize());

        Assert.NotNull(copy.PublishedWeights);
        Assert.NotNull(opened.PublishedWeights);
        AssertSameState(result, copy);
        AssertSameState(result, again);
        Assert.Equal(result.Predict(x).ToArray(), again.Predict(x).ToArray());
    }

    // The published layer norms, statistics and so on may move without being trained. Taking them from the published file
    // would then give other answers without a word.
    [Fact(Timeout = 120000)]
    public async Task ValuesThatChangedWithoutTraining_AreSaved()
    {
        var result = await Train(Checkpoint("published", 0f), TrainedLayerScope.LastLayer);
        var statistics = NetworkOf(result).Layers[1];
        statistics.SetParameters(new Vector<float>(statistics.GetParameters().ToArray().Select(value => value + 0.25f).ToArray()));

        var opened = new Builder().DeserializeModel(result.Serialize());

        var reference = Assert.IsType<PublishedReference>(result.PublishedWeights);
        Assert.DoesNotContain(reference.Layers, layer => layer.Index == 1);
        AssertSameState(result, opened);
    }

    [Fact(Timeout = 120000)]
    public async Task AnotherFileOrNone_IsRefused()
    {
        string directory = Checkpoint("published", 0f);
        byte[] saved = (await Train(directory, TrainedLayerScope.LastLayer)).Serialize();

        Checkpoint("published", 0.5f);
        var other = Assert.Throws<InvalidOperationException>(() => new Builder().DeserializeModel(saved));
        File.Delete(Path.Combine(directory, "model.safetensors"));
        var missing = Assert.Throws<InvalidOperationException>(() => new Builder().DeserializeModel(saved));

        Assert.IsType<InvalidDataException>(other.InnerException);
        Assert.Contains("another file", other.Message);
        Assert.IsType<FileNotFoundException>(missing.InnerException);
        Assert.Contains("SHA-256", missing.Message);
    }

    [Fact(Timeout = 120000)]
    public async Task FilesThatMoved_AreFoundThroughTheConfiguredSource()
    {
        string directory = Checkpoint("published", 0f);
        var result = await Train(directory, TrainedLayerScope.LastLayer);
        byte[] saved = result.Serialize();
        string moved = Path.Combine(_root, "moved");
        Directory.Move(directory, moved);

        var opened = new Builder().ConfigureModel(PretrainedSource.Safetensors(moved)).DeserializeModel(saved);

        AssertSameState(result, opened);
    }

    [Fact(Timeout = 120000)]
    public async Task OpenedResults_ShareTheFrozenWeightsOnly()
    {
        byte[] saved = (await Train(Checkpoint("published", 0f), TrainedLayerScope.LastLayer)).Serialize();

        var first = NetworkOf(new Builder().DeserializeModel(saved));
        var second = NetworkOf(new Builder().DeserializeModel(saved));

        var third = NetworkOf(new Builder().DeserializeModel(saved));

        Assert.Contains(first.GetParameterStateChunks().Zip(third.GetParameterStateChunks(), (a, b) => (A: a.Tensor, B: b.Tensor)),
            pair => pair.A.Length == Inputs * Hidden && pair.A.SharesStorageWith(pair.B));
        var pairs = first.GetParameterStateChunks().Zip(second.GetParameterStateChunks(), (a, b) => (a.StableId, A: a.Tensor, B: b.Tensor)).ToList();
        Assert.Contains(pairs, pair => pair.A.Length == Inputs * Hidden && pair.A.SharesStorageWith(pair.B));
        Assert.All(pairs.Where(pair => pair.StableId.StartsWith("layers/00000002", StringComparison.Ordinal)),
            pair => Assert.False(pair.A.SharesStorageWith(pair.B)));

        // Writing to one must not reach the other.
        var before = second.Layers[0].GetParameters().ToArray();
        first.Layers[0].SetParameters(new Vector<float>(new float[before.Length]));
        Assert.Equal(before, second.Layers[0].GetParameters().ToArray());
        Assert.Equal(before, third.Layers[0].GetParameters().ToArray());
    }

    [Theory(Timeout = 120000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task DisposingOrTrainingOneOpenedResult_LeavesTheOthersAsTheyWere(bool dispose)
    {
        byte[] saved = (await Train(Checkpoint("published", 0f), TrainedLayerScope.LastLayer)).Serialize();
        var (x, y) = Data();
        var first = new Builder().DeserializeModel(saved);
        var second = new Builder().DeserializeModel(saved);
        var expected = second.Predict(x).ToArray();
        var weights = NetworkOf(second).Layers.Select(layer => layer.GetParameters().ToArray()).ToList();
        first.Predict(x);
        var body = NetworkOf(first).Layers[0].GetParameters().ToArray();

        if (dispose) first.Dispose();
        else
        {
            NetworkOf(first).SetTrainedLayers(TrainedLayerScope.AllLayers);
            for (int step = 0; step < 3; step++) NetworkOf(first).Train(x, y);
            Assert.NotEqual(body, NetworkOf(first).Layers[0].GetParameters().ToArray());
        }

        OverwritePool();
        for (int i = 0; i < weights.Count; i++) Assert.Equal(weights[i], NetworkOf(second).Layers[i].GetParameters().ToArray());
        Assert.Equal(expected, second.Predict(x).ToArray());
        Assert.Equal(expected, new Builder().DeserializeModel(saved).Predict(x).ToArray());
    }

    // The original owns the pooled arrays its copy reads.
    [Fact]
    public void DisposingANetwork_LeavesItsCopyAsItWas()
    {
        var network = Network(Classes);
        network.Predict(Data().X);
        var copy = Assert.IsType<FeedForwardNeuralNetwork<float>>(network.DeepCopy());
        var expected = copy.Layers.Select(layer => layer.GetParameters().ToArray()).ToList();

        network.Dispose();
        OverwritePool();

        for (int i = 0; i < expected.Count; i++) Assert.Equal(expected[i], copy.Layers[i].GetParameters().ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task TheSharedWeights_AreReleasedAfterTheLastResult()
    {
        byte[] saved = (await Train(Checkpoint("published", 0f), TrainedLayerScope.LastLayer)).Serialize();

        var shared = OpenTwoAndDispose(saved);
        for (int i = 0; i < 5 && shared.IsAlive; i++)
        {
            GC.Collect();
            GC.WaitForPendingFinalizers();
        }

        Assert.False(shared.IsAlive);
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static WeakReference OpenTwoAndDispose(byte[] saved)
    {
        using var first = new Builder().DeserializeModel(saved);
        using var second = new Builder().DeserializeModel(saved);
        var published = NetworkOf(first).PublishedOrigin?.Published;
        Assert.NotNull(published);
        Assert.Same(published, NetworkOf(second).PublishedOrigin?.Published);
        return new WeakReference(published);
    }

    // Takes back whatever a dispose gave to the pool, in the sizes of the network's weights.
    private static void OverwritePool()
    {
        foreach (int[] shape in new[] { new[] { Inputs, Hidden }, new[] { Hidden }, new[] { Hidden, Classes }, new[] { Classes } })
            for (int i = 0; i < 8; i++) AiDotNet.Tensors.Helpers.TensorAllocator.Rent<float>(shape).Fill(9f);
    }

    // The ordinary save has the layout it had before, so this is also what an earlier file looks like.
    [Fact(Timeout = 120000)]
    public async Task AFullyTrainedNetwork_IsSavedInFull_AndNeedsNoPublishedFile()
    {
        string directory = Checkpoint("published", 0f);
        var result = await Train(directory, null);

        byte[] saved = result.Serialize();
        Directory.Delete(directory, recursive: true);
        var opened = new Builder().DeserializeModel(saved);

        Assert.DoesNotContain("PublishedWeights", Encoding.UTF8.GetString(saved));
        Assert.Equal(SavedNetworkHeader.Version, BitConverter.ToInt32(result.SerializedModelData, sizeof(int)));
        AssertSameState(result, opened);
    }

    // Without the published file, only a full save keeps the training.
    [Fact(Timeout = 120000)]
    public async Task AFileThatIsGoneWhenSaving_GivesAFullSave()
    {
        string directory = Checkpoint("published", 0f);
        var result = await Train(directory, TrainedLayerScope.LastLayer);
        Directory.Delete(directory, recursive: true);

        var opened = new Builder().DeserializeModel(result.Serialize());

        Assert.Null(result.PublishedWeights);
        AssertSameState(result, opened);
    }

    private static NeuralNetworkBase<float> NetworkOf(Result result) => Assert.IsAssignableFrom<NeuralNetworkBase<float>>(result.Model);

    private static void AssertSameState(Result expected, Result actual)
    {
        var a = NetworkOf(expected).Layers;
        var b = NetworkOf(actual).Layers;
        Assert.Equal(a.Count, b.Count);
        for (int i = 0; i < a.Count; i++) Assert.Equal(a[i].GetParameters().ToArray(), b[i].GetParameters().ToArray());
    }

    private static FeedForwardNeuralNetwork<float> Network(int outputs)
        => new(new NeuralNetworkArchitecture<float>(
                InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: Inputs, outputSize: outputs,
                layers: new List<ILayer<float>>
                {
                    new DenseLayer<float>(Hidden, activationFunction: new TanhActivation<float>()),
                    new BatchNormalizationLayer<float>(Hidden),
                    new DenseLayer<float>(outputs, activationFunction: new IdentityActivation<float>()),
                }),
            lossFunction: new MeanSquaredErrorLoss<float>());

    private string Checkpoint(string name, float offset)
    {
        string directory = Path.Combine(_root, name);
        Directory.CreateDirectory(directory);
        File.WriteAllText(Path.Combine(directory, "config.json"),
            "{\"architectures\":[\"" + Architecture + "\"],\"model_type\":\"test\",\"hidden_size\":4,\"num_attention_heads\":1,"
            + "\"intermediate_size\":4,\"num_hidden_layers\":1,\"vocab_size\":5,\"max_position_embeddings\":8,"
            + "\"id2label\":{\"0\":\"a\",\"1\":\"b\",\"2\":\"c\",\"3\":\"d\",\"4\":\"e\"}}");
        int count = BodyBytes / sizeof(float);
        byte[] header = Encoding.UTF8.GetBytes(
            "{\"body\":{\"dtype\":\"F32\",\"shape\":[" + count + "],\"data_offsets\":[0," + BodyBytes + "]}}");
        using var writer = new BinaryWriter(File.Create(Path.Combine(directory, "model.safetensors")));
        writer.Write((long)header.Length);
        writer.Write(header);
        for (int i = 0; i < count; i++) writer.Write((i % 7 - 3) * 0.125f + offset);
        return directory;
    }

    private static (Tensor<float> X, Tensor<float> Y) Data()
    {
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(1);
        var x = new Tensor<float>(new[] { Rows, Inputs });
        var y = new Tensor<float>(new[] { Rows, Classes });
        for (int r = 0; r < Rows; r++)
        {
            for (int d = 0; d < Inputs; d++) x[r, d] = (float)(random.NextDouble() * 2 - 1);
            for (int o = 0; o < Classes; o++) y[r, o] = 0.5f * x[r, o] + 0.1f;
        }

        return (x, y);
    }

    private static Task<Result> Train(string directory, TrainedLayerScope? trained)
    {
        var (x, y) = Data();
        return new Builder()
            .ConfigureModel(PretrainedSource.Safetensors(directory).WithOutputClasses(Classes))
            .ConfigureOptimizer(new AdamOptimizer<float, Tensor<float>, Tensor<float>>(null,
                new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
                {
                    MaxIterations = 2, BatchSize = 7, InitialLearningRate = 0.002, TrainedLayers = trained,
                }))
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
            .BuildAsync();
    }
}
