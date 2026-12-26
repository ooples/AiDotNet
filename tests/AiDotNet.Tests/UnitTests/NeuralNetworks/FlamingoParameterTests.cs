using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tokenization;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>The latent queries of Flamingo's Perceiver Resampler are parameters: trained, saved, and absent from what release
/// 0.236.1 wrote.</summary>
public sealed class FlamingoParameterTests
{
    private const int Queries = 4 * 8;

    private static FlamingoNeuralNetwork<double> Create() => new(
        new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.ImageClassification,
            inputDepth: 3, inputHeight: 16, inputWidth: 16, outputSize: 32),
        new FlamingoOptions
        {
            ImageSize = 16, PatchSize = 8, EmbeddingDimension = 8, VisionDim = 8, LmHiddenDim = 8, NumHeads = 2, VisionLayers = 1,
            NumPerceiverLayers = 1, NumPerceiverTokens = 4, NumLmLayers = 4, VocabSize = 32, MaxSequenceLength = 8, MaxImagesInContext = 2,
        },
        ClipTokenizerFactory.CreateShapeCompatibleForTesting(32, new[] { "a" }),
        new StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.1 }),
        new MeanSquaredErrorLoss<double>());

    private static Tensor<double> Image() =>
        new(Enumerable.Range(0, 3 * 16 * 16).Select(i => 0.5 + 0.5 * Math.Sin(0.37 * i)).ToArray(), new[] { 3, 16, 16 });

    // The queries come last in the parameters.
    private static double[] LatentQueries(FlamingoNeuralNetwork<double> model)
    {
        var parameters = model.GetParameters().ToArray();
        return parameters.Skip(parameters.Length - Queries).ToArray();
    }

    private static void Train(FlamingoNeuralNetwork<double> model)
    {
        var output = model.Predict(Image());
        model.Train(Image(), new Tensor<double>(output.ToArray().Select(v => v + 1).ToArray(), output.Shape.ToArray()));
    }

    // What a call writes to the trace.
    private static string Traced(Action action)
    {
        using var text = new StringWriter();
        using var listener = new TextWriterTraceListener(text);
        Trace.Listeners.Add(listener);
        try { action(); }
        finally { Trace.Listeners.Remove(listener); }
        listener.Flush();
        return text.ToString();
    }

    [Fact(Timeout = 120000)]
    public async Task LatentQueries_AreTrained()
    {
        await Task.Yield();
        using var model = Create();
        model.Predict(Image());
        var before = LatentQueries(model);
        Train(model);
        var after = LatentQueries(model);
        Assert.True(before.Zip(after, (a, b) => Math.Abs(a - b)).Max() > 0, "The latent queries did not change.");
    }

    [Fact(Timeout = 120000)]
    public async Task CaptionTraining_UpdatesLatentQueriesWhenVisualGateIsOpen()
    {
        await Task.Yield();
        using var model = Create();
        model.Predict(Image());
        // A closed cross-attention gate blocks all gradient from the caption to the visual branch.
        model.Layers.OfType<TanhGateLayer<double>>().First().SetParameters(new Vector<double>(new[] { 1.0 }));
        var before = LatentQueries(model);
        model.TrainRecognition(Image(), new[] { "a a" });
        var after = LatentQueries(model);
        Assert.True(before.Zip(after, (a, b) => Math.Abs(a - b)).Max() > 0, "The caption did not update the queries.");
    }

    [Fact(Timeout = 120000)]
    public async Task ParametersWithoutTheQueries_Load_KeepingTheModelsOwn()
    {
        await Task.Yield();
        using var trained = Create();
        Train(trained);
        var old = trained.GetParameters().ToArray();
        old = old.Take(old.Length - Queries).ToArray();
        using var model = Create();
        model.Predict(Image());
        var own = LatentQueries(model);
        var original = model.GetParameters().ToArray();
        using var copy = model.WithParameters(new Vector<double>(old));
        Assert.Equal(old.Concat(own), copy.GetParameters().ToArray());
        Assert.Equal(original, model.GetParameters().ToArray());
        Assert.ThrowsAny<ArgumentException>(() => model.WithParameters(new Vector<double>(old.Skip(1).ToArray())));
        string warning = Traced(() => model.SetParameters(new Vector<double>(old)));
        Assert.Contains("latent queries", warning);
        Assert.Equal(old.Concat(own), model.GetParameters().ToArray());
        Assert.ThrowsAny<ArgumentException>(() => model.SetParameters(new Vector<double>(old.Skip(1).ToArray())));
    }

    [Fact(Timeout = 120000)]
    public async Task FileOfRelease0236_Loads_KeepingTheModelsOwnQueries()
    {
        await Task.Yield();
        using var model = Create();
        model.Predict(Image());
        var own = LatentQueries(model);
        model.Deserialize(File.ReadAllBytes(SavedByRelease0236()));
        var gates = model.Layers.OfType<TanhGateLayer<double>>().ToArray();
        Assert.Equal(2, gates.Length);
        Assert.Equal(1.0, gates[0].Gate, 12);
        Assert.Equal(0.0, gates[1].Gate);
        Assert.Equal(own, LatentQueries(model));
        // The first scores that release gave for this image.
        var scores = model.Predict(Image()).ToArray();
        var expected = new[] { 0.6767602934565302, 0.052097415630386945, 0.4126738645015834, 0.3417228700229281 };
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], scores[i], 10);
    }

    private static string SavedByRelease0236()
    {
        string relative = Path.Combine("NeuralNetworks", "ReferenceData", "flamingo_0.236.1.bin");
        var directory = new DirectoryInfo(AppContext.BaseDirectory);
        while (directory is not null && !File.Exists(Path.Combine(directory.FullName, "tests", "AiDotNet.Tests", relative)))
            directory = directory.Parent;
        return Path.Combine(directory?.FullName ?? throw new FileNotFoundException(relative), "tests", "AiDotNet.Tests", relative);
    }

    [Fact(Timeout = 120000)]
    public async Task SavedHeader_MatchesCurrentWriter_AndPreservesStreamPosition()
    {
        await Task.Yield();
        using var model = Create();
        model.Predict(Image());
        byte[] bytes = model.Serialize();
        using var stream = new MemoryStream(bytes) { Position = 3 };
        var header = SavedNetworkHeader.Read(model.Architecture, stream);
        Assert.True(header.HasValue);
        Assert.Equal(model.Layers.Count, header.Value.Layers);
        var first = model.Layers[0].GetType();
        Assert.Equal(AiDotNet.Helpers.DeserializationHelper.GetLayerTypeIdentity(
            first.IsGenericType ? first.GetGenericTypeDefinition() : first), header.Value.FirstType);
        Assert.Equal(3L, stream.Position);

        bytes[sizeof(int)] = byte.MaxValue; // A format that does not exist.
        Assert.Null(SavedNetworkHeader.Read(model.Architecture, stream));
        Assert.Equal(3L, stream.Position);
        Assert.Throws<InvalidDataException>(() => model.Deserialize(bytes));
    }

    [Fact(Timeout = 120000)]
    public async Task TrainedQueries_SurviveSavingCloningAndTheParameterVector()
    {
        await Task.Yield();
        using var model = Create();
        Train(model);
        var expected = model.Predict(Image()).ToArray();

        using var loaded = Create();
        loaded.Deserialize(model.Serialize());
        Assert.Equal(LatentQueries(model), LatentQueries(loaded));
        Assert.Equal(expected, loaded.Predict(Image()).ToArray());
        Assert.Equal(expected, model.Clone().Predict(Image()).ToArray());

        using var filled = Create();
        filled.Predict(Image());
        Assert.DoesNotContain("latent queries", Traced(() => filled.SetParameters(model.GetParameters())));
        Assert.Equal(expected, filled.Predict(Image()).ToArray());
    }
}
