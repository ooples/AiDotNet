using System;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Reflection;
using AiDotNet.ActivationFunctions;
using AiDotNet.Audio.Foundations;
using AiDotNet.Audio.SpeechRecognition;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.SpeechRecognition.ConformerFamily;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// Files saved before the Conformer recognizers had relative positions. Some would load without an error and answer wrongly, so
/// every model whose blocks changed refuses them. The models that keep their blocks still open theirs.
/// </summary>
public class RelativeConformerEarlierFileTests
{
    private static object Fixture(string name) => Activator.CreateInstance(
        typeof(RelativeConformerEarlierFileTests).Assembly.GetType($"AiDotNet.Tests.ModelFamilyTests.Generated.{name}Tests", throwOnError: true)!)!;

    internal static object Call(object fixture, string name, params object[] arguments)
    {
        for (var type = fixture.GetType(); type is not null; type = type.BaseType)
            if (type.GetMethod(name, BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.Instance | BindingFlags.DeclaredOnly) is { } method)
                return method.Invoke(fixture, arguments)!;
        throw new MissingMethodException(fixture.GetType().Name, name);
    }

    // Runs a check at the numeric type of the model's fixture.
    internal static void Run(string check, string name, Type? owner = null)
    {
        var fixture = Fixture(name);
        var network = (object)Call(fixture, "CreateNetwork");
        Type? type = network.GetType();
        while (type is not null && !(type.IsGenericType && type.GetGenericTypeDefinition() == typeof(NeuralNetworkBase<>))) type = type.BaseType;
        (network as IDisposable)?.Dispose();
        (owner ?? typeof(RelativeConformerEarlierFileTests)).GetMethod(check, BindingFlags.NonPublic | BindingFlags.Static)!
            .MakeGenericMethod(type!.GetGenericArguments()[0]).Invoke(null, new[] { fixture });
    }

    internal static NeuralNetworkBase<T> Create<T>(object fixture) => (NeuralNetworkBase<T>)Call(fixture, "CreateNetwork");

    internal static Tensor<T> Input<T>(object fixture) => (Tensor<T>)Call(fixture, "CreateRandomTensor", (int[])Call(fixture, "get_InputShape"), new Random(5));

    // The layer that stood where this one is: the same sizes with rotary positions.
    private static ILayer<T> Earlier<T>(LayerBase<T> layer)
    {
        var saved = layer.GetMetadata();
        int Number(string key) => int.Parse(saved[key], CultureInfo.InvariantCulture);
        int channels = Number("Channels"), heads = Number("Heads");
        LayerBase<T> earlier;
        if (layer is RelativeConformerLayer<T>)
            earlier = new ConformerBlockLayer<T>(channels, heads, 4, Number("KernelSize"), attentionChunkSize: Number("ChunkSize"), causal: bool.Parse(saved["Causal"]),
                attentionLeftChunks: Number("LeftChunks"), causalConvolution: bool.Parse(saved["CausalConvolution"]), feedForwardUnits: Number("FeedForwardUnits"));
        else
        {
            var attention = new MultiHeadAttentionLayer<T>(heads, channels / heads);
            attention.ConfigurePositionalEncoding(PositionalEncodingType.Rotary, 10000.0, 2048);
            earlier = attention;
        }
        earlier.Forward(new Tensor<T>(new[] { 5, channels }));
        return earlier;
    }

    // A file of the version before relative positions: its blocks, and no dropout in front of them.
    private static byte[] EarlierFile<T>(NeuralNetworkBase<T> model)
    {
        var layers = model.Layers;
        int first = layers.FindIndex(layer => layer is RelativeConformerLayer<T>);
        if (first > 0 && layers[first - 1] is DropoutLayer<T>) layers.RemoveAt(first - 1);
        int replaced = 0;
        for (int i = 0; i < layers.Count; i++)
        {
            if (layers[i] is not (RelativeConformerLayer<T> or RelativePositionAttentionLayer<T>)) continue;
            layers[i] = Earlier((LayerBase<T>)layers[i]);
            replaced++;
        }
        Assert.True(replaced > 0, "The model has no relative positions.");
        return model.Serialize();
    }

    private static void AssertRefused<T>(NeuralNetworkBase<T> model, byte[] file, Tensor<T> input)
    {
        var answer = model.Predict(input).ToArray();
        var layers = model.Layers.ToArray();
        var saved = model.Serialize();

        string message = Assert.Throws<InvalidDataException>(() => model.Deserialize(file)).Message;

        Assert.Contains("saved by an earlier AiDotNet version", message);
        Assert.Contains("another position encoding", message);
        Assert.Contains("Train the model again and save it", message);
        Assert.Equal(layers, model.Layers);
        Assert.Equal(answer, model.Predict(input).ToArray());
        Assert.Equal(saved, model.Serialize());
        using var clone = (NeuralNetworkBase<T>)model.DeepCopy();
        Assert.Equal(answer, clone.Predict(input).ToArray());
        model.Deserialize(saved);
        Assert.Equal(answer, model.Predict(input).ToArray());
    }

    // The generated suite's small models. They have no dropout, so an earlier file has as many layers as a current one.
    [Theory]
    [InlineData("Conformer")]
    [InlineData("ConformerCTC")]
    [InlineData("ConformerTransducer")]
    [InlineData("Branchformer")]
    [InlineData("EBranchformer")]
    [InlineData("ParakeetCTC")]
    [InlineData("ParakeetRNNT")]
    [InlineData("ParakeetTDT")]
    [InlineData("NeMoMultitask")]
    [InlineData("CanaryFlash")]
    [InlineData("CanaryQwen")]
    [InlineData("NemotronSpeech")]
    [InlineData("SALM")]
    [InlineData("FireRedASR")]
    [InlineData("FireRedASRLLM")]
    [InlineData("FastEmit")]
    [InlineData("StreamingConformer")]
    [InlineData("TDTDecoder")]
    [InlineData("ESPnetASR")]
    [InlineData("RevAI")]
    [InlineData("AWSTranscribe")]
    [InlineData("AzureSpeechSTT")]
    [InlineData("SarvamASR")]
    [InlineData("SpeechmaticsASR")]
    public void EarlierFile_IsRefused_AndTheModelIsUnchanged(string name) => Run(nameof(Refuses), name);

    private static void Refuses<T>(object fixture)
    {
        var input = Input<T>(fixture);
        using var earlier = Create<T>(fixture);
        earlier.Predict(input);
        using var model = Create<T>(fixture);
        AssertRefused(model, EarlierFile(earlier), input);
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(0.1)]
    public void EarlierFile_IsRefused_WhateverTheDropout(double rate)
    {
        ConformerCTC<double> Model() => new(RelativeConformerChecks.Architecture(), new ConformerCTCOptions
        {
            EncoderDim = 16, NumEncoderLayers = 2, NumAttentionHeads = 2, ConvKernel = 3, NumMels = 16, VocabSize = 8, DropoutRate = rate, Seed = 5,
        });
        using var earlier = Model();
        earlier.Predict(RelativeConformerChecks.Voice());
        using var model = Model();
        AssertRefused(model, EarlierFile(earlier), RelativeConformerChecks.Voice());
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(0.1)]
    public void FastConformer_RefusesTheFormerLayerStack(double rate)
    {
        FastConformer<double> Model() => new(RelativeConformerChecks.Architecture(), new FastConformerOptions
        {
            EncoderDim = 16, NumLayers = 1, NumHeads = 2, FeedForwardDim = 24, ConvKernelSize = 3, NumMels = 16, VocabSize = 8, DropoutRate = rate, Seed = 5,
        });
        using var earlier = Model();
        // A block of the former stack: its front end, attention with a norm, and the output layer.
        IActivationFunction<double> gelu = new GELUActivation<double>();
        earlier.Layers.Clear();
        earlier.Layers.AddRange(new ILayer<double>[]
        {
            new FullyConnectedLayer<double>(8, gelu), new LayerNormalizationLayer<double>(), new FullyConnectedLayer<double>(16, gelu), new LayerNormalizationLayer<double>(),
            new MultiHeadAttentionLayer<double>(2, 8), new LayerNormalizationLayer<double>(), new FullyConnectedLayer<double>(8, (IActivationFunction<double>?)null),
        });
        var x = new Tensor<double>(new[] { 5, 16 });
        foreach (var layer in earlier.Layers) x = layer.Forward(x);
        using var model = Model();
        AssertRefused(model, earlier.Serialize(), RelativeConformerChecks.Voice());
    }

    [Theory]
    [InlineData("SpeechBrain")]         // rotary positions
    [InlineData("OWSM")]                // absolute positions
    [InlineData("InterCTC")]
    public void ModelsThatKeepTheirBlocks_StillOpenTheirFiles(string name) => Run(nameof(Opens), name);

    private static void Opens<T>(object fixture)
    {
        var input = Input<T>(fixture);
        using var earlier = Create<T>(fixture);
        Assert.DoesNotContain(earlier.Layers, layer => layer is RelativeConformerLayer<T> or RelativePositionAttentionLayer<T>);
        var answer = earlier.Predict(input).ToArray();
        using var model = Create<T>(fixture);
        model.Deserialize(earlier.Serialize());
        Assert.Equal(answer, model.Predict(input).ToArray());
    }
}
