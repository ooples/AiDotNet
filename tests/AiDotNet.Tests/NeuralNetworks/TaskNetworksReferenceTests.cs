using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Audio.Classification;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.SelfSupervisedLearning;
using AiDotNet.SelfSupervisedLearning.Losses;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Newtonsoft.Json.Linq;
using Xunit;
using static AiDotNet.Tests.NeuralNetworks.ClassicNetworksReferenceTests;

namespace AiDotNet.Tests.NeuralNetworks;

/// <summary>
/// The Transformer, the audio event detector, FastText, SimCLR and the mixture of experts against PyTorch
/// (tools/reference-data/task_networks_reference.py).
/// </summary>
public class TaskNetworksReferenceTests
{
    private static readonly Lazy<JObject> Fixture = new(() => JObject.Parse(File.ReadAllText(FixturePath("task_networks_reference.json"))));

    [Theory]
    [InlineData("transformer-default")]
    [InlineData("transformer-scores")]
    [InlineData("audio")]
    [InlineData("fasttext-default")]
    [InlineData("fasttext-scores")]
    public void Network_MatchesTorch(string name)
    {
        var expected = Get(Fixture.Value, "cases").Single(c => (string)Get(c, "name")! == name);
        var ids = new Tensor<double>(Enumerable.Range(0, 24).Select(i => (double)(i * 7 % 11)).ToArray(), new[] { 4, 6 });
        ILossFunction<double>? loss = name.EndsWith("scores", StringComparison.Ordinal) ? new CrossEntropyWithLogitsLoss<double>() : null;
        if (name == "audio")
        {
            using var audio = new AudioEventDetector<double>(
                new NeuralNetworkArchitecture<double>(InputType.TwoDimensional, NeuralNetworkTaskType.MultiLabelClassification,
                    inputHeight: 16, inputWidth: 16, outputSize: 3),
                new AudioEventDetectorOptions { NumMels = 16, PatchFrames = 16, BaseChannels = 4, StageDepths = new[] { 1, 2, 1, 1 }, CustomLabels = new[] { "a", "b", "c" } });
            MatchesTorch(expected, audio, ClassicNetworksReferenceTests.Data(2, 16, 16), Targets("multilabel", 2, 3));
        }
        else if (name.StartsWith("transformer", StringComparison.Ordinal))
        {
            using var transformer = new Transformer<double>(new TransformerArchitecture<double>(InputType.OneDimensional,
                NeuralNetworkTaskType.MultiClassClassification, numEncoderLayers: 2, numDecoderLayers: 0, numHeads: 2, modelDimension: 8,
                feedForwardDimension: 16, inputSize: 6, outputSize: 3, dropoutRate: 0, maxSequenceLength: 6, vocabularySize: 11), loss);
            MatchesTorch(expected, transformer, ids, Targets("class", 4, 3));
        }
        else
        {
            using var text = new FastText<double>(
                new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification, inputSize: 6, outputSize: 11),
                new FastTextOptions { VocabSize = 11, BucketSize = 7, EmbeddingDimension = 5 }, lossFunction: loss);
            MatchesTorch(expected, text, ids, Targets("class", 4, 11));
        }
    }

    // Releases up to 0.239 ended the default network in a softmax under this loss too. Such a file keeps it.
    [Fact]
    public void FastTextFileOfAnOlderRelease_KeepsItsSoftmaxAndItsAnswers()
    {
        FastText<double> Create(bool older)
        {
            NeuralNetworkArchitecture<double> Shape(List<ILayer<double>>? layers) => new(InputType.OneDimensional,
                NeuralNetworkTaskType.MultiClassClassification, inputSize: 6, outputSize: 11, layers: layers);
            var layers = older ? AiDotNet.Helpers.LayerHelper<double>.CreateDefaultFastTextLayers(Shape(null), 11, 7, 5).ToList() : null;
            return new FastText<double>(Shape(layers), new FastTextOptions { VocabSize = 11, BucketSize = 7, EmbeddingDimension = 5 },
                lossFunction: new CrossEntropyWithLogitsLoss<double>());
        }

        var ids = new Tensor<double>(Enumerable.Range(0, 24).Select(i => (double)(i * 7 % 11)).ToArray(), new[] { 4, 6 });
        using var old = Create(true);
        var answers = old.Predict(ids).ToArray();
        Assert.Equal(4.0, answers.Sum(), 9);
        using var loaded = Create(false);
        loaded.Deserialize(old.Serialize());
        Assert.IsType<ActivationLayer<double>>(loaded.Layers.Last());
        Assert.Equal(answers, loaded.Predict(ids).ToArray());
    }

    [Fact]
    public void SimClr_ProjectorAndLoss_MatchTorch()
    {
        var expected = Get(Fixture.Value, "simclr");
        var projector = new MLPProjector<double>(6, 7, 5);
        projector.SetTrainingMode(true);
        var weights = projector.GetTrainableTensors();
        for (int k = 0; k < weights.Count; k++)
        {
            int[] shape = weights[k].Shape.ToArray();
            var values = Formula(shape.Reverse().ToArray(), k);
            for (int i = 0; i < values.Length; i++)
                weights[k][shape.Length == 2 ? i % shape[0] * shape[1] + i / shape[0] : i] = values[i] + (k == 2 ? 1 : 0);
        }

        var views = ClassicNetworksReferenceTests.Data(8, 6).ToArray();
        using var tape = new GradientTape<double>();
        var first = projector.Project(new Tensor<double>(views.Take(24).ToArray(), new[] { 4, 6 }));
        var second = projector.Project(new Tensor<double>(views.Skip(24).ToArray(), new[] { 4, 6 }));
        Same(Values(Get(expected, "projection")), first, "projection");
        var loss = new NTXentLoss<double>().ComputeLoss(first, second);
        Same((double)Get(expected, "loss")!, loss.ToArray()[0], "loss");
        var gradients = tape.ComputeGradients(loss, weights.ToArray());
        SameSums(Get(expected, "gradients"), weights.Select(w => gradients[w]).ToArray(), "gradient");
    }

    // One row of a batch selects two of the four experts. The others keep moving by Adam's momentum, compiled or not.
    [Theory]
    [InlineData(1)]
    [InlineData(4)]
    public void MixtureOfExperts_TrainsAlike_CompiledAndUncompiled(int rows)
    {
        double[] Train(bool compile)
        {
            using var network = new MixtureOfExpertsNeuralNetwork<double>(
                new MixtureOfExpertsOptions<double> { InputDim = 16, OutputDim = 16, Seed = 5 },
                new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 16, outputSize: 16) { RandomSeed = 5 });
            var saved = TensorCodecOptions.Current;
            try
            {
                TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compile });
                network.SetTrainingMode(true);
                for (int step = 0; step < 8; step++) network.Train(ClassicNetworksReferenceTests.Data(rows, 16), ClassicNetworksReferenceTests.Data(rows, 16));
                return TapeTrainingStep<double>.CollectParameters(network.Layers, structureVersion: -1).SelectMany(w => w.ToArray()).ToArray();
            }
            finally
            {
                TensorCodecOptions.SetCurrent(saved);
            }
        }

        var uncompiled = Train(false);
        var compiled = Train(true);
        Assert.Equal(0, uncompiled.Zip(compiled, (a, b) => Math.Abs(a - b)).Max(), 9);
    }

    [Fact]
    public void Dropout_ZeroesItsShare_ScalesTheRest_AndIsOffWhenPredicting()
    {
        var layer = new DropoutLayer<double>(0.3);
        var ones = new Tensor<double>(Enumerable.Repeat(1.0, 20000).ToArray(), new[] { 100, 200 });
        layer.SetTrainingMode(true);
        var values = layer.Forward(ones).ToArray();
        Assert.InRange(values.Count(v => v == 0) / 20000.0, 0.28, 0.32);
        Assert.All(values.Where(v => v != 0), v => Assert.Equal(1 / 0.7, v, 12));
        layer.SetTrainingMode(false);
        Assert.All(layer.Forward(ones).ToArray(), v => Assert.Equal(1.0, v));
    }
}
