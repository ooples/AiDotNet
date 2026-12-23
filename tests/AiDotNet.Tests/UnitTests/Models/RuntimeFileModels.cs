using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tests.UnitTests.Models;

/// <summary>
/// Small models whose saved files are read on another .NET runtime than the one that wrote them. Also compiled into
/// scripts/reference-fixtures/released_runtime_files, which writes the files of a published release.
/// </summary>
internal static class RuntimeFileModels
{
    internal static readonly string[] Names = ["FeedForwardNeuralNetwork", "RandomForestRegression", "ConvolutionalNeuralNetwork", "Transformer"];

    internal static string Runtime =>
        RuntimeInformation.FrameworkDescription.StartsWith(".NET Framework", StringComparison.Ordinal) ? ".NET Framework" : ".NET";

    internal static (byte[] Saved, double[] Output) TrainAndSave(string name)
    {
        if (name == "RandomForestRegression")
        {
            var forest = Forest();
            var (rows, targets) = Table();
            forest.Train(rows, targets);
            return (forest.Serialize(), forest.Predict(rows).ToArray());
        }

        var (network, input, target) = Network(name);
        for (int i = 0; i < 3; i++) network.Train(input, target);
        return (network.Serialize(), network.Predict(input).ToArray());
    }

    internal static double[] LoadAndPredict(string name, byte[] saved)
    {
        if (name == "RandomForestRegression")
        {
            var forest = Forest();
            forest.Deserialize(saved);
            return forest.Predict(Table().Rows).ToArray();
        }

        var (network, input, _) = Network(name);
        network.Deserialize(saved);
        return network.Predict(input).ToArray();
    }

    private static RandomForestRegression<double> Forest() =>
        new(new RandomForestRegressionOptions { NumberOfTrees = 3, MaxDepth = 3, Seed = 11 });

    private static (Matrix<double> Rows, Vector<double> Targets) Table()
    {
        var rows = new Matrix<double>(16, 2);
        var targets = new Vector<double>(16);
        for (int i = 0; i < 16; i++)
        {
            rows[i, 0] = i % 5 - 2;
            rows[i, 1] = i * 0.25;
            targets[i] = rows[i, 0] * 2 - rows[i, 1];
        }

        return (rows, targets);
    }

    private static (NeuralNetworkBase<double> Network, Tensor<double> Input, Tensor<double> Target) Network(string name)
    {
        switch (name)
        {
            case "FeedForwardNeuralNetwork":
                return (new FeedForwardNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
                    InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 3, outputSize: 1,
                    layers: new List<ILayer<double>>
                    {
                        new DenseLayer<double>(4, activationFunction: new ReLUActivation<double>()),
                        new DropoutLayer<double>(0.25),
                        new DenseLayer<double>(1, activationFunction: new IdentityActivation<double>()),
                    })), Values(4, 3), Values(4, 1));
            case "ConvolutionalNeuralNetwork":
                return (new ConvolutionalNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
                    InputType.ThreeDimensional, NeuralNetworkTaskType.Regression, inputHeight: 5, inputWidth: 5, inputDepth: 1, outputSize: 2,
                    layers: new List<ILayer<double>>
                    {
                        new ConvolutionalLayer<double>(2, 3, 1, 0, activationFunction: new ReLUActivation<double>()),
                        new FlattenLayer<double>(),
                        new DenseLayer<double>(2, activationFunction: new IdentityActivation<double>()),
                    })), Values(3, 1, 5, 5), Values(3, 2));
            case "Transformer":
                var tokens = new Tensor<double>(Enumerable.Range(0, 8).Select(i => (double)(i % 4)).ToArray(), [2, 4]);
                return (new Transformer<double>(new TransformerArchitecture<double>(
                    inputType: InputType.TwoDimensional, taskType: NeuralNetworkTaskType.SequenceClassification,
                    numEncoderLayers: 1, numDecoderLayers: 0, numHeads: 2, modelDimension: 8, feedForwardDimension: 8,
                    inputSize: 4, outputSize: 2, maxSequenceLength: 4, vocabularySize: 4)),
                    tokens, new Tensor<double>([1.0, 0.0, 0.0, 1.0], [2, 2]));
            default:
                throw new ArgumentOutOfRangeException(nameof(name), name, "There is no such model.");
        }
    }

    private static Tensor<double> Values(params int[] shape)
    {
        int length = shape.Aggregate(1, (product, size) => product * size);
        return new Tensor<double>(Enumerable.Range(0, length).Select(i => (i * 7 % 11 - 5) / 5.0).ToArray(), shape);
    }
}
