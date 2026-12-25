using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LoRA.Adapters;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// A network's file has every weight once, also when layers are inside other layers, and what the network's own weights do
/// not include (the frozen layer under an adapter, running statistics) stays in it.
/// </summary>
public class NestedLayerFileTests
{
    private const int Width = 8;

    [Theory(Timeout = 120000)]
    [InlineData("MixtureOfExperts")]
    [InlineData("GRU")]
    public async Task AFile_HasTheWeightsOnce(string model)
    {
        await Task.Yield();
        using NeuralNetworkBase<float> network = model == "GRU"
            ? new GRUNeuralNetwork<float>()
            : new MixtureOfExpertsNeuralNetwork<float>();
        network.Predict(new Tensor<float>([128])); // Layers that size themselves on first use have their weights now.
        long weights = (long)network.GetParameters().Length * sizeof(float);
        long file = network.Serialize().LongLength;
        // Room for the description of the layers, and not for a second copy of the weights.
        Assert.InRange(file, weights, weights + weights / 2 + 65536);
    }

    [Theory(Timeout = 120000)]
    [InlineData("two levels", false)]
    [InlineData("list", false)]
    [InlineData("statistics", false)]
    [InlineData("frozen", true)]
    [InlineData("notes its values", true)]
    public async Task ALoadedNetwork_GivesTheSameAnswers(string kind, bool keepsValues)
    {
        await Task.Yield();
        var random = new Random(5);
        var input = Values(random, 6, Width);
        using var network = Network(kind);
        for (int step = 0; step < 3; step++) network.Train(input, Values(random, 6, 1));
        network.SetTrainingMode(false);
        var expected = network.Predict(input);

        byte[] saved = network.Serialize();
        byte[] older = InTheOlderForm(network, saved, out var descriptions);
        Assert.Equal(11, BitConverter.ToInt32(saved, sizeof(int)));
        Assert.Contains(descriptions, text => text.StartsWith("aidotnet-layer-v1:", StringComparison.Ordinal) == keepsValues
            && text.StartsWith("aidotnet-layer-", StringComparison.Ordinal));
        if (!keepsValues) Assert.True(saved.Length < older.Length, $"{saved.Length} bytes, with values {older.Length}.");

        AssertLoads(saved);
        AssertLoads(older);

        void AssertLoads(byte[] file)
        {
            using var loaded = Network(kind);
            loaded.Deserialize(file);
            loaded.SetTrainingMode(false);
            var actual = loaded.Predict(input);
            Assert.Equal(expected.Length, actual.Length);
            for (int i = 0; i < expected.Length; i++) Assert.Equal(expected.GetFlat(i), actual.GetFlat(i), 12);
        }
    }

    /// <summary>A layer described on its own, without a network that saves its weights, still has them.</summary>
    [Fact]
    public void ALayerOnItsOwn_IsDescribedWithItsValues()
    {
        var expert = new ExpertLayer<double>(new List<ILayer<double>> { new DenseLayer<double>(Width) }, [Width], [Width]);
        expert.Forward(Values(new Random(3), 2, Width));
        Assert.StartsWith("aidotnet-layer-v1:", AiDotNet.Serialization.LayerStateBag.FormatCloneObject(expert), StringComparison.Ordinal);
    }

    private static Tensor<double> Values(Random random, int rows, int columns)
    {
        var values = new double[rows * columns];
        for (int i = 0; i < values.Length; i++) values[i] = random.NextDouble() * 2 - 1;
        return new Tensor<double>(new[] { rows, columns }, new Vector<double>(values));
    }

    private static FeedForwardNeuralNetwork<double> Network(string kind)
    {
        static ILayer<double> Expert() => new ExpertLayer<double>(
            new List<ILayer<double>> { new DenseLayer<double>(Width), new DenseLayer<double>(Width) }, [Width], [Width]);
        static ILayer<double> Around(ILayer<double> inner) => new ResidualLayer<double>(inner, (IActivationFunction<double>?)null);
        // An adapter takes the size of its own weights from the layer it adapts, so that layer has to know its input.
        static DenseLayer<double> Sized(DenseLayer<double> layer)
        {
            layer.ResolveFromShape([Width]);
            return layer;
        }

        ILayer<double> nested = kind switch
        {
            "two levels" => Around(Around(new DenseLayer<double>(Width))),
            "list" => new MixtureOfExpertsLayer<double>(
                new List<ILayer<double>> { Expert(), Expert() }, new DenseLayer<double>(2), [Width], [Width]),
            "statistics" => Around(new BatchNormalizationLayer<double>(Width)),
            "frozen" => Around(new StandardLoRAAdapter<double>(Sized(new DenseLayer<double>(Width)), rank: 2)),
            _ => Around(new RBFLayer<double>(Width, Width)),
        };
        return new FeedForwardNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression, inputSize: Width, outputSize: 1,
            layers: new List<ILayer<double>> { new DenseLayer<double>(Width), nested, new DenseLayer<double>(1) }));
    }

    /// <summary>
    /// The same file as format 10 had it: every layer inside another one is described with its values.
    /// </summary>
    internal static byte[] InTheOlderForm(NeuralNetworkBase<double> network, byte[] saved, out List<string> descriptions)
    {
        descriptions = new List<string>();
        using var source = new MemoryStream(saved, writable: false);
        source.Position = SavedNetworkHeader.ReadPrefix(source);
        using var reader = new BinaryReader(source, Encoding.UTF8, leaveOpen: true);
        int layers = SavedNetworkHeader.ReadDescriptor(network.Architecture, reader, adopt: false).Layers;
        Assert.Equal(network.Layers.Count, layers);

        using var older = new MemoryStream();
        using var writer = new BinaryWriter(older, Encoding.UTF8, leaveOpen: true);
        int copied = 0;
        for (int i = 0; i < layers; i++)
        {
            _ = reader.ReadString();
            SkipValues(sizeof(int)); // The input shape.
            SkipValues(sizeof(int)); // The output shape.
            writer.Write(saved, copied, (int)source.Position - copied);
            for (int entries = reader.ReadInt32(); entries > 0; entries--)
            {
                _ = reader.ReadString();
                descriptions.Add(reader.ReadString());
            }

            copied = (int)source.Position;
            var metadata = Assert.IsAssignableFrom<LayerBase<double>>(network.Layers[i]).GetMetadata();
            writer.Write(metadata.Count);
            foreach (var pair in metadata)
            {
                writer.Write(pair.Key);
                writer.Write(pair.Value);
            }

            if (reader.ReadBoolean()) _ = ParameterLayoutNode.Read(reader);
            SkipValues(sizeof(double));
            SkipValues(sizeof(double)); // The extra parameters.
            for (int buffers = reader.ReadInt32(); buffers > 0; buffers--)
            {
                _ = reader.ReadString();
                int rank = reader.ReadInt32();
                if (rank < 0) continue;
                source.Position += (long)rank * sizeof(int);
                SkipValues(sizeof(double));
            }
        }

        Assert.Equal(0, reader.ReadInt32()); // These networks keep no layers outside their list.
        writer.Write(saved, copied, (int)source.Position - copied);
        // The older format had no learning-rate schedules.
        for (int schedules = reader.ReadInt32(); schedules > 0; schedules--)
        {
            _ = reader.ReadString();
            _ = AiDotNet.LearningRateSchedulers.SavedSchedule.Read(reader);
        }

        copied = (int)source.Position;
        writer.Write(saved, copied, saved.Length - copied);
        writer.Flush();
        byte[] result = older.ToArray();
        BitConverter.GetBytes(10).CopyTo(result, sizeof(int));
        return result;

        void SkipValues(int size)
        {
            int count = reader.ReadInt32();
            source.Position += (long)count * size;
        }
    }
}
