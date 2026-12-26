using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Tabular;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// GANDALFNetwork used to be the gated stages and one dense layer, and its stages held their matrices as [outputs, inputs].
/// These tests write such a file themselves and calculate its answers with plain loops.
/// </summary>
public class GANDALFNetworkEarlierFileTests
{
    private const int Features = 3, Stages = 2, Classes = 3;

    private static readonly double[] Sparsity = { 0.6, 0.25 };

    private static double[] Wave(int length, double scale, double phase)
        => Enumerable.Range(0, length).Select(i => scale * Math.Sin(phase + 1.7 * i)).ToArray();

    private static double[,] Matrix(int rows, int columns, double scale, double phase)
    {
        var values = Wave(rows * columns, scale, phase);
        var matrix = new double[rows, columns];
        Buffer.BlockCopy(values, 0, matrix, 0, values.Length * sizeof(double));
        return matrix;
    }

    // The stages as the earlier file holds them: a matrix has one row per output.
    private static readonly (double[] Mask, double[,] Gate, double[] GateBias, double[,] Candidate, double[] CandidateBias)[] Saved =
        Enumerable.Range(0, Stages).Select(s => (
        Wave(Features, 0.5, 0.3 + s),
        Matrix(2 * Features, 2 * Features, 0.9, 1.0 + s), Wave(2 * Features, 0.3, 2.0 + s),
        Matrix(Features, 2 * Features, 0.8, 3.0 + s), Wave(Features, 0.2, 4.0 + s))).ToArray();

    // The dense layer behind the stages, [inputs, outputs] then and now.
    private static readonly double[,] Head = Matrix(Features, Classes, 1.1, 0.4);
    private static readonly double[] HeadBias = Wave(Classes, 0.4, 5.0);

    private static double[] TimesRows(double[,] weights, double[] bias, double[] input)
        => bias.Select((b, o) => b + input.Select((v, i) => weights[o, i] * v).Sum()).ToArray();

    private static double[] Softmax(double[] scores)
    {
        double max = scores.Max();
        var weights = scores.Select(v => Math.Exp(v - max)).ToArray();
        return weights.Select(v => v / weights.Sum()).ToArray();
    }

    private static double Sigmoid(double v) => 1 / (1 + Math.Exp(-v));

    // t_softmax(mask, relu(sparsity)) of the paper's authors.
    private static double[] MaskOf(int stage)
    {
        double max = Saved[stage].Mask.Max();
        return Softmax(Saved[stage].Mask
            .Select(m => m - max + Math.Log(Math.Max(0, m - max + Math.Max(0, Sparsity[stage])) + 1e-8)).ToArray());
    }

    private static double[] Representation(double[] x)
    {
        var h = x;
        for (int s = 0; s < Stages; s++)
        {
            var mask = MaskOf(s);
            var gates = TimesRows(Saved[s].Gate, Saved[s].GateBias, x.Select((v, f) => v * mask[f]).Concat(h).ToArray())
                .Select(Sigmoid).ToArray();
            var before = h;
            var candidate = TimesRows(Saved[s].Candidate, Saved[s].CandidateBias,
                before.Select((v, f) => v * gates[Features + f]).Concat(x).ToArray()).Select(Math.Tanh).ToArray();
            h = before.Select((v, f) => (1 - gates[f]) * v + gates[f] * candidate[f]).ToArray();
        }
        return h;
    }

    private static double[] Probabilities(double[] x)
    {
        var h = Representation(x);
        return Softmax(HeadBias.Select((b, o) => b + h.Select((v, i) => v * Head[i, o]).Sum()).ToArray());
    }

    private static readonly double[][] Rows =
        Enumerable.Range(0, 5).Select(r => Wave(Features, 1.5, 0.8 * r)).ToArray();

    private static Tensor<double> Input() => new([Rows.Length, Features], new Vector<double>(Rows.SelectMany(r => r).ToArray()));

    // Masks, sparsities, gate matrices, candidate matrices: the order of the layer's parameter vector.
    private static double[] SavedValues()
        => Saved.SelectMany(s => s.Mask).Concat(Sparsity)
            .Concat(Saved.SelectMany(s => s.Gate.Cast<double>().Concat(s.GateBias)))
            .Concat(Saved.SelectMany(s => s.Candidate.Cast<double>().Concat(s.CandidateBias))).ToArray();

    private static void WriteShape(BinaryWriter writer, params int[] shape)
    {
        writer.Write(shape.Length);
        foreach (int size in shape) writer.Write(size);
    }

    private static void WriteLayout(BinaryWriter writer, int transposedStages = Stages, bool withSparsity = true)
    {
        writer.Write(0); // no values of its own outside the tensors
        WriteShape(writer, Features);
        writer.Write(withSparsity ? Stages + 1 : Stages);
        for (int s = 0; s < Stages; s++) WriteShape(writer, Features);
        if (withSparsity) WriteShape(writer, Stages);
        writer.Write(0); // buffers
        writer.Write(2 * Stages);
        for (int s = 0; s < Stages; s++)
        {
            Projection(2 * Features, 2 * Features, 2 * Features);
            if (s < transposedStages) Projection(Features, Features, 2 * Features);
            else Projection(Features, 2 * Features, Features);
        }

        void Projection(int outputs, int rows, int columns)
        {
            writer.Write(0);
            WriteShape(writer, 2 * Features);
            writer.Write(2);
            WriteShape(writer, rows, columns);
            WriteShape(writer, outputs);
            writer.Write(0);
            writer.Write(0);
        }
    }

    private static ParameterLayoutNode Layout(int transposedStages = Stages, bool withSparsity = true)
    {
        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true)) WriteLayout(writer, transposedStages, withSparsity);
        stream.Position = 0;
        using var reader = new BinaryReader(stream);
        return ParameterLayoutNode.Read(reader);
    }

    private static NeuralNetworkArchitecture<double> Architecture(List<ILayer<double>>? layers = null)
        => new(InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification, inputSize: Features, outputSize: Classes, layers: layers);

    /// <summary>
    /// The file of the earlier network. The parts around the stages come from a network of today with the same two layers,
    /// because they haven't changed; the record of the stages is written here.
    /// </summary>
    private static byte[] EarlierFile()
    {
        var head = new DenseLayer<double>(Classes, (IActivationFunction<double>)new SoftmaxActivation<double>());
        head.ResolveFromShape([Features]);
        head.SetParameters(new Vector<double>(Head.Cast<double>().Concat(HeadBias).ToArray()));
        byte[] current = new GANDALFNetwork<double>(Architecture([new GandalfGFLULayer<double>(Features, Stages), head])).Serialize();

        using var source = new MemoryStream(current);
        using var reader = new BinaryReader(source, System.Text.Encoding.UTF8);
        source.Position = SavedNetworkHeader.ReadPrefix(source);
        Assert.Equal(SerializedParameterEncoding.Float64, SavedNetworkHeader.ReadDescriptor(Architecture(), reader, adopt: false).Encoding);
        int stagesAt = checked((int)source.Position);

        using var file = new MemoryStream();
        using var writer = new BinaryWriter(file, System.Text.Encoding.UTF8);
        writer.Write(current, 0, stagesAt - 2 * sizeof(int));
        writer.Write(0); // the network made its layers itself; its architecture named none
        writer.Write(2);

        writer.Write(reader.ReadString()); // the layer's type
        for (int shape = 0; shape < 2; shape++) WriteShape(writer, Enumerable.Range(0, reader.ReadInt32()).Select(_ => reader.ReadInt32()).ToArray());
        var settings = Enumerable.Range(0, reader.ReadInt32()).Select(_ => (Key: reader.ReadString(), Value: reader.ReadString()))
            .Where(setting => setting.Key is not ("dropoutRate" or "initialFeatureSparsity" or "learnSparsity")).ToArray();
        writer.Write(settings.Length);
        foreach (var (key, value) in settings)
        {
            writer.Write(key);
            writer.Write(value);
        }

        Assert.True(reader.ReadBoolean());
        ParameterLayoutNode.Read(reader);
        writer.Write(true);
        WriteLayout(writer);

        var values = SavedValues();
        Assert.Equal(values.Length, reader.ReadInt32());
        source.Position += values.Length * sizeof(double);
        writer.Write(values.Length);
        foreach (double value in values) writer.Write(value);
        writer.Write(current, (int)source.Position, current.Length - (int)source.Position);
        writer.Flush();
        return file.ToArray();
    }

    private static GANDALFNetwork<double> Opened()
    {
        var network = new GANDALFNetwork<double>(Architecture());
        network.Deserialize(EarlierFile());
        return network;
    }

    private static void AssertAnswersAsBefore(GANDALFNetwork<double> network)
    {
        var expected = Rows.SelectMany(Probabilities).ToArray();
        var actual = network.Predict(Input()).ToVector().ToArray();
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 12);
    }

    [Fact(Timeout = 60000)]
    public async Task EarlierFile_GivesTheSameProbabilities()
    {
        await Task.Yield();
        var network = Opened();
        AssertAnswersAsBefore(network);
        Assert.Equal(2, network.Layers.Count);
        Assert.Equal(Stages, network.NumStages);

        // Saved again, it is a file of today's arrangement with the same answers.
        var again = new GANDALFNetwork<double>(Architecture());
        again.Deserialize(network.Serialize());
        AssertAnswersAsBefore(again);
    }

    [Fact(Timeout = 60000)]
    public async Task EarlierFile_GivesTheSameImportance()
    {
        await Task.Yield();
        // That version averaged the masks over the stages.
        var importance = Opened().GetFeatureImportance();
        Assert.Equal(Features, importance.Count);
        for (int f = 0; f < Features; f++)
            Assert.Equal(Enumerable.Range(0, Stages).Average(s => MaskOf(s)[f]), importance[$"feature_{f}"], 12);
    }

    [Fact(Timeout = 120000)]
    public async Task EarlierFile_CanBeTrainedFurther()
    {
        await Task.Yield();
        var network = Opened();
        var target = new Tensor<double>([Rows.Length, Classes]);
        for (int r = 0; r < Rows.Length; r++) target[r, r % Classes] = 1;
        double Loss()
        {
            var p = network.Predict(Input());
            return -Enumerable.Range(0, Rows.Length).Average(r => Math.Log(p[r, r % Classes]));
        }

        double before = Loss();
        for (int step = 0; step < 60; step++) network.Train(Input(), target);
        double after = Loss();
        Assert.True(after < before, $"The loss went from {before} to {after}.");
    }

    [Fact]
    public void EarlierStages_SavedAlone_GiveTheSameOutput()
    {
        var layer = new GandalfGFLULayer<double>(Features, Stages);
        using var current = new MemoryStream();
        using (var writer = new BinaryWriter(current, System.Text.Encoding.UTF8, leaveOpen: true)) layer.Serialize(writer);
        var values = SavedValues();
        current.Position = 0;
        using var reader = new BinaryReader(current);
        int magic = reader.ReadInt32();
        ParameterLayoutNode.Read(reader);
        // The layer's shape and buffers follow, then the values, which end the record.
        byte[] between = reader.ReadBytes((int)(current.Length - current.Position) - values.Length * sizeof(double));

        using var earlier = new MemoryStream();
        using (var writer = new BinaryWriter(earlier, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            writer.Write(magic);
            WriteLayout(writer);
            writer.Write(between);
            foreach (double value in values) writer.Write(value);
        }

        earlier.Position = 0;
        using var file = new BinaryReader(earlier);
        layer.Deserialize(file);
        var expected = Rows.SelectMany(Representation).ToArray();
        var actual = layer.Forward(Input()).ToVector().ToArray();
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 12);
    }

    [Theory]
    [InlineData(1, true)] // only one stage in the earlier arrangement
    [InlineData(Stages, false)] // stages of a still earlier version, which had no sparsities
    public void OtherStages_AreRefusedBeforeAnythingChanges(int transposedStages, bool withSparsity)
    {
        var layer = new GandalfGFLULayer<double>(Features, Stages);
        var before = layer.Forward(Input()).ToVector().ToArray();
        var error = Assert.Throws<InvalidDataException>(() => layer.ApplyParameterLayout(Layout(transposedStages, withSparsity)));
        Assert.Contains("earlier version", error.Message);
        Assert.Equal(before, layer.Forward(Input()).ToVector().ToArray());
    }
}
