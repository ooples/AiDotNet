using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AiDotNet.ComputerVision.Segmentation.Medical;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Newtonsoft.Json.Linq;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.NeuralNetworks;

// Temporary measurements for local/proven-networks; not for a release.
public class ProbeTests
{
    private readonly ITestOutputHelper _out;
    public ProbeTests(ITestOutputHelper output) => _out = output;

    [Theory]
    [InlineData("ConvolutionalNeuralNetwork", "pic2.1")]
    [InlineData("VoxelCNN", "shapes.1")]
    public void SavedFile(string model, string data)
    {
        string root = (Environment.GetEnvironmentVariable("SAVED_MODELS") ?? throw new InvalidOperationException("Set SAVED_MODELS.")).TrimEnd('/', '\\') + "/";
        byte[] file = File.ReadAllBytes($"{root}test-files/{model}.{data}.bin");
        int at = 40 + model.Length;
        int columns = BitConverter.ToInt32(file, at), classes = BitConverter.ToInt32(file, at + 4), third = BitConverter.ToInt32(file, at + 8);
        double[] Doubles(int from) => Enumerable.Range(0, columns).Select(i => BitConverter.ToDouble(file, from + 8 * i)).ToArray();
        var mean = Doubles(at + 12);
        var std = Doubles(at + 12 + 8 * columns);
        using var network = model == "VoxelCNN"
            ? (NeuralNetworkBase<double>)new VoxelCNN<double>(new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
                inputDepth: 16, inputHeight: 16, inputWidth: 16, outputSize: classes), options: new VoxelCNNOptions { VoxelResolution = 16 })
            : new ConvolutionalNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
                inputDepth: 1, inputHeight: 8, inputWidth: 8, outputSize: classes));
        byte[] own = network.Serialize();
        int start = -1;
        for (int i = at + 12; i < file.Length - 4 && start < 0; i++) if (file[i] == own[0] && file[i + 1] == own[1] && file[i + 2] == own[2] && file[i + 3] == own[3]) start = i;
        _out.WriteLine($"columns {columns}, classes {classes}, third {third}, stats end {at + 12 + 16 * columns}, payload {start}, mean {mean[0]}, std {std[0]}");
        network.Deserialize(file.Skip(start).ToArray());
        foreach (var layer in network.Layers.OfType<Conv3DLayer<double>>()) _out.WriteLine("filters " + layer.GetTrainableParameters()[0].Shape[0]);
        var rows = File.ReadAllLines($"{root}data/{data}.test.csv").Where(l => l.Length > 0 && (char.IsDigit(l[0]) || l[0] == '-')).Select(l => l.Split(',').Take(columns).Select(double.Parse).ToArray()).ToList();
        var expected = JObject.Parse(File.ReadAllText($"{root}test-files/{model}.{data}.json"))["answers"]!["confidence"]!.Select(v => (double)v).ToArray();
        int[] shape = model == "VoxelCNN" ? new[] { rows.Count, 1, 16, 16, 16 } : new[] { rows.Count, 1, 8, 8 };
        foreach (var (name, scale) in new (string, Func<double, int, double>)[] { ("raw", (v, _) => v), ("standardised", (v, i) => (v - mean[i]) / std[i]) })
        {
            var x = new Tensor<double>(rows.SelectMany(r => r.Select(scale)).ToArray(), shape);
            foreach (var net in new[] { network, (NeuralNetworkBase<double>)network.DeepCopy() })
            {
                var actual = net.Predict(x).ToArray();
                int n = Math.Min(actual.Length, expected.Length);
                if (name == "standardised")
                {
                    Assert.Equal(expected.Length, actual.Length);
                    for (int i = 0; i < n; i++) Assert.Equal(expected[i], actual[i], 9);
                }

                _out.WriteLine($"{name}: {actual.Length} answers, {expected.Length} saved, largest gap {Enumerable.Range(0, n).Max(i => Math.Abs(actual[i] - expected[i])):E2}");
            }
        }
    }

    private static List<double[]> Weights(NeuralNetworkBase<float> network) => network.GetParameterChunks().Select(c => c.ToArray().Select(v => (double)v).ToArray()).ToList();

    private static double Distance(List<double[]> a, List<double[]> b) => Math.Sqrt(a.Zip(b, (p, q) => p.Zip(q, (u, v) => (u - v) * (u - v)).Sum()).Sum());

    private List<double[]> Train(Func<NeuralNetworkBase<float>> create, Tensor<float> x, Tensor<float> y, bool compile, Action<NeuralNetworkBase<float>>? change, int before = 4, int after = 4)
    {
        using var network = create();
        network.SetTrainingMode(true);
        var saved = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compile });
            for (int i = 0; i < before; i++) network.Train(x, y);
            if (before == 1) _out.WriteLine($"compile {compile}: loss of step 1 {network.GetLastLoss():R}");
            change?.Invoke(network);
            var log = EagerTrainingLog.Collect();
            for (int i = 0; i < after; i++) network.Train(x, y);
            if (compile) _out.WriteLine($"uncompiled steps {log.StepCount}, reason {log.Reason}");
            return Weights(network);
        }
        finally
        {
            TensorCodecOptions.SetCurrent(saved);
            CompiledTapeTrainingStep<float>.Invalidate(network);
        }
    }

    private void Compare(string name, Func<NeuralNetworkBase<float>> create, Tensor<float> x, Tensor<float> y, Action<NeuralNetworkBase<float>>? change, int before = 4, int after = 4)
    {
        List<double[]> start;
        using (var n = create()) { n.Predict(x); start = Weights(n); }
        var eager = Train(create, x, y, false, change, before, after);
        var compiled = Train(create, x, y, true, change, before, after);
        _out.WriteLine($"{name}: update {Distance(start, eager):E3}, compiled {Distance(start, compiled):E3}, gap {Distance(eager, compiled):E3}");
        if (change is null) return;
        _out.WriteLine($"   effect uncompiled {Distance(eager, Train(create, x, y, false, null, before, after)):E3}, compiled {Distance(compiled, Train(create, x, y, true, null, before, after)):E3}");
    }

    private static Tensor<float> Data(params int[] shape) => new(Enumerable.Range(0, shape.Aggregate(1, (a, b) => a * b)).Select(i => (float)(Math.Sin(i * 0.7391 + 0.3) + 0.5 * Math.Cos((double)i * i * 0.0137))).ToArray(), shape);

    [Fact]
    public void Moe()
    {
        NeuralNetworkBase<float> Create() => new MixtureOfExpertsNeuralNetwork<float>(new MixtureOfExpertsOptions<float> { InputDim = 6, OutputDim = 8, Seed = 5 },
            new NeuralNetworkArchitecture<float>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 6, outputSize: 2) { RandomSeed = 5 });
        var x = Data(8, 6);
        var y = Data(8, 2);
        Compare("moe 1+0", Create, x, y, null, 1, 0);
        Compare("moe 1+1", Create, x, y, null, 1, 1);
        Compare("moe 4+4", Create, x, y, null);
        Compare("moe weight", Create, x, y, n => { foreach (var l in n.Layers.OfType<MixtureOfExpertsLayer<float>>()) { _out.WriteLine($"weight {l.AuxiliaryLossWeight}"); l.AuxiliaryLossWeight *= 50; } });
    }

    [Fact]
    public void NnUNetRate()
    {
        NeuralNetworkBase<float> Create() => new NnUNet<float>(new NeuralNetworkArchitecture<float>(InputType.ThreeDimensional, NeuralNetworkTaskType.ImageSegmentation,
            inputDepth: 1, inputHeight: 16, inputWidth: 16, outputSize: 2) { RandomSeed = 5 }, options: new NnUNetOptions { NumClasses = 2, ModelSize = NnUNetModelSize.UNet2D, Seed = 5 });
        var x = Data(2, 1, 16, 16);
        var y = new Tensor<float>(Enumerable.Range(0, 512).Select(i => i % 16 < 8 ? 0f : 1f).ToArray(), new[] { 2, 16, 16 });
        using (var n = Create())
        {
            n.Predict(x);
            var o = (GradientBasedOptimizerBase<float, Tensor<float>, Tensor<float>>)n.ResolveTrainingOptimizer()!;
            _out.WriteLine($"rate {o.GetCurrentLearningRate()}");
            for (int i = 0; i < 3; i++) n.Train(x, y);
            _out.WriteLine($"rate after 3 {o.GetCurrentLearningRate()}, loss {n.GetLastLoss()}, parameters {n.ParameterCount}");
        }
        Compare("nnunet", Create, x, y, null, 2, 2);
        Compare("nnunet rate", Create, x, y, n => { var o = (GradientBasedOptimizerBase<float, Tensor<float>, Tensor<float>>)n.ResolveTrainingOptimizer()!; o.SetScheduledLearningRate(o.GetCurrentLearningRate() * 0.5); }, 2, 2);
    }

    // One uint8 array of a .npz file.
    private static (byte[] Values, int[] Shape) Npy(System.IO.Compression.ZipArchive zip, string name)
    {
        using var memory = new MemoryStream();
        using (var entry = zip.GetEntry(name + ".npy")!.Open()) entry.CopyTo(memory);
        byte[] all = memory.ToArray();
        int header = 10 + BitConverter.ToUInt16(all, 8);
        string text = System.Text.Encoding.ASCII.GetString(all, 10, header - 10);
        if (all[6] != 1 || !text.Contains("|u1") || text.Contains("'fortran_order': True")) throw new InvalidDataException(text);
        int open = text.IndexOf('('), close = text.IndexOf(')');
        var shape = text.Substring(open + 1, close - open - 1).Split(',').Where(v => v.Trim().Length > 0).Select(int.Parse).ToArray();
        return (all.Skip(header).ToArray(), shape);
    }

    // OrganMNIST3D (MedMNIST v2, CC BY 4.0), 28^3, padded to 32^3; at 16^3 the mean of every 2x2x2 cells.
    // ORGAN_NPZ names organmnist3d.npz. Runs until 50 epochs or 40 minutes of training per network.
    [Theory]
    [InlineData(16, 2, 16, 401)]
    [InlineData(16, 3, 48, 401)]
    [InlineData(16, 2, 16, 1)]
    [InlineData(16, 3, 48, 1)]
    [InlineData(16, 2, 16, 2)]
    [InlineData(16, 3, 48, 2)]
    [InlineData(32, 2, 16, 401)]
    [InlineData(32, 3, 48, 401)]
    public void VoxelBench(int side, int blocks, int filters, int seed)
    {
        using var zip = System.IO.Compression.ZipFile.OpenRead(Environment.GetEnvironmentVariable("ORGAN_NPZ") ?? throw new InvalidOperationException("Set ORGAN_NPZ."));
        (double[][] X, int[] Y) Part(string part)
        {
            var (pixels, shape) = Npy(zip, part + "_images");
            int rows = shape[0], cells = 28 * 28 * 28, pool = 32 / side;
            var x = Enumerable.Range(0, rows).Select(r =>
            {
                var row = new double[side * side * side];
                for (int i = 0; i < cells; i++)
                {
                    int d = (i / 784 + 2) / pool, h = (i / 28 % 28 + 2) / pool, w = (i % 28 + 2) / pool;
                    row[(d * side + h) * side + w] += pixels[r * cells + i] / 255.0 / (pool * pool * pool);
                }

                return row;
            }).ToArray();
            return (x, Npy(zip, part + "_labels").Values.Select(v => (int)v).ToArray());
        }

        var (x, y) = Part("train");
        var (testX, testY) = Part("test");
        double mean = x.Average(r => r.Average()), std = Math.Sqrt(x.Average(r => r.Average(v => (v - mean) * (v - mean))));
        Tensor<double> Batch(double[][] from, IEnumerable<int> rows)
        {
            var list = rows.ToList();
            return new Tensor<double>(list.SelectMany(r => from[r].Select(v => (v - mean) / std)).ToArray(), new[] { list.Count, 1, side, side, side });
        }

        using var network = new VoxelCNN<double>(new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
            inputDepth: side, inputHeight: side, inputWidth: side, outputSize: 11) { RandomSeed = seed },
            options: new VoxelCNNOptions { Seed = seed, VoxelResolution = side, NumConvBlocks = blocks, BaseFilters = filters });
        double Accuracy()
        {
            network.SetTrainingMode(false);
            int right = 0;
            for (int from = 0; from < testX.Length; from += 32)
            {
                var rows = Enumerable.Range(from, Math.Min(32, testX.Length - from)).ToList();
                var p = network.Predict(Batch(testX, rows)).ToArray();
                right += rows.Count(r => Enumerable.Range(0, 11).OrderByDescending(c => p[(r - from) * 11 + c]).First() == testY[r]);
            }

            return right / (double)testX.Length;
        }

        var random = new Random(seed);
        var clock = new System.Diagnostics.Stopwatch();
        string name = $"side {side}, blocks {blocks}, filters {filters}, seed {seed}";
        for (int epoch = 1; epoch <= 50 && clock.Elapsed.TotalMinutes < 40; epoch++)
        {
            var order = Enumerable.Range(0, x.Length).OrderBy(_ => random.Next()).ToArray();
            network.SetTrainingMode(true);
            clock.Start();
            double loss = 0;
            int steps = 0;
            for (int from = 0; from + 32 <= order.Length; from += 32, steps++)
            {
                var rows = order.Skip(from).Take(32).ToArray();
                var target = new double[32 * 11];
                for (int r = 0; r < 32; r++) target[r * 11 + y[rows[r]]] = 1;
                network.Train(Batch(x, rows), new Tensor<double>(target, new[] { 32, 11 }));
                loss += network.GetLastLoss();
            }

            clock.Stop();
            if (epoch is 1 or 2 or 5 or 10 or 20 or 30 or 40 or 50)
                _out.WriteLine($"{name}: epoch {epoch}, loss {loss / steps:0.0000}, test accuracy {Accuracy():0.0000}, trained {clock.Elapsed.TotalSeconds:0} s on {Environment.ProcessorCount} cores");
        }

        network.SetTrainingMode(false);
        _out.WriteLine($"{name}: {network.ParameterCount} parameters, file {network.Serialize().Length} bytes");
    }
}
