using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.ContinualLearning.Strategies;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.ContinualLearning;

/// <summary>
/// GEM / A-GEM (Lopez-Paz and Ranzato 2017; Chaudhry et al. 2019): the projection QP covers every stored
/// constraint, and the constraint directions are memory gradients at the current parameters (issue #2936).
/// </summary>
public class GEMReferenceGradientTests
{
    private sealed class TensorDataset : IDataset<double, Tensor<double>, Tensor<double>>
    {
        private readonly List<Tensor<double>> _inputs;
        private readonly List<Tensor<double>> _outputs;

        public TensorDataset(List<Tensor<double>> inputs, List<Tensor<double>> outputs)
        {
            _inputs = inputs;
            _outputs = outputs;
        }

        public int Count => _inputs.Count;
        public IReadOnlyList<Tensor<double>> Inputs => _inputs;
        public IReadOnlyList<Tensor<double>> Outputs => _outputs;
        public bool HasLabels => true;
        public Tensor<double> GetInput(int index) => _inputs[index];
        public Tensor<double> GetOutput(int index) => _outputs[index];
        public (Tensor<double> Input, Tensor<double> Output) GetSample(int index) => (_inputs[index], _outputs[index]);
        public IDataset<double, Tensor<double>, Tensor<double>> Subset(int[] indices) =>
            new TensorDataset(indices.Select(i => _inputs[i]).ToList(), indices.Select(i => _outputs[i]).ToList());
        public IDataset<double, Tensor<double>, Tensor<double>> Except(int[] indices)
        {
            var exclude = new HashSet<int>(indices);
            return Subset(Enumerable.Range(0, Count).Where(i => !exclude.Contains(i)).ToArray());
        }
        public IDataset<double, Tensor<double>, Tensor<double>> Merge(IDataset<double, Tensor<double>, Tensor<double>> other) =>
            throw new NotSupportedException();
        public IDataset<double, Tensor<double>, Tensor<double>> AddSamples(Tensor<double>[] inputs, Tensor<double>[] outputs) =>
            throw new NotSupportedException();
        public IDataset<double, Tensor<double>, Tensor<double>> RemoveSamples(int[] indices) => Except(indices);
        public IDataset<double, Tensor<double>, Tensor<double>> UpdateLabels(int[] indices, Tensor<double>[] labels) =>
            throw new NotSupportedException();
        public IDataset<double, Tensor<double>, Tensor<double>> Shuffle(Random? random = null) => Clone();
        public (IDataset<double, Tensor<double>, Tensor<double>> Train, IDataset<double, Tensor<double>, Tensor<double>> Test) Split(
            double trainRatio = 0.8, Random? random = null) => throw new NotSupportedException();
        public int[] GetIndices() => Enumerable.Range(0, Count).ToArray();
        public IDataset<double, Tensor<double>, Tensor<double>> Clone() =>
            new TensorDataset(new List<Tensor<double>>(_inputs), new List<Tensor<double>>(_outputs));
    }

    private static NeuralNetwork<double> Net()
    {
        var net = new NeuralNetwork<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 1,
            layers: new List<ILayer<double>> { new DenseLayer<double>(1, (IActivationFunction<double>)new IdentityActivation<double>()) }));
        net.SetParameters(new Vector<double>(new[] { 0.3, -0.2, 0.1 }));
        return net;
    }

    private static TensorDataset Task0()
    {
        double[][] x = { new[] { 1, 0.5 }, new[] { -0.3, 0.8 }, new[] { 0.2, -1.0 }, new[] { 0.7, 0.1 } };
        double[] y = { 1, -0.5, 0.3, 0.9 };
        return new TensorDataset(
            x.Select(r => new Tensor<double>(new[] { 1, 2 }, new Vector<double>(r))).ToList(),
            y.Select(v => new Tensor<double>(new[] { 1, 1 }, new Vector<double>(new[] { v }))).ToList());
    }

    private static double Dot(double[] a, double[] b) => a.Zip(b, (p, q) => p * q).Sum();

    [Fact]
    public void Gem_QpKeepsConstraintsTheUnprojectedGradientAlreadySatisfied()
    {
        var net = Net();
        var gem = new GradientEpisodicMemory<double, Tensor<double>, Tensor<double>>(
            new MeanSquaredErrorLoss<double>(), new GEMOptions<double> { NormalizeGradients = false });
        var g1 = new[] { 1.0, 0, 0 };
        var g2 = new[] { -1.0, -0.5, 0 };
        gem.StoreTaskGradient(new Vector<double>(g1)); gem.FinalizeTask(net);
        gem.StoreTaskGradient(new Vector<double>(g2)); gem.FinalizeTask(net);

        var gp = gem.AdjustGradients(net, new Vector<double>(new[] { -1.0, 1, 0 })).ToArray();

        // The GEM QP over all constraints (scipy SLSQP): g' = 0. Projecting on g1 alone gave (0, 1, 0), g'.g2 = -0.5.
        Assert.True(Dot(gp, g1) >= -1e-9);
        Assert.True(Dot(gp, g2) >= -1e-9);
        foreach (double v in gp) Assert.Equal(0.0, v, 9);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void GemAndAgem_ProjectOntoTheMemoryGradientAtTheCurrentParameters(bool agem)
    {
        var net = Net();
        var loss = new MeanSquaredErrorLoss<double>();
        var gem = new GradientEpisodicMemory<double, Tensor<double>, Tensor<double>>(
            loss, new GEMOptions<double> { NormalizeGradients = false, UseAGEM = agem, MemorySizePerTask = 4, GradientBatchSize = 64 });
        var data = Task0();
        gem.PrepareForTask(net, data);
        gem.FinalizeTask(net); // no stored task gradient: the old code kept a zero vector and never projected

        // Train "task 1" for a while: the reference gradient must be the one at THESE parameters.
        net.SetParameters(new Vector<double>(new[] { -0.4, 0.6, 0.25 }));
        var memory = new double[3];
        for (int i = 0; i < data.Count; i++)
        {
            var gi = net.ComputeGradients(data.GetInput(i), data.GetOutput(i), loss).ToArray();
            for (int k = 0; k < 3; k++) memory[k] += gi[k] / data.Count;
        }

        // g = -g_mem + u with u orthogonal to g_mem: the projection must remove exactly the -g_mem part.
        var u = new[] { memory[1], -memory[0], 0.0 };
        var g = memory.Select((m, k) => -m + u[k]).ToArray();
        var gp = gem.AdjustGradients(net, new Vector<double>(g)).ToArray();

        Assert.Equal(0.0, Dot(gp, memory), 9);
        for (int k = 0; k < 3; k++) Assert.Equal(u[k], gp[k], 9);
    }
}
