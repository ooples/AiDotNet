using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.PhysicsInformed.Interfaces;
using AiDotNet.PhysicsInformed.PINNs;
using AiDotNet.PhysicsInformed.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Moq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.PhysicsInformed.PINNs;

/// <summary>
/// Regression tests for the per-epoch loss reported by <see cref="MultiScalePINN{T}"/>. The epoch
/// loss is the mean of the per-batch losses, but it was divided by the integer quotient
/// numPoints / batchSize, which drops the trailing partial batch from the count.
/// </summary>
public class MultiScalePINNPrecisionTests
{
    [Fact]
    public void Solve_WithTrailingPartialBatch_ReportsMeanBatchLoss()
    {
        var architecture = new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputSize: 1,
            outputSize: 1);

        // No-op optimizer: this test is about loss bookkeeping, not parameter updates.
        var optimizer = new Mock<IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>>();

        // 300 collocation points with the fixed batch size of 256 -> two batches (256 + 44).
        var pinn = new MultiScalePINN<double>(
            architecture,
            new ConstantResidualPDE(),
            Array.Empty<IBoundaryCondition<double>>(),
            options: new MultiScalePINNOptions { NumCollocationPointsPerScale = 300, UseAdaptiveScaleWeighting = false },
            optimizer: optimizer.Object);

        var history = pinn.Solve(epochs: 1, verbose: false);

        // Every point has residual 1 and the scale weight is 1, so each batch loss is exactly 1.0 and
        // their mean is 1.0. The old divisor 300 / 256 == 1 reported the sum of both batches, 2.0.
        Assert.Single(history.Losses);
        Assert.Equal(1.0, history.Losses[0], 12);
    }

    private static double[] TwoScaleLosses(MultiScalePINNOptions options, int epochs, Action<MultiScalePINNOptions>? update = null)
    {
        options.NumCollocationPointsPerScale = 8;
        var pinn = new MultiScalePINN<double>(
            new NeuralNetworkArchitecture<double>(
                InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 1),
            new ConstantResidualPDE(scales: 2, coupling: 3.0),
            Array.Empty<IBoundaryCondition<double>>(),
            optimizer: new Mock<IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>>().Object,
            options: options);
        Assert.Same(options, pinn.GetOptions());
        update?.Invoke(options);
        return pinn.Solve(epochs, verbose: false).Losses.ToArray();
    }

    [Fact]
    public void Solve_UsesAndValidatesCurrentManualWeights()
    {
        Assert.Equal(new[] { 16.0 }, TwoScaleLosses(new MultiScalePINNOptions(), 1,
            o => o.ManualScaleWeights = new[] { 2.0, 5.0 }));
        Assert.Equal(new[] { 11.0 }, TwoScaleLosses(
            new MultiScalePINNOptions { ManualScaleWeights = new[] { 2.0, 5.0 } }, 1,
            o => o.ManualScaleWeights = null));
        Assert.Throws<ArgumentException>(() => TwoScaleLosses(new MultiScalePINNOptions(), 1,
            o => o.ManualScaleWeights = new[] { 1.0 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => TwoScaleLosses(new MultiScalePINNOptions(), 1,
            o => o.ManualScaleWeights = new[] { 1.0, double.NaN }));
    }

    /// <summary>
    /// Two scales with a residual of 1 each and a coupling residual of 3, so the loss is w1 + w2 + 9 * coupling weight.
    /// </summary>
    [Fact]
    public void Solve_WeighsTheScalesAndTheirCouplingAsConfigured()
    {
        // The coupling loss used to be off by default for double and float, and given weights were ignored.
        Assert.Equal(new[] { 11.0 }, TwoScaleLosses(new MultiScalePINNOptions(), 1));
        Assert.Equal(new[] { 2.0 }, TwoScaleLosses(new MultiScalePINNOptions { CouplingWeight = 0.0 }, 1));
        Assert.Equal(new[] { 2.0 + 5.0 + 4.5 }, TwoScaleLosses(
            new MultiScalePINNOptions { CouplingWeight = 0.5, ManualScaleWeights = new[] { 2.0, 5.0 } }, 1));
        Assert.Throws<ArgumentException>(
            () => TwoScaleLosses(new MultiScalePINNOptions { ManualScaleWeights = new[] { 1.0 } }, 1));
        Assert.Throws<ArgumentOutOfRangeException>(
            () => TwoScaleLosses(new MultiScalePINNOptions { CouplingWeight = double.NaN }, 1));
    }

    [Fact]
    public void Solve_AddsTheNextScaleAfterThePretrainingEpochs()
    {
        MultiScalePINNOptions Sequential(int pretraining)
            => new() { UseSequentialScaleTraining = true, ScalePretrainingEpochs = pretraining };

        Assert.Equal(new[] { 1.0, 1.0, 11.0, 11.0, 11.0, 11.0, 11.0 }, TwoScaleLosses(Sequential(2), 7));

        // Too few epochs for the pretraining: equal shares.
        Assert.Equal(new[] { 1.0, 1.0, 11.0, 11.0 }, TwoScaleLosses(Sequential(100), 4));
    }

    /// <summary>
    /// PDE whose residual is identically 1 on every scale, making every single-scale batch loss exactly 1.
    /// </summary>
    private sealed class ConstantResidualPDE : IMultiScalePDE<double>
    {
        private readonly double _coupling;

        public ConstantResidualPDE(int scales = 1, double coupling = 0.0)
        {
            NumberOfScales = scales;
            _coupling = coupling;
        }

        public int NumberOfScales { get; }
        public double[] ScaleCharacteristicLengths => Enumerable.Repeat(1.0, NumberOfScales).ToArray();
        public int InputDimension => 1;
        public int OutputDimension => 1;
        public string Name => "Constant residual";

        public double ComputeResidual(Vector<double> inputs, Vector<double> outputs, PDEDerivatives<double> derivatives) => 1.0;

        public Tensor<double> ComputeScaleResidual(
            int scaleIndex, Tensor<double> inputs, Tensor<double> outputs, PDEDerivatives<double> derivatives)
            => Tensor<double>.CreateDefault(new[] { inputs.Shape[0] }, 1.0);

        public Tensor<double> ComputeScaleCoupling(
            int coarseIndex,
            int fineIndex,
            Tensor<double> inputs,
            Tensor<double> coarseOutputs,
            Tensor<double> fineOutputs,
            PDEDerivatives<double> coarseDerivatives,
            PDEDerivatives<double> fineDerivatives) => Tensor<double>.CreateDefault(new[] { inputs.Shape[0] }, _coupling);

        public double GetScaleLossWeight(int scaleIndex) => 1.0;

        public int GetScaleOutputDimension(int scaleIndex) => 1;
    }
}
