using System;
using System.Linq;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.PointCloud.Models;
using AiDotNet.NeuralRadianceFields.Models;
using AiDotNet.Regularization;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>A learning rate or weight decay in a model's options is the one its default optimizer trains with (#3176).</summary>
public class ConfiguredTrainingOptionsTests
{
    private static double TrainingRate(IOwnTrainingSetup<double> model)
    {
        using var _ = model as IDisposable;
        return Assert.IsAssignableFrom<AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>>(
            model.ResolveTrainingOptimizer().GetOptions()).InitialLearningRate;
    }

    [Theory]
    [InlineData(0.02)]
    [InlineData(3e-5)]
    public void DefaultOptimizer_TrainsAtTheOptionsRate(double rate)
    {
        Assert.Equal(rate, TrainingRate(new DGCNN<double>(new DGCNNOptions { LearningRate = rate })), 12);
        Assert.Equal(rate, TrainingRate(new PointNet<double>(new PointNetOptions { LearningRate = rate })), 12);
        Assert.Equal(rate, TrainingRate(new NeRF<double>(options: new NeRFOptions { LearningRate = rate })), 12);
        Assert.Equal(rate, TrainingRate(new InstantNGP<double>(new InstantNGPOptions<double>
        {
            LearningRate = rate, HashTableSize = 64, NumLevels = 2, FinestResolution = 32, OccupancyGridResolution = 4,
        })), 12);
    }

    [Fact]
    public void DefaultOptimizer_RefusesARateThatCannotTrain()
        => Assert.Throws<InvalidOperationException>(() => TrainingRate(new DGCNN<double>(new DGCNNOptions { LearningRate = 0 })));

    [Fact]
    public void SuppliedOptimizer_KeepsItsOwnRate()
    {
        using var model = new DGCNN<double>(new DGCNNOptions { LearningRate = 0.02 });
        model.SetBaseTrainOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(model,
            new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.007 }));
        Assert.Equal(0.007, ((IOwnTrainingSetup<double>)model).ResolveTrainingOptimizer().GetOptions().InitialLearningRate, 12);
    }

    [Fact]
    public void Recipe_WeightDecayReachesAdafactor()
    {
        using var model = new AdafactorModel();
        var optimizer = PaperOptimizerFactory.CreateFor<double, Tensor<double>, Tensor<double>>(model);
        Assert.NotNull(optimizer);
        var options = Assert.IsType<AdafactorOptimizerOptions<double, Tensor<double>, Tensor<double>>>(optimizer.GetOptions());
        Assert.Equal(0.03, options.WeightDecay, 12);
    }

    [Theory]
    [InlineData(0.0, 0.0)]
    [InlineData(0.05, 0.05)]
    public void CoupledWeightDecay_IsL2OfTheSameStrength(double configured, double expected)
    {
        var options = PaperOptimizerFactory.ApplyCoupledWeightDecay<double, Tensor<double>, Tensor<double>,
            AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>>(new(), configured);
        double strength = options.RegularizationExplicitlySet
            && options.Regularization is L2Regularization<double, Tensor<double>, Tensor<double>> l2 ? l2.GetOptions().Strength : 0.0;
        Assert.Equal(expected, strength, 12);
    }

    [Theory]
    [InlineData(-0.1)]
    [InlineData(double.PositiveInfinity)]
    public void CoupledWeightDecay_RefusesAnInvalidValue(double configured)
        => Assert.Throws<ArgumentOutOfRangeException>(() => PaperOptimizerFactory.ApplyCoupledWeightDecay<double, Tensor<double>,
            Tensor<double>, AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>>(new(), configured));

    [Fact]
    public void UnsetNumericList_IsTriedAtSeveralLengths()
        => Assert.Equal(new[] { 1, 2, 3, 4 },
            OptionSensitivityHarness.Perturbations(typeof(double[]), null).Select(value => Assert.IsType<double[]>(value).Length));

    [PaperOptimizer(OptimizerKind.Adafactor, LearningRate = 1e-3, WeightDecay = 0.03, Source = "Test recipe.")]
    private sealed class AdafactorModel : FeedForwardNeuralNetwork<double>
    {
        public AdafactorModel() : base(new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 4, outputSize: 2)) { }
    }
}
