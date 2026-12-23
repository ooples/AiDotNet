using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Deployment.Optimization.Quantization;
using AiDotNet.Deployment.Optimization.Quantization.Calibration;
using AiDotNet.Diagnostics;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Quantization;

/// <summary>
/// Unit and end-to-end <see cref="AiModelBuilder{T, TInput, TOutput}"/> facade tests for
/// post-quantization retention attribution and residual spectral diagnostics.
/// </summary>
public class QuantizationRetentionDiagnosticsTests
{
    private const int Features = 8;
    private const int Samples = 48;

    private static (Tensor<double> X, Tensor<double> Y) LinearData()
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(2026);
        var x = new double[Samples, Features];
        var y = new double[Samples, 1];
        double[] weights = { 2.0, -1.5, 0.5, -0.25, 0.75, -0.4, 1.1, -1.9 };
        for (int i = 0; i < Samples; i++)
        {
            double acc = 0.1;
            for (int j = 0; j < Features; j++)
            {
                x[i, j] = rng.NextDouble() * 2.0 - 1.0;
                acc += weights[j] * x[i, j];
            }

            y[i, 0] = acc;
        }

        return (Tensor<double>.FromMatrix(new Matrix<double>(x)), Tensor<double>.FromMatrix(new Matrix<double>(y)));
    }

    private static FeedForwardNeuralNetwork<double> CreateLayeredNetwork()
    {
        var layers = new List<ILayer<double>>
        {
            new DenseLayer<double>(outputSize: 16, activationFunction: new ReLUActivation<double>()) { RandomSeed = 11 },
            new FullyConnectedLayer<double>(16, (IActivationFunction<double>)new ReLUActivation<double>()),
            new DenseLayer<double>(outputSize: 1, activationFunction: new IdentityActivation<double>()) { RandomSeed = 13 }
        };

        var arch = new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: Features,
            layers: layers)
        {
            RandomSeed = 7
        };

        return new FeedForwardNeuralNetwork<double>(arch);
    }

    [Fact(Timeout = 120000)]
    public async Task BuildAsync_WithEnableRetentionDiagnostics_PopulatesQuantizationRetentionReport()
    {
        var (x, y) = LinearData();
        var network = CreateLayeredNetwork();
        var config = new QuantizationConfiguration
        {
            Mode = QuantizationMode.Int4,
            TargetBitWidth = 4,
            GroupSize = 4,
            EnableRetentionDiagnostics = true
        };

        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
            .ConfigureModel(network)
            .ConfigureQuantization(new Int4Quantizer<double, Tensor<double>, Tensor<double>>(config))
            .BuildAsync();

        Assert.NotNull(result.QuantizationInfo);
        Assert.True(result.QuantizationInfo?.IsQuantized);
        Assert.NotNull(result.QuantizationRetentionReport);

        var report = result.QuantizationRetentionReport;
        if (report is null) throw new InvalidOperationException("Expected non-null report.");

        Assert.Null(report.Error);
        Assert.True(report.EvaluatedSamples > 0);
        Assert.Equal(3, report.LayerAttributions.Count);
        Assert.True(report.GroupAttributions.Count >= 2);
        Assert.Equal(3, report.LayerResiduals.Count);
        Assert.NotNull(report.OverallResidual);
        Assert.True(report.OverallResidual?.RelativeFrobeniusError >= 0.0);
        Assert.True(report.OverallResidual?.EffectiveRank >= 0.0);
        Assert.False(double.IsNaN(report.RetentionRatio));

        string summary = report.FormatSummary();
        Assert.Contains("Quantization Retention Report", summary, StringComparison.Ordinal);
        Assert.Contains("Group Attribution", summary, StringComparison.Ordinal);
        Assert.Contains("Top Layer Swap-In Attributions", summary, StringComparison.Ordinal);
    }

    [Fact(Timeout = 120000)]
    public async Task BuildAsync_WithRetentionDiagnosticsDisabled_LeavesReportNull()
    {
        var (x, y) = LinearData();
        var network = CreateLayeredNetwork();
        var config = new QuantizationConfiguration
        {
            Mode = QuantizationMode.Int8,
            TargetBitWidth = 8,
            EnableRetentionDiagnostics = false
        };

        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
            .ConfigureModel(network)
            .ConfigureQuantization(new Int8Quantizer<double, Tensor<double>, Tensor<double>>(config))
            .BuildAsync();

        Assert.NotNull(result.QuantizationInfo);
        Assert.Null(result.QuantizationRetentionReport);
    }

    [Fact]
    public void AnalyzeResidualMatrix_KnownRankOrthogonalError_ProducesExactEffectiveRankAndTopKEnergy()
    {
        const int rows = 16;
        const int cols = 16;
        var reference = new double[rows * cols];
        var quantized = new double[rows * cols];

        // Construct reference = identity-like + quantized with exact rank-4 residual having equal singular values = 2.0.
        for (int i = 0; i < rows; i++)
        {
            reference[i * cols + i] = 10.0;
            quantized[i * cols + i] = 10.0;
        }

        for (int r = 0; r < 4; r++)
        {
            quantized[r * cols + r] -= 2.0; // residual diagonal entries = 2.0 on first 4 axes
        }

        var summary = QuantizationRetentionAnalyzer<double>.AnalyzeResidualMatrix(
            reference,
            quantized,
            rows,
            cols,
            layerIndex: 2,
            layerName: "test_proj");

        Assert.Equal(2, summary.LayerIndex);
        Assert.Equal("test_proj", summary.LayerName);
        Assert.Equal(rows, summary.Rows);
        Assert.Equal(cols, summary.Columns);
        Assert.InRange(summary.EffectiveRank, 4.0 - 1e-6, 4.0 + 1e-6);
        Assert.InRange(summary.TopSingularValueEnergyFractions[1], 0.25 - 1e-6, 0.25 + 1e-6);
        Assert.InRange(summary.TopSingularValueEnergyFractions[4], 1.0 - 1e-6, 1.0 + 1e-6);
        Assert.InRange(summary.TopSingularValueEnergyFractions[16], 1.0 - 1e-6, 1.0 + 1e-6);
        Assert.InRange(summary.TopSingularValueEnergyFractions[64], 1.0 - 1e-6, 1.0 + 1e-6);

        // Expected relative Frobenius error = sqrt(4 * 4) / sqrt(16 * 100) = 4 / 40 = 0.1
        Assert.InRange(summary.RelativeFrobeniusError, 0.1 - 1e-6, 0.1 + 1e-6);
        Assert.InRange(summary.RelativeHessianError, 0.1 - 1e-6, 0.1 + 1e-6);
    }

    [Fact]
    public void AnalyzeResidualMatrix_WithDiagonalHessianWeights_ReflectsWeightedErrorAndRank()
    {
        const int rows = 8;
        const int cols = 8;
        var reference = new double[rows * cols];
        var quantized = new double[rows * cols];
        var hSqrt = new double[cols];

        for (int i = 0; i < rows; i++)
        {
            reference[i * cols + i] = 1.0;
            quantized[i * cols + i] = 1.0;
            hSqrt[i] = i == 0 ? 10.0 : 1.0;
        }

        // Put equal unweighted error (1.0) on col 0 (heavy Hessian weight 10) and col 1 (weight 1).
        quantized[0 * cols + 0] -= 1.0;
        quantized[1 * cols + 1] -= 1.0;

        var summary = QuantizationRetentionAnalyzer<double>.AnalyzeResidualMatrix(
            reference,
            quantized,
            rows,
            cols,
            hessianSqrtDiag: hSqrt);

        // Unweighted residual has singular values (1, 1); Hessian-weighted has (10, 1).
        // Top-1 energy fraction of weighted residual = 100 / 101.
        Assert.InRange(summary.TopSingularValueEnergyFractions[1], 100.0 / 101.0 - 1e-6, 100.0 / 101.0 + 1e-6);
        Assert.True(summary.RelativeHessianError > summary.RelativeFrobeniusError);
        Assert.True(summary.EffectiveRank < 2.0 && summary.EffectiveRank > 1.0);
    }

    [Fact]
    public void Analyze_SwapInAttribution_IdentifiesSinglePerturbedLayerExactly()
    {
        var network = CreateLayeredNetwork();
        var baseParams = network.GetParameters();
        var slices = new LayerSensitivityProfiler<double>(new QuantizationConfiguration())
            .ExtractLayerSlices(network, baseParams.Length);
        Assert.Equal(3, slices.Count);

        // Perturb ONLY layer 1 heavily; leave layers 0 and 2 untouched.
        var perturbed = baseParams.ToArray();
        var targetSlice = slices[1];
        for (int i = targetSlice.Offset; i < targetSlice.Offset + targetSlice.Count; i++)
        {
            perturbed[i] += 1.5;
        }

        var perturbedModel = network.DeepCopy();
        perturbedModel.SetParameters(new Vector<double>(perturbed));

        var config = new QuantizationConfiguration { EnableRetentionDiagnostics = true };
        var report = QuantizationRetentionAnalyzer<double>.Analyze(
            network,
            perturbedModel,
            config,
            evaluationSamples: null,
            lossEvaluator: m =>
            {
                var p = m.GetParameters();
                double err = 0.0;
                for (int i = 0; i < p.Length; i++)
                {
                    double d = p[i] - baseParams[i];
                    err += d * d;
                }

                return 1.0 + err;
            });

        Assert.Equal(1.0, report.BaselineLoss, 12);
        Assert.True(report.QuantizedLoss > report.BaselineLoss);
        Assert.InRange(report.RetentionRatio, 0.0, 1.0);
        Assert.Equal(3, report.LayerAttributions.Count);

        // Layer 1 must be ranked #1 and recover 100% of the loss delta when swapped back in.
        var topLayer = report.LayerAttributions[0];
        Assert.Equal(targetSlice.Index, topLayer.LayerIndex);
        Assert.InRange(topLayer.RestoredLoss, 1.0 - 1e-9, 1.0 + 1e-9);
        Assert.InRange(topLayer.RelativeContribution, 1.0 - 1e-9, 1.0 + 1e-9);

        // Untouched layers 0 and 2 have zero swap-in delta.
        Assert.InRange(report.LayerAttributions[1].DeltaLoss, -1e-9, 1e-9);
        Assert.InRange(report.LayerAttributions[2].DeltaLoss, -1e-9, 1e-9);
    }

    [Fact]
    public void Analyze_IncomparableSample_IsExcludedFromEveryScoreAndReported()
    {
        var network = CreateLayeredNetwork();
        var perturbed = network.GetParameters().ToArray();
        for (int i = 0; i < perturbed.Length; i++)
        {
            perturbed[i] += 0.05;
        }

        var perturbedModel = network.DeepCopy();
        perturbedModel.SetParameters(new Vector<double>(perturbed));

        Tensor<double> Sample(double value)
        {
            var sample = new Tensor<double>(new[] { 1, Features });
            for (int i = 0; i < Features; i++)
            {
                sample[0, i] = value + 0.1 * i;
            }

            return sample;
        }

        var finite = new[] { Sample(0.25), Sample(0.5) };
        var withIncomparable = new[] { finite[0], Sample(double.NaN), finite[1] };
        var config = new QuantizationConfiguration { EnableRetentionDiagnostics = true };

        var expected = QuantizationRetentionAnalyzer<double>.Analyze(network, perturbedModel, config, finite);
        var report = QuantizationRetentionAnalyzer<double>.Analyze(network, perturbedModel, config, withIncomparable);

        Assert.Null(expected.Error);
        Assert.Equal(2, expected.EvaluatedSamples);
        Assert.True(expected.QuantizedLoss > 0.0);

        Assert.Equal(2, report.EvaluatedSamples);
        Assert.Contains("2 of 3", report.Error, StringComparison.Ordinal);
        Assert.Equal(expected.QuantizedLoss, report.QuantizedLoss, 12);
        Assert.Equal(
            expected.LayerAttributions.Select(l => l.RestoredLoss),
            report.LayerAttributions.Select(l => l.RestoredLoss));
    }

    [Fact]
    public void Analyze_WithOnlyIncomparableSamples_FallsBackToTheWeights()
    {
        var network = CreateLayeredNetwork();
        var perturbedModel = network.DeepCopy();
        perturbedModel.SetParameters(new Vector<double>(network.GetParameters().ToArray().Select(v => v + 0.05).ToArray()));
        var sample = new Tensor<double>(new[] { 1, Features });
        for (int i = 0; i < Features; i++) sample[0, i] = double.NaN;

        var report = QuantizationRetentionAnalyzer<double>.Analyze(network, perturbedModel,
            new QuantizationConfiguration { EnableRetentionDiagnostics = true }, new[] { sample });

        Assert.Equal("WeightMSE", report.MetricName);
        Assert.True(report.QuantizedLoss > 0.0 && !double.IsInfinity(report.QuantizedLoss));
        Assert.Null(report.KlDivergenceNats);
        Assert.Contains("0 of 1", report.Error, StringComparison.Ordinal);
        Assert.All(report.LayerAttributions, layer => Assert.False(double.IsNaN(layer.RestoredLoss)));
    }

    [Theory]
    [InlineData(1e-13)]
    [InlineData(1.0)]
    public void AnalyzeResidualMatrix_OfALargeIdentity_DoesNotDependOnItsScale(double scale)
    {
        const int n = 129;
        var reference = new double[n * n];
        for (int i = 0; i < n; i++) reference[i * n + i] = scale;

        var summary = QuantizationRetentionAnalyzer<double>.AnalyzeResidualMatrix(reference, new double[n * n], n, n);

        Assert.InRange(summary.EffectiveRank, 129.0 - 1e-3, 129.0 + 1e-3);
        Assert.InRange(summary.TopSingularValueEnergyFractions[64], 64.0 / 129.0 - 1e-3, 64.0 / 129.0 + 1e-3);
    }

    [Fact]
    public void InferGroupName_NormalizesIndexedLayerAndProjectionNames()
    {
        Assert.Equal("DenseLayer", QuantizationRetentionAnalyzer<double>.InferGroupName("DenseLayer_0", LayerCategory.Dense));
        Assert.Equal("DenseLayer", QuantizationRetentionAnalyzer<double>.InferGroupName("DenseLayer_12", LayerCategory.Dense));
        Assert.Equal("q_proj", QuantizationRetentionAnalyzer<double>.InferGroupName("layers.0.self_attn.q_proj", LayerCategory.Attention));
        Assert.Equal("q_proj", QuantizationRetentionAnalyzer<double>.InferGroupName("layers.15.self_attn.q_proj", LayerCategory.Attention));
        Assert.Equal("Attention", QuantizationRetentionAnalyzer<double>.InferGroupName("", LayerCategory.Attention));
    }

    [Fact]
    public void FormatSummary_FormatsNumericSignedDeltasAndFreezesCollections()
    {
        var layers = new List<LayerRetentionAttribution>
        {
            new LayerRetentionAttribution
            {
                LayerIndex = 0,
                LayerName = "Dense_0",
                GroupName = "Dense",
                ParameterCount = 16,
                RestoredLoss = 1.5,
                DeltaLoss = 0.75,
                RelativeContribution = 0.6
            }
        };
        var groups = new List<GroupRetentionAttribution>
        {
            new GroupRetentionAttribution
            {
                GroupName = "Dense",
                LayerCount = 1,
                ParameterCount = 16,
                RestoredLoss = 1.5,
                DeltaLoss = 0.75,
                SummedLayerDeltaLoss = 0.75,
                RelativeContribution = 0.6
            }
        };
        var energy = new Dictionary<int, double> { [1] = 0.5, [4] = 1.0 };
        var residuals = new List<ResidualSpectralSummary>
        {
            new ResidualSpectralSummary
            {
                LayerIndex = 0,
                LayerName = "Dense_0",
                Rows = 4,
                Columns = 4,
                RelativeFrobeniusError = 0.1,
                RelativeHessianError = 0.1,
                EffectiveRank = 2.0,
                TopSingularValueEnergyFractions = energy
            }
        };

        var report = new QuantizationRetentionReport
        {
            ModelName = "TestNet",
            EvaluatedSamples = 4,
            MetricName = "MSE",
            BaselineLoss = 1.0,
            QuantizedLoss = 2.25,
            RetentionRatio = 1.0 / 2.25,
            LayerAttributions = layers,
            GroupAttributions = groups,
            LayerResiduals = residuals
        };

        // Mutating caller-owned collections must not affect the immutable report snapshot.
        layers.Clear();
        groups.Clear();
        residuals.Clear();
        energy[1] = 0.0;

        Assert.Single(report.LayerAttributions);
        Assert.Single(report.GroupAttributions);
        Assert.Single(report.LayerResiduals);
        Assert.Equal(0.5, report.LayerResiduals[0].TopSingularValueEnergyFractions[1]);
        Assert.Throws<NotSupportedException>(() => ((IList<LayerRetentionAttribution>)report.LayerAttributions).Clear());
        Assert.Throws<NotSupportedException>(() => ((IDictionary<int, double>)report.LayerResiduals[0].TopSingularValueEnergyFractions).Clear());

        string summary = report.FormatSummary();
        Assert.Contains("Delta: +1.25", summary, StringComparison.Ordinal);
        Assert.Contains("Delta=+0.75", summary, StringComparison.Ordinal);
        Assert.DoesNotContain("+G6", summary, StringComparison.Ordinal);
        Assert.DoesNotContain("+G5", summary, StringComparison.Ordinal);
    }

    [Fact]
    public void AnalyzeResidualMatrix_TinyScaleRankOneAndLargeFullRank_ProduceAccurateEffectiveRank()
    {
        // Tiny-magnitude rank-1 residual [[1e-8, 0], [1e-8, 0]] tests scale-relative Jacobi convergence.
        var tinyRef = new double[] { 1e-8, 0.0, 1e-8, 0.0 };
        var tinyQ = new double[] { 0.0, 0.0, 0.0, 0.0 };
        var tinySummary = QuantizationRetentionAnalyzer<double>.AnalyzeResidualMatrix(tinyRef, tinyQ, 2, 2);
        Assert.InRange(tinySummary.EffectiveRank, 1.0 - 1e-6, 1.0 + 1e-6);
        Assert.InRange(tinySummary.TopSingularValueEnergyFractions[1], 1.0 - 1e-6, 1.0 + 1e-6);

        // 129x129 identity residual exceeds ExactGramLimit (128); full-spectrum tail estimate preserves eRank = 129.
        const int dim = 129;
        var bigRef = new double[dim * dim];
        var bigQ = new double[dim * dim];
        for (int i = 0; i < dim; i++)
        {
            bigRef[i * dim + i] = 1.0;
        }

        var bigSummary = QuantizationRetentionAnalyzer<double>.AnalyzeResidualMatrix(bigRef, bigQ, dim, dim);
        Assert.InRange(bigSummary.EffectiveRank, 129.0 - 1e-3, 129.0 + 1e-3);
        Assert.InRange(bigSummary.TopSingularValueEnergyFractions[64], 64.0 / 129.0 - 1e-3, 64.0 / 129.0 + 1e-3);
    }
}
