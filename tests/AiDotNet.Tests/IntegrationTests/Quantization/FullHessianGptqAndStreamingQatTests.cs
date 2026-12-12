using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Deployment.Optimization.Quantization;
using AiDotNet.Deployment.Optimization.Quantization.Calibration;
using AiDotNet.Deployment.Optimization.Quantization.Strategies;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.IntegrationTests.Quantization;

/// <summary>
/// Verifies per-layer full-Hessian Cholesky GPTQ (over both DenseLayer and FullyConnectedLayer layouts)
/// and end-to-end AiModelBuilder wiring across in-memory and streaming training paths including STE QAT.
/// </summary>
public class FullHessianGptqAndStreamingQatTests
{
    private readonly ITestOutputHelper _output;

    public FullHessianGptqAndStreamingQatTests(ITestOutputHelper output) => _output = output;

    private static FeedForwardNeuralNetwork<double> CreateTwoLayerLinearNetwork(int inFeatures, int hidden, int outFeatures)
    {
        var layers = new List<ILayer<double>>
        {
            new DenseLayer<double>(outputSize: hidden, activationFunction: new IdentityActivation<double>()) { RandomSeed = 19 },
            new FullyConnectedLayer<double>(outFeatures, (IActivationFunction<double>)new IdentityActivation<double>())
        };
        var arch = new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: inFeatures,
            layers: layers)
        {
            RandomSeed = 23
        };
        var network = new FeedForwardNeuralNetwork<double>(arch);
        // Materialize lazy layer shapes with a dummy forward pass.
        _ = network.Predict(new Tensor<double>(new[] { 1, inFeatures }));
        return network;
    }

    private static List<Tensor<double>> CreateCorrelatedInputs(int sampleCount, int features, int seed)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        const double rho = 0.85;
        double noiseScale = Math.Sqrt(1.0 - rho * rho);

        var samples = new List<Tensor<double>>(sampleCount);
        for (int n = 0; n < sampleCount; n++)
        {
            var row = new double[features];
            double prev = rng.NextDouble() * 2.0 - 1.0;
            row[0] = prev;
            for (int f = 1; f < features; f++)
            {
                double eps = rng.NextDouble() * 2.0 - 1.0;
                prev = rho * prev + noiseScale * eps;
                row[f] = prev * (1.0 + 0.25 * (f % 4));
            }

            samples.Add(new Tensor<double>(new[] { 1, features }, new Vector<double>(row)));
        }

        return samples;
    }

    private static double ComputeOutputMse(
        IFullModel<double, Tensor<double>, Tensor<double>> reference,
        IFullModel<double, Tensor<double>, Tensor<double>> candidate,
        IReadOnlyList<Tensor<double>> inputs)
    {
        double sumSq = 0.0;
        int count = 0;
        for (int i = 0; i < inputs.Count; i++)
        {
            var refOut = reference.Predict(inputs[i]).ToArray();
            var candOut = candidate.Predict(inputs[i]).ToArray();
            Assert.Equal(refOut.Length, candOut.Length);
            for (int j = 0; j < refOut.Length; j++)
            {
                double diff = refOut[j] - candOut[j];
                sumSq += diff * diff;
                count++;
            }
        }

        return count > 0 ? sumSq / count : 0.0;
    }

    [Fact]
    public void FullHessianGptq_OnCorrelatedActivations_BeatsDiagonalOnlyGptqMse()
    {
        const int inFeatures = 32;
        const int hidden = 24;
        const int outFeatures = 8;

        var model = CreateTwoLayerLinearNetwork(inFeatures, hidden, outFeatures);
        var calibrationInputs = CreateCorrelatedInputs(sampleCount: 160, features: inFeatures, seed: 101);
        var evalInputs = CreateCorrelatedInputs(sampleCount: 64, features: inFeatures, seed: 202);

        var config = QuantizationConfiguration.ForGPTQ(groupSize: 16, actOrder: true);
        config.TargetBitWidth = 4;
        config.Granularity = QuantizationGranularity.PerGroup;
        config.GPTQDampingFactor = 0.01;
        config.NumCalibrationSamples = calibrationInputs.Count;

        // 1. Full-Hessian per-layer Cholesky GPTQ.
        var fullQuantizer = new GPTQQuantizer<double, Tensor<double>, Tensor<double>>(config);
        fullQuantizer.Calibrate(model, calibrationInputs);
        Assert.True(fullQuantizer.UsedRealForwardPasses);
        Assert.True(fullQuantizer.HasFullLayerHessians);
        var fullQuantModel = fullQuantizer.Quantize(model, config);

        // 2. Diagonal-only GPTQ baseline on the exact same model and calibration statistics.
        var diagConfig = QuantizationConfiguration.ForGPTQ(groupSize: 16, actOrder: true);
        diagConfig.TargetBitWidth = 4;
        diagConfig.Granularity = QuantizationGranularity.PerGroup;
        diagConfig.GPTQDampingFactor = 0.01;
        diagConfig.CalibrationMethod = CalibrationMethod.None;
        var diagQuantizer = new GPTQQuantizer<double, Tensor<double>, Tensor<double>>(diagConfig);
        var diagQuantModel = diagQuantizer.Quantize(model, diagConfig);

        // Also compute an apples-to-apples diagonal-of-H Cholesky ablation using the exact same per-layer Hessians
        // with off-diagonal entries zeroed out.
        var calHelper = new CalibrationHelper<double, Tensor<double>, Tensor<double>>(config);
        var stats = calHelper.CollectActivationStatistics(model, calibrationInputs);
        var diagOfHParams = TransformQuantizationHelper.ToDoubles(model.GetParameters());
        foreach (var info in model.GetAllLayerInfo())
        {
            if (!stats.LayerStatsByIndex.TryGetValue(info.Index, out var layerStats)) continue;
            var h = layerStats.BuildNormalizedInputHessian();
            var wTensor = info.Layer.GetWeights();
            if (h is null || wTensor is null || wTensor.Rank != 2) continue;

            bool isDense = info.Layer is DenseLayer<double>;
            int inF = isDense ? wTensor.Shape[0] : wTensor.Shape[1];
            int outF = isDense ? wTensor.Shape[1] : wTensor.Shape[0];
            var diagH = new double[inF];
            for (int c = 0; c < inF; c++) diagH[c] = h[c * inF + c];

            var wMat = new double[outF * inF];
            int start = info.ParameterOffset;
            if (isDense)
            {
                for (int i = 0; i < inF; i++)
                    for (int o = 0; o < outF; o++)
                        wMat[o * inF + i] = diagOfHParams[start + i * outF + o];
            }
            else
            {
                Array.Copy(diagOfHParams, start, wMat, 0, outF * inF);
            }

            var coderOpts = new GptqCoderOptions
            {
                Bits = 4,
                GroupSize = 16,
                Symmetric = config.UseSymmetricQuantization,
                ActOrder = true,
                DampPercent = 0.01,
                BlockSize = GptqBlockCoder.DefaultBlockSize,
                ZeroDeadColumns = true
            };
            var diagCodes = GptqBlockCoder.Quantize(wMat, outF, inF, null, diagH, coderOpts);
            if (isDense)
            {
                for (int o = 0; o < outF; o++)
                    for (int i = 0; i < inF; i++)
                        diagOfHParams[start + i * outF + o] = diagCodes.Dequantized[o * inF + i];
            }
            else
            {
                Array.Copy(diagCodes.Dequantized, 0, diagOfHParams, start, outF * inF);
            }
        }
        var diagOfHModel = model.WithParameters(TransformQuantizationHelper.FromPadded<double>(diagOfHParams, diagOfHParams.Length));

        double fullMse = ComputeOutputMse(model, fullQuantModel, evalInputs);
        double diagOnlyMse = ComputeOutputMse(model, diagQuantModel, evalInputs);
        double diagOfHMse = ComputeOutputMse(model, diagOfHModel, evalInputs);

        _output.WriteLine($"Full-Hessian GPTQ MSE: {fullMse:E4}");
        _output.WriteLine($"Diagonal-of-H GPTQ MSE: {diagOfHMse:E4}");
        _output.WriteLine($"Diagonal-Fallback GPTQ MSE: {diagOnlyMse:E4}");

        Assert.True(fullMse < diagOfHMse,
            $"Expected full-Hessian Cholesky GPTQ MSE ({fullMse:E4}) < diagonal-of-H GPTQ MSE ({diagOfHMse:E4}) on correlated activations.");
        Assert.True(fullMse < diagOnlyMse,
            $"Expected full-Hessian Cholesky GPTQ MSE ({fullMse:E4}) < diagonal-fallback GPTQ MSE ({diagOnlyMse:E4}).");
    }

    [Fact(Timeout = 120000)]
    public async Task BuildAsync_InMemoryNeuralNetwork_WithGptqQuantizer_SucceedsCleanly()
    {
        const int samples = 48;
        const int features = 8;
        var rng = RandomHelper.CreateSeededRandom(31);
        var xMat = new double[samples, features];
        var yMat = new double[samples, 1];
        for (int i = 0; i < samples; i++)
        {
            double target = 0.2;
            for (int j = 0; j < features; j++)
            {
                xMat[i, j] = rng.NextDouble() * 2.0 - 1.0;
                target += (j % 2 == 0 ? 0.5 : -0.4) * xMat[i, j];
            }
            yMat[i, 0] = target;
        }

        var x = Tensor<double>.FromMatrix(new Matrix<double>(xMat));
        var y = Tensor<double>.FromMatrix(new Matrix<double>(yMat));

        var config = QuantizationConfiguration.ForGPTQ(groupSize: 4, actOrder: true);
        config.TargetBitWidth = 8;
        var quantizer = new GPTQQuantizer<double, Tensor<double>, Tensor<double>>(config);

        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
            .ConfigureModel(CreateTwoLayerLinearNetwork(features, 8, 1))
            .ConfigureQuantization(quantizer)
            .BuildAsync();

        Assert.NotNull(result.QuantizationInfo);
        Assert.True(result.QuantizationInfo?.IsQuantized);
        Assert.Equal(QuantizationStrategy.GPTQ, result.QuantizationInfo?.Strategy);
        Assert.True(quantizer.HasFullLayerHessians);

        var preds = result.Predict(x).ToArray();
        Assert.Equal(samples, preds.Length);
        for (int i = 0; i < preds.Length; i++)
        {
            Assert.False(double.IsNaN(preds[i]) || double.IsInfinity(preds[i]));
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task BuildAsync_StreamingTraining_WithGptqQuantizer_HonorsQuantizerAndSteQat(bool useQat)
    {
        const int samples = 32;
        const int features = 8;
        const int batchSize = 4;
        var rng = RandomHelper.CreateSeededRandom(55);
        var xs = new Tensor<double>[samples];
        var ys = new Tensor<double>[samples];
        for (int i = 0; i < samples; i++)
        {
            var xi = new double[features];
            double target = 0.1;
            for (int j = 0; j < features; j++)
            {
                xi[j] = rng.NextDouble() * 2.0 - 1.0;
                target += 0.3 * xi[j];
            }
            xs[i] = new Tensor<double>(new[] { features }, new Vector<double>(xi));
            ys[i] = new Tensor<double>(new[] { 1 }, new Vector<double>(new[] { target }));
        }

        var loader = new StreamingDataLoader<double, Tensor<double>, Tensor<double>>(
            samples, (idx, _) => Task.FromResult((xs[idx], ys[idx])), batchSize);

        var config = QuantizationConfiguration.ForGPTQ(groupSize: 4, actOrder: true);
        config.TargetBitWidth = 4;
        config.UseQuantizationAwareTraining = useQat;
        config.QATWarmupEpochs = 0;
        config.NumCalibrationSamples = 16;

        var quantizer = new GPTQQuantizer<double, Tensor<double>, Tensor<double>>(config);

        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureDataLoader(loader, new StreamingTrainingOptions<double, Tensor<double>, Tensor<double>>
            {
                Seed = 42,
                MaxSteps = 8
            })
            .ConfigureModel(CreateTwoLayerLinearNetwork(features, 8, 1))
            .ConfigureQuantization(quantizer)
            .BuildAsync();

        Assert.NotNull(result.QuantizationInfo);
        Assert.True(result.QuantizationInfo?.IsQuantized);
        Assert.Equal(QuantizationStrategy.GPTQ, result.QuantizationInfo?.Strategy);
        Assert.Equal(useQat, result.QuantizationInfo?.UsedQAT);
        Assert.True(quantizer.HasFullLayerHessians);

        var pred = result.Predict(xs[0]).ToArray();
        Assert.Single(pred);
        Assert.False(double.IsNaN(pred[0]) || double.IsInfinity(pred[0]));
    }
}
