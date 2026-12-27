using System;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Classification.NaiveBayes;
using AiDotNet.Classification.Online;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.OnlineLearning;
using AiDotNet.Regression;
using AiDotNet.SurvivalAnalysis;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.UncertaintyQuantification.BayesianNeuralNetworks;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests;

public class WeakTypesProofVerificationTests
{
    private readonly ITestOutputHelper _output;

    public WeakTypesProofVerificationTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static (Matrix<double> X, Vector<double> Y) MakeLinearData(int n, int features, int seed, double noise = 0.05)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(n, features);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            double val = 1.5;
            for (int j = 0; j < features; j++)
            {
                double v = rng.NextDouble() * 4.0 - 2.0;
                x[i, j] = v;
                val += (j + 1.0) * v;
            }
            y[i] = val + (rng.NextDouble() * 2.0 - 1.0) * noise;
        }
        return (x, y);
    }

    private static (Matrix<double> X, Vector<double> Y) MakeBinaryClassificationData(int n, int features, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(n, features);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            int label = i % 2;
            for (int j = 0; j < features; j++)
            {
                double center = label == 1 ? 2.0 : -2.0;
                x[i, j] = center + (rng.NextDouble() * 2.0 - 1.0) * 0.5;
            }
            y[i] = label;
        }
        return (x, y);
    }

    private static double ComputeR2(Vector<double> actual, Vector<double> predicted)
    {
        double mean = 0;
        for (int i = 0; i < actual.Length; i++) mean += actual[i];
        mean /= actual.Length;
        double ssRes = 0, ssTot = 0;
        for (int i = 0; i < actual.Length; i++)
        {
            double d = actual[i] - predicted[i];
            ssRes += d * d;
            double t = actual[i] - mean;
            ssTot += t * t;
        }
        return ssTot == 0 ? 1.0 : 1.0 - ssRes / ssTot;
    }

    private static double ComputeAccuracy(Vector<double> actual, Vector<double> predicted)
    {
        int right = 0;
        for (int i = 0; i < actual.Length; i++)
        {
            if (Math.Round(actual[i]) == Math.Round(predicted[i])) right++;
        }
        return (double)right / actual.Length;
    }

    // 1. AdaptiveRandomForestClassifier
    [Fact]
    public async Task AdaptiveRandomForestClassifier_VerifyAllCriteria()
    {
        var (x, y) = MakeBinaryClassificationData(120, 4, 42);
        var (xTest, yTest) = MakeBinaryClassificationData(40, 4, 99);

        // AiModelBuilder with default settings
        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new AdaptiveRandomForestClassifier<double>())
            .BuildAsync(x, y);
        var preds = result.Predict(xTest);
        double acc = ComputeAccuracy(yTest, preds);
        _output.WriteLine($"AdaptiveRandomForestClassifier AiModelBuilder acc={acc:F4}");
        Assert.True(acc >= 0.85, $"Expected accuracy >= 0.85, got {acc:F4}");

        // Save/Load/Clone
        var model = new AdaptiveRandomForestClassifier<double>(new AdaptiveRandomForestOptions<double> { Seed = 7 });
        model.Train(x, y);
        var pOrig = model.Predict(xTest);
        var bytes = model.Serialize();
        var loaded = new AdaptiveRandomForestClassifier<double>();
        loaded.Deserialize(bytes);
        var pLoaded = loaded.Predict(xTest);
        var cloned = (AdaptiveRandomForestClassifier<double>)model.Clone();
        var pCloned = cloned.Predict(xTest);
        for (int i = 0; i < pOrig.Length; i++)
        {
            Assert.Equal(pOrig[i], pLoaded[i]);
            Assert.Equal(pOrig[i], pCloned[i]);
        }

        // Options effect (NumTrees)
        var mSmall = new AdaptiveRandomForestClassifier<double>(new AdaptiveRandomForestOptions<double> { NumTrees = 2, Seed = 7 });
        var mLarge = new AdaptiveRandomForestClassifier<double>(new AdaptiveRandomForestOptions<double> { NumTrees = 15, Seed = 7 });
        mSmall.Train(x, y);
        mLarge.Train(x, y);
        Assert.NotEqual(mSmall.Serialize().Length, mLarge.Serialize().Length);

        // Cancellation
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(async () =>
            await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
                .ConfigureModel(new AdaptiveRandomForestClassifier<double>())
                .BuildAsync(x, y, cts.Token));

        // Bad input
        var ex = Assert.ThrowsAny<ArgumentException>(() => model.Train(x, new Vector<double>(5)));
        Assert.False(string.IsNullOrWhiteSpace(ex.Message));
    }

    // 2. BernoulliNaiveBayes
    [Fact]
    public async Task BernoulliNaiveBayes_VerifyAllCriteria()
    {
        var (x, y) = MakeBinaryClassificationData(100, 4, 42);
        var (xTest, yTest) = MakeBinaryClassificationData(40, 4, 99);

        // AiModelBuilder with default settings
        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new BernoulliNaiveBayes<double>())
            .BuildAsync(x, y);
        var preds = result.Predict(xTest);
        double acc = ComputeAccuracy(yTest, preds);
        _output.WriteLine($"BernoulliNaiveBayes AiModelBuilder acc={acc:F4}");
        Assert.True(acc >= 0.90, $"Expected accuracy >= 0.90, got {acc:F4}");

        // Save/Load/Clone
        var model = new BernoulliNaiveBayes<double>();
        model.Train(x, y);
        var pOrig = model.Predict(xTest);
        var bytes = model.Serialize();
        var loaded = new BernoulliNaiveBayes<double>();
        loaded.Deserialize(bytes);
        var pLoaded = loaded.Predict(xTest);
        var cloned = (BernoulliNaiveBayes<double>)model.Clone();
        var pCloned = cloned.Predict(xTest);
        for (int i = 0; i < pOrig.Length; i++)
        {
            Assert.Equal(pOrig[i], pLoaded[i]);
            Assert.Equal(pOrig[i], pCloned[i]);
        }

        // Options effect (Alpha)
        var m1 = new BernoulliNaiveBayes<double>(new NaiveBayesOptions<double> { Alpha = 0.01 });
        var m2 = new BernoulliNaiveBayes<double>(new NaiveBayesOptions<double> { Alpha = 100.0 });
        m1.Train(x, y);
        m2.Train(x, y);
        var prob1 = m1.PredictProbabilities(xTest);
        var prob2 = m2.PredictProbabilities(xTest);
        Assert.NotEqual(prob1[0, 0], prob2[0, 0]);

        // Cancellation
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(async () =>
            await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
                .ConfigureModel(new BernoulliNaiveBayes<double>())
                .BuildAsync(x, y, cts.Token));

        // Bad input
        var ex = Assert.ThrowsAny<ArgumentException>(() => model.Train(x, new Vector<double>(5)));
        Assert.False(string.IsNullOrWhiteSpace(ex.Message));
    }

    // 3. BayesianNeuralNetwork
    [Fact]
    public async Task BayesianNeuralNetwork_VerifyAllCriteria()
    {
        var rng = new Random(42);
        var x = new Tensor<double>(new[] { 60, 2 });
        var y = new Tensor<double>(new[] { 60, 1 });
        for (int i = 0; i < 60; i++)
        {
            double a = rng.NextDouble() * 2 - 1;
            double b = rng.NextDouble() * 2 - 1;
            x[i, 0] = a;
            x[i, 1] = b;
            y[i, 0] = 0.5 * a - 0.3 * b + 0.1;
        }

        var arch = new NeuralNetworkArchitecture<double>(inputFeatures: 2, outputSize: 1);
        var bnn = new BayesianNeuralNetwork<double>(arch, new BayesianNeuralNetworkOptions { NumSamples = 10, Seed = 42 });

        // AiModelBuilder with default settings
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(bnn)
            .BuildAsync(x, y);
        var preds = result.Predict(x);
        Assert.Equal(60, preds.Shape[0]);
        for (int i = 0; i < 60; i++) Assert.False(double.IsNaN(preds[i, 0]));

        // Save/Load/Clone
        var bnn2 = new BayesianNeuralNetwork<double>(arch, new BayesianNeuralNetworkOptions { NumSamples = 5, Seed = 123 });
        bnn2.Train(x, y);
        var pOrig = bnn2.Predict(x);
        var bytes = bnn2.Serialize();
        var loaded = new BayesianNeuralNetwork<double>(arch, new BayesianNeuralNetworkOptions { NumSamples = 5, Seed = 123 });
        loaded.Deserialize(bytes);
        var pLoaded = loaded.Predict(x);
        var cloned = (BayesianNeuralNetwork<double>)bnn2.Clone();
        var pCloned = cloned.Predict(x);
        for (int i = 0; i < 10; i++)
        {
            Assert.Equal(pOrig[i, 0], pLoaded[i, 0], precision: 8);
            Assert.Equal(pOrig[i, 0], pCloned[i, 0], precision: 8);
        }

        // Options effect (NumSamples / Seed)
        var u1 = bnn2.PredictWithUncertainty(x);
        Assert.NotNull(u1.Prediction);
        Assert.NotNull(u1.Variance);

        // Cancellation
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(async () =>
            await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
                .ConfigureModel(new BayesianNeuralNetwork<double>(arch))
                .BuildAsync(x, y, cts.Token));

        // Bad input
        var ex = Assert.ThrowsAny<Exception>(() => new BayesianNeuralNetwork<double>(arch, new BayesianNeuralNetworkOptions { NumSamples = 0 }));
        Assert.False(string.IsNullOrWhiteSpace(ex.Message));
    }

    // 4. MCDropoutNeuralNetwork
    [Fact]
    public async Task MCDropoutNeuralNetwork_VerifyAllCriteria()
    {
        var rng = new Random(42);
        var x = new Tensor<double>(new[] { 60, 2 });
        var y = new Tensor<double>(new[] { 60, 1 });
        for (int i = 0; i < 60; i++)
        {
            double a = rng.NextDouble() * 2 - 1;
            double b = rng.NextDouble() * 2 - 1;
            x[i, 0] = a;
            x[i, 1] = b;
            y[i, 0] = 0.5 * a - 0.3 * b + 0.1;
        }

        var arch = new NeuralNetworkArchitecture<double>(inputFeatures: 2, outputSize: 1);
        var mc = new MCDropoutNeuralNetwork<double>(arch, new MCDropoutNeuralNetworkOptions { NumSamples = 10, Seed = 42 });

        // AiModelBuilder with default settings
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(mc)
            .BuildAsync(x, y);
        var preds = result.Predict(x);
        Assert.Equal(60, preds.Shape[0]);
        for (int i = 0; i < 60; i++) Assert.False(double.IsNaN(preds[i, 0]));

        // Save/Load/Clone
        var mc2 = new MCDropoutNeuralNetwork<double>(arch, new MCDropoutNeuralNetworkOptions { NumSamples = 5, Seed = 123 });
        mc2.Train(x, y);
        var pOrig = mc2.Predict(x);
        var bytes = mc2.Serialize();
        var loaded = new MCDropoutNeuralNetwork<double>(arch, new MCDropoutNeuralNetworkOptions { NumSamples = 5, Seed = 123 });
        loaded.Deserialize(bytes);
        var pLoaded = loaded.Predict(x);
        var cloned = (MCDropoutNeuralNetwork<double>)mc2.Clone();
        var pCloned = cloned.Predict(x);
        for (int i = 0; i < 10; i++)
        {
            Assert.Equal(pOrig[i, 0], pLoaded[i, 0], precision: 8);
            Assert.Equal(pOrig[i, 0], pCloned[i, 0], precision: 8);
        }

        // Cancellation
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(async () =>
            await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
                .ConfigureModel(new MCDropoutNeuralNetwork<double>(arch))
                .BuildAsync(x, y, cts.Token));

        // Bad input
        var ex = Assert.ThrowsAny<Exception>(() => new MCDropoutNeuralNetwork<double>(arch, new MCDropoutNeuralNetworkOptions { NumSamples = 0 }));
        Assert.False(string.IsNullOrWhiteSpace(ex.Message));
    }

    // 5. GeneticAlgorithmRegression
    [Fact]
    public async Task GeneticAlgorithmRegression_VerifyAllCriteria()
    {
        var (x, y) = MakeLinearData(80, 2, 42, noise: 0.01);
        var (xTest, yTest) = MakeLinearData(20, 2, 99, noise: 0.01);

        // AiModelBuilder with default settings
        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new GeneticAlgorithmRegression<double>())
            .BuildAsync(x, y);
        var preds = result.Predict(xTest);
        double r2 = ComputeR2(yTest, preds);
        _output.WriteLine($"GeneticAlgorithmRegression AiModelBuilder R2={r2:F4}");
        Assert.True(r2 > 0.5, $"Expected R2 > 0.5, got {r2:F4}");

        // Save/Load/Clone
        var model = new GeneticAlgorithmRegression<double>(null, new GeneticAlgorithmOptimizerOptions<double, Matrix<double>, Vector<double>> { Seed = 7, MaxGenerations = 30 });
        model.Train(x, y);
        var pOrig = model.Predict(xTest);
        var bytes = model.Serialize();
        var loaded = new GeneticAlgorithmRegression<double>();
        loaded.Deserialize(bytes);
        var pLoaded = loaded.Predict(xTest);
        var cloned = (GeneticAlgorithmRegression<double>)model.Clone();
        var pCloned = cloned.Predict(xTest);
        for (int i = 0; i < pOrig.Length; i++)
        {
            Assert.Equal(pOrig[i], pLoaded[i], precision: 10);
            Assert.Equal(pOrig[i], pCloned[i], precision: 10);
        }

        // Cancellation
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(async () =>
            await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
                .ConfigureModel(new GeneticAlgorithmRegression<double>())
                .BuildAsync(x, y, cts.Token));

        // Bad input
        var ex = Assert.ThrowsAny<ArgumentException>(() => model.Train(x, new Vector<double>(5)));
        Assert.False(string.IsNullOrWhiteSpace(ex.Message));
    }

    // 6. OnlineSGDRegressor
    [Fact]
    public async Task OnlineSGDRegressor_VerifyAllCriteria()
    {
        var (x, y) = MakeLinearData(150, 3, 42, noise: 0.05);
        var (xTest, yTest) = MakeLinearData(30, 3, 99, noise: 0.05);

        // AiModelBuilder with default settings
        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new OnlineSGDRegressor<double>())
            .BuildAsync(x, y);
        var preds = result.Predict(xTest);
        double r2 = ComputeR2(yTest, preds);
        _output.WriteLine($"OnlineSGDRegressor AiModelBuilder R2={r2:F4}");
        Assert.True(r2 > 0.85, $"Expected R2 > 0.85, got {r2:F4}");

        // Save/Load/Clone
        var model = new OnlineSGDRegressor<double>(learningRate: 0.05);
        model.Train(x, y);
        var pOrig = model.Predict(xTest);
        var bytes = model.Serialize();
        var loaded = new OnlineSGDRegressor<double>();
        loaded.Deserialize(bytes);
        var pLoaded = loaded.Predict(xTest);
        var cloned = (OnlineSGDRegressor<double>)model.Clone();
        var pCloned = cloned.Predict(xTest);
        for (int i = 0; i < pOrig.Length; i++)
        {
            Assert.Equal(pOrig[i], pLoaded[i], precision: 10);
            Assert.Equal(pOrig[i], pCloned[i], precision: 10);
        }

        // Options effect (learningRate)
        var mSlow = new OnlineSGDRegressor<double>(learningRate: 0.0001);
        var mFast = new OnlineSGDRegressor<double>(learningRate: 0.05);
        mSlow.Train(x, y);
        mFast.Train(x, y);
        Assert.NotEqual(mSlow.Predict(xTest)[0], mFast.Predict(xTest)[0]);

        // Cancellation
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(async () =>
            await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
                .ConfigureModel(new OnlineSGDRegressor<double>())
                .BuildAsync(x, y, cts.Token));

        // Bad input
        var ex = Assert.ThrowsAny<ArgumentException>(() => model.Train(x, new Vector<double>(5)));
        Assert.False(string.IsNullOrWhiteSpace(ex.Message));
    }

    // 7. OrthogonalRegression
    [Fact]
    public async Task OrthogonalRegression_VerifyAllCriteria()
    {
        var (x, y) = MakeLinearData(100, 3, 42, noise: 0.02);
        var (xTest, yTest) = MakeLinearData(30, 3, 99, noise: 0.02);

        // AiModelBuilder with default settings
        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new OrthogonalRegression<double>())
            .BuildAsync(x, y);
        var preds = result.Predict(xTest);
        double r2 = ComputeR2(yTest, preds);
        _output.WriteLine($"OrthogonalRegression AiModelBuilder R2={r2:F4}");
        Assert.True(r2 > 0.99, $"Expected R2 > 0.99, got {r2:F4}");

        // Save/Load/Clone
        var model = new OrthogonalRegression<double>();
        model.Train(x, y);
        var pOrig = model.Predict(xTest);
        var bytes = model.Serialize();
        var loaded = new OrthogonalRegression<double>();
        loaded.Deserialize(bytes);
        var pLoaded = loaded.Predict(xTest);
        var cloned = (OrthogonalRegression<double>)model.Clone();
        var pCloned = cloned.Predict(xTest);
        for (int i = 0; i < pOrig.Length; i++)
        {
            Assert.Equal(pOrig[i], pLoaded[i], precision: 10);
            Assert.Equal(pOrig[i], pCloned[i], precision: 10);
        }

        // Options effect (ScaleVariables)
        var mScaled = new OrthogonalRegression<double>(new OrthogonalRegressionOptions<double> { ScaleVariables = true });
        var mUnscaled = new OrthogonalRegression<double>(new OrthogonalRegressionOptions<double> { ScaleVariables = false });
        // Use features with different scales so ScaleVariables matters
        var xs = new Matrix<double>(x.Rows, x.Columns);
        for (int i = 0; i < x.Rows; i++)
        {
            xs[i, 0] = x[i, 0] * 100.0;
            xs[i, 1] = x[i, 1];
            xs[i, 2] = x[i, 2] * 0.01;
        }
        mScaled.Train(xs, y);
        mUnscaled.Train(xs, y);
        Assert.NotEqual(mScaled.Predict(xs)[0], mUnscaled.Predict(xs)[0]);

        // Cancellation
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(async () =>
            await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
                .ConfigureModel(new OrthogonalRegression<double>())
                .BuildAsync(x, y, cts.Token));

        // Bad input
        var ex = Assert.ThrowsAny<ArgumentException>(() => model.Train(x, new Vector<double>(5)));
        Assert.False(string.IsNullOrWhiteSpace(ex.Message));
    }

    // 8. DeepHit (measure only - do not edit DeepHit)
    [Fact]
    public async Task DeepHit_MeasureOnly_VerifyAllCriteria()
    {
        var rng = new Random(7);
        var x = new Matrix<double>(80, 2);
        var y = new Vector<double>(80);
        for (int i = 0; i < 80; i++)
        {
            x[i, 0] = rng.NextDouble() * 2.0;
            x[i, 1] = rng.NextDouble() * 2.0;
            y[i] = Math.Exp(-(0.5 * x[i, 0] + 0.3 * x[i, 1])) + 0.1;
        }

        // AiModelBuilder with default settings
        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new DeepHit<double>(new DeepHitOptions<double> { Epochs = 15, Seed = 7 }))
            .BuildAsync(x, y);
        var preds = result.Predict(x);
        Assert.Equal(80, preds.Length);
        for (int i = 0; i < preds.Length; i++) Assert.False(double.IsNaN(preds[i]));

        // Save/Load/Clone
        var model = new DeepHit<double>(new DeepHitOptions<double> { Epochs = 10, Seed = 11 });
        model.Train(x, y);
        var pOrig = model.Predict(x);
        var bytes = model.Serialize();
        var loaded = new DeepHit<double>();
        loaded.Deserialize(bytes);
        var pLoaded = loaded.Predict(x);
        var cloned = (DeepHit<double>)model.Clone();
        var pCloned = cloned.Predict(x);
        for (int i = 0; i < pOrig.Length; i++)
        {
            Assert.Equal(pOrig[i], pLoaded[i], precision: 8);
            Assert.Equal(pOrig[i], pCloned[i], precision: 8);
        }

        // Cancellation
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(async () =>
            await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
                .ConfigureModel(new DeepHit<double>())
                .BuildAsync(x, y, cts.Token));

        // Bad input
        var ex = Assert.ThrowsAny<ArgumentException>(() => model.Train(x, new Vector<double>(5)));
        Assert.False(string.IsNullOrWhiteSpace(ex.Message));
    }

    // 9. NelsonAalenEstimator
    [Fact]
    public async Task NelsonAalenEstimator_VerifyAllCriteria()
    {
        var features = new Matrix<double>(new double[,]
        {
            { 1, 45 }, { 0, 52 }, { 1, 38 }, { 0, 61 }, { 1, 47 }, { 1, 55 },
            { 1, 50 }, { 0, 42 }, { 1, 58 }, { 1, 49 }
        });
        var times = new Vector<double>(new double[] { 5.0, 12.0, 3.0, 18.0, 9.0, 21.0, 7.0, 15.0, 11.0, 25.0 });
        var events = new Vector<double>(new double[] { 1, 0, 1, 0, 1, 1, 1, 0, 1, 1 });

        // AiModelBuilder with default settings
        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new NelsonAalenEstimator<double>())
            .BuildAsync(features, times);
        var preds = result.Predict(features);
        Assert.Equal(10, preds.Length);
        for (int i = 0; i < preds.Length; i++) Assert.False(double.IsNaN(preds[i]));

        // Save/Load/Clone
        var model = new NelsonAalenEstimator<double>();
        model.Fit(times, events);
        var pOrig = model.Predict(features);
        var bytes = model.Serialize();
        var loaded = new NelsonAalenEstimator<double>();
        loaded.Deserialize(bytes);
        var pLoaded = loaded.Predict(features);
        var cloned = (NelsonAalenEstimator<double>)model.Clone();
        var pCloned = cloned.Predict(features);
        for (int i = 0; i < pOrig.Length; i++)
        {
            Assert.Equal(pOrig[i], pLoaded[i], precision: 10);
            Assert.Equal(pOrig[i], pCloned[i], precision: 10);
        }

        // Cancellation
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(async () =>
            await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
                .ConfigureModel(new NelsonAalenEstimator<double>())
                .BuildAsync(features, times, cts.Token));

        // Bad input
        var ex = Assert.ThrowsAny<ArgumentException>(() => model.Fit(times, new Vector<double>(2)));
        Assert.False(string.IsNullOrWhiteSpace(ex.Message));
    }
}
