using System;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

[Collection("RealModelInference")]
public class LangSeqLearningTests
{
    private readonly ITestOutputHelper _output;

    public LangSeqLearningTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static (Tensor<float> X, Tensor<float> Y, int[] Labels) CreateTokenSequenceDataset(
        int count, int seqLen, int vocabSize, int seed)
    {
        var rng = new Random(seed);
        var x = new Tensor<float>(new[] { count, seqLen });
        var y = new Tensor<float>(new[] { count, seqLen, vocabSize });
        var labels = new int[count];

        for (int b = 0; b < count; b++)
        {
            int firstToken = rng.Next(vocabSize);
            int cls = firstToken < (vocabSize / 2) ? 0 : 1;
            labels[b] = cls;
            x[b, 0] = firstToken;
            for (int t = 1; t < seqLen; t++)
            {
                x[b, t] = rng.Next(vocabSize);
            }
            for (int t = 0; t < seqLen; t++)
            {
                y[b, t, cls] = 1.0f;
            }
        }
        return (x, y, labels);
    }

    private static double EvaluateTokenModelLastPosAccuracy(
        NeuralNetworkBase<float> model, Tensor<float> x, int[] labels, int seqLen, int numClasses)
    {
        model.ResetState();
        var logits = model.Predict(x);
        int correct = 0;
        for (int b = 0; b < labels.Length; b++)
        {
            int bestClass = 0;
            float bestVal = logits[b, seqLen - 1, 0];
            for (int c = 1; c < numClasses; c++)
            {
                float v = logits[b, seqLen - 1, c];
                if (v > bestVal)
                {
                    bestVal = v;
                    bestClass = c;
                }
            }
            if (bestClass == labels[b]) correct++;
        }
        return (double)correct / labels.Length;
    }

    private static void AssertSaveLoadParity(
        NeuralNetworkBase<float> trained,
        NeuralNetworkBase<float> reloaded,
        Tensor<float> probeInput,
        float tolerance = 1e-4f)
    {
        trained.ResetState();
        var expected = trained.Predict(probeInput);
        byte[] bytes = trained.Serialize();
        reloaded.Deserialize(bytes);
        reloaded.ResetState();
        var actual = reloaded.Predict(probeInput);

        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(
                Math.Abs(expected[i] - actual[i]) <= tolerance,
                $"Save/load parity mismatch at flat index {i}: expected={expected[i]}, actual={actual[i]}");
        }
    }

    private static async Task AssertCancellationAsync(NeuralNetworkBase<float> model, Tensor<float> probeInput)
    {
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(
            () => model.ForwardDeferredAsync(probeInput, cts.Token));
    }

    [Fact(Timeout = 120000)]
    public async Task GatedDeltaNetLanguageModel_LearnsHeldOutSequenceClassification_SaveLoad_And_Cancel()
    {
        await Task.Yield();
        const int vocabSize = 8;
        const int seqLen = 4;
        var (trainX, trainY, trainLabels) = CreateTokenSequenceDataset(32, seqLen, vocabSize, seed: 42);
        var (testX, _, testLabels) = CreateTokenSequenceDataset(16, seqLen, vocabSize, seed: 999);

        var arch = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional, NeuralNetworkTaskType.TextGeneration,
            inputSize: vocabSize, outputSize: vocabSize)
        {
            RandomSeed = 42
        };
        var opts = new GatedDeltaNetOptions
        {
            VocabSize = vocabSize,
            ModelDimension = 16,
            NumLayers = 2,
            NumHeads = 2,
            MaxSequenceLength = seqLen,
            LearningRate = 1e-2
        };
        var model = new GatedDeltaNetLanguageModel<float>(arch, opts);

        var initialParams = model.GetParameters();
        float firstLoss = 0, lastLoss = 0;
        for (int epoch = 0; epoch < 40; epoch++)
        {
            model.Train(trainX, trainY);
            float loss = model.GetLastLoss();
            if (epoch == 0) firstLoss = loss;
            lastLoss = loss;
        }
        var finalParams = model.GetParameters();
        double paramDiff = 0;
        for (int i = 0; i < initialParams.Length; i++)
            paramDiff += Math.Abs(finalParams[i] - initialParams[i]);

        double trainAcc = EvaluateTokenModelLastPosAccuracy(model, trainX, trainLabels, seqLen, vocabSize);
        double testAcc = EvaluateTokenModelLastPosAccuracy(model, testX, testLabels, seqLen, vocabSize);
        _output.WriteLine($"GatedDeltaNet: firstLoss={firstLoss:F4}, lastLoss={lastLoss:F4}, paramDiff={paramDiff:F4}, trainAcc={trainAcc:P1}, testAcc={testAcc:P1}");

        Assert.True(paramDiff > 0, "Parameters did not change");
        Assert.True(lastLoss < firstLoss, $"Loss did not decrease: {firstLoss} -> {lastLoss}");
        Assert.True(testAcc >= 0.75, $"Held-out accuracy {testAcc:P1} did not beat chance");

        var reloaded = new GatedDeltaNetLanguageModel<float>(arch, opts);
        AssertSaveLoadParity(model, reloaded, testX);
        await AssertCancellationAsync(model, testX);
    }

    [Fact(Timeout = 120000)]
    public async Task MambaLanguageModel_LearnsHeldOutSequenceClassification_SaveLoad_And_Cancel()
    {
        await Task.Yield();
        const int vocabSize = 8;
        const int seqLen = 4;
        var (trainX, trainY, trainLabels) = CreateTokenSequenceDataset(32, seqLen, vocabSize, seed: 42);
        var (testX, _, testLabels) = CreateTokenSequenceDataset(16, seqLen, vocabSize, seed: 999);

        var arch = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional, NeuralNetworkTaskType.TextGeneration,
            inputSize: vocabSize, outputSize: vocabSize)
        {
            RandomSeed = 42
        };
        var opts = new MambaOptions
        {
            VocabSize = vocabSize,
            ModelDimension = 16,
            NumLayers = 2,
            StateDimension = 4,
            ExpandFactor = 2,
            MaxSequenceLength = seqLen
        };
        var model = new MambaLanguageModel<float>(arch, opts);

        var initialParams = model.GetParameters();
        float firstLoss = 0, lastLoss = 0;
        for (int epoch = 0; epoch < 150; epoch++)
        {
            model.Train(trainX, trainY);
            float loss = model.GetLastLoss();
            if (epoch == 0) firstLoss = loss;
            lastLoss = loss;
        }
        var finalParams = model.GetParameters();
        double paramDiff = 0;
        for (int i = 0; i < initialParams.Length; i++)
            paramDiff += Math.Abs(finalParams[i] - initialParams[i]);

        double trainAcc = EvaluateTokenModelLastPosAccuracy(model, trainX, trainLabels, seqLen, vocabSize);
        double testAcc = EvaluateTokenModelLastPosAccuracy(model, testX, testLabels, seqLen, vocabSize);
        _output.WriteLine($"Mamba: firstLoss={firstLoss:F4}, lastLoss={lastLoss:F4}, paramDiff={paramDiff:F4}, trainAcc={trainAcc:P1}, testAcc={testAcc:P1}");

        Assert.True(paramDiff > 0, "Parameters did not change");
        Assert.True(lastLoss < firstLoss, $"Loss did not decrease: {firstLoss} -> {lastLoss}");
        Assert.True(testAcc >= 0.75, $"Held-out accuracy {testAcc:P1} did not beat chance");

        var reloaded = new MambaLanguageModel<float>(arch, opts);
        AssertSaveLoadParity(model, reloaded, testX);
        await AssertCancellationAsync(model, testX);
    }

    [Fact(Timeout = 120000)]
    public async Task XLSTMLanguageModel_LearnsHeldOutSequenceClassification_SaveLoad_And_Cancel()
    {
        await Task.Yield();
        const int vocabSize = 8;
        const int seqLen = 4;
        var (trainX, trainY, trainLabels) = CreateTokenSequenceDataset(32, seqLen, vocabSize, seed: 42);
        var (testX, _, testLabels) = CreateTokenSequenceDataset(16, seqLen, vocabSize, seed: 999);

        var arch = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional, NeuralNetworkTaskType.TextGeneration,
            inputSize: vocabSize, outputSize: vocabSize)
        {
            RandomSeed = 42
        };
        var opts = new XLSTMOptions
        {
            VocabSize = vocabSize,
            ModelDimension = 16,
            NumLayers = 2,
            NumHeads = 2,
            MaxSequenceLength = seqLen,
            LearningRate = 1e-2
        };
        var model = new InspectableXLSTMLanguageModel(arch, opts);
        var wiredOptimizer = Assert.IsType<AdamWOptimizer<float, Tensor<float>, Tensor<float>>>(
            model.ExposedBaseOptimizer);
        var wiredOptions = Assert.IsType<AdamWOptimizerOptions<float, Tensor<float>, Tensor<float>>>(
            wiredOptimizer.GetOptions());
        Assert.Equal(1e-2, wiredOptions.InitialLearningRate, 12);

        var initialParams = model.GetParameters();
        float firstLoss = 0, lastLoss = 0;
        for (int epoch = 0; epoch < 40; epoch++)
        {
            model.Train(trainX, trainY);
            float loss = model.GetLastLoss();
            if (epoch == 0) firstLoss = loss;
            lastLoss = loss;
        }
        var finalParams = model.GetParameters();
        double paramDiff = 0;
        for (int i = 0; i < initialParams.Length; i++)
            paramDiff += Math.Abs(finalParams[i] - initialParams[i]);

        double trainAcc = EvaluateTokenModelLastPosAccuracy(model, trainX, trainLabels, seqLen, vocabSize);
        double testAcc = EvaluateTokenModelLastPosAccuracy(model, testX, testLabels, seqLen, vocabSize);
        _output.WriteLine($"xLSTM: firstLoss={firstLoss:F4}, lastLoss={lastLoss:F4}, paramDiff={paramDiff:F4}, trainAcc={trainAcc:P1}, testAcc={testAcc:P1}");

        Assert.True(paramDiff > 0, "Parameters did not change");
        Assert.True(lastLoss < firstLoss, $"Loss did not decrease: {firstLoss} -> {lastLoss}");
        Assert.True(testAcc >= 0.75, $"Held-out accuracy {testAcc:P1} did not beat chance");

        var reloaded = new XLSTMLanguageModel<float>(arch, opts);
        AssertSaveLoadParity(model, reloaded, testX);
        await AssertCancellationAsync(model, testX);
    }

    [Fact(Timeout = 120000)]
    public async Task NeuralTuringMachine_LearnsHeldOutSequenceClassification_SaveLoad_And_Cancel()
    {
        await Task.Yield();
        const int seqLen = 4;
        const int features = 4;
        const int numClasses = 2;

        (Tensor<float> X, Tensor<float> Y, int[] Labels) MakeData(int count, int seed)
        {
            var rng = new Random(seed);
            var x = new Tensor<float>(new[] { count, seqLen, features });
            var y = new Tensor<float>(new[] { count, seqLen, numClasses });
            var labels = new int[count];
            for (int b = 0; b < count; b++)
            {
                int cls = rng.Next(2);
                labels[b] = cls;
                x[b, 0, 0] = cls == 0 ? -1.5f : 1.5f;
                for (int f = 1; f < features; f++)
                    x[b, 0, f] = (float)(rng.NextDouble() * 0.2 - 0.1);
                for (int t = 1; t < seqLen; t++)
                    for (int f = 0; f < features; f++)
                        x[b, t, f] = (float)(rng.NextDouble() * 0.2 - 0.1);
                for (int t = 0; t < seqLen; t++)
                    y[b, t, cls] = 1.0f;
            }
            return (x, y, labels);
        }

        var (trainX, trainY, trainLabels) = MakeData(32, seed: 42);
        var (testX, _, testLabels) = MakeData(16, seed: 999);

        var arch = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification,
            inputSize: features, outputSize: numClasses)
        {
            RandomSeed = 42
        };
        var opts = new NeuralTuringMachineOptions { LearningRate = 1e-2 };
        var model = new NeuralTuringMachine<float>(
            arch, memorySize: 8, memoryVectorSize: 8, controllerSize: 16,
            contentAddressingActivation: (IActivationFunction<float>?)null, options: opts);

        var initialParams = model.GetParameters();
        float firstLoss = 0, lastLoss = 0;
        for (int epoch = 0; epoch < 40; epoch++)
        {
            model.Train(trainX, trainY);
            float loss = model.GetLastLoss();
            if (epoch == 0) firstLoss = loss;
            lastLoss = loss;
        }
        var finalParams = model.GetParameters();
        double paramDiff = 0;
        for (int i = 0; i < initialParams.Length; i++)
            paramDiff += Math.Abs(finalParams[i] - initialParams[i]);

        double Eval(Tensor<float> x, int[] labels)
        {
            var preds = model.Predict(x);
            int correct = 0;
            for (int b = 0; b < labels.Length; b++)
            {
                int best = preds[b, seqLen - 1, 1] > preds[b, seqLen - 1, 0] ? 1 : 0;
                if (best == labels[b]) correct++;
            }
            return (double)correct / labels.Length;
        }

        double trainAcc = Eval(trainX, trainLabels);
        double testAcc = Eval(testX, testLabels);
        _output.WriteLine($"NTM: firstLoss={firstLoss:F4}, lastLoss={lastLoss:F4}, paramDiff={paramDiff:F4}, trainAcc={trainAcc:P1}, testAcc={testAcc:P1}");

        Assert.True(paramDiff > 0, "Parameters did not change");
        Assert.True(lastLoss < firstLoss, $"Loss did not decrease: {firstLoss} -> {lastLoss}");
        Assert.True(testAcc >= 0.75, $"Held-out accuracy {testAcc:P1} did not beat chance");

        var reloaded = new NeuralTuringMachine<float>(
            arch, memorySize: 8, memoryVectorSize: 8, controllerSize: 16,
            contentAddressingActivation: (IActivationFunction<float>?)null, options: opts);
        AssertSaveLoadParity(model, reloaded, testX);
        await AssertCancellationAsync(model, testX);
    }

    private sealed class InspectableXLSTMLanguageModel : XLSTMLanguageModel<float>
    {
        public InspectableXLSTMLanguageModel(
            NeuralNetworkArchitecture<float> architecture,
            XLSTMOptions? options = null)
            : base(architecture, options)
        {
        }

        public IGradientBasedOptimizer<float, Tensor<float>, Tensor<float>> ExposedBaseOptimizer
            => GetOrCreateBaseOptimizer();
    }
}
