using AiDotNet.Diffusion;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.NER.Interfaces;
using AiDotNet.NER.Options;
using AiDotNet.NER.SequenceLabeling;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tokenization.Algorithms;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Helpers;

/// <summary>
/// Verifies that cooperative <see cref="BuildCancellation"/> checks stop iterative
/// Diffusion sampling, Tokenization training, and NER training loops promptly.
/// </summary>
public class DiffusionAndNlpCancellationTests
{
    private sealed class CountingDDPMModel : DDPMModel<float>
    {
        public int PredictNoiseCalls { get; private set; }

        public CountingDDPMModel(int? seed = null) : base(seed: seed)
        {
        }

        public override Tensor<float> PredictNoise(Tensor<float> noisySample, int timestep)
        {
            PredictNoiseCalls++;
            return base.PredictNoise(noisySample, timestep);
        }
    }

    private static IEnumerable<string> ThrowingCorpus()
    {
        throw new InvalidOperationException("Corpus enumeration should not start when already cancelled.");
        yield break;
    }

    [Fact]
    public void DiffusionGenerate_StopsWhenBuildIsCancelled()
    {
        var model = new CountingDDPMModel(seed: 1);
        var shape = new[] { 1, 3, 4, 4 };

        using var cts = new CancellationTokenSource();
        cts.Cancel();
        using var scope = BuildCancellation.Enter(cts.Token);

        Assert.ThrowsAny<OperationCanceledException>(() =>
            model.Generate(shape, numInferenceSteps: 5, seed: 1));
        Assert.Equal(0, model.PredictNoiseCalls);
    }

    [Fact]
    public async Task DiffusionGenerateAsync_StopsWhenBuildIsCancelled()
    {
        var model = new CountingDDPMModel(seed: 1);
        var shape = new[] { 1, 3, 4, 4 };

        using var cts = new CancellationTokenSource();
        cts.Cancel();
        using var scope = BuildCancellation.Enter(cts.Token);

        await Assert.ThrowsAnyAsync<OperationCanceledException>(async () =>
            await model.GenerateAsync(shape, numInferenceSteps: 5, seed: 1, cancellationToken: CancellationToken.None));
        Assert.Equal(0, model.PredictNoiseCalls);
    }

    [Fact]
    public async Task DiffusionGenerateAsync_StopsWhenTokenPreCancelled_WithZeroModelCalls()
    {
        var model = new CountingDDPMModel(seed: 1);
        var shape = new[] { 1, 3, 4, 4 };

        using var cts = new CancellationTokenSource();
        cts.Cancel();

        await Assert.ThrowsAnyAsync<OperationCanceledException>(async () =>
            await model.GenerateAsync(shape, numInferenceSteps: 5, seed: 1, cancellationToken: cts.Token));
        Assert.Equal(0, model.PredictNoiseCalls);
    }

    [Fact]
    public void BpeTokenizerTrain_StopsWhenBuildIsCancelled()
    {
        var corpus = new[] { "hello world", "hello there", "world peace" };

        using var cts = new CancellationTokenSource();
        cts.Cancel();
        using var scope = BuildCancellation.Enter(cts.Token);

        Assert.ThrowsAny<OperationCanceledException>(() =>
            BpeTokenizer.Train(corpus, vocabSize: 100));
    }

    [Fact]
    public void WordPieceTokenizerTrain_StopsWhenBuildIsCancelled()
    {
        var corpus = new[] { "hello world", "hello there", "world peace" };

        using var cts = new CancellationTokenSource();
        cts.Cancel();
        using var scope = BuildCancellation.Enter(cts.Token);

        Assert.ThrowsAny<OperationCanceledException>(() =>
            WordPieceTokenizer.Train(corpus, vocabSize: 100));
    }

    [Fact]
    public void WordPieceTokenizerTrain_PreCancelledEmptyCorpus_ThrowsOperationCanceled()
    {
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        using var scope = BuildCancellation.Enter(cts.Token);

        Assert.ThrowsAny<OperationCanceledException>(() =>
            WordPieceTokenizer.Train(Array.Empty<string>(), vocabSize: 100));
    }

    [Fact]
    public void WordPieceTokenizerTrain_PreCancelledThrowingCorpus_ThrowsOperationCanceledBeforeEnumeration()
    {
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        using var scope = BuildCancellation.Enter(cts.Token);

        Assert.ThrowsAny<OperationCanceledException>(() =>
            WordPieceTokenizer.Train(ThrowingCorpus(), vocabSize: 100));
    }

    [Fact]
    public void UnigramTokenizerTrain_StopsWhenBuildIsCancelled()
    {
        var corpus = new[] { "hello world", "hello there", "world peace" };

        using var cts = new CancellationTokenSource();
        cts.Cancel();
        using var scope = BuildCancellation.Enter(cts.Token);

        Assert.ThrowsAny<OperationCanceledException>(() =>
            UnigramTokenizer.Train(corpus, vocabSize: 100));
    }

    [Fact]
    public async Task NerTrainAsync_StopsWhenBuildIsCancelled()
    {
        var architecture = new NeuralNetworkArchitecture<double>(
            inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Simple,
            inputHeight: 4,
            inputWidth: 4,
            inputDepth: 1,
            outputSize: 3);

        var options = new BiLSTMCRFOptions
        {
            EmbeddingDimension = 4,
            HiddenDimension = 4,
            NumLabels = 3,
            LabelNames = ["O", "B-PER", "I-PER"],
            UseCRF = false
        };

        INERModel<double> model = new BiLSTMCRF<double>(architecture, options);
        var embeddings = new Tensor<double>(new[] { 1, 4, 4 });
        var labels = new Tensor<double>(new[] { 1, 4 });

        using var cts = new CancellationTokenSource();
        cts.Cancel();
        using var scope = BuildCancellation.Enter(cts.Token);

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
            model.TrainAsync(embeddings, labels, epochs: 5, progress: null, cancellationToken: CancellationToken.None));
    }
}
