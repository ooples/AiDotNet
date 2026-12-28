using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Audio;
using AiDotNet.Audio.Foundations;
using AiDotNet.Audio.SpeechRecognition;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.SpeechRecognition.Robust;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Files = AiDotNet.Tests.Audio.RelativeConformerEarlierFileTests;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// What the Conformer recognizers report about their answers: the output shape, the text of a token without a vocabulary
/// entry, and the confidence of a decoded transcript.
/// </summary>
public class ConformerRecognizerAnswerTests
{
    private static void Run(string check, string name) => Files.Run(check, name, typeof(ConformerRecognizerAnswerTests));

    /// <summary>The mean probability of the tokens greedy decoding emits, from the scores of the next token after a prefix.</summary>
    internal static double GreedyConfidence(Func<IReadOnlyList<int>, double[]> next, int end, int limit, out List<int> tokens)
    {
        tokens = new List<int>();
        double sum = 0;
        while (tokens.Count < limit)
        {
            var scores = next(tokens);
            double top = scores.Max();
            int best = Array.IndexOf(scores, top);
            if (best == end) break;
            tokens.Add(best);
            sum += 1 / scores.Sum(s => Math.Exp(s - top));
        }
        return tokens.Count == 0 ? 0.0 : sum / tokens.Count;
    }

    [Theory]
    [InlineData("Conformer")]
    [InlineData("FastConformer")]
    [InlineData("ConformerCTC")]
    [InlineData("ConformerTransducer")]
    [InlineData("Branchformer")]
    [InlineData("EBranchformer")]
    [InlineData("ParakeetCTC")]
    [InlineData("ParakeetRNNT")]
    [InlineData("ParakeetTDT")]
    [InlineData("NeMoMultitask")]
    [InlineData("CanaryFlash")]
    [InlineData("CanaryQwen")]
    [InlineData("NemotronSpeech")]
    [InlineData("SALM")]
    [InlineData("FireRedASR")]
    [InlineData("FireRedASRLLM")]
    [InlineData("FastEmit")]
    [InlineData("StreamingConformer")]
    [InlineData("TDTDecoder")]
    [InlineData("ESPnetASR")]
    [InlineData("RevAI")]
    [InlineData("AWSTranscribe")]
    [InlineData("AzureSpeechSTT")]
    [InlineData("SarvamASR")]
    [InlineData("SpeechmaticsASR")]
    public void OutputShape_IsTheOnePredictGives(string name) => Run(nameof(StatesItsShape), name);

    private static void StatesItsShape<T>(object fixture)
    {
        using var model = Files.Create<T>(fixture);
        var sample = Files.Input<T>(fixture);
        int samples = sample.Shape[sample.Rank - 1];
        var random = new Random(7);
        foreach (var shape in new[] { new[] { 1, samples }, new[] { 2, samples }, new[] { 2, samples + 159 }, new[] { 2, samples + 1601 } })
        {
            var stated = ShapeInference.InferOutputShape(model, shape);
            Assert.NotNull(stated);
            Assert.Equal(3, stated!.Length);
            var audio = (Tensor<T>)Files.Call(fixture, "CreateRandomTensor", shape, random);
            Assert.Equal(model.Predict(audio).Shape.ToArray(), stated);
        }
        Assert.True(ShapeInference.ContractMatchesLayout(model, 2, out var mismatch), mismatch);
    }

    [Theory]
    [InlineData(400, 160)]
    [InlineData(275, 110)]           // an odd window, 25 ms at 11,025 Hz
    public void EncodedFrames_AgreesWithTheEncoder(int window, int hop)
    {
        foreach (var subsampling in new[] { ConformerAsrSubsampling.Conv4x, ConformerAsrSubsampling.DepthwiseStriding4x, ConformerAsrSubsampling.DepthwiseStriding8x })
            foreach (bool causal in new[] { false, true })
            {
                if (causal && subsampling == ConformerAsrSubsampling.Conv4x) continue;
                var network = new ConformerAsrNetwork<double>(AiDotNetEngine.Current, new List<LayerBase<double>>(), new ConformerAsrConfiguration
                {
                    EncoderDim = 16, NumEncoderLayers = 1, NumAttentionHeads = 2, ConvKernel = 3, NumMels = 16, SubsamplingChannels = 4, VocabSize = 8,
                    WindowLength = window, HopLength = hop, Subsampling = subsampling, RelativePositions = true, CausalDownsampling = causal,
                });
                for (int samples = 4000; samples < 4000 + (16 * hop); samples += 37)
                {
                    int melFrames = network.FeatureTensor(RelativeConformerChecks.Voice(0, samples)).Shape[0];
                    Assert.True(network.EncodedFrames.TryResolve(new Dictionary<TensorAxis, int> { [TensorAxis.Features] = samples }, out int frames));
                    Assert.Equal(network.EncodedLength(melFrames), frames);
                }
            }
    }

    [Fact]
    public void OutputShape_IsNotStated_ForSuppliedLayers()
    {
        var layers = new List<ILayer<double>> { new FullyConnectedLayer<double>(8, (IActivationFunction<double>?)null) };
        using var model = new FastConformer<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.SequenceToSequence,
            inputSize: 8000, outputSize: 8, layers: layers), new FastConformerOptions { VocabSize = 8 });
        Assert.Null(model.Network);
        Assert.Null(model.OutputAxesFor(2));
    }

    [Theory]
    [InlineData("Conformer")]
    [InlineData("FastConformer")]
    [InlineData("ConformerCTC")]
    [InlineData("ConformerTransducer")]
    [InlineData("Branchformer")]
    [InlineData("EBranchformer")]
    [InlineData("ParakeetCTC")]
    [InlineData("ParakeetRNNT")]
    [InlineData("ParakeetTDT")]
    [InlineData("NeMoMultitask")]
    [InlineData("CanaryFlash")]
    [InlineData("CanaryQwen")]
    [InlineData("NemotronSpeech")]
    [InlineData("SALM")]
    [InlineData("FireRedASR")]
    [InlineData("FireRedASRLLM")]
    [InlineData("FastEmit")]
    [InlineData("StreamingConformer")]
    [InlineData("TDTDecoder")]
    [InlineData("ESPnetASR")]
    [InlineData("RevAI")]
    [InlineData("AWSTranscribe")]
    [InlineData("AzureSpeechSTT")]
    [InlineData("SpeechmaticsASR")]
    public void TokenWithoutAnEntry_IsTheUnknownSign(string name) => Run(nameof(WritesTheUnknownSign), name);

    private static void WritesTheUnknownSign<T>(object fixture) => Assert.Equal("a\u2047\u2047", Text<T>(fixture, 1, 2, 65));

    // Sarvam's tokens are the characters' code points.
    [Fact]
    public void Sarvam_KeepsItsCodePoints() => Run(nameof(WritesCodePoints), "SarvamASR");

    private static void WritesCodePoints<T>(object fixture) => Assert.Equal("a\u0928\u092E", Text<T>(fixture, 1, 0x0928, 0x092E));

    private static string Text<T>(object fixture, params int[] tokens)
    {
        using var model = Files.Create<T>(fixture);
        Set(model, "Vocabulary", new[] { "<blank>", "a" });
        return Files.Call(model, "get_Network") is ConformerAsrNetwork<T>
            ? (string)Files.Call(model, "Text", tokens.ToList())
            : (string)Files.Call(model, "Text", Files.Call(model, "get_Network"), tokens);
    }

    private static void Set<T>(NeuralNetworkBase<T> model, string option, object value)
    {
        var options = model.GetOptions();
        options.GetType().GetProperty(option)!.SetValue(options, value);
    }

    [Theory]
    [InlineData("Branchformer")]
    [InlineData("EBranchformer")]
    [InlineData("ConvTransformer")]
    [InlineData("NeMoMultitask")]
    [InlineData("CanaryFlash")]
    [InlineData("FireRedASR")]
    [InlineData("ESPnetASR")]
    [InlineData("SpeechBrain")]
    [InlineData("RevAI")]
    [InlineData("CTCSegmentation")]
    [InlineData("OWSM")]
    [InlineData("Moonshine")]
    [InlineData("MoonshineBase")]
    public void Confidence_IsTheDecodersMeanProbability(string name) => Run(nameof(ReportsTheDecodersProbability), name);

    private static void ReportsTheDecodersProbability<T>(object fixture)
    {
        using var model = Files.Create<T>(fixture);
        Set(model, "MaxTextLength", 5);
        var wave = Files.Input<T>(fixture);
        wave = wave.Reshape(new[] { wave.Length });
        AssertConfidence(model, wave, typeof(T) == typeof(double) ? 10 : 4);
    }

    private static List<int> AssertConfidence<T>(NeuralNetworkBase<T> model, Tensor<T> wave, int digits)
    {
        var network = (ConformerAsrNetwork<T>)Files.Call(model, "get_Network");
        var encoded = network.Encode(network.FeatureTensor((Tensor<T>)Files.Call(model, "PreprocessAudio", wave)), training: false);
        double expected = GreedyConfidence(tokens =>
        {
            var scores = network.DecoderLogits(new[] { network.StartToken }.Concat(tokens).ToList(), encoded).ToArray();
            int width = scores.Length / (tokens.Count + 1);
            return scores.Skip(tokens.Count * width).Select(s => Convert.ToDouble(s)).ToArray();
        }, network.EndToken, 5, out var emitted);
        Assert.Equal(expected, Convert.ToDouble(((ISpeechRecognizer<T>)model).Transcribe(wave).Confidence), digits);
        return emitted;
    }

    [Fact]
    public void Confidence_OfATrainedDecoder()
    {
        using var model = new ESPnetASR<double>(RelativeConformerChecks.Architecture(), new ESPnetASROptions
        {
            EncoderDim = 16, NumEncoderLayers = 1, NumAttentionHeads = 2, ConvKernel = 3, NumMels = 16, AttentionDecoderLayers = 1, AttentionDecoderFeedForward = 16,
            VocabSize = 8, FrequencyMasks = 0, TimeMasks = 0, DropoutRate = 0, MaxAudioLengthSeconds = 1, MaxTextLength = 5, Seed = 5,
        });
        var audio = RelativeConformerChecks.Voice();
        for (int step = 0; step < 30; step++) model.Train(audio, RelativeConformerChecks.Labels(3, 5, 2));
        Assert.NotEmpty(AssertConfidence(model, audio, 10));
        Assert.InRange(model.Transcribe(audio).Confidence, 1.0 / 8, 1 - 1e-6);
    }
}
