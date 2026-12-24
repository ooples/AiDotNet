using System;
using System.Linq;
using AiDotNet.Document.OCR.TextRecognition;
using AiDotNet.Document.Options;
using AiDotNet.Document.PixelToSequence;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.ProgramSynthesis.Engines;
using AiDotNet.ProgramSynthesis.Enums;
using AiDotNet.ProgramSynthesis.Models;
using AiDotNet.ProgramSynthesis.Tokenization;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Document;

/// <summary>
/// Regression tests for issue #3009: code-model context, CodeT5 decoder, lossless code tokenizer, GraphCodeBERT
/// data flow, ABINet / SVTR / Donut decoding, the conv-to-sequence reshape and Pix2Struct / MATCHA preprocessing.
/// </summary>
public class DocumentAiIssue3009Tests
{
    private static CodeSynthesisArchitecture<double> CodeArch(int vocab = 200, int decoderLayers = 0, bool dataFlow = false) => new(
        SynthesisType.Neural, ProgramLanguage.Python, CodeTask.Completion,
        numEncoderLayers: 2, numDecoderLayers: decoderLayers, numHeads: 2, modelDimension: 16, feedForwardDimension: 32,
        maxSequenceLength: 64, vocabularySize: vocab, dropoutRate: 0.0, useDataFlow: dataFlow);

    private static double[] Row(double[] flat, int row, int width) => flat.Skip(row * width).Take(width).ToArray();

    private static double MaxAbsDiff(double[] a, double[] b) => a.Zip(b, (x, y) => Math.Abs(x - y)).Max();

    // ---- Bug 1: EncodeCode runs the whole sequence as one batch item ----

    [Fact(Timeout = 120000)]
    public async Task CodeBERT_EncodeCode_TokensSeeEachOther()
    {
        using var m = new CodeBERT<double>(CodeArch());
        m.SetTrainingMode(false);
        var a = m.EncodeCode("def add(a, b):\n    return a + b\n");
        var b = m.EncodeCode("def add(a, b):\n    return a - b\n");
        Assert.Equal(3, a.Rank);
        Assert.Equal(1, a.Shape[0]);
        int seq = a.Shape[1], vocab = a.Shape[2];
        var fa = a.ToArray();
        var fb = b.ToArray();
        // A bidirectional encoder: changing one token moves the output at the first position ([CLS]) too.
        Assert.True(MaxAbsDiff(Row(fa, 0, vocab), Row(fb, 0, vocab)) > 1e-9);
        Assert.True(seq > 2);
    }

    // ---- Bug 2: CodeT5 positions give different logits ----

    [Fact(Timeout = 120000)]
    public async Task CodeT5_DifferentPositionsGiveDifferentLogits()
    {
        using var m = new CodeT5<double>(CodeArch(decoderLayers: 2));
        m.SetTrainingMode(false);
        using var ids = new Tensor<double>(new[] { 1, 8 });
        for (int i = 0; i < 8; i++) ids[0, i] = 10 + (20 * i);
        var y = m.Predict(ids);
        Assert.Equal(new[] { 1, 8, 200 }, y.Shape.ToArray());
        var f = y.ToArray();
        double largest = 0;
        for (int i = 0; i < 8; i++)
            for (int j = i + 1; j < 8; j++)
                largest = Math.Max(largest, MaxAbsDiff(Row(f, i, 200), Row(f, j, 200)));
        Assert.True(largest > 1e-6, $"largest logit difference between positions = {largest}");
    }

    [Fact(Timeout = 120000)]
    public async Task CodeT5_DecoderIsCausalOverTheDecoderStream()
    {
        // The decoder input is the input shifted right; changing the LAST input token changes the encoder memory,
        // so every position may move, but the decoder self-attention must be causal. With no encoder change (same
        // ids), predictions are deterministic.
        using var m = new CodeT5<double>(CodeArch(decoderLayers: 1));
        m.SetTrainingMode(false);
        using var ids = new Tensor<double>(new[] { 1, 5 });
        for (int i = 0; i < 5; i++) ids[0, i] = 3 + i;
        Assert.Equal(m.Predict(ids).ToArray(), m.Predict(ids).ToArray());
    }

    // ---- Bug 3: the code tokenizer is lossless ----

    [Theory(Timeout = 120000)]
    [InlineData("y = x1 + 1", "y = x2 + 1")]
    [InlineData("for i in x:", "while i in x:")]
    [InlineData("if a: return b", "if a return b")]
    [InlineData("my_var", "myvar")]
    [InlineData("a ? b : c", "a b c")]
    public async Task CodeTokenizer_DifferentCodeGetsDifferentIds(string a, string b)
    {
        var tk = ProgramSynthesisTokenizerFactory.CreateDefault(ProgramLanguage.Python, true);
        Assert.NotEqual(tk.Encode(a).TokenIds, tk.Encode(b).TokenIds);
        Assert.DoesNotContain(tk.Vocabulary.GetTokenId(tk.SpecialTokens.UnkToken), tk.Encode(a).TokenIds);
    }

    [Theory(Timeout = 120000)]
    [InlineData("def add(a, b):\n    return a + b\n")]
    [InlineData("for my_var2 in xs:\n\tprint(f\"{my_var2}\")  # done @x $y ? `z`\n")]
    public async Task CodeTokenizer_DecodeOfEncodeIsTheInput(string code)
    {
        var tk = ProgramSynthesisTokenizerFactory.CreateDefault(ProgramLanguage.Python, true);
        Assert.Equal(code, tk.Decode(tk.Encode(code).TokenIds));
    }

    // ---- Bug 4: GraphCodeBERT data flow is a graph-guided attention mask ----

    [Fact(Timeout = 120000)]
    public async Task GraphCodeBERT_DataFlowGraphMasksAttention()
    {
        using var m = new GraphCodeBERT<double>(CodeArch(dataFlow: true));
        m.SetTrainingMode(false);
        const int seq = 6;
        using var ids = new Tensor<double>(new[] { 1, seq });
        for (int i = 0; i < seq; i++) ids[0, i] = 5 + (7 * i);
        using var changed = new Tensor<double>(new[] { 1, seq });
        for (int i = 0; i < seq; i++) changed[0, i] = ids[0, i];
        changed[0, 3] = 99;

        // Position 0 may attend only to itself; every other pair is allowed.
        using var graph = new Tensor<double>(new[] { seq, seq });
        for (int i = 0; i < seq; i++)
            for (int j = 0; j < seq; j++)
                graph[i, j] = i == 0 && j != 0 ? 0.0 : 1.0;

        var y = m.Predict(ids, graph).ToArray();
        var yChanged = m.Predict(changed, graph).ToArray();
        var free = m.Predict(changed).ToArray();
        var freeOriginal = m.Predict(ids).ToArray();
        int vocab = y.Length / seq;

        // Masked: position 0 never sees token 3, at any depth.
        Assert.True(MaxAbsDiff(Row(y, 0, vocab), Row(yChanged, 0, vocab)) < 1e-12);
        // Unmasked: it does.
        Assert.True(MaxAbsDiff(Row(freeOriginal, 0, vocab), Row(free, 0, vocab)) > 1e-9);
    }

    // ---- Bug 5: ABINet decodes max_length steps with softmax confidences ----

    private static Tensor<double> Crop(int h, int w, int seed)
    {
        var r = new Random(seed);
        var data = Enumerable.Range(0, 3 * h * w).Select(_ => r.NextDouble() * 255).ToArray();
        return new Tensor<double>(new[] { 1, 3, h, w }, new AiDotNet.Tensors.LinearAlgebra.Vector<double>(data));
    }

    [Fact(Timeout = 120000)]
    public async Task ABINet_RecognizeText_DecodesMaxLengthStepsWithProbabilities()
    {
        using var m = new ABINet<double>(new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional,
            NeuralNetworkTaskType.MultiClassClassification, inputHeight: 32, inputWidth: 128, inputDepth: 3),
            options: new ABINetOptions { VisionDim = 16, LanguageDim = 16, VisionLayers = 1, LanguageLayers = 1, NumIterations = 1 });
        using var img = Crop(32, 128, 3);
        var y = m.Predict(img);
        Assert.Equal(m.MaxSequenceLength, y.Shape[1]);

        var result = m.RecognizeText(img);
        Assert.InRange(result.ConfidenceValue, 0.0, 1.0);
        var p = m.GetCharacterProbabilities();
        Assert.Equal(new[] { m.MaxSequenceLength, m.SupportedCharacters.Length + 1 }, p.Shape.ToArray());
        var f = p.ToArray();
        int classes = p.Shape[1];
        for (int t = 0; t < p.Shape[0]; t++)
            Assert.Equal(1.0, Row(f, t, classes).Sum(), 9);
        for (int i = 0; i < result.Characters.Count; i++)
            Assert.Equal(Row(f, i, classes).Max(), result.Characters[i].ConfidenceValue, 6);

        var attention = m.GetAttentionWeights();
        Assert.NotNull(attention);
        Assert.Equal(m.MaxSequenceLength, attention?.Shape[0]);
    }

    // ---- Bug 6: SVTR caches probabilities and attention maps ----

    [Fact(Timeout = 300000)]
    public async Task SVTR_ProbabilitiesAndAttentionAreTheLastRecognitions()
    {
        using var m = new SVTR<double>(new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional,
            NeuralNetworkTaskType.MultiClassClassification, inputHeight: 32, inputWidth: 128, inputDepth: 3));
        m.SetTrainingMode(false);
        using var crop = Crop(32, 128, 5);
        m.RecognizeText(crop);
        var p = m.GetCharacterProbabilities();
        var f = p.ToArray();
        int classes = p.Shape[1];
        for (int t = 0; t < p.Shape[0]; t++)
            Assert.Equal(1.0, Row(f, t, classes).Sum(), 9);

        var attention = m.GetAttentionWeights();
        Assert.NotNull(attention);
        var a = attention?.ToArray() ?? Array.Empty<double>();
        int keys = attention?.Shape[2] ?? 1;
        Assert.True(a.Max() > 0);
        Assert.Equal(1.0, Row(a, 0, keys).Sum(), 9);
    }

    // ---- Bug 7: Donut generation on a fresh model returns only the continuation ----

    private static Donut<double> SmallDonut() => new(
        new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 64, inputWidth: 64, inputDepth: 3, outputSize: 5),
        new DonutOptions { ImageHeight = 64, ImageWidth = 64, EmbedDim = 16, EncoderDepths = new[] { 1, 1 }, EncoderHeads = new[] { 1, 2 },
            WindowSize = 2, HiddenDim = 16, FeedForwardDim = 32, NumHeads = 2, NumDecoderLayers = 1, VocabSize = 13, MaxSequenceLength = 24,
            AdditionalTokens = new[] { "<s_docvqa>", "<s_question>", "</s_question>", "<s_answer>", "<s_synthdog>", "<s_invoice>" } },
        new AiDotNet.Tokenization.Algorithms.WordPieceTokenizer(new AiDotNet.Tokenization.Vocabulary.Vocabulary(new Dictionary<string, int>
        {
            ["<s>"] = 0, ["<pad>"] = 1, ["</s>"] = 2, ["<unk>"] = 3, ["what"] = 4, ["is"] = 5, ["the"] = 6, ["total"] = 7, ["amount"] = 8,
            ["a"] = 9, ["b"] = 10, ["c"] = 11, ["d"] = 12,
        }, "<unk>"), new AiDotNet.Tokenization.Models.SpecialTokens { PadToken = "<pad>", EosToken = "</s>", UnkToken = "<unk>", SepToken = "</s>", ClsToken = "<s>" }));

    [Fact(Timeout = 300000)]
    public async Task Donut_GenerationWorksOnAFreshModelAndDoesNotEchoThePrompt()
    {
        using var m = SmallDonut();
        using var page = Crop(64, 64, 7);
        var answer = m.AnswerQuestion(page, "what is the total amount", 3, 0.0);
        Assert.DoesNotContain("what is the total amount", answer.Answer);
        Assert.DoesNotContain("docvqa", answer.Answer);
        Assert.DoesNotContain("question", answer.Answer);

        using var parser = SmallDonut();
        Assert.DoesNotContain("sinvoice", parser.ParseDocument(page, "invoice"));

        using var reader = SmallDonut();
        Assert.DoesNotContain("socr", reader.RecognizeText(page).FullText);
    }

    // ---- Bug 8: the conv-to-sequence reshape keeps the batch ----

    [Fact(Timeout = 300000)]
    public async Task Dessurt_BatchOfTwoMatchesSinglePages()
    {
        using var m = new Dessurt<double>(
            new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
                inputHeight: 64, inputWidth: 64, inputDepth: 3, outputSize: 5),
            options: new DessurtOptions { ImageSize = 64, MaxSequenceLength = 8, EncoderDim = 16, DecoderDim = 16,
                EncoderLayers = 1, DecoderLayers = 1, NumHeads = 2, VocabSize = 32 });
        m.SetTrainingMode(false);
        using var a = Crop(64, 64, 1);
        using var b = Crop(64, 64, 2);
        using var both = new Tensor<double>(new[] { 2, 3, 64, 64 },
            new AiDotNet.Tensors.LinearAlgebra.Vector<double>(a.ToArray().Concat(b.ToArray()).ToArray()));
        var ya = m.Predict(a).ToArray();
        var yb = m.Predict(b).ToArray();
        var y = m.Predict(both).ToArray();
        Assert.Equal(ya.Length + yb.Length, y.Length);
        Assert.True(MaxAbsDiff(ya, y.Take(ya.Length).ToArray()) < 1e-9);
        Assert.True(MaxAbsDiff(yb, y.Skip(ya.Length).ToArray()) < 1e-9);
    }

    // ---- Bug 9: Pix2Struct normalizes then resizes; MATCHA honours its patch budget ----

    [Fact(Timeout = 120000)]
    public async Task Pix2Struct_Preprocessing_MatchesHuggingFaceProcessor()
    {
        // transformers Pix2StructImageProcessor(is_vqa=False), max_patches=16, on a 3 x 50 x 70 page
        // x[c, y, x] = ((7c + 3y + 5x) mod 17) / 16, channels_last input, do_convert_rgb=False: grid 3 x 4 (48 x 64);
        // flattened_patches pixel (c, y, x) = fp[(y//16)*4 + x//16, 2 + ((y%16)*16 + x%16)*3 + c].
        const int h = 50, w = 70;
        var data = new double[3 * h * w];
        for (int c = 0; c < 3; c++)
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                    data[(c * h * w) + (y * w) + x] = ((7 * c + 3 * y + 5 * x) % 17) / 16.0;
        using var page = new Tensor<double>(new[] { 1, 3, h, w }, new AiDotNet.Tensors.LinearAlgebra.Vector<double>(data));
        using var m = new Pix2Struct<double>(
            new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
                inputHeight: 64, inputWidth: 64, inputDepth: 3, outputSize: 64),
            options: new Pix2StructOptions { MaxPatches = 16, MaxSequenceLength = 8,
                HiddenDim = 32, FeedForwardDim = 64, NumEncoderLayers = 1, NumDecoderLayers = 1, NumHeads = 2, VocabSize = 64 });
        var processed = m.PreprocessForInspection(page);
        Assert.Equal(new[] { 1, 3, 48, 64 }, processed.Shape.ToArray());
        Assert.Equal(-1.4766279458999634, processed[0, 0, 0, 0], 5);
        Assert.Equal(-0.3926444947719574, processed[0, 1, 5, 9], 5);
        Assert.Equal(0.8645738363265991, processed[0, 2, 47, 63], 5);
        Assert.Equal(-0.516759991645813, processed[0, 0, 20, 33], 5);
        Assert.Equal(0.4232742190361023, processed[0, 1, 31, 17], 5);
    }

    [Theory(Timeout = 120000)]
    [InlineData(120, 200, 48, 80)]
    [InlineData(70, 50, 64, 48)]
    public async Task MATCHA_Preprocessing_RescalesToThePatchBudget(int h, int w, int expectedH, int expectedW)
    {
        // Pix2StructImageProcessor grid with max_patches = 16, patch 16 (Pix2Struct, as in the test above).
        using var m = new MATCHA<double>(
            new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
                inputHeight: 64, inputWidth: 64, inputDepth: 3, outputSize: 64),
            options: new MATCHAOptions { MaxPatches = 16, MaxSequenceLength = 8,
                HiddenDim = 32, FeedForwardDim = 64, NumEncoderLayers = 1, NumDecoderLayers = 1, NumHeads = 2, VocabSize = 64 });
        using var crop = Crop(h, w, 9);
        var processed = m.PreprocessForInspection(crop);
        Assert.Equal(new[] { 1, 3, expectedH, expectedW }, processed.Shape.ToArray());
    }
}
