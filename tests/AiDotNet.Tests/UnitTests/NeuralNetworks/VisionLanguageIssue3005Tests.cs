using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// Regression tests for #3005 items 4-6: the BLIP-2 ITC text embedding, Flamingo's tanh-gated
/// cross-attention and the ImageBind audio encoder input.
/// </summary>
public class VisionLanguageIssue3005Tests
{
    private static NeuralNetworkArchitecture<double> Architecture() => new(
        InputType.TwoDimensional,
        NeuralNetworkTaskType.MultiClassClassification,
        NetworkComplexity.Simple,
        inputSize: 256,
        outputSize: 10);

    private static Tensor<double> Image(int size, int seed)
    {
        var random = new Random(seed);
        var image = new Tensor<double>(new[] { 3, size, size });
        var span = image.AsWritableSpan();
        for (int i = 0; i < span.Length; i++) span[i] = random.NextDouble();
        return image;
    }

    private static double MaxAbsDiff(Vector<double> a, Vector<double> b)
    {
        Assert.Equal(a.Length, b.Length);
        double max = 0;
        for (int i = 0; i < a.Length; i++) max = Math.Max(max, Math.Abs(a[i] - b[i]));
        return max;
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task Blip2_TextEmbedding_DependsOnTheText()
    {
        await System.Threading.Tasks.Task.Yield();
        // BLIP-2 ITC (Li et al. 2023, Sec. 3.2): the text feature is the Q-Former text path's [CLS]
        // output, so it depends on every token. The first token's raw embedding (the old path) is the
        // same for every string, which made ZeroShotClassify exactly uniform.
        var model = new Blip2NeuralNetwork<double>(Architecture(), new Blip2Options
        {
            QformerHiddenDim = 32, LmHiddenDim = 32, NumQformerLayers = 1, NumQueryTokens = 8, NumHeads = 2,
            VisionDim = 32, VisionLayers = 1, EmbeddingDimension = 32, PatchSize = 32, ImageSize = 224,
        });

        var dog = model.GetTextEmbedding("a photo of a dog");
        var car = model.GetTextEmbedding("a red car");
        Assert.True(MaxAbsDiff(dog, car) > 1e-6, "Different strings must give different BLIP-2 text embeddings.");

        var scores = model.ZeroShotClassify(Image(224, 1), new[] { "dog", "car", "tree" });
        var values = scores.Values.ToArray();
        Assert.True(values.Max() - values.Min() > 1e-9, "Zero-shot scores must not be exactly uniform.");
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task Blip2_TextEmbedding_TruncatesToMaxSequenceLength()
    {
        await System.Threading.Tasks.Task.Yield();
        // The native text path is bounded like the ONNX one: tokens past MaxSequenceLength are dropped before the
        // Q-Former self-attention, so two texts that differ only beyond the limit embed identically.
        var model = new Blip2NeuralNetwork<double>(Architecture(), new Blip2Options
        {
            QformerHiddenDim = 32, LmHiddenDim = 32, NumQformerLayers = 1, NumQueryTokens = 8, NumHeads = 2,
            VisionDim = 32, VisionLayers = 1, EmbeddingDimension = 32, PatchSize = 32, ImageSize = 224,
        });

        string prefix = string.Concat(Enumerable.Repeat("a photo of a dog ", 4 * model.MaxSequenceLength));
        var cat = model.GetTextEmbedding(prefix + "cat");
        var car = model.GetTextEmbedding(prefix + "car");
        Assert.True(MaxAbsDiff(cat, car) < 1e-12, "Tokens past MaxSequenceLength must not reach the text encoder.");
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task TanhGate_ScalesByTanhOfAlpha()
    {
        await System.Threading.Tasks.Task.Yield();
        // Reference: math.tanh(0.5) = 0.46211715726000974 (Python 3.12 math module).
        const double tanhHalf = 0.46211715726000974;
        var gate = new TanhGateLayer<double>(0.5);
        var input = new Tensor<double>(new[] { 1, 4 });
        var span = input.AsWritableSpan();
        span[0] = 1.0; span[1] = -2.0; span[2] = 0.25; span[3] = 3.0;
        var output = gate.Forward(input).ToArray();
        Assert.Equal(1.0 * tanhHalf, output[0], 12);
        Assert.Equal(-2.0 * tanhHalf, output[1], 12);
        Assert.Equal(0.25 * tanhHalf, output[2], 12);
        Assert.Equal(3.0 * tanhHalf, output[3], 12);
        Assert.Equal(tanhHalf, gate.Gate, 12);

        // Alpha 0 (Flamingo's initialization) closes the gate: tanh(0) = 0.
        var closed = new TanhGateLayer<double>().Forward(input).ToArray();
        Assert.All(closed, v => Assert.Equal(0.0, v));
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task Flamingo_UntrainedGatedBlocks_LeaveTheLanguageModelIndependentOfTheImage()
    {
        await System.Threading.Tasks.Task.Yield();
        // Alayrac et al. 2022, Sec. 2.2: y = x + tanh(a_xattn) * xattn(x, v); y = y + tanh(a_dense) * ffw(y),
        // alpha = 0 at initialization, so the untrained model's output equals the language model alone.
        var model = new FlamingoNeuralNetwork<double>(Architecture(), options: new FlamingoOptions
        {
            EmbeddingDimension = 32, MaxSequenceLength = 16, ImageSize = 28, PatchSize = 14, Channels = 3,
            NumPerceiverTokens = 4, MaxImagesInContext = 1, VisionDim = 32, LmHiddenDim = 32, VisionLayers = 1,
            NumLmLayers = 4, NumHeads = 2, VocabSize = 1000, NumPerceiverLayers = 1,
        });

        // NumLmLayers = 4 gives one GATED XATTN-DENSE block: one gate on the cross-attention, one on the FFW.
        var gates = model.Layers.OfType<TanhGateLayer<double>>().ToList();
        Assert.Equal(2, gates.Count);
        Assert.All(gates, g => Assert.Equal(0.0, g.Gate));

        string first = model.GenerateCaption(Image(28, 1), maxLength: 4);
        string second = model.GenerateCaption(Image(28, 2), maxLength: 4);
        Assert.Equal(first, second);
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task Flamingo_CaptionTraining_OpensTheGates()
    {
        await System.Threading.Tasks.Task.Yield();
        // Flamingo's objective is the next-token loss of a caption given its image, run through the gated
        // cross-attention branch generation uses. Its gradient reaches both tanh gates, so one step moves them off 0.
        var model = new FlamingoNeuralNetwork<double>(Architecture(), options: new FlamingoOptions
        {
            EmbeddingDimension = 32, MaxSequenceLength = 16, ImageSize = 28, PatchSize = 14, Channels = 3,
            NumPerceiverTokens = 4, MaxImagesInContext = 1, VisionDim = 32, LmHiddenDim = 32, VisionLayers = 1,
            NumLmLayers = 4, NumHeads = 2, VocabSize = 50272, NumPerceiverLayers = 1,
        });

        // The OPT tokenizer's ids span 50272 entries, so the output vocabulary covers every caption token.
        model.TrainRecognition(Image(28, 1), new[] { "a photo of a dog" });

        var gates = model.Layers.OfType<TanhGateLayer<double>>().ToList();
        Assert.Equal(2, gates.Count);
        Assert.All(gates, g => Assert.NotEqual(0.0, g.Gate));
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task ImageBind_AudioEmbedding_AcceptsAOneDimensionalWaveform()
    {
        await System.Threading.Tasks.Task.Yield();
        // ImageBind treats the [mel, frames] spectrogram as a one-channel image [1, mel, frames].
        var model = new ImageBindNeuralNetwork<double>(Architecture(), options: new ImageBindOptions
        {
            PatchSize = 32, NumHeads = 2, HiddenDim = 32, NumEncoderLayers = 1, VisionDim = 32, VisionLayers = 1,
            EmbeddingDimension = 32, ImageSize = 224,
        });

        var waveform = new Tensor<double>(new[] { 16000 });
        var span = waveform.AsWritableSpan();
        for (int i = 0; i < span.Length; i++) span[i] = Math.Sin(2 * Math.PI * 440.0 * i / 16000.0);

        var embedding = model.GetAudioEmbedding(waveform);
        Assert.Equal(32, embedding.Length);
        double norm = 0;
        for (int i = 0; i < embedding.Length; i++)
        {
            Assert.False(double.IsNaN(embedding[i]) || double.IsInfinity(embedding[i]));
            norm += embedding[i] * embedding[i];
        }
        Assert.Equal(1.0, Math.Sqrt(norm), 9);
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task ImageBind_AudioPositionalTable_CoversTheWholeMelByFramePatchGrid()
    {
        await System.Threading.Tasks.Task.Yield();
        // The [1, 128, frames] spectrogram is tiled by 16x16 patches in both axes: AudioMaxDuration = 2 s at 16 kHz,
        // hop 160, gives 200 frames, cropped to 192, so the grid is (128/16) * (192/16) = 8 * 12 = 96 patches. The
        // table used to have 192/16 + 1 = 13 rows, so 83 of the 96 patches were zeroed out.
        var model = new ImageBindNeuralNetwork<double>(Architecture(), options: new ImageBindOptions
        {
            PatchSize = 32, NumHeads = 2, HiddenDim = 32, NumEncoderLayers = 1, VisionDim = 32, VisionLayers = 1,
            EmbeddingDimension = 32, ImageSize = 224, AudioMaxDuration = 2,
        });
        var field = typeof(ImageBindNeuralNetwork<double>).GetField("_audioPositionalEmbeddings",
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
        Assert.NotNull(field);
        var table = Assert.IsType<Tensor<double>>(field?.GetValue(model));
        Assert.Equal(96, table.Shape[0]);

        // Audio longer than AudioMaxDuration is cropped to it (as ImageBind clips), so a 3 s waveform embeds like
        // its first 2 s, and a 1 s waveform is zero-padded to the same grid.
        Tensor<double> Wave(int samples)
        {
            var w = new Tensor<double>(new[] { samples });
            var span = w.AsWritableSpan();
            for (int i = 0; i < span.Length; i++) span[i] = Math.Sin(2 * Math.PI * 330.0 * i / 16000.0) * (1 + i / 16000.0);
            return w;
        }

        var full = model.GetAudioEmbedding(Wave(48000));
        var cropped = model.GetAudioEmbedding(Wave(32000));
        for (int i = 0; i < full.Length; i++) Assert.Equal(cropped[i], full[i], 12);
        Assert.Equal(32, model.GetAudioEmbedding(Wave(16000)).Length);
    }
}
