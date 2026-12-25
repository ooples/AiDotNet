using AiDotNet.Helpers;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.EndToEnd;
using AiDotNet.TextToSpeech.Latest;

namespace AiDotNet.TextToSpeech.CodecBased;

/// <summary>GPT-SoVITS's loaders over a <see cref="TorchTensorSource"/>: <see cref="MeloOps"/>' layouts, each tensor
/// copied straight into its layer.</summary>
internal static class GptSoVitsWeights
{
    /// <summary>A weight-normalized convolution's <c>weight_v</c>, <c>weight_g</c> and <c>bias</c>, else its <c>weight</c>
    /// and bias (zero without one).</summary>
    public static void Conv<T>(TorchTensorSource source, NormedConv1DLayer<T> conv, string name, bool bias = true)
    {
        if (conv.Normalization == ConvolutionNormalization.Weight)
            conv.LoadTorchWeights(source, name + ".weight_v", conv.TorchWeightShape, name + ".weight_g", name + ".bias");
        else
            conv.LoadTorchWeights(source, name + ".weight", conv.TorchWeightShape, null, bias ? name + ".bias" : null);
    }

    /// <summary>A layer norm's <c>{name}.{weight}</c> and <c>{name}.{bias}</c>.</summary>
    public static void Norm<T>(IEngine engine, TorchTensorSource source, LayerNormalizationLayer<T> norm, string name, string weight = "gamma",
        string bias = "beta") => TorchParameters.LayerNorm(engine, norm, source, $"{name}.{weight}", $"{name}.{bias}");

    /// <summary>An <c>nn.Linear</c>'s <c>weight [out, in]</c> and <c>bias</c>.</summary>
    public static void Linear<T>(IEngine engine, TorchTensorSource source, DenseLayer<T> dense, int inputs, int outputs, string name) =>
        TorchParameters.Linear(engine, dense, inputs, outputs, source, name + ".weight", name + ".bias");

    /// <summary>The reader a loader that still takes values per name needs (allocates each tensor).</summary>
    public static Func<string, double[]> Values(TorchTensorSource source) => name => source.Read(name, Array.Empty<int>());
}

/// <summary>The sizes of GPT-SoVITS's v3/v4/V5 DiT (<c>DiT(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512,
/// conv_layers=4)</c>).</summary>
internal sealed record GptSoVitsDiTConfiguration(int Dim = 1024, int Depth = 22, int Heads = 16, int HeadDim = 64, int FfMult = 2,
    int MelDim = 100, int TextDim = 512, int ConvLayers = 4, double Dropout = 0.1, bool UseStepEmbedding = true,
    int SpeakerDim = 0, bool CausalPosition = false, int StaticChunkSize = 0);

/// <summary>
/// GPT-SoVITS's diffusion Transformer (<c>f5_tts/model/backbones/dit.py</c>, after F5-TTS) for one sequence: the
/// conditioning features with absolute positions refined by ConvNeXt V2 blocks, the noisy mel, the prompt mel and the
/// features projected together with a convolutional position embedding, adaLN-zero DiT blocks (rotary positions on the
/// first head) conditioned on the time embedding plus the step size's (shortcut models; not in V5), and a final modulated
/// projection to the velocity.
/// </summary>
internal sealed class GptSoVitsDiT<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly float[] _textPositions;
    private const int TextPositionRows = 4096;

    internal sealed record ConvNeXt(NormedConv1DLayer<T> Depthwise, LayerNormalizationLayer<T> Norm, DenseLayer<T> Expand,
        BiasFreeLinearLayer<T> GrnGamma, BiasFreeLinearLayer<T> GrnBeta, DenseLayer<T> Project);

    internal sealed record Block(DenseLayer<T> Modulation, DenseLayer<T> Query, DenseLayer<T> Key, DenseLayer<T> Value, DenseLayer<T> Out,
        DenseLayer<T> FfIn, DenseLayer<T> FfOut);

    /// <summary>A LoRA adapter (peft's <c>lora_A</c>, <c>lora_B</c>): the update <c>(α/r)·B(A x)</c>.</summary>
    internal sealed record Lora(BiasFreeLinearLayer<T> A, BiasFreeLinearLayer<T> B);

    /// <summary>One block's adapters on <c>to_q</c>, <c>to_k</c>, <c>to_v</c> and <c>to_out.0</c>.</summary>
    internal sealed record BlockLora(Lora Query, Lora Key, Lora Value, Lora Out);

    private readonly List<BlockLora> _lora = new();
    private double _loraScale;

    public GptSoVitsDiT(IEngine engine, List<LayerBase<T>> layers, GptSoVitsDiTConfiguration configuration, Random random)
    {
        _constructionEngine = engine;
        Configuration = configuration;
        var c = configuration;
        int inner = c.Heads * c.HeadDim;
        TimeIn = IndexTtsOps.Linear(engine, layers, random, 256, c.Dim);
        TimeOut = IndexTtsOps.Linear(engine, layers, random, c.Dim, c.Dim);
        if (c.UseStepEmbedding)
        {
            StepIn = IndexTtsOps.Linear(engine, layers, random, 256, c.Dim);
            StepOut = IndexTtsOps.Linear(engine, layers, random, c.Dim, c.Dim);
        }
        for (int i = 0; i < c.ConvLayers; i++)
            TextBlocks.Add(new ConvNeXt(MeloOps.Conv(layers, c.TextDim, c.TextDim, 7, 1, 3, c.TextDim), IndexTtsOps.LayerNorm(layers, c.TextDim, 1e-6),
                IndexTtsOps.Linear(engine, layers, random, c.TextDim, 2 * c.TextDim), IndexTtsOps.Values(layers, new double[2 * c.TextDim]),
                IndexTtsOps.Values(layers, new double[2 * c.TextDim]), IndexTtsOps.Linear(engine, layers, random, 2 * c.TextDim, c.TextDim)));
        InputProjection = IndexTtsOps.Linear(engine, layers, random, 2 * c.MelDim + c.TextDim + c.SpeakerDim, c.Dim);
        PositionConv1 = MeloOps.Conv(layers, c.Dim, c.Dim, 31, 1, c.CausalPosition ? 0 : 15, 16);
        PositionConv2 = MeloOps.Conv(layers, c.Dim, c.Dim, 31, 1, c.CausalPosition ? 0 : 15, 16);
        for (int i = 0; i < c.Depth; i++)
            Blocks.Add(new Block(IndexTtsOps.Linear(engine, layers, random, c.Dim, 6 * c.Dim), IndexTtsOps.Linear(engine, layers, random, c.Dim, inner),
                IndexTtsOps.Linear(engine, layers, random, c.Dim, inner), IndexTtsOps.Linear(engine, layers, random, c.Dim, inner),
                IndexTtsOps.Linear(engine, layers, random, inner, c.Dim), IndexTtsOps.Linear(engine, layers, random, c.Dim, c.FfMult * c.Dim),
                IndexTtsOps.Linear(engine, layers, random, c.FfMult * c.Dim, c.Dim)));
        NormOut = IndexTtsOps.Linear(engine, layers, random, c.Dim, 2 * c.Dim);
        ProjectionOut = IndexTtsOps.Linear(engine, layers, random, c.Dim, c.MelDim);
        // precompute_freqs_cis(text_dim, 4096): [cos; sin] of t·θ_i, built in float32.
        int half = c.TextDim / 2;
        _textPositions = new float[TextPositionRows * c.TextDim];
        var freqs = new float[half];
        for (int i = 0; i < half; i++) freqs[i] = 1.0f / MathF.Pow(10000.0f, (2.0f * i) / c.TextDim);
        for (int t = 0; t < TextPositionRows; t++)
            for (int i = 0; i < half; i++)
            {
                float a = t * freqs[i];
                _textPositions[t * c.TextDim + i] = MathF.Cos(a);
                _textPositions[t * c.TextDim + half + i] = MathF.Sin(a);
            }
    }

    public GptSoVitsDiTConfiguration Configuration { get; }
    public DenseLayer<T> TimeIn { get; }
    public DenseLayer<T> TimeOut { get; }
    public DenseLayer<T>? StepIn { get; }
    public DenseLayer<T>? StepOut { get; }
    public List<ConvNeXt> TextBlocks { get; } = new();
    public DenseLayer<T> InputProjection { get; }
    public NormedConv1DLayer<T> PositionConv1 { get; }
    public NormedConv1DLayer<T> PositionConv2 { get; }
    public List<Block> Blocks { get; } = new();
    public DenseLayer<T> NormOut { get; }
    public DenseLayer<T> ProjectionOut { get; }

    private Tensor<T> Drop(Tensor<T> x, bool training, Random? random) =>
        training && Configuration.Dropout > 0 ? T5Seq2Seq<T>.Dropout(_engine, x, Configuration.Dropout, random ?? throw new ArgumentNullException(nameof(random))) : x;

    // SinusPositionEmbedding(256)'s frequencies exp(−i·ln(10⁴)/127) exactly as torch computes them in float32 (its
    // vectorized expf is one ulp off the correctly rounded value at i = 4, which moves the angle 1000·t·f by up to 3e-5).
    private static readonly float[] TimeFrequencies =
    {
        1.0f, 0.930044949054718f, 0.8649836182594299f, 0.8044736385345459f, 0.7481966018676758f, 0.695856511592865f,
        0.6471778154373169f, 0.6019044518470764f, 0.5597981810569763f, 0.5206375122070312f, 0.48421624302864075f, 0.45034289360046387f,
        0.41883912682533264f, 0.3895392119884491f, 0.3622889518737793f, 0.3369450569152832f, 0.31337401270866394f, 0.29145193099975586f,
        0.2710634171962738f, 0.2521011531352997f, 0.23446539044380188f, 0.2180633693933487f, 0.20280872285366058f, 0.18862122297286987f,
        0.17542622983455658f, 0.16315427422523499f, 0.15174080431461334f, 0.14112575352191925f, 0.13125328719615936f, 0.12207148224115372f,
        0.11353196203708649f, 0.10558982193470001f, 0.09820327907800674f, 0.09133346378803253f, 0.0849442183971405f, 0.07900194078683853f,
        0.07347536832094193f, 0.0683353915810585f, 0.06355498731136322f, 0.05910899117588997f, 0.054974015802145004f, 0.05112830549478531f,
        0.047551631927490234f, 0.04422515258193016f, 0.04113137722015381f, 0.0382540263235569f, 0.035577964037656784f, 0.033089105039834976f,
        0.03077436052262783f, 0.02862153761088848f, 0.026619315147399902f, 0.024757158011198044f, 0.0230252705514431f, 0.021414535120129585f,
        0.019916478544473648f, 0.01852322369813919f, 0.017227426171302795f, 0.01602228358387947f, 0.014901447109878063f, 0.01385901216417551f,
        0.012889507226645947f, 0.011987817473709583f, 0.0111492108553648f, 0.010369264520704746f, 0.009643884375691414f, 0.008969247341156006f,
        0.008341801352798939f, 0.007758251391351223f, 0.007215520367026329f, 0.0067107598297297955f, 0.006241306662559509f, 0.005804696585983038f,
        0.005398630164563656f, 0.005020967219024897f, 0.0046697258949279785f, 0.004343053791671991f, 0.004039236344397068f, 0.0037566719111055136f,
        0.0034938727039843798f, 0.003249459434300661f, 0.0030221424531191587f, 0.002810728969052434f, 0.002614103490486741f, 0.002431234112009406f,
        0.002261157613247633f, 0.0021029775962233543f, 0.001955864019691944f, 0.0018190409755334258f, 0.0016917901812121272f, 0.001573440502397716f,
        0.001463370630517602f, 0.0013610008172690868f, 0.0012657915940508246f, 0.0011772433063015342f, 0.0010948888957500458f, 0.0010182959958910942f,
        0.0009470612858422101f, 0.0008808093261905015f, 0.0008191924425773323f, 0.0007618855452165008f, 0.000708587933331728f, 0.0006590184639208019f,
        0.0006129168905317783f, 0.0005700403708033264f, 0.0005301630590111017f, 0.0004930755821987987f, 0.000458582304418087f, 0.00042650222894735634f,
        0.0003966661461163312f, 0.0003689174191094935f, 0.000343109859386459f, 0.00031910763937048614f, 0.00029678421560674906f, 0.00027602273621596396f,
        0.0002567135961726308f, 0.00023875522310845554f, 0.00022205313143786043f, 0.00020651923841796815f, 0.00019207221339456737f, 0.0001786358334356919f,
        0.0001661393907852471f, 0.00015451697981916368f, 0.00014370775897987187f, 0.0001336547138635069f, 0.00012430490460246801f, 0.00011560917482711375f,
        0.00010752164962468669f, 9.99999901978299e-05f,
    };

    // SinusPositionEmbedding(256) of scale·t: the float32 frequencies, the product and sin/cos in the model's precision.
    private static Tensor<T> Sinusoidal(double t)
    {
        const int half = 128;
        var values = new double[2 * half];
        for (int i = 0; i < half; i++)
        {
            double a = 1000.0 * t * TimeFrequencies[i];
            values[i] = Math.Sin(a);
            values[half + i] = Math.Cos(a);
        }
        return new Tensor<T>(ConversionsHelper.FromDoubles<T>(values), new[] { 1, 2 * half });
    }

    /// <summary>The time embedding <c>[1, dim]</c>, plus the step size's when the model has one.</summary>
    public Tensor<T> TimeEmbedding(double t, double? step)
    {
        var time = TimeOut.Forward(_engine.Swish(TimeIn.Forward(Sinusoidal(t))));
        if (StepIn is null || step is not { } d) return time;
        return _engine.TensorAdd(time, StepOut!.Forward(_engine.Swish(StepIn.Forward(Sinusoidal(d)))));
    }

    private Tensor<T> Mish(Tensor<T> x) => _engine.TensorMultiply(x, _engine.Tanh(_engine.Softplus(x)));

    // [T, C] through a [1, C, T] convolution.
    private Tensor<T> ConvRows(NormedConv1DLayer<T> conv, Tensor<T> rows, bool causal = false)
    {
        int t = rows.Shape[0], ci = rows.Shape[1];
        var channels = _engine.Reshape(_engine.TensorTranspose(rows), new[] { 1, ci, t });
        if (causal)
            channels = _engine.TensorConcatenate(new[] { new Tensor<T>(new[] { 1, ci, 30 }), channels }, 2);
        var y = conv.Forward(channels);
        return _engine.TensorTranspose(_engine.Reshape(y, new[] { y.Shape[1], t }));
    }

    /// <summary>The conditioning features <c>[T, text_dim]</c> (zeros when dropped) with positions, through the
    /// ConvNeXt V2 blocks (<c>TextEmbedding</c>).</summary>
    public Tensor<T> TextEmbedding(Tensor<T> text, bool drop)
    {
        var c = Configuration;
        int t = text.Shape[0];
        if (drop) text = new Tensor<T>(new[] { t, c.TextDim });
        if (c.ConvLayers == 0) return text;
        var positionValues = new double[t * c.TextDim];
        for (int i = 0; i < t; i++)
        {
            int row = Math.Min(i, TextPositionRows - 1);
            for (int j = 0; j < c.TextDim; j++) positionValues[i * c.TextDim + j] = _textPositions[row * c.TextDim + j];
        }
        var positions = new Tensor<T>(ConversionsHelper.FromDoubles<T>(positionValues), new[] { t, c.TextDim });
        var x = _engine.TensorAdd(text, positions);
        foreach (var b in TextBlocks)
        {
            var y = b.Norm.Forward(ConvRows(b.Depthwise, x));
            y = AiDotNet.Helpers.ActivationHelper.ExactGelu(b.Expand.Forward(y), _engine);
            // GRN: γ·(y·N) + β + y with N the time L2 norm over its channel mean.
            int width = y.Shape[1];
            var g = _engine.TensorSqrt(_engine.ReduceSum(_engine.TensorMultiply(y, y), new[] { 0 }, keepDims: true));          // [1, width]
            var mean = _engine.TensorMultiplyScalar(_engine.ReduceSum(g, new[] { 1 }, keepDims: true), NumOps.FromDouble(1.0 / width));
            var n = _engine.TensorDivide(g, _engine.TensorBroadcastTo(_engine.TensorAddScalar(mean, NumOps.FromDouble(1e-6)), new[] { 1, width }));
            var shape = new[] { t, width };
            var gamma = _engine.TensorBroadcastTo(_engine.Reshape(IndexTtsOps.Value(b.GrnGamma), new[] { 1, width }), shape);
            var beta = _engine.TensorBroadcastTo(_engine.Reshape(IndexTtsOps.Value(b.GrnBeta), new[] { 1, width }), shape);
            y = _engine.TensorAdd(_engine.TensorAdd(_engine.TensorMultiply(gamma, _engine.TensorMultiply(y, _engine.TensorBroadcastTo(n, shape))), beta), y);
            x = _engine.TensorAdd(x, b.Project.Forward(y));
        }
        return x;
    }

    /// <summary>
    /// The velocity <c>[T, mel]</c> of the noisy mel <paramref name="x"/> <c>[T, mel]</c> given the prompt mel
    /// <paramref name="cond"/> (zeros past the prompt; zeroed when <paramref name="dropAudioCond"/>), the embedded
    /// features <paramref name="textEmbedding"/> <c>[T, text_dim]</c> and the time embedding <c>[1, dim]</c>.
    /// </summary>
    public Tensor<T> Forward(Tensor<T> x, Tensor<T> cond, Tensor<T> textEmbedding, Tensor<T> time, bool dropAudioCond, bool training = false,
        Random? random = null, Tensor<T>? speaker = null, bool streaming = false)
    {
        var c = Configuration;
        int frames = x.Shape[0], inner = c.Heads * c.HeadDim;
        if (dropAudioCond) cond = new Tensor<T>(cond.Shape.ToArray());
        var inputs = new List<Tensor<T>> { x, cond, textEmbedding };
        if (c.SpeakerDim > 0)
        {
            if (speaker is null || speaker.Length != c.SpeakerDim)
                throw new ArgumentException($"The DiT needs a speaker conditioning vector with {c.SpeakerDim} values.", nameof(speaker));
            inputs.Add(_engine.TensorBroadcastTo(_engine.Reshape(speaker, new[] { 1, c.SpeakerDim }), new[] { frames, c.SpeakerDim }));
        }
        var h = InputProjection.Forward(_engine.TensorConcatenate(inputs.ToArray(), 1));
        h = _engine.TensorAdd(Mish(ConvRows(PositionConv2, Mish(ConvRows(PositionConv1, h, c.CausalPosition)), c.CausalPosition)), h);
        var silu = _engine.Swish(time);
        foreach (var b in Blocks)
        {
            var m = b.Modulation.Forward(silu);                                                          // [1, 6 dim]
            Tensor<T> Chunk(int i) => _engine.TensorNarrow(m, 1, i * c.Dim, c.Dim);
            Tensor<T> Rows(Tensor<T> row) => _engine.TensorBroadcastTo(row, new[] { frames, c.Dim });
            var normed = _engine.TensorAdd(_engine.TensorMultiply(AiDotNet.TextToSpeech.FlowDiffusion.FlowMatchingTts.PlainLayerNorm(_engine, h),
                Rows(_engine.TensorAddScalar(Chunk(1), NumOps.One))), Rows(Chunk(0)));
            // Attention: q, k, v over all heads; the rotary table (head width) rotates the first head's dimensions only.
            var lora = _lora.Count > 0 ? _lora[Blocks.IndexOf(b)] : null;
            var q = Project(b.Query, lora?.Query, normed);
            var k = Project(b.Key, lora?.Key, normed);
            var v = Project(b.Value, lora?.Value, normed);
            q = RotateFirstHead(q);
            k = RotateFirstHead(k);
            Tensor<T> Split(Tensor<T> y) => _engine.TensorPermute(_engine.Reshape(y, new[] { frames, c.Heads, c.HeadDim }), new[] { 1, 0, 2 });
            var scores = _engine.TensorMultiplyScalar(_engine.BatchMatMul(Split(q), _engine.TensorPermute(Split(k), new[] { 0, 2, 1 })),
                NumOps.FromDouble(1.0 / Math.Sqrt(c.HeadDim)));
            if (streaming && c.StaticChunkSize > 0)
            {
                var maskValues = new T[frames * frames];
                var blocked = NumOps.FromDouble(-1e9);
                for (int query = 0; query < frames; query++)
                {
                    int end = Math.Min(frames, (query / c.StaticChunkSize + 1) * c.StaticChunkSize);
                    maskValues.AsSpan(query * frames + end, frames - end).Fill(blocked);
                }
                var mask = new Tensor<T>(maskValues, new[] { 1, frames, frames });
                scores = _engine.TensorAdd(scores, _engine.TensorBroadcastTo(mask, new[] { c.Heads, frames, frames }));
            }
            var attended = _engine.Reshape(_engine.TensorPermute(_engine.BatchMatMul(_engine.Softmax(scores, axis: 2), Split(v)), new[] { 1, 0, 2 }),
                new[] { frames, inner });
            var attention = Drop(Project(b.Out, lora?.Out, attended), training, random);
            h = _engine.TensorAdd(h, _engine.TensorMultiply(Rows(Chunk(2)), attention));
            normed = _engine.TensorAdd(_engine.TensorMultiply(AiDotNet.TextToSpeech.FlowDiffusion.FlowMatchingTts.PlainLayerNorm(_engine, h),
                Rows(_engine.TensorAddScalar(Chunk(4), NumOps.One))), Rows(Chunk(3)));
            var ff = b.FfOut.Forward(Drop(GeluTanh(b.FfIn.Forward(normed)), training, random));
            h = _engine.TensorAdd(h, _engine.TensorMultiply(Rows(Chunk(5)), ff));
        }
        var final = NormOut.Forward(silu);
        var scale = _engine.TensorBroadcastTo(_engine.TensorAddScalar(_engine.TensorNarrow(final, 1, 0, c.Dim), NumOps.One), new[] { frames, c.Dim });
        var shift = _engine.TensorBroadcastTo(_engine.TensorNarrow(final, 1, c.Dim, c.Dim), new[] { frames, c.Dim });
        h = _engine.TensorAdd(_engine.TensorMultiply(AiDotNet.TextToSpeech.FlowDiffusion.FlowMatchingTts.PlainLayerNorm(_engine, h), scale), shift);
        return ProjectionOut.Forward(h);
    }

    private Tensor<T> Project(DenseLayer<T> layer, Lora? lora, Tensor<T> x)
    {
        var y = layer.Forward(x);
        if (lora is null) return y;
        return _engine.TensorAdd(y, _engine.TensorMultiplyScalar(lora.B.Forward(lora.A.Forward(x)), NumOps.FromDouble(_loraScale)));
    }

    /// <summary>Whether LoRA adapters are attached.</summary>
    public bool HasLora => _lora.Count > 0;

    /// <summary>The adapters' layers (what LoRA training updates).</summary>
    public IReadOnlyList<LayerBase<T>> LoraLayers =>
        _lora.SelectMany(l => new[] { l.Query, l.Key, l.Value, l.Out }).SelectMany(a => new LayerBase<T>[] { a.A, a.B }).ToList();

    /// <summary>
    /// Attaches LoRA adapters of rank <paramref name="rank"/> to every block's <c>to_q</c>, <c>to_k</c>, <c>to_v</c> and
    /// <c>to_out.0</c> (s2_train_v3_lora.py's <c>LoraConfig</c>: α = rank, so the update is unscaled; peft's
    /// initialization, A from U(±1/√fan_in) and B zero, so the adapted model starts equal to the base).
    /// </summary>
    public void AddLora(List<LayerBase<T>> layers, int rank, double alpha, Random random)
    {
        if (rank <= 0) throw new ArgumentOutOfRangeException(nameof(rank), "The LoRA rank is positive.");
        if (HasLora) throw new InvalidOperationException("The DiT already has LoRA adapters.");
        var c = Configuration;
        int inner = c.Heads * c.HeadDim;
        Lora Adapter(int inputs, int outputs)
        {
            var a = IndexTtsOps.BiasFree(layers, random, inputs, rank);
            var b = IndexTtsOps.BiasFree(layers, random, rank, outputs);
            TorchParameters.Linear(b, rank, outputs, new double[rank * outputs]);
            return new Lora(a, b);
        }
        foreach (var _ in Blocks) _lora.Add(new BlockLora(Adapter(c.Dim, inner), Adapter(c.Dim, inner), Adapter(c.Dim, inner), Adapter(inner, c.Dim)));
        _loraScale = alpha / rank;
    }

    /// <summary>Loads peft's adapter weights (<c>...attn.to_q.lora_A.weight</c>, with or without <c>.default</c>).</summary>
    public void LoadLora(Func<string, double[]?> read, string prefix, int rank) => LoadLora(TorchTensorSource.From(read), prefix, rank);

    /// <summary>Loads peft's adapter weights from <paramref name="source"/>, each tensor copied straight into its layer.</summary>
    internal void LoadLora(TorchTensorSource source, string prefix, int rank)
    {
        var c = Configuration;
        int inner = c.Heads * c.HeadDim;
        void Load(Lora lora, string name, int inputs, int outputs)
        {
            string Name(string part) => source.Contains($"{name}.{part}.weight") ? $"{name}.{part}.weight"
                : source.Contains($"{name}.{part}.default.weight") ? $"{name}.{part}.default.weight"
                : throw new KeyNotFoundException($"The LoRA checkpoint has no '{name}.{part}.weight'.");
            TorchParameters.Linear(lora.A, inputs, rank, source, Name("lora_A"));
            TorchParameters.Linear(lora.B, rank, outputs, source, Name("lora_B"));
        }
        for (int i = 0; i < _lora.Count; i++)
        {
            string n = $"{prefix}transformer_blocks.{i}.attn.";
            Load(_lora[i].Query, n + "to_q", c.Dim, inner);
            Load(_lora[i].Key, n + "to_k", c.Dim, inner);
            Load(_lora[i].Value, n + "to_v", c.Dim, inner);
            Load(_lora[i].Out, n + "to_out.0", inner, c.Dim);
        }
    }

    /// <summary>peft's <c>merge_and_unload</c>: each adapter's <c>(α/r)·B A</c> added to its base weight, the adapters
    /// removed (the release merges a LoRA checkpoint before inference).</summary>
    public void MergeLora()
    {
        if (!HasLora) return;
        for (int i = 0; i < Blocks.Count; i++)
        {
            var b = Blocks[i];
            Merge(b.Query, _lora[i].Query);
            Merge(b.Key, _lora[i].Key);
            Merge(b.Value, _lora[i].Value);
            Merge(b.Out, _lora[i].Out);
        }
        _lora.Clear();
    }

    private void Merge(DenseLayer<T> layer, Lora lora)
    {
        var w = layer.GetWeights();                                                                       // [in, out]
        var a = ConversionsHelper.ToDoubles<T>(lora.A.GetParameters().AsSpan());                         // [in, r]
        var bw = ConversionsHelper.ToDoubles<T>(lora.B.GetParameters().AsSpan());                        // [r, out]
        int inputs = w.Shape[0], outputs = w.Shape[1], rank = a.Length / inputs;
        var updates = new double[inputs * outputs];
        for (int i = 0; i < inputs; i++)
            for (int o = 0; o < outputs; o++)
            {
                double update = 0;
                for (int r = 0; r < rank; r++) update += a[i * rank + r] * bw[r * outputs + o];
                updates[i * outputs + o] = _loraScale * update;
            }
        // Each weight gains its converted update with T's own addition, as the per-element adds did.
        var weights = w.AsWritableSpan().Slice(0, inputs * outputs);
        NumOps.Add(weights, ConversionsHelper.FromDoubles<T>(updates), weights);
        _engine.InvalidatePersistentTensor(w);
    }

    // GELU with the tanh approximation (FeedForward's approximate="tanh").
    private Tensor<T> GeluTanh(Tensor<T> x) => IndexTtsOps.NewGelu(_engine, x);

    // apply_rotary_pos_emb over the first head_dim columns of [T, inner].
    private Tensor<T> RotateFirstHead(Tensor<T> x)
    {
        int d = Configuration.HeadDim, frames = x.Shape[0], width = x.Shape[1];
        var head = AiDotNet.TextToSpeech.FlowDiffusion.FlowMatchingTts.Rotary(_engine, _engine.TensorNarrow(x, 1, 0, d));
        return width == d ? head : _engine.TensorConcatenate(new[] { head, _engine.TensorNarrow(x, 1, d, width - d) }, 1);
    }

    /// <summary>Loads <c>cfm.estimator.*</c> (names after the prefix).</summary>
    public void Load(Func<string, double[]> read, string prefix) => Load(TorchTensorSource.From(read), prefix);

    /// <summary>Loads <c>cfm.estimator.*</c> from <paramref name="source"/>, each tensor copied straight into its layer.</summary>
    internal void Load(TorchTensorSource source, string prefix)
    {
        var c = Configuration;
        int inner = c.Heads * c.HeadDim;
        void Linear(DenseLayer<T> layer, string name, int inputs, int outputs) => GptSoVitsWeights.Linear(_engine, source, layer, inputs, outputs, prefix + name);
        Linear(TimeIn, "time_embed.time_mlp.0", 256, c.Dim);
        Linear(TimeOut, "time_embed.time_mlp.2", c.Dim, c.Dim);
        if (StepIn is not null)
        {
            Linear(StepIn, "d_embed.time_mlp.0", 256, c.Dim);
            Linear(StepOut!, "d_embed.time_mlp.2", c.Dim, c.Dim);
        }
        for (int i = 0; i < TextBlocks.Count; i++)
        {
            var b = TextBlocks[i];
            string n = $"text_embed.text_blocks.{i}";
            GptSoVitsWeights.Conv(source, b.Depthwise, prefix + n + ".dwconv");
            GptSoVitsWeights.Norm(_engine, source, b.Norm, prefix + n + ".norm", "weight", "bias");
            Linear(b.Expand, n + ".pwconv1", c.TextDim, 2 * c.TextDim);
            TorchParameters.Linear(b.GrnGamma, 1, 2 * c.TextDim, source, prefix + n + ".grn.gamma", new[] { 1, 1, 2 * c.TextDim });
            TorchParameters.Linear(b.GrnBeta, 1, 2 * c.TextDim, source, prefix + n + ".grn.beta", new[] { 1, 1, 2 * c.TextDim });
            Linear(b.Project, n + ".pwconv2", 2 * c.TextDim, c.TextDim);
        }
        Linear(InputProjection, "input_embed.proj", 2 * c.MelDim + c.TextDim + c.SpeakerDim, c.Dim);
        GptSoVitsWeights.Conv(source, PositionConv1, prefix + (c.CausalPosition ? "input_embed.conv_pos_embed.conv1.0" : "input_embed.conv_pos_embed.conv1d.0"));
        GptSoVitsWeights.Conv(source, PositionConv2, prefix + (c.CausalPosition ? "input_embed.conv_pos_embed.conv2.0" : "input_embed.conv_pos_embed.conv1d.2"));
        for (int i = 0; i < Blocks.Count; i++)
        {
            var b = Blocks[i];
            string n = $"transformer_blocks.{i}";
            Linear(b.Modulation, n + ".attn_norm.linear", c.Dim, 6 * c.Dim);
            Linear(b.Query, n + ".attn.to_q", c.Dim, inner);
            Linear(b.Key, n + ".attn.to_k", c.Dim, inner);
            Linear(b.Value, n + ".attn.to_v", c.Dim, inner);
            Linear(b.Out, n + ".attn.to_out.0", inner, c.Dim);
            Linear(b.FfIn, n + ".ff.ff.0.0", c.Dim, c.FfMult * c.Dim);
            Linear(b.FfOut, n + ".ff.ff.2", c.FfMult * c.Dim, c.Dim);
        }
        Linear(NormOut, "norm_out.linear", c.Dim, 2 * c.Dim);
        Linear(ProjectionOut, "proj_out", c.Dim, c.MelDim);
    }
}

/// <summary>
/// GPT-SoVITS's conditional flow matching for v3, v4 and V5 (<c>module/models.py</c> <c>CFM</c> and
/// <c>models_v5.py</c> <c>CFMV5</c>): Euler integration of the DiT's velocity from noise at t = 0 with the prompt's frames
/// held at zero, optionally with classifier-free guidance; and the training loss with the shortcut models' bootstrap
/// (v3/v4) or plain flow matching (V5).
/// </summary>
internal sealed class GptSoVitsCfm<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;

    public GptSoVitsCfm(IEngine engine, GptSoVitsDiT<T> estimator, bool v5)
    {
        _constructionEngine = engine;
        Estimator = estimator;
        IsV5 = v5;
    }

    public GptSoVitsDiT<T> Estimator { get; }

    /// <summary>V5: no step embedding, CFG keeps the text, the noise temperature fixed at 0.875.</summary>
    public bool IsV5 { get; }

    /// <summary>V5's noise temperature (V5_TEMPERATURE).</summary>
    public const double V5Temperature = 0.875;

    /// <summary>
    /// <c>inference(mu, x_lens, prompt, n_timesteps, temperature, inference_cfg_rate)</c> for one sequence: the mel
    /// <c>[T, mel]</c> from the features <paramref name="mu"/> <c>[T, text_dim]</c> and the prompt mel <c>[P, mel]</c>,
    /// the starting noise <paramref name="noise"/> <c>[T, mel]</c> (standard normal; scaled by the temperature).
    /// </summary>
    public Tensor<T> Inference(Tensor<T> mu, Tensor<T> prompt, int steps, double temperature, double cfgRate, Tensor<T> noise)
    {
        if (IsV5) temperature = V5Temperature;
        int frames = mu.Shape[0], mel = Estimator.Configuration.MelDim, promptLength = prompt.Shape[0];
        var x = _engine.TensorMultiplyScalar(noise, NumOps.FromDouble(temperature));
        var promptSource = prompt.ToArray();
        int promptStride = prompt.Shape[1];
        var promptValues = new T[frames * mel];
        for (int i = 0; i < promptLength && i < frames; i++)
            Array.Copy(promptSource, i * promptStride, promptValues, i * mel, mel);
        var promptX = new Tensor<T>(promptValues, new[] { frames, mel });
        x = ZeroPrompt(x, promptLength);
        double t = 0, d = 1.0 / steps;
        var text = Estimator.TextEmbedding(mu, drop: false);
        Tensor<T>? negativeText = null;
        for (int j = 0; j < steps; j++)
        {
            var time = Estimator.TimeEmbedding(IsV5 ? j * d : t, IsV5 ? null : d);
            var v = Estimator.Forward(x, promptX, text, time, dropAudioCond: false);
            if (cfgRate > 1e-5)
            {
                // CFG drops the prompt, and for v3/v4 the features too (cfg_drop_text).
                var negText = IsV5 ? text : negativeText ??= Estimator.TextEmbedding(mu, drop: true);
                var negative = Estimator.Forward(x, promptX, negText, time, dropAudioCond: true);
                v = _engine.TensorAdd(v, _engine.TensorMultiplyScalar(_engine.TensorSubtract(v, negative), NumOps.FromDouble(cfgRate)));
            }
            x = _engine.TensorAdd(x, _engine.TensorMultiplyScalar(v, NumOps.FromDouble(d)));
            t += d;
            x = ZeroPrompt(x, promptLength);
        }
        return x;
    }

    private Tensor<T> ZeroPrompt(Tensor<T> x, int promptLength)
    {
        int frames = x.Shape[0];
        if (promptLength <= 0) return x;
        if (promptLength >= frames) return new Tensor<T>(x.Shape.ToArray());
        return _engine.TensorConcatenate(new[] { new Tensor<T>(new[] { promptLength, x.Shape[1] }), _engine.TensorNarrow(x, 0, promptLength, frames - promptLength) }, 0);
    }

    /// <summary>
    /// <c>forward(x1, x_lens, prompt_lens, mu)</c> for one sequence: the flow-matching loss of the mel <c>[T, mel]</c>
    /// given the features <c>[T, text_dim]</c>, over the frames after the prompt. v3/v4 bootstrap the shortcut model with
    /// probability 0.3 (a step of 1/2^k, k ∈ [2, 8), the target the mean of two detached half-step velocities, the step
    /// embedding 2d); V5 does not.
    /// </summary>
    public Tensor<T> Loss(Tensor<T> mel, Tensor<T> mu, int promptLength, Random random, bool training = true)
    {
        int frames = mel.Shape[0], channels = mel.Shape[1];
        double t = random.NextDouble();
        var draws = new double[frames * channels];
        for (int i = 0; i < draws.Length; i++) draws[i] = IndexTtsOps.Gaussian(random);
        var x0 = new Tensor<T>(ConversionsHelper.FromDoubles<T>(draws), new[] { frames, channels });
        int? exponent = !IsV5 && random.NextDouble() < 0.3 ? random.Next(2, 8) : null;
        return Loss(mel, mu, promptLength, t, x0, exponent, training, random);
    }

    /// <summary>The loss with its draws given: the time <paramref name="t"/>, the noise <paramref name="x0"/>
    /// <c>[T, mel]</c>, and the shortcut step's exponent k (step 1/2^k) when the bootstrap fires, else null.</summary>
    public Tensor<T> Loss(Tensor<T> mel, Tensor<T> mu, int promptLength, double t, Tensor<T> x0, int? exponent, bool training, Random random)
    {
        int frames = mel.Shape[0], channels = mel.Shape[1];
        var vt = _engine.TensorSubtract(mel, x0);
        var xt = _engine.TensorAdd(x0, _engine.TensorMultiplyScalar(vt, NumOps.FromDouble(t)));
        var prompt = promptLength <= 0
            ? new Tensor<T>(new[] { frames, channels })
            : promptLength >= frames
                ? mel
                : _engine.TensorConcatenate(new[] { _engine.TensorNarrow(mel, 0, 0, promptLength), new Tensor<T>(new[] { frames - promptLength, channels }) }, 0);
        xt = ZeroPrompt(xt, promptLength);
        var text = Estimator.TextEmbedding(mu, drop: false);
        double? dt = IsV5 ? null : 0.0;
        if (!IsV5 && exponent is { } k)
        {
            double d = 1.0 / Math.Pow(2, k);
            double dInput = d < 1e-2 ? 0 : d;
            var v1 = MeloOps.Detach(Estimator.Forward(xt, prompt, text, Estimator.TimeEmbedding(t, dInput), false, training, random));
            var middle = _engine.TensorAdd(xt, _engine.TensorMultiplyScalar(v1, NumOps.FromDouble(d)));
            var v2 = MeloOps.Detach(Estimator.Forward(middle, prompt, text, Estimator.TimeEmbedding(t + d, dInput), false, training, random));
            vt = _engine.TensorMultiplyScalar(_engine.TensorAdd(v1, v2), NumOps.FromDouble(0.5));
            dt = 2 * d;
        }
        var predicted = Estimator.Forward(xt, prompt, text, Estimator.TimeEmbedding(t, dt), false, training, random);
        int count = frames - promptLength;
        if (count <= 0) throw new ArgumentException("The prompt covers every frame; nothing is left to learn.", nameof(promptLength));
        var difference = _engine.TensorSubtract(_engine.TensorNarrow(predicted, 0, promptLength, count), _engine.TensorNarrow(vt, 0, promptLength, count));
        return _engine.TensorMultiplyScalar(_engine.ReduceSum(_engine.TensorMultiply(difference, difference), null),
            NumOps.FromDouble(1.0 / ((double)count * channels)));
    }
}

/// <summary>
/// The WaveNet encoder of v3/v4/V5's mel path (<c>models.Encoder</c>: 1×1 pre-convolution, <c>modules.WN</c> with the
/// style condition, 1×1 projection), with its frame mask: frames at or past <c>length</c> are zeroed at every layer.
/// </summary>
internal sealed class GptSoVitsMaskedEncoder<T>
{
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly int _hidden;
    private readonly List<NormedConv1DLayer<T>> _in = new(), _resSkip = new();

    public GptSoVitsMaskedEncoder(IEngine engine, List<LayerBase<T>> layers, int inChannels, int outChannels, int hidden, int kernel,
        int dilationRate, int count, int gin)
    {
        _constructionEngine = engine;
        _hidden = hidden;
        Pre = MeloOps.Conv(layers, inChannels, hidden, 1);
        Condition = MeloOps.WeightNormConv(layers, gin, 2 * hidden * count, 1);
        for (int i = 0; i < count; i++)
        {
            int dilation = (int)Math.Pow(dilationRate, i);
            _in.Add(MeloOps.WeightNormConv(layers, hidden, 2 * hidden, kernel, dilation, (kernel * dilation - dilation) / 2));
            _resSkip.Add(MeloOps.WeightNormConv(layers, hidden, i < count - 1 ? 2 * hidden : hidden, 1));
        }
        Projection = MeloOps.Conv(layers, hidden, outChannels, 1);
    }

    public NormedConv1DLayer<T> Pre { get; }
    public NormedConv1DLayer<T> Condition { get; }
    public NormedConv1DLayer<T> Projection { get; }

    private Tensor<T> Mask(Tensor<T> x, int length)
    {
        int t = x.Shape[2];
        if (length >= t) return x;
        if (length <= 0) return new Tensor<T>(x.Shape.ToArray());
        return _engine.TensorConcatenate(new[] { _engine.TensorNarrow(x, 2, 0, length), new Tensor<T>(new[] { 1, x.Shape[1], t - length }) }, 2);
    }

    /// <summary>The encoding <c>[1, out, T]</c> of <paramref name="x"/> <c>[1, in, T]</c> with frames past
    /// <paramref name="length"/> masked, conditioned on <paramref name="ge"/> <c>[1, gin, 1]</c> (detached).</summary>
    public Tensor<T> Forward(Tensor<T> x, int length, Tensor<T> ge)
    {
        int t = x.Shape[2];
        x = Mask(Pre.Forward(x), length);
        var conditions = Condition.Forward(MeloOps.Detach(ge));
        Tensor<T>? output = null;
        for (int i = 0; i < _in.Count; i++)
        {
            var xin = _engine.TensorAdd(_in[i].Forward(x), MeloOps.OverTime(_engine, MeloOps.Channels(_engine, conditions, i * 2 * _hidden, 2 * _hidden), t));
            var acts = _engine.TensorMultiply(_engine.Tanh(MeloOps.Channels(_engine, xin, 0, _hidden)), _engine.Sigmoid(MeloOps.Channels(_engine, xin, _hidden, _hidden)));
            var rs = _resSkip[i].Forward(acts);
            if (i < _in.Count - 1)
            {
                x = Mask(_engine.TensorAdd(x, MeloOps.Channels(_engine, rs, 0, _hidden)), length);
                var skip = MeloOps.Channels(_engine, rs, _hidden, _hidden);
                output = output is null ? skip : _engine.TensorAdd(output, skip);
            }
            else output = output is null ? rs : _engine.TensorAdd(output, rs);
        }
        return Mask(Projection.Forward(Mask(output!, length)), length);
    }

    public void Load(TorchTensorSource source, string prefix)
    {
        GptSoVitsWeights.Conv(source, Pre, prefix + "pre");
        GptSoVitsWeights.Conv(source, Condition, prefix + "enc.cond_layer");
        for (int i = 0; i < _in.Count; i++)
        {
            GptSoVitsWeights.Conv(source, _in[i], $"{prefix}enc.in_layers.{i}");
            GptSoVitsWeights.Conv(source, _resSkip[i], $"{prefix}enc.res_skip_layers.{i}");
        }
        GptSoVitsWeights.Conv(source, Projection, prefix + "proj");
    }
}
