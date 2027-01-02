using AiDotNet.Configuration;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Inference;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// Regression tests for issue #3003 items 2-4: Griffin had no local attention (it equalled Hawk), Jamba, Samba
/// and Zamba built one identical network with gated linear attention, and the Mamba-2 / Gated DeltaNet language
/// models lost the input with depth because their blocks had no residual connection.
/// </summary>
public class HybridSequenceModelCorrectnessIssue3003Tests
{
    private const int Vocab = 32;
    private const int Seq = 8;

    // ---- sliding-window attention math vs PyTorch ---------------------------------------------------------------

    // Expected values: scratch script swa_ref.py, torch 2.x float64, F.scaled_dot_product_attention with the HF
    // Mistral sliding-window mask (key j visible to query i iff j <= i and i - j < window), MQA (one shared K/V
    // head repeated over 2 query heads), out = ctx @ Wo + bo. Weights p[k] = 0.3 sin(0.7k + 0.1) laid out as
    // Wq[8,8], Wk[8,4], Wv[8,4], Wo[8,8], bo[8]; input x[n] = 0.8 cos(0.5n + 0.2) reshaped to [2, 6, 8].
    private static readonly double[] TorchWindow3 =
    {
        0.171814965819318, -0.038092758136941, -0.230084862725626, -0.313864461199301, -0.250028699303454, -0.068600533319001,
        0.145091535398286, 0.290544787899974, 0.175517365882096, -0.023967156804523, -0.212179551148813, -0.300600587190879,
        -0.247644470063332, -0.078217289113419, 0.127996705085398, 0.274011848878859, 0.161449215364785, -0.037533144914768,
        -0.218863080669331, -0.297258289755142, -0.235848280380205, -0.063515139511424, 0.138690163921017, 0.275667316167808,
        0.170695581842462, -0.030932472354284, -0.218012501469591, -0.302557844604448, -0.244805505825101, -0.071917312464667,
        0.134794716686912, 0.278110684355082, 0.165936758647398, -0.032847960974501, -0.216183771286537, -0.297844975997911,
        -0.239425034541339, -0.068399758220616, 0.134794993166974, 0.274593553038261, 0.163325016921553, -0.036713088429982,
        -0.219484454635059, -0.299028852286065, -0.237935308252227, -0.064937070905624, 0.138602085557623, 0.276954515465786,
        0.179342239627269, -0.017725599178185, -0.206456811720004, -0.298088159733238, -0.24952398846795, -0.083604786506318,
        0.121635052910066, 0.269668026342711, 0.168770631901828, -0.024546879378787, -0.206319609731982, -0.291057003795399,
        -0.238905741082701, -0.074393375333634, 0.125107357263402, 0.265768144883073, 0.165848788527992, -0.034929894682655,
        -0.219280502629383, -0.300500063837147, -0.240389749579279, -0.06722037990083, 0.137563784792397, 0.277649552004322,
        0.170875132350343, -0.029449649590373, -0.215923801165262, -0.300845615149671, -0.24427503548678, -0.072818089731742,
        0.132886341438179, 0.276092249823356, 0.161564140474861, -0.036680832022803, -0.217674236066325, -0.296292045634097,
        -0.23555907644923, -0.064038992898193, 0.137599629649738, 0.274522996319868, 0.168307812196318, -0.032969831736318,
        -0.218741248635525, -0.301635238375156, -0.242665462326338, -0.069566327593004, 0.13625093801118, 0.277987258489066,
    };

    // Same script, window = 0 (full causal attention).
    private static readonly double[] TorchFullCausal =
    {
        0.171814965819318, -0.038092758136941, -0.230084862725626, -0.313864461199301, -0.250028699303454, -0.068600533319001,
        0.145091535398286, 0.290544787899974, 0.175517365882096, -0.023967156804523, -0.212179551148813, -0.300600587190879,
        -0.247644470063332, -0.078217289113419, 0.127996705085398, 0.274011848878859, 0.161449215364785, -0.037533144914768,
        -0.218863080669331, -0.297258289755142, -0.235848280380205, -0.063515139511424, 0.138690163921017, 0.275667316167808,
        0.171001584801998, -0.032714416020278, -0.22104431581136, -0.305413619963654, -0.246142126427587, -0.071106144755811,
        0.137372167858789, 0.281242203430061, 0.168968904229963, -0.029802004489854, -0.21455656482892, -0.298401820190145,
        -0.241904036858884, -0.071635005138052, 0.132325088827045, 0.274050625880227, 0.16276588141248, -0.037117317524201,
        -0.219543662055158, -0.298715191857231, -0.23739629937522, -0.064426217877546, 0.138844520575368, 0.276814511496201,
        0.179342239627269, -0.017725599178185, -0.206456811720004, -0.298088159733238, -0.24952398846795, -0.083604786506318,
        0.121635052910066, 0.269668026342711, 0.168770631901828, -0.024546879378787, -0.206319609731982, -0.291057003795399,
        -0.238905741082701, -0.074393375333634, 0.125107357263402, 0.265768144883073, 0.165848788527992, -0.034929894682655,
        -0.219280502629383, -0.300500063837147, -0.240389749579279, -0.06722037990083, 0.137563784792397, 0.277649552004322,
        0.173212887263958, -0.026600531070737, -0.213903303998095, -0.30060401072383, -0.245925954138912, -0.075585078623433,
        0.130304640418085, 0.2749100510048, 0.164049524488296, -0.032094462836024, -0.213143922798739, -0.293948465403548,
        -0.236504451657596, -0.067828698813084, 0.132747950935883, 0.270891165115746, 0.167882938565483, -0.033591396401976,
        -0.219267172761532, -0.301818171627259, -0.242419368337662, -0.069006948211748, 0.136860517921467, 0.278360343971628,
    };

    private static GroupedQueryAttentionLayer<double> CopiedWeightsMqa(int window)
    {
        var layer = new GroupedQueryAttentionLayer<double>(6, 8, 2, 1, useCausalMask: true, slidingWindowSize: window);
        var p = new double[200];
        for (int k = 0; k < p.Length; k++) p[k] = 0.3 * Math.Sin(0.7 * k + 0.1);
        Assert.Equal(200, layer.GetParameters().Length);
        layer.SetParameters(new Vector<double>(p));
        layer.SetTrainingMode(false);
        return layer;
    }

    private static Tensor<double> ReferenceInput()
    {
        var x = new double[2 * 6 * 8];
        for (int n = 0; n < x.Length; n++) x[n] = 0.8 * Math.Cos(0.5 * n + 0.2);
        return new Tensor<double>(x, new[] { 2, 6, 8 });
    }

    [Theory]
    [InlineData(3)]
    [InlineData(0)]
    public void SlidingWindowMqa_MatchesTorchReference(int window)
    {
        var expected = window == 3 ? TorchWindow3 : TorchFullCausal;
        var output = CopiedWeightsMqa(window).Forward(ReferenceInput());
        Assert.Equal(expected.Length, output.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(output[i] - expected[i]) < 1e-9, $"element {i}: {output[i]:R} vs torch {expected[i]:R}");
    }

    [Fact]
    public void SlidingWindow_AppliesToALiBiAttention()
    {
        // Window 1: each query sees only its own key, where the ALiBi bias is 0, so configuring ALiBi must not
        // change the output. Before the fix the ALiBi path ignored the window and attended the whole prefix.
        var plain = CopiedWeightsMqa(1);
        var alibi = CopiedWeightsMqa(1);
        alibi.ConfigurePositionalEncoding(PositionalEncodingType.ALiBi, maxSequenceLength: 6);
        var expected = plain.Forward(ReferenceInput());
        var actual = alibi.Forward(ReferenceInput());
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(actual[i] - expected[i]) < 1e-9, $"element {i}: {actual[i]:R} vs {expected[i]:R}");
    }

    [Fact]
    public void Deserialization_RejectsMalformedSlidingWindowSize()
    {
        var metadata = CopiedWeightsMqa(3).GetMetadata().ToDictionary(kv => kv.Key, kv => (object)kv.Value);
        Assert.Equal("3", metadata["SlidingWindowSize"]);
        metadata["SlidingWindowSize"] = "broken";
        Assert.Throws<InvalidOperationException>(() => DeserializationHelper.CreateLayerFromType<double>(
            "GroupedQueryAttentionLayer`1", new[] { 6, 8 }, new[] { 6, 8 }, metadata));
    }

    [Fact]
    public void InferenceOptimizer_KeepsSlidingWindowLayer()
    {
        var model = new NeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
            inputType: InputType.TwoDimensional,
            taskType: NeuralNetworkTaskType.SequenceToSequence,
            inputHeight: 6,
            inputWidth: 8,
            outputSize: 8,
            layers: new List<AiDotNet.Interfaces.ILayer<double>> { CopiedWeightsMqa(3) }));
        var input = ReferenceInput();
        var expected = model.Predict(input);

        var (optimized, _) = new InferenceOptimizer<double>(InferenceOptimizationConfig.Default).OptimizeForInference(model);

        // The cached / paged GQA replacements have no per-layer local-attention mask.
        Assert.All(optimized.Layers, layer => Assert.IsType<GroupedQueryAttentionLayer<double>>(layer));
        var actual = optimized.Predict(input);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(actual[i] - expected[i]) < 1e-9, $"element {i}: {actual[i]:R} vs {expected[i]:R}");
    }

    [Fact]
    public void SlidingWindow_RequiresCausalMask()
    {
        Assert.Throws<ArgumentException>(() => new GroupedQueryAttentionLayer<double>(6, 8, 2, 1, slidingWindowSize: 3));
    }

    // ---- model level ---------------------------------------------------------------------------------------------

    private static NeuralNetworkArchitecture<double> Arch() =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.TextGeneration, inputSize: Vocab, outputSize: Vocab);

    private static T Configure<T>(T options) where T : SequenceModelOptions
    {
        options.Seed = 42;
        options.VocabSize = Vocab;
        options.ModelDimension = 16;
        options.NumLayers = 4;
        options.NumHeads = 2;
        options.StateDimension = 8;
        options.MaxSequenceLength = Seq;
        options.AttentionInterval = 2;
        return options;
    }

    private static Tensor<double> Tokens(int mul, int add)
    {
        var t = new Tensor<double>(new[] { 1, Seq });
        for (int i = 0; i < Seq; i++) t[i] = (i * mul + add) % Vocab;
        return t;
    }

    private static double[] Logits(NeuralNetworkBase<double> model, Tensor<double> tokens)
    {
        var y = model.Predict(tokens);
        var r = new double[y.Length];
        for (int i = 0; i < r.Length; i++) r[i] = y[i];
        return r;
    }

    private static double MaxAbsDiff(double[] a, double[] b)
    {
        Assert.Equal(a.Length, b.Length);
        double m = 0;
        for (int i = 0; i < a.Length; i++) m = Math.Max(m, Math.Abs(a[i] - b[i]));
        return m;
    }

    private static double Std(double[] a)
    {
        double mean = 0;
        foreach (var v in a) mean += v;
        mean /= a.Length;
        double s = 0;
        foreach (var v in a) s += (v - mean) * (v - mean);
        return Math.Sqrt(s / a.Length);
    }

    private static JambaLanguageModel<double> Jamba() => new(Arch(), Configure(new JambaOptions()));
    private static SambaLanguageModel<double> Samba(int window)
    {
        var o = Configure(new SambaOptions());
        o.SlidingWindowSize = window;
        return new SambaLanguageModel<double>(Arch(), o);
    }
    private static ZambaLanguageModel<double> Zamba() => new(Arch(), Configure(new ZambaOptions()));

    private static GriffinLanguageModel<double> Griffin(int attentionInterval)
    {
        var o = Configure(new GriffinOptions());
        o.NumLayers = 3;
        o.RecurrenceDimension = 16;
        o.AttentionInterval = attentionInterval;
        o.LocalAttentionWindowSize = 2;
        return new GriffinLanguageModel<double>(Arch(), o);
    }

    private static HawkLanguageModel<double> Hawk()
    {
        var o = Configure(new HawkOptions());
        o.NumLayers = 3;
        o.RecurrenceDimension = 16;
        return new HawkLanguageModel<double>(Arch(), o);
    }

    [Fact]
    public void JambaSambaZamba_AreDifferentNetworks()
    {
        var x = Tokens(7, 3);
        var jamba = Logits(Jamba(), x);
        var samba = Logits(Samba(window: 2), x);
        var zamba = Logits(Zamba(), x);
        Assert.True(MaxAbsDiff(jamba, samba) > 1e-6, "Samba (sliding window 2) must differ from Jamba (full attention)");
        Assert.True(MaxAbsDiff(jamba, zamba) > 1e-6, "Zamba must differ from Jamba");
        Assert.True(MaxAbsDiff(samba, zamba) > 1e-6, "Zamba must differ from Samba");
    }

    [Fact]
    public void Samba_WindowCoveringTheSequence_EqualsJambaFullAttention()
    {
        // Same seed, same block schedule: the window is the only difference between the two networks, so a window
        // as long as the sequence must reproduce Jamba's causal full attention.
        var x = Tokens(7, 3);
        Assert.True(MaxAbsDiff(Logits(Jamba(), x), Logits(Samba(window: Seq), x)) < 1e-9);
    }

    [Fact]
    public void Zamba_SharesOneAttentionBlockAcrossPositions()
    {
        // 4 layers, interval 2: two attention positions. Jamba holds two independent attention blocks; Zamba ties
        // them, so it has exactly one attention block (4 * 16 * 16 weights + 16 output bias) fewer parameters.
        int attentionParameters = 4 * 16 * 16 + 16;
        Assert.Equal(Jamba().ParameterCount - attentionParameters, Zamba().ParameterCount);
    }

    [Fact]
    public void Griffin_HasLocalAttention_AndHonorsAttentionInterval()
    {
        var x = Tokens(7, 3);
        var hawk = Logits(Hawk(), x);
        Assert.True(MaxAbsDiff(Logits(Griffin(attentionInterval: 3), x), hawk) > 1e-6,
            "Griffin with an attention block must differ from Hawk");
        // No attention block: Griffin is Hawk, which pins that AttentionInterval is what adds the attention.
        Assert.True(MaxAbsDiff(Logits(Griffin(attentionInterval: 0), x), hawk) < 1e-12);
    }

    [Fact]
    public void HybridModels_AreCausal()
    {
        var a = Tokens(7, 3);
        var b = Tokens(7, 3);
        b[Seq - 1] = (b[Seq - 1] + 5) % Vocab;
        foreach (var model in new NeuralNetworkBase<double>[] { Jamba(), Samba(window: 2), Zamba(), Griffin(3) })
        {
            var la = Logits(model, a);
            var lb = Logits(model, b);
            int perPosition = la.Length / Seq;
            for (int i = 0; i < (Seq - 1) * perPosition; i++)
                Assert.True(Math.Abs(la[i] - lb[i]) < 1e-10, $"{model.GetType().Name}: earlier logit {i} saw a future token");
            Assert.True(MaxAbsDiff(la, lb) > 1e-8, $"{model.GetType().Name}: last position ignores its own token");
        }
    }

    private static RecurrentGemmaLanguageModel<double> RecurrentGemma(int attentionInterval)
    {
        var o = Configure(new RecurrentGemmaOptions());
        o.AttentionInterval = attentionInterval;
        return new RecurrentGemmaLanguageModel<double>(Arch(), o);
    }

    /// <summary>
    /// De et al. 2024 (Griffin), Sec. 3: two recurrent blocks, then one block of local multi-query attention. Botev et al.
    /// 2024 keep that stack for RecurrentGemma, which had recurrent blocks only.
    /// </summary>
    [Fact]
    public void RecurrentGemma_HasLocalAttentionInEveryThirdBlock()
    {
        Assert.Equal(3, new RecurrentGemmaOptions().AttentionInterval);
        var layers = RecurrentGemma(new RecurrentGemmaOptions().AttentionInterval).Layers;
        // Embedding, R, R, attention, R, final norm, head.
        Assert.Equal(new[] { 3 }, Enumerable.Range(0, layers.Count)
            .Where(i => layers[i] is not AiDotNet.NeuralNetworks.Layers.SSM.RealGatedLinearRecurrenceLayer<double>)
            .Where(i => i > 0 && i < layers.Count - 2));

        var x = Tokens(7, 3);
        Assert.True(MaxAbsDiff(Logits(RecurrentGemma(3), x), Logits(RecurrentGemma(0), x)) > 1e-6,
            "the attention block must change the answers");
    }

    [Fact]
    public void RecurrentGemma_IsCausal()
    {
        var a = Tokens(7, 3);
        var b = Tokens(7, 3);
        b[Seq - 1] = (b[Seq - 1] + 5) % Vocab;
        var model = RecurrentGemma(3);
        var la = Logits(model, a);
        var lb = Logits(model, b);
        int perPosition = la.Length / Seq;
        for (int i = 0; i < (Seq - 1) * perPosition; i++)
            Assert.True(Math.Abs(la[i] - lb[i]) < 1e-10, $"earlier logit {i} saw a future token");
        Assert.True(MaxAbsDiff(la, lb) > 1e-8, "the last position ignores its own token");
    }

    /// <summary>A file from before the attention blocks holds recurrent blocks only, and still answers the same.</summary>
    [Fact]
    public void RecurrentGemma_OpensAFileWithRecurrentBlocksOnly()
    {
        var x = Tokens(5, 11);
        var saved = RecurrentGemma(0);
        var opened = RecurrentGemma(3);
        opened.Deserialize(saved.Serialize());
        Assert.Equal(saved.Layers.Count, opened.Layers.Count);
        Assert.True(MaxAbsDiff(Logits(saved, x), Logits(opened, x)) < 1e-12);
    }

    [Fact]
    public void SambaAndZamba_SerializeRoundTrip_PreservesWindowAndTying()
    {
        var x = Tokens(5, 11);
        var samba = Samba(window: 2);
        var sambaCopy = Samba(window: 2);
        sambaCopy.Deserialize(samba.Serialize());
        Assert.True(MaxAbsDiff(Logits(samba, x), Logits(sambaCopy, x)) < 1e-12);

        var zamba = Zamba();
        var zambaCopy = Zamba();
        zambaCopy.Deserialize(zamba.Serialize());
        Assert.Equal(zamba.ParameterCount, zambaCopy.ParameterCount);
        Assert.True(MaxAbsDiff(Logits(zamba, x), Logits(zambaCopy, x)) < 1e-12);
    }

    [Fact]
    public void Mamba2_Depth24_LogitsDependOnTheInput()
    {
        var o = Configure(new Mamba2Options());
        o.ModelDimension = 32;
        o.NumHeads = 4;
        o.NumLayers = 24;
        var model = new Mamba2LanguageModel<double>(Arch(), o);
        AssertInputSensitive(model);
    }

    [Fact]
    public void GatedDeltaNet_Depth4_LogitsDependOnTheInput()
    {
        var o = Configure(new GatedDeltaNetOptions());
        o.ModelDimension = 32;
        o.NumHeads = 4;
        o.NumLayers = 4;
        var model = new GatedDeltaNetLanguageModel<double>(Arch(), o);
        AssertInputSensitive(model);
    }

    private static void AssertInputSensitive(NeuralNetworkBase<double> model)
    {
        // Before the residual wiring the logits were ~0 (std 5e-147 for GDN at depth 4, exactly 0 for Mamba-2 at
        // depth 24) and identical for every input.
        var a = Logits(model, Tokens(7, 3));
        var b = Logits(model, Tokens(5, 11));
        Assert.True(Std(a) > 1e-2, $"logit std {Std(a):R}");
        Assert.True(Std(b) > 1e-2, $"logit std {Std(b):R}");
        Assert.True(MaxAbsDiff(a, b) > 1e-2, $"two different sequences give logits differing by only {MaxAbsDiff(a, b):R}");
    }
}
