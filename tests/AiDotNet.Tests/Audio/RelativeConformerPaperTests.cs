using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AiDotNet.Audio;
using AiDotNet.Audio.Foundations;
using AiDotNet.Audio.SpeechRecognition;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.SpeechRecognition.ConformerFamily;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// The Conformer block with Transformer-XL relative positions. The expected values come from a torch (float64) reference we wrote
/// from the formulas of NeMo's ConformerLayer, RelPositionMultiHeadAttention and ConvSubsampling, with every parameter set to a
/// formula of its name. NeMo itself was not run.
/// </summary>
public class RelativeConformerPaperTests
{
    private const double Tolerance = 1e-9;

    private static readonly double[] Attention =
    {
        0.709519347411335, 0.2775109295574076, -0.7481591737055535, 0.715210827659585, 0.6920226564711605,
        0.3256313177923088, -0.6803944000697366, 0.6999019624390037, 0.727302336154944, 0.20230463803575227,
        -0.8015750937016801, 0.6467120442101365, 0.7385255954059249, 0.19892985648883307, -0.8176710757359675,
        0.6545538250187437, 0.7431165512282727, 0.21454773385867693, -0.8092442718513361, 0.6536068490138626,
        0.6521687434395941, 0.3208538413553413, -0.6257878611235863, 0.7342302811633683, 0.763701751670486,
        0.30233498039280804, -0.7863911883041093, 0.758352526152348, 0.8214271923113363, 0.27237875229327513,
        -0.8866866795253925, 0.7567489108451559, 0.7840175701873342, 0.33211349308388594, -0.7899477587699801,
        0.7765172879816609, 0.8350049903802284, 0.18266801636684238, -0.9613918120268559, 0.6961408531134904,
    };

    private static readonly double[] Chunked =
    {
        0.6340398948528573, 0.46758986741233044, -0.5795783704492721, 0.8538397584191838, 0.5843060866801563,
        0.5423168041696874, -0.4918015930875421, 0.8780835270383003, 0.6617543753667638, 0.1768684072592842,
        -0.7367202980868874, 0.5900803114568636, 0.6643177297638028, 0.16660173947257295, -0.7501645615382319,
        0.5861352704051374, 0.8129140640544477, 0.052824032506398305, -0.9531244237762162, 0.5231171176030934,
        0.4895206892980559, 0.34890083077572576, -0.37179096264079786, 0.6911004151419569, 0.5203974009989325,
        0.33208869479999237, -0.425212418501449, 0.6864806558218592, 0.7974123031215719, 0.43322110181992096,
        -0.7804836932396332, 0.9009370532076646, 0.7481859140355909, 0.43317007354685205, -0.7156384346946247,
        0.8788046018488359, 0.9812220658762278, 0.1362066301884965, -1.1981729303514808, 0.7110951661431826,
    };

    private static readonly double[] Causal =
    {
        0.7599378875309075, 0.27684578719872754, -0.8001267765739003, 0.7869520798146425, 0.5843060866801563,
        0.5423168041696874, -0.4918015930875421, 0.8780835270383003, 0.6426027048836083, 0.2736672689443747,
        -0.6716167419859098, 0.6872256470943304, 0.6643177297638028, 0.16660173947257295, -0.7501645615382319,
        0.5861352704051374, 0.7431165512282727, 0.21454773385867693, -0.8092442718513361, 0.6536068490138626,
        0.3981308012140872, 0.38385151071250667, -0.22370459100331985, 0.6976523694900554, 0.5203974009989325,
        0.33208869479999237, -0.425212418501449, 0.6864806558218592, 0.8555975221887155, 0.3766059765969349,
        -0.860101394533632, 0.8940149456445893, 0.7481859140355909, 0.43317007354685205, -0.7156384346946247,
        0.8788046018488359, 0.8350049903802284, 0.18266801636684238, -0.9613918120268559, 0.6961408531134904,
    };

    private static readonly double[] BlockTraining =
    {
        -1.4371051384692477, 0.9806595541959824, 1.2019915804597106, -1.1273812563705459, -0.329573574740911,
        -0.2588469948635957, 1.5635505273103996, -1.2686504087978219, -1.6025976138236258, 0.7047066832415778,
        1.3760075107883663, -0.8679872169746087, -1.3719425775386118, 0.014441930087562144, 1.6546402619821294,
        -0.6625544116651193, -1.4481060139332538, 0.07879188586308289, 1.6318954335355107, -0.6328617053573173,
        -1.6377770915734662, 1.470472317240217, 0.6873582143892653, -0.8831413464150881, -1.0732222123442579,
        0.7675872711931022, 1.315881353150596, -1.3760464493449935, -1.3103912429062177, 0.06616988392585485,
        1.6514711832270987, -0.7734216169714767, -0.5708560764456927, -0.29173858078983655, 1.6453238874740541,
        -1.0933743355711452, -1.6882269530432081, -0.1112680499468367, 1.5483533212568399, -0.10562932031815844,
    };

    private static readonly double[] BlockInference =
    {
        -1.314000388556498, 0.8217529309475347, 1.3122800773898997, -1.198890650111707, -0.5503302944690238,
        -0.20165671656047718, 1.622012381413025, -1.1833701832739694, -1.6551653566712472, 0.6669137693007723,
        1.3873573748320118, -0.7898011609676815, -1.5772083118429832, 0.03587257585722817, 1.6049799881299927,
        -0.432936209921169, -1.621665093210884, 0.31988722893851956, 1.5378061303883817, -0.6189810557093326,
        -1.499352324803679, 1.2692382829990707, 0.942510388744601, -1.0861168210205925, -1.5451776265587258,
        0.4599485824050326, 1.503698140173316, -0.804076938848834, -1.4128325227255853, 0.08491216743268336,
        1.6365065150623788, -0.6784197014617356, -0.7514406667261573, -0.15715045471013328, 1.660219280055026,
        -1.0807171504075885, -1.8718893256975713, 0.1151196692843064, 1.4435298503965228, -0.0543101288024003,
    };

    private static readonly double[] Stepped =
    {
        1.1717872100561142, 0.6500733597881437, 1.615401675117282, -0.1885743562857079, 0.693516835331788,
        -0.3987070699401167, 1.2805204523248106, 0.5672517003022278, 1.428250764523054, -0.19882996027527094,
        0.6544695407819799, -0.4723790674436315, 1.1687840177012947, 0.592906395390546, 1.5268155445699492,
        -0.14707031466991866, 0.6947031067169255, -0.3953635697490188, 1.1751948397841732, 0.6088213984524692,
        1.5929267766137816, -0.2344859086684989, 0.6928381718175598, -0.4194080993712475, 1.06676967062379,
        0.6242643180984125, 1.5814956313170292, -0.13390576996717513, 0.7149935661047488, -0.36145924746082864,
    };

    // Each parameter's gradient in the network of Network_LossGradientsAndStep_MatchTheReference, summed against cos(0.9 i + 0.3).
    private static readonly (string Name, double Value)[] Gradients =
    {
        ("conv0.weight", 0.05438910673859066),
        ("conv0.bias", -0.05260803525656806),
        ("dw1.weight", 0.47319553077657034),
        ("pw1.weight", -0.12735264560094658),
        ("pw1.bias", 0.15465757112295508),
        ("dw2.weight", -0.08299183328458357),
        ("pw2.weight", 0.5236939893440961),
        ("pw2.bias", -0.8544566973779202),
        ("out.weight", 0.8775787206814865),
        ("out.bias", 0.13314859493723064),
        ("block.norm_feed_forward1.weight", 0.019772734346522512),
        ("block.norm_feed_forward1.bias", 0.017630263722757385),
        ("block.feed_forward1.linear1.weight", 0.6351125261122343),
        ("block.feed_forward1.linear1.bias", -0.12595773294791804),
        ("block.feed_forward1.linear2.weight", -0.18048908549640635),
        ("block.feed_forward1.linear2.bias", 0.019784263496936093),
        ("block.norm_self_att.weight", 0.31737935909989773),
        ("block.norm_self_att.bias", -0.13638249662275687),
        ("block.self_attn.pos_bias_u", -0.00010958070605822292),
        ("block.self_attn.pos_bias_v", 0.0007297996203129639),
        ("block.self_attn.linear_q.weight", -0.004496776501113819),
        ("block.self_attn.linear_q.bias", 0.000620218914254741),
        ("block.self_attn.linear_k.weight", 0.00012499720000723024),
        ("block.self_attn.linear_k.bias", -1.2797468539506364e-17),
        ("block.self_attn.linear_v.weight", -1.2419134822554676),
        ("block.self_attn.linear_v.bias", 0.410114860356063),
        ("block.self_attn.linear_out.weight", 0.10832701746654724),
        ("block.self_attn.linear_out.bias", -0.07048393102583775),
        ("block.self_attn.linear_pos.weight", -0.003149801703424214),
        ("block.norm_conv.weight", 0.2206916049660518),
        ("block.norm_conv.bias", 0.0484475046602421),
        ("block.conv.pointwise_conv1.weight", -2.064965730673952),
        ("block.conv.pointwise_conv1.bias", 0.28555644775652844),
        ("block.conv.depthwise_conv.weight", -0.5300668488670054),
        ("block.conv.depthwise_conv.bias", -2.4146454634604726e-14),
        ("block.conv.batch_norm.weight", 0.22301826659953744),
        ("block.conv.batch_norm.bias", 0.21735686630665568),
        ("block.conv.pointwise_conv2.weight", -0.013761606813502915),
        ("block.conv.pointwise_conv2.bias", -0.048244544482190836),
        ("block.norm_feed_forward2.weight", -0.025961679644745272),
        ("block.norm_feed_forward2.bias", 0.18064351929792719),
        ("block.feed_forward2.linear1.weight", 0.18472171511705596),
        ("block.feed_forward2.linear1.bias", -0.10112646360913526),
        ("block.feed_forward2.linear2.weight", -0.4072589480277115),
        ("block.feed_forward2.linear2.bias", -0.08071472626799055),
        ("block.norm_out.weight", 0.42397110632458296),
        ("block.norm_out.bias", -0.26194779882143837),
        ("head.weight", 1.9732883292976875),
        ("head.bias", -0.41707374607287795),
    };

    private static double[] Weight(string name, int[] shape)
    {
        int seed = name.Select((c, i) => (i + 1) * c).Sum() % 997, count = shape.Aggregate(1, (a, b) => a * b);
        bool gain = name.Contains("norm") && name.EndsWith("weight");
        double offset = gain ? 1 : name is "conv0.bias" or "pw1.bias" or "pw2.bias" ? 0.5 : 0, scale = gain ? 0.1 : 0.4;
        return Enumerable.Range(0, count).Select(i => offset + (scale * Math.Sin((0.37 * i * i) + (1.3 * i) + (0.13 * seed)))).ToArray();
    }

    private static Tensor<double> Input(params int[] shape) =>
        new(Enumerable.Range(0, shape.Aggregate(1, (a, b) => a * b)).Select(i => 1.2 * Math.Sin((0.23 * i * i) + (0.9 * i))).ToArray(), shape);

    private static void Close(double[] expected, Tensor<double> actual)
    {
        var values = actual.ToArray();
        Assert.Equal(expected.Length, values.Length);
        for (int i = 0; i < expected.Length; i++) Assert.InRange(values[i] - expected[i], -Tolerance, Tolerance);
    }

    // Loads the reference weights by name and returns the trainable tensors under those names.
    private static Dictionary<string, Tensor<double>> Load(RelativePositionAttentionLayer<double> layer, string prefix = "")
    {
        var loader = new TorchStateDictLoader<double>(Weight, AiDotNetEngine.Current);
        var named = new Dictionary<string, Tensor<double>>();
        var names = new[] { "linear_q", "linear_k", "linear_v", "linear_out", "linear_pos" };
        for (int i = 0; i < names.Length; i++) Dense(loader, named, layer.Linears[i], prefix + names[i]);
        Raw(loader, named, layer.ContentBias, prefix + "pos_bias_u");
        Raw(loader, named, layer.PositionBias, prefix + "pos_bias_v");
        return named;
    }

    private static void Dense(TorchStateDictLoader<double> loader, Dictionary<string, Tensor<double>> named, DenseLayer<double> layer, string name)
    {
        loader.Linear(layer, name);
        var parameters = layer.GetTrainableParameters();
        named[name + ".weight"] = parameters[0];
        if (parameters.Count > 1) named[name + ".bias"] = parameters[1];
    }

    private static void Raw(TorchStateDictLoader<double> loader, Dictionary<string, Tensor<double>> named, Tensor<double> tensor, string name)
    {
        loader.Tensor(tensor, name);
        named[name] = tensor;
    }

    private static Dictionary<string, Tensor<double>> Load(RelativeConformerLayer<double> block, string prefix = "")
    {
        var loader = new TorchStateDictLoader<double>(Weight, AiDotNetEngine.Current);
        var named = Load(block.Attention, prefix + "self_attn.");
        var linears = new[] { "feed_forward1.linear1", "feed_forward1.linear2", "conv.pointwise_conv1", "conv.pointwise_conv2", "feed_forward2.linear1", "feed_forward2.linear2" };
        for (int i = 0; i < linears.Length; i++) Dense(loader, named, block.Linears[i], prefix + linears[i]);
        var norms = new[] { "norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2", "norm_out" };
        for (int i = 0; i < norms.Length; i++)
        {
            Raw(loader, named, block.Norms[i].GetGammaTensor(), prefix + norms[i] + ".weight");
            Raw(loader, named, block.Norms[i].GetBetaTensor(), prefix + norms[i] + ".bias");
        }
        var depthwise = block.Depthwise.GetTrainableParameters();
        Raw(loader, named, depthwise[0], prefix + "conv.depthwise_conv.weight");
        Raw(loader, named, depthwise[1], prefix + "conv.depthwise_conv.bias");
        var batchNorm = block.BatchNorm.GetTrainableParameters();
        Raw(loader, named, batchNorm[0], prefix + "conv.batch_norm.weight");
        Raw(loader, named, batchNorm[1], prefix + "conv.batch_norm.bias");
        return named;
    }

    [Theory]
    [InlineData("full")]
    [InlineData("chunked")]
    [InlineData("causal")]
    public void Attention_MatchesTheReference(string context)
    {
        var layer = new RelativePositionAttentionLayer<double>(4, 2, 0.0, context == "chunked" ? 2 : 0, context == "chunked" ? 1 : 0, context == "causal");
        layer.Forward(Input(2, 5, 4));
        Load(layer);
        Close(context == "full" ? Attention : context == "chunked" ? Chunked : Causal, layer.Forward(Input(2, 5, 4)));
    }

    [Fact]
    public void Block_MatchesTheReference_InTrainingAndThenInInference()
    {
        var block = new RelativeConformerLayer<double>(4, 2, 6, 3);
        block.SetTrainingMode(false);
        block.Forward(Input(2, 5, 4));
        Load(block);
        block.SetTrainingMode(true);
        Close(BlockTraining, block.Forward(Input(2, 5, 4)));
        block.SetTrainingMode(false);           // with the running statistics that training left
        var batch = block.Forward(Input(2, 5, 4));
        Close(BlockInference, batch);
        // A row on its own is answered as in the batch.
        Close(BlockInference.Take(20).ToArray(), block.Forward(new Tensor<double>(Input(2, 5, 4).ToArray().Take(20).ToArray(), new[] { 5, 4 })));
    }

    [Fact]
    public void Network_LossGradientsAndStep_MatchTheReference()
    {
        var layers = new List<LayerBase<double>>();
        var network = new ConformerAsrNetwork<double>(AiDotNetEngine.Current, layers, new ConformerAsrConfiguration
        {
            NumMels = 16, SubsamplingChannels = 4, EncoderDim = 8, NumEncoderLayers = 1, NumAttentionHeads = 2, FeedForwardUnits = 12, ConvKernel = 5,
            RelativePositions = true, Subsampling = ConformerAsrSubsampling.DepthwiseStriding8x, VocabSize = 6,
        });
        var features = Input(40, 16);
        network.CtcLogits(network.Encode(features, training: false));
        var block = Assert.IsType<RelativeConformerLayer<double>>(Assert.Single(network.Blocks));
        var loader = new TorchStateDictLoader<double>(Weight, AiDotNetEngine.Current);
        var named = Load(block, "block.");
        var front = network.FirstConv!.GetTrainableParameters();
        Raw(loader, named, network.FirstConv.Kernel, "conv0.weight");
        Raw(loader, named, front[front.Count - 1], "conv0.bias");
        for (int s = 0; s < 2; s++)
        {
            var stage = network.DepthwiseStages[s].GetTrainableParameters();
            Raw(loader, named, stage[0], $"dw{s + 1}.weight");
            Raw(loader, named, stage[1], $"pw{s + 1}.weight");
            Raw(loader, named, stage[2], $"pw{s + 1}.bias");
        }
        Dense(loader, named, network.InputProjection!, "out");
        Dense(loader, named, network.CtcHead!, "head");
        Assert.Equal(Gradients.Select(g => g.Name).OrderBy(n => n, StringComparer.Ordinal), named.Keys.OrderBy(n => n, StringComparer.Ordinal));

        var parameters = named.Values.ToArray();
        var labels = new[] { 2, 4, 1 };
        using (var tape = new GradientTape<double>())
        {
            var loss = network.CtcTrainingLoss(features, labels, training: true);
            Assert.InRange(loss.ToArray()[0] - 4.799659280616887, -Tolerance, Tolerance);
            var gradients = tape.ComputeGradients(loss, sources: parameters);
            foreach (var (name, value) in Gradients)
            {
                var gradient = gradients[named[name]];
                // Dense layers hold torch's [out, in] weights as [in, out].
                if (gradient.Rank == 2 && name.EndsWith(".weight")) gradient = AiDotNetEngine.Current.TensorPermute(gradient, new[] { 1, 0 }).Contiguous();
                double actual = gradient.ToArray().Select((g, i) => g * Math.Cos((0.9 * i) + 0.3)).Sum();
                Assert.True(Math.Abs(actual - value) < Tolerance, $"{name}: {actual} against {value}");
            }
            // Batch normalization removes the depthwise bias and softmax the key bias, so their gradients are zero. The reference steps
            // with exact zeros too, since Adam would turn the rounding noise into updates.
            foreach (string name in new[] { "block.conv.depthwise_conv.bias", "block.self_attn.linear_k.bias" })
            {
                Assert.All(gradients[named[name]].ToArray(), g => Assert.InRange(g, -1e-12, 1e-12));
                gradients[named[name]] = new Tensor<double>(named[name].Shape.ToArray());
            }
            new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(null, new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = 0.01, Beta1 = 0.9, Beta2 = 0.98, Epsilon = 1e-8, WeightDecay = 0.001,
                EnableGradientClipping = false,         // torch's AdamW does not clip
            }).Step(new TapeStepContext<double>(parameters, gradients, loss: loss.ToArray()[0]));
        }
        var logits = network.CtcLogits(network.Encode(features, training: false));
        Close(Stepped, logits);
        Assert.InRange(network.CtcLoss(logits, labels).ToArray()[0] - 4.51803119011961, -Tolerance, Tolerance);
    }

    [Fact]
    public void Dropout_ActsInTrainingOnly()
    {
        var block = new RelativeConformerLayer<double>(4, 2, 6, 3, dropoutRate: 0.5);
        block.SetTrainingMode(false);
        Assert.Equal(block.Forward(Input(5, 4)).ToArray(), block.Forward(Input(5, 4)).ToArray());
        block.SetTrainingMode(true);
        Assert.NotEqual(block.Forward(Input(5, 4)).ToArray(), block.Forward(Input(5, 4)).ToArray());
    }

    [Fact]
    public void Block_AcceptsTheKernelsAndLengthsOfThePaper()
    {
        // Table 1's kernel is 32, and a clip can be one frame long.
        var block = new RelativeConformerLayer<double>(4, 2, 6, 32);
        block.SetTrainingMode(false);
        Assert.Equal(new[] { 40, 4 }, block.Forward(Input(40, 4)).Shape.ToArray());
        Assert.Equal(new[] { 1, 4 }, block.Forward(Input(1, 4)).Shape.ToArray());
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void CausalAttention_OnAShortClip_MatchesTheStartOfALongerOne(int length)
    {
        var layer = new RelativePositionAttentionLayer<double>(4, 2, causal: true);
        var full = Input(1, 5, 4);
        layer.Forward(full);
        Load(layer);
        var start = new Tensor<double>(full.ToArray().Take(length * 4).ToArray(), new[] { 1, length, 4 });
        Close(layer.Forward(full).ToArray().Take(length * 4).ToArray(), layer.Forward(start));
    }

    [Theory]
    [InlineData(1, false)]
    [InlineData(2, false)]
    [InlineData(4, false)]
    [InlineData(5, false)]
    [InlineData(2, true)]
    [InlineData(4, true)]
    [InlineData(5, true)]
    public void Convolution_PutsItsSilenceWhereExplicitPaddingDoes(int kernel, bool causal)
    {
        var engine = AiDotNetEngine.Current;
        var block = new RelativeConformerLayer<double>(4, 2, 6, kernel, causalConvolution: causal);
        block.SetTrainingMode(false);
        block.Forward(Input(2, 5, 4));
        Load(block);
        int before = causal ? kernel - 1 : (kernel - 1) / 2;

        // The block again, with the engine's padding.
        Tensor<double> Expected(Tensor<double> x)
        {
            int batch = x.Shape[0], length = x.Shape[1];
            Tensor<double> Half(Tensor<double> v, int expand) => engine.TensorMultiplyScalar(
                block.Linears[expand + 1].Forward(engine.Swish(block.Linears[expand].Forward(v))), 0.5);
            x = engine.TensorAdd(x, Half(block.Norms[0].Forward(x), 0));
            x = engine.TensorAdd(x, block.Attention.Forward(block.Norms[1].Forward(x)));
            var h = block.Linears[2].Forward(block.Norms[2].Forward(x));
            var half = new[] { batch, length, 4 };
            h = engine.TensorMultiply(engine.TensorSlice(h, new[] { 0, 0, 0 }, half), engine.Sigmoid(engine.TensorSlice(h, new[] { 0, 0, 4 }, half)));
            h = engine.TensorPermute(h, new[] { 0, 2, 1 }).Contiguous();
            if (kernel > 1) h = engine.TensorConstantPad(h, new[] { before, kernel - 1 - before }, 0.0);
            h = engine.Swish(block.BatchNorm.Forward(block.Depthwise.Forward(h)));
            x = engine.TensorAdd(x, block.Linears[3].Forward(engine.TensorPermute(h, new[] { 0, 2, 1 }).Contiguous()));
            return block.Norms[4].Forward(engine.TensorAdd(x, Half(block.Norms[3].Forward(x), 4)));
        }

        var sources = block.Linears[2].GetTrainableParameters().Concat(block.Depthwise.GetTrainableParameters()).ToArray();
        double[][] Gradients(Func<Tensor<double>, Tensor<double>> forward, Tensor<double> x)
        {
            using var tape = new GradientTape<double>();
            var y = forward(x);
            // Unequal weights: a layer normalization's plain sum does not depend on its input.
            var loss = engine.ReduceSum(engine.TensorMultiply(y, Input(y.Shape.ToArray())), null);
            var gradients = tape.ComputeGradients(loss, sources: sources);
            return sources.Select(s => gradients[s].ToArray()).ToArray();
        }

        foreach (int length in new[] { 1, 2, 5 })
        {
            var x = Input(2, length, 4);
            Close(Expected(x).ToArray(), block.Forward(x));
            var expected = Gradients(Expected, x);
            var actual = Gradients(v => block.Forward(v), x);
            Assert.Contains(expected[^1], g => Math.Abs(g) > 1e-6);
            for (int s = 0; s < sources.Length; s++)
                for (int i = 0; i < expected[s].Length; i++)
                    Assert.InRange(actual[s][i] - expected[s][i], -Tolerance, Tolerance);
        }
    }
}

/// <summary>What the recognizers with relative positions have in common.</summary>
internal static class RelativeConformerChecks
{
    internal static NeuralNetworkArchitecture<double> Architecture() =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.SequenceToSequence, inputSize: 8000, outputSize: 8);

    internal static Tensor<double> Voice(int batch = 0, int samples = 8000)
    {
        int rows = Math.Max(1, batch);
        var audio = new double[rows * samples];
        for (int b = 0; b < rows; b++)
            for (int i = 0; i < samples; i++)
            {
                double t = i / 16000.0, pitch = 180 + (70 * b);
                audio[(b * samples) + i] = (0.3 * Math.Sin(2 * Math.PI * pitch * t)) + (0.15 * Math.Sin(6 * Math.PI * pitch * t) * Math.Sin(8 * Math.PI * t));
            }
        return new Tensor<double>(audio, batch == 0 ? new[] { samples } : new[] { batch, samples });
    }

    internal static Tensor<double> Labels(params double[] labels) => new(labels, new[] { labels.Length });

    /// <summary>Relative-position blocks, equal answers after saving, cloning and batching, and dropout on the training pass only.</summary>
    internal static void Check(AudioNeuralNetworkBase<double> model, ConformerAsrNetwork<double>? network, Func<AudioNeuralNetworkBase<double>> create)
    {
        Assert.NotNull(network);
        Assert.All(network!.Blocks, block => Assert.IsType<RelativeConformerLayer<double>>(block));
        for (int i = 0; i < 2; i++) model.Train(Voice(), Labels(3, 5, 2));
        var expected = model.Predict(Voice()).ToArray();
        using (var clone = Assert.IsAssignableFrom<NeuralNetworkBase<double>>(model.Clone())) Assert.Equal(expected, clone.Predict(Voice()).ToArray());
        string path = Path.Combine(Path.GetTempPath(), $"aidotnet-conformer-{Guid.NewGuid():N}.bin");
        try
        {
            model.SaveModel(path);
            using var restored = create();
            restored.LoadModel(path);
            Assert.Equal(expected, restored.Predict(Voice()).ToArray());
        }
        finally { File.Delete(path); }

        var both = model.Predict(Voice(2)).ToArray();
        Assert.Equal(2 * expected.Length, both.Length);
        for (int i = 0; i < expected.Length; i++) Assert.InRange(both[i] - expected[i], -1e-10, 1e-10);

        var features = network.FeatureTensor(Voice());
        Assert.NotEqual(network.Encode(features, training: true).ToArray(), network.Encode(features, training: true).ToArray());
    }
}

/// <summary>Gulati et al. 2020, Conformer (M).</summary>
public class ConformerPaperTests
{
    private static Conformer<double> Create() => new(RelativeConformerChecks.Architecture(), new ConformerOptions
    {
        EncoderDim = 16, NumEncoderLayers = 1, NumAttentionHeads = 2, ConvKernel = 3, NumMels = 16, PredictionDim = 8, JointDim = 8, VocabSize = 8,
        FrequencyMasks = 0, TimeMasks = 0, Seed = 5,
    });

    [Fact]
    public void RelativePositions_SurviveSavingCloningAndBatching()
    {
        using var model = Create();
        RelativeConformerChecks.Check(model, model.Network, Create);
        Assert.InRange(model.Transcribe(RelativeConformerChecks.Voice()).Confidence, 0.0, 1.0);
    }
}

/// <summary>Gulati et al. 2020 with a CTC layer.</summary>
public class ConformerCTCPaperTests
{
    private static ConformerCTC<double> Create() => new(RelativeConformerChecks.Architecture(), new ConformerCTCOptions
    {
        EncoderDim = 16, NumEncoderLayers = 1, NumAttentionHeads = 2, ConvKernel = 3, NumMels = 16, VocabSize = 8, FrequencyMasks = 0, TimeMasks = 0, Seed = 5,
    });

    [Fact]
    public void RelativePositions_SurviveSavingCloningAndBatching()
    {
        using var model = Create();
        RelativeConformerChecks.Check(model, model.Network, Create);
        Assert.InRange(model.Transcribe(RelativeConformerChecks.Voice()).Confidence, 0.0, 1.0);
    }
}

/// <summary>Gulati et al. 2020, Conformer (L) with the transducer.</summary>
public class ConformerTransducerPaperTests
{
    private static ConformerTransducer<double> Create() => new(RelativeConformerChecks.Architecture(), new ConformerTransducerOptions
    {
        EncoderDim = 16, NumEncoderLayers = 1, NumAttentionHeads = 2, ConvKernel = 3, NumMels = 16, PredictionDim = 8, JointDim = 8, VocabSize = 8,
        FrequencyMasks = 0, TimeMasks = 0, Seed = 5,
    });

    [Fact]
    public void RelativePositions_SurviveSavingCloningAndBatching()
    {
        using var model = Create();
        RelativeConformerChecks.Check(model, model.Network, Create);
    }

    [Fact]
    public void Confidence_IsTheMeanProbabilityOfTheEmittedLabels()
    {
        using var model = Create();
        var network = model.Network!;
        var encoded = network.Encode(network.FeatureTensor(RelativeConformerChecks.Voice()), training: false);
        var labels = network.GreedyTransducer(encoded, out double confidence);
        Assert.Equal(labels, network.GreedyTransducer(encoded));
        if (labels.Count == 0) Assert.Equal(0.0, confidence);
        else Assert.InRange(confidence, 1.0 / 8, 1.0);          // the most likely of 8 symbols has at least an eighth
        Assert.Equal(confidence, model.Transcribe(RelativeConformerChecks.Voice()).Confidence, 12);
    }
}
