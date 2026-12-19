using System;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.NeuralNetworks;

/// <summary>
/// Issue #3019 items 3-5: BigGAN class conditioning (conditional batch norm, projection discriminator), the SAGAN
/// self-attention block and spectral normalization of conv and transposed-conv kernels. Expected values come from
/// PyTorch 2 in float64 (nn.utils.spectral_norm, F.batch_norm, the SAGAN authors' attention block); the inputs are
/// W(shape, s)[i] = 0.5·sin(0.37·i + s) in row-major order.
/// </summary>
public class GanArchitectureIssue3019Tests
{
    private const double Tolerance = 1e-10;

    private static double[] W(int count, double s) => Enumerable.Range(0, count).Select(i => 0.5 * Math.Sin(0.37 * i + s)).ToArray();

    private static Tensor<double> T(int[] shape, double s)
        => new Tensor<double>(shape, new Vector<double>(W(shape.Aggregate(1, (a, b) => a * b), s)));

    private static Vector<double> Concat(params double[][] parts) => new Vector<double>(parts.SelectMany(p => p).ToArray());

    private static void AssertClose(double[] expected, Tensor<double> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        var values = actual.ToArray();
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - values[i]) < Tolerance,
                $"Element {i}: expected {expected[i]:R}, got {values[i]:R}.");
    }

    [Fact(Timeout = 60000)]
    public async Task SelfAttention2D_MatchesSaganReference()
    {
        await Task.Yield();
        var layer = new SelfAttention2DLayer<double>(8);
        Assert.Equal(1, layer.KeyChannels);
        layer.Query.SetParameters(Concat(W(8, 2.0), W(1, 3.0)));
        layer.Key.SetParameters(Concat(W(8, 4.0), W(1, 5.0)));
        layer.Value.SetParameters(Concat(W(64, 6.0), W(8, 7.0)));
        layer.Gamma[0] = 0.7;

        AssertClose(AttentionExpected, layer.Forward(T(new[] { 2, 8, 3, 3 }, 1.0)));
    }

    [Fact(Timeout = 60000)]
    public async Task SelfAttention2D_StartsAsIdentity()
    {
        await Task.Yield();
        var layer = new SelfAttention2DLayer<double>(8);
        var x = T(new[] { 2, 8, 3, 3 }, 1.0);
        AssertClose(x.ToArray(), layer.Forward(x));
    }

    [Fact(Timeout = 60000)]
    public async Task SpectralNorm_ConvolutionMatchesTorchDimZero()
    {
        await Task.Yield();
        var conv = ConvolutionalLayer<double>.WithInputDepth(2, 3, kernelSize: 3, stride: 1, padding: 1,
            activationFunction: new IdentityActivation<double>());
        conv.SetParameters(Concat(W(54, 8.0), W(3, 9.0)));
        var layer = new SpectralNormalizationLayer<double>(conv);
        SetU(layer, U0Expected);
        layer.SetTrainingMode(true);

        AssertClose(SnConvExpected, layer.Forward(T(new[] { 1, 2, 4, 4 }, 11.0)));
    }

    [Fact(Timeout = 60000)]
    public async Task SpectralNorm_TransposedConvolutionMatchesTorchDimOne()
    {
        await Task.Yield();
        var deconv = DeconvolutionalLayer<double>.WithInputDepth(3, 2, kernelSize: 4, stride: 2, padding: 1,
            activationFunction: new IdentityActivation<double>());
        deconv.SetParameters(Concat(W(96, 12.0), W(2, 13.0)));
        var layer = new SpectralNormalizationLayer<double>(deconv);
        // torch's u for dim = 1 has one entry per OUTPUT channel (2); for dim 0 it would have 3.
        SetU(layer, U1Expected);
        layer.SetTrainingMode(true);

        AssertClose(SnDeconvExpected, layer.Forward(T(new[] { 1, 3, 3, 3 }, 15.0)));
    }

    private static void SetU(SpectralNormalizationLayer<double> layer, double[] u)
    {
        var field = typeof(SpectralNormalizationLayer<double>).GetField("_u", BindingFlags.NonPublic | BindingFlags.Instance);
        Assert.NotNull(field);
        var current = (Tensor<double>?)field?.GetValue(layer);
        Assert.Equal(u.Length, current?.Length ?? -1);
        field?.SetValue(layer, new Tensor<double>(new[] { u.Length }, new Vector<double>(u)));
    }

    [Fact(Timeout = 60000)]
    public async Task ConditionalBatchNorm_MatchesBigGanCcbn()
    {
        await Task.Yield();
        var layer = new ConditionalBatchNormalizationLayer<double>(4, 3);
        layer.GainProjection.SetParameters(new Vector<double>(W(12, 18.0)));
        layer.BiasProjection.SetParameters(new Vector<double>(W(12, 19.0)));
        layer.SetTrainingMode(true);

        AssertClose(CbnExpected, layer.Forward(T(new[] { 2, 4, 2, 2 }, 16.0), T(new[] { 2, 3 }, 17.0)));
    }

    [Fact(Timeout = 60000)]
    public async Task ProjectionDiscriminator_MatchesMiyatoKoyama()
    {
        await Task.Yield();
        var body = new BigGanDiscriminatorBody<double>(imageChannels: 1, imageSize: 8, featureMaps: 2, numClasses: 3,
            spectralNormalization: false, selfAttention: false);
        Assert.Single(body.Blocks);
        body.Blocks[0].SetParameters(Concat(W(32, 21.0), W(2, 22.0)));
        body.ScoreLayer.SetParameters(Concat(W(2, 23.0), W(1, 24.0)));
        body.ClassProjection.SetParameters(new Vector<double>(W(6, 25.0)));
        var images = T(new[] { 2, 1, 8, 8 }, 20.0);
        var classes = new Tensor<double>(new[] { 2, 3 }, new Vector<double>(new double[] { 1, 0, 0, 0, 0, 1 }));

        AssertClose(ProjUncondExpected, body.Forward(images));
        AssertClose(ProjCondExpected, body.Forward(images, classes));
    }

    [Fact(Timeout = 120000)]
    public async Task BigGAN_ParameterCountDependsOnClasses()
    {
        await Task.Yield();
        // The issue's repro: 4768 parameters for 3 and for 1000 classes. The shared embedding holds
        // numClasses x classEmbeddingDim (4) weights and the projection numClasses x 4 discriminator features.
        long Count(int classes) => new BigGAN<double>(8, classes, 4, 1, 16, 16,
            new BigGANOptions { GeneratorChannels = 2, DiscriminatorChannels = 2, UseSpectralNormalization = false })
            .GetParameterCount();
        Assert.Equal(997L * (4 + 4), Count(1000) - Count(3));
    }

    [Fact(Timeout = 120000)]
    public async Task BigGAN_GeneratesPerClassAndTrainsTheClassPath()
    {
        await Task.Yield();
        var gan = new BigGAN<double>(8, 3, 4, 1, 16, 16, new BigGANOptions { GeneratorChannels = 2, DiscriminatorChannels = 2 });
        Assert.True(gan.UseSpectralNormalization);
        Assert.True(gan.UseSelfAttention);
        var generatorBody = Assert.IsType<BigGanGeneratorBody<double>>(Assert.Single(gan.Generator.Layers));
        var discriminatorBody = Assert.IsType<BigGanDiscriminatorBody<double>>(Assert.Single(gan.Discriminator.Layers));
        Assert.NotNull(generatorBody.Attention);
        Assert.NotNull(discriminatorBody.Attention);
        Assert.Single(generatorBody.Norms);

        var noise = T(new[] { 2, 8 }, 30.0);
        var first = gan.GenerateConditional(noise, gan.CreateOneHotLabels(2, 0));
        var last = gan.GenerateConditional(noise, gan.CreateOneHotLabels(2, 2));
        Assert.Equal(new[] { 2, 1, 16, 16 }, first.Shape.ToArray());
        double difference = first.ToArray().Zip(last.ToArray(), (a, b) => Math.Abs(a - b)).Max();
        Assert.True(difference > 1e-9, $"Different classes generated the same images (max difference {difference}).");

        var embeddingBefore = generatorBody.ClassEmbedding.GetParameters().ToArray();
        var projectionBefore = discriminatorBody.ClassProjection.GetParameters().ToArray();
        var realImages = T(new[] { 2, 1, 16, 16 }, 31.0);
        var (dLoss, gLoss) = gan.TrainStep(realImages, gan.CreateOneHotLabels(2, 1), noise, gan.CreateOneHotLabels(2, 2));
        Assert.False(double.IsNaN(dLoss) || double.IsInfinity(dLoss));
        Assert.False(double.IsNaN(gLoss) || double.IsInfinity(gLoss));
        Assert.NotEqual(embeddingBefore, generatorBody.ClassEmbedding.GetParameters().ToArray());
        Assert.NotEqual(projectionBefore, discriminatorBody.ClassProjection.GetParameters().ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task SAGAN_BuildsAttentionAndSpectralNormFromItsSettings()
    {
        await Task.Yield();
        var gan = new SAGAN<double>(8, 1, 64, 64, new SAGANOptions { GeneratorChannels = 2, DiscriminatorChannels = 2 });
        // Default stages [2, 3]: generator stage 2 (32x32; stage 3 is the output), discriminator stages 2 and 3.
        Assert.Single(gan.Generator.Layers.OfType<SelfAttention2DLayer<double>>());
        Assert.Equal(2, gan.Discriminator.Layers.OfType<SelfAttention2DLayer<double>>().Count());
        Assert.Equal(5, gan.Generator.Layers.OfType<SpectralNormalizationLayer<double>>().Count());
        Assert.Equal(5, gan.Discriminator.Layers.OfType<SpectralNormalizationLayer<double>>().Count());
        var image = gan.Generator.Predict(T(new[] { 1, 8 }, 32.0));
        Assert.Equal(64 * 64, image.Length);

        var plain = new SAGAN<double>(8, 1, 64, 64,
            new SAGANOptions { GeneratorChannels = 2, DiscriminatorChannels = 2, UseSpectralNormalization = false },
            attentionLayers: Array.Empty<int>());
        Assert.False(plain.UseSpectralNormalization);
        Assert.Empty(plain.Generator.Layers.OfType<SpectralNormalizationLayer<double>>());
        Assert.Empty(plain.Discriminator.Layers.OfType<SelfAttention2DLayer<double>>());
    }

    private static readonly double[] AttentionExpected = { 0.6583608865031438, 0.7275077694331497, 0.7302595542852668, 0.6662438168806762, 0.5441248090474418, 0.3804307814815544, 0.19731694995062418, 0.019566888244992392, -0.12876179889225547, -0.16111553237320447, -0.19709789188196886, -0.16530812338028544, -0.07004885734056931, 0.07578697167720749, 0.2524611437271882, 0.4360616473068686, 0.6017390584700251, 0.7270697704799212, 0.844499555514272, 0.8460436588498652, 0.7808369633052625, 0.6577049399762813, 0.4933129867578658, 0.3099108159087584, 0.13232103636967996, -0.015420468426368683, -0.11331765215523537, -0.1664649654749621, -0.13351589224016946, -0.03719951307948621, 0.10944813653093072, 0.28657891445020994, 0.47021896137550756, 0.6355134781148825, 0.7600907026105495, 0.8270897824261099, 0.7791093025259868, 0.7128328973509732, 0.5888150552355895, 0.4238410872078854, 0.24023952885369254, 0.06286003483531494, -0.08428993663474882, -0.181294415338014, -0.21502440487363467, -0.2781010964240032, -0.18084271685922612, -0.03351200584671321, 0.14395042821295895, 0.32752578495029916, 0.4923679518671101, 0.6161663428768006, 0.682165524488512, 0.6814329326086115, 0.49587668744683555, 0.3710782067607858, 0.2056482942698198, 0.02197720743219176, -0.15507593490264462, -0.30154776887343526, -0.3976140495793062, -0.4302727611996347, -0.39510382284623485, -0.4235666018321774, -0.2756446038348258, -0.09796973010369958, 0.08541045991784657, 0.24967621569909637, 0.372594885373339, 0.43753003612547475, 0.4356931077292192, 0.36733284531645927, 0.5681607408635079, 0.4024280153976787, 0.21902150398953057, 0.042764441910239454, -0.10248758003086067, -0.19707537035760414, -0.22819692229323785, -0.19164010176721963, -0.09235272865824373, 0.04103072738325614, 0.21881198006962443, 0.4017172947026042, 0.5649912587939597, 0.6865354710630653, 0.7498994751216701, 0.7465072605706373, 0.6768179804686005, 0.5502637901960779, 0.5376771952224149, 0.35413937586070005, 0.17820859458768176, 0.033696304179233416, -0.059838387914753766, -0.08973597730407057, -0.051949978862049995, 0.04840540738138793, 0.19774750116882256, 0.23403275498257908, 0.4168314758556434, 0.579561262210944, 0.7001973448881349, 0.7624121399998328, 0.7577851398684647, 0.6869426032031121, 0.5594727856827364, 0.39262818828200036, 0.29927369113879176, 0.12368354721403979, -0.02008602216519706, -0.11257641698278792, -0.14126943286265592, -0.10228157416146211, -0.0008896826835005367, 0.14918326742273233, 0.3276255395252489, 0.26391100211263263, 0.4260782409179371, 0.5457994376965125, 0.6068708216507607, 0.6010265989112247, 0.5290577245377912, 0.40070486757400914, 0.23334004709249104, 0.04961537875993127, -0.08893982545052942, -0.23194491375067716, -0.3233807243982867, -0.35087177796993835, -0.3106972178148084, -0.20829444767626118, -0.05752322246487809, 0.12121021508783543, 0.3037150572074915, 0.1831634219959016, 0.3019453149069012, 0.36185981927362415, 0.35479771600664034, 0.28171475552269387, 0.1525023388692866, -0.015351218979593795, -0.19912766114854108, -0.3739536322085983 };
    private static readonly double[] SnConvExpected = { 0.09975925349276175, 0.049267054425444025, 0.06875551257790413, 0.14181858183338658, 0.14582307306819414, 0.19877615456630038, 0.28888752269607043, 0.3120652228961872, 0.3532665169822896, 0.4522062320549045, 0.4462974955957352, 0.3441692801443219, 0.2731412141888727, 0.25944188930905493, 0.20424007995513677, 0.16518891298177393, -0.06916756685949892, -0.13607272871551512, -0.13741197847309075, -0.0676815962336492, -0.07690586140224731, -0.059778338247840346, 0.02747729324425327, 0.08529697327700163, 0.13572275499758812, 0.2435302578457496, 0.26766558866961626, 0.18608400379445117, 0.11867550373369089, 0.1324351086602149, 0.0873987752640692, 0.028728235255918028, -0.22825288443859107, -0.30218306651694293, -0.32416210445672833, -0.2675487787114732, -0.28870747755534404, -0.3098087982194345, -0.2376523661161027, -0.15330379977437414, -0.10072913310113535, 0.0008189144685977747, 0.0516117114028998, 0.002024053725566591, -0.052306310884736196, -0.013018484892461449, -0.04156997175323324, -0.11162740101384024 };
    private static readonly double[] SnDeconvExpected = { 0.2328105376162708, 0.2524025918712772, 0.24926230740937474, 0.2414578242696987, 0.23126555263502582, 0.21480726144680357, 0.24298629763149487, 0.26667383885126666, 0.2453819507199409, 0.24834966370826245, 0.22514429273685388, 0.21309085648441345, 0.1916200730179933, 0.16712394952076698, 0.1480681660587944, 0.15677771979386945, 0.144735167347935, 0.1776309161969189, 0.2119473208016672, 0.19934494755463728, 0.1815687219599849, 0.1752969649838939, 0.1641285582486089, 0.18396648288230869, 0.18266367332897626, 0.15815316890494607, 0.1638569797897509, 0.16968868715825955, 0.18372374333290364, 0.20336291376414348, 0.18036051130983713, 0.15922277036177857, 0.1767435973561203, 0.17522693073030965, 0.19377796517986956, 0.20552048979733017, 0.37898929304519224, 0.3997701653247671, 0.40225287030179663, 0.3971948783666781, 0.39116150443223296, 0.37109452158836803, 0.39834708287119613, 0.4299939800568948, 0.41619991905882614, 0.41596313993061146, 0.3978167411828561, 0.3744250178765321, 0.3550152849834501, 0.3413592525054024, 0.3165675256012757, 0.3254858988237924, 0.3063405059483173, 0.33172672540244985, 0.3715237877847658, 0.3680793079176015, 0.3488529798619857, 0.3407071680606254, 0.3248994118124774, 0.3370792159212915, 0.3358604874676054, 0.30924603166801234, 0.30805210730143795, 0.3110775080287165, 0.3197590710938571, 0.3445585990152349, 0.3258899474732266, 0.2985656333803692, 0.30934573955397365, 0.31144976878358643, 0.3253893525149449, 0.3464025350982238 };
    private static readonly double[] U0Expected = { -0.3958043981242807, -0.5897743933405847, -0.7039211911749931 };
    private static readonly double[] U1Expected = { 0.7134126333410284, 0.7007441862687263 };
    private static readonly double[] CbnExpected = { 0.378395908798, -0.4367272782718467, -1.0443415654557535, -1.3622092094308669, -0.9718054886534089, -0.5370126938388556, 0.25498205577524113, 1.296985986243956, -0.8041652133752117, -0.1328409465272302, 0.41916831750571226, 0.7771507144292716, 0.5137386546803104, 0.22643104816180676, -0.5420030878180937, -1.6875597978420047, 1.8808106527712947, 0.7182142169984245, -0.3176337470106052, -1.0865360767096313, -1.1136277270050938, -1.0787327073354485, -0.49897344365375806, 0.5471823674743038, -1.847565005429182, -0.9408093084639457, -0.07317000196876286, 0.6379220042022515, 0.3155734747619257, 0.588176249378654, 0.2257575115266135, -0.722631062809068 };
    private static readonly double[] ProjUncondExpected = { -1.4968997034833542, -0.5331982001499289 };
    private static readonly double[] ProjCondExpected = { -1.5709037828371464, -0.41655626418238184 };
}
