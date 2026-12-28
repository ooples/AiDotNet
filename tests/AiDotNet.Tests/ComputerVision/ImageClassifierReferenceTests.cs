using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.LossFunctions;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// MobileNetV2, MobileNetV3, VGG and the Vision Transformer against reference networks in PyTorch 2.16 (CPU, double
/// precision): the same weights give the same outputs, loss, gradients and weights after one step of the default optimizer.
/// </summary>
/// <remarks>
/// The reference networks were written for these tests after torchvision's layers and parameter names, and have the
/// published parameter counts. torchvision itself was not run. Every weight and picture is a hash of its name and position
/// (<see cref="Hash"/>), so both sides can make them, and only the results are stored. The hard sigmoid is written as
/// relu6(x + 3) / 6 there, because <c>torch.nn.functional.hardsigmoid</c> backpropagates 1/6 in single precision.
/// </remarks>
public class ImageClassifierReferenceTests
{
    private const int Rows = 3, Classes = 5;
    private static readonly int[] Labels = { 1, 4, 0 };

    [Fact(Timeout = 300000)]
    public async Task MobileNetV2_MatchesReference()
    {
        await Task.Yield();
        AssertMatchesReference(
            () => new MobileNetV2Network<double>(new MobileNetV2Options { NumClasses = 5, InputHeight = 72, InputWidth = 72, DropoutRate = 0 }),
            parameters: 2230277, loss: 1.461323227776111, gradients: -9.419045499875097,
            eval: new[]
            {
                -1.6977157149319066, -0.5598547267491834, 1.9243003695911458, -7.321211164566298, -2.767166228069759,
                -1.4061502831213868, -0.858182591611431, 1.7599288669610647, -6.993641065290538, -3.2086362478512065,
                -0.9442356733599201, -1.3585335895255677, 1.565744650643162, -6.341493201087999, -3.2680422749955342,
            },
            afterStep: new[]
            {
                -2.408453488495958, -1.3830465815006618, 1.7921384457919276, -6.142991851659693, -2.7425688441189005,
                -0.9373313455054664, -1.623409960328556, 1.719304639594287, -6.676416295786305, -3.085882605150064,
                -1.8708776060048746, -1.8445682200987057, 1.666941079655321, -5.793976217433096, -3.37378597593189,
            });
    }

    [Fact(Timeout = 300000)]
    public async Task MobileNetV2_Width035_MatchesReference()
    {
        await Task.Yield();
        AssertMatchesReference(
            () => new MobileNetV2Network<double>(new MobileNetV2Options
            {
                WidthMultiplier = MobileNetV2WidthMultiplier.Alpha035, NumClasses = 5, InputHeight = 72, InputWidth = 72, DropoutRate = 0
            }),
            parameters: 402533, loss: 1.6542742764045137, gradients: 1.946123380497721,
            eval: new[]
            {
                -0.2722855099062903, 0.7940643890618317, -1.446481907799293, -1.6914989719556541, -1.998802957804061,
                -0.4254977022253368, 1.029011245475607, -1.3776186135450716, -1.7300951377290172, -1.8114382430376714,
                -0.23249906806412984, 0.8140606353814814, -1.8688653137352524, -1.5613810222264286, -1.8624862323724583,
            },
            afterStep: new[]
            {
                -0.34489821844932594, 0.4279820910769075, -1.713328846194346, -1.4045381775070136, -1.9187551387011537,
                -0.7527045726885324, 1.260350901686178, -1.50807321079306, -1.1345760495483772, -1.5358841068020541,
                -0.16026936899217872, 1.2339730979261252, -1.1193282815496084, -2.180959994326159, -1.7005804938480291,
            });
    }

    [Fact(Timeout = 300000)]
    public async Task MobileNetV3Small_MatchesReference()
    {
        await Task.Yield();
        AssertMatchesReference(
            () => new MobileNetV3Network<double>(new MobileNetV3Options
            {
                Variant = MobileNetV3Variant.Small, NumClasses = 5, InputHeight = 72, InputWidth = 72, DropoutRate = 0
            }),
            parameters: 1522981, loss: 1.7527245473171689, gradients: 19.488771711938497,
            eval: new[]
            {
                0.1074975524398992, 0.15043741149910395, 0.1956080605458541, -0.26991589244713593, 0.0614995767684505,
                0.10810321563210594, 0.1488957445825846, 0.19535340422313358, -0.26934269240716663, 0.061478307480684696,
                0.10752286238597944, 0.15129623900599296, 0.1958676137974068, -0.2701547896760497, 0.06212552805178327,
            },
            afterStep: new[]
            {
                0.1059606221352788, 0.15228906670462483, 0.19512535208748588, -0.2679350867217981, 0.06207632107191567,
                0.10647760698978861, 0.15074389031621013, 0.1948768166073487, -0.267351237509296, 0.06204789961055119,
                0.10591540575248241, 0.15314492237029087, 0.19538166381656205, -0.2682275861100389, 0.06267404183844952,
            });
    }

    /// <summary>Pictures of at most 64 pixels keep their size in the first convolution; the reference has the same stride there.</summary>
    [Fact(Timeout = 300000)]
    public async Task MobileNetV3Large_SmallGrayPictures_MatchesReference()
    {
        await Task.Yield();
        AssertMatchesReference(
            () => new MobileNetV3Network<double>(new MobileNetV3Options
            {
                NumClasses = 5, InputHeight = 32, InputWidth = 32, InputChannels = 1, DropoutRate = 0
            }),
            parameters: 4208149, loss: 1.6272419569283774, gradients: 5.5298635253734005,
            eval: new[]
            {
                0.05114919091897, 0.027106691454278117, 0.09298249132727499, 0.09634205655630214, -0.01999182223553944,
                0.050338494861457396, 0.030228701135463526, 0.09359060348536602, 0.09336591440592011, -0.01821571436767598,
                0.05394283246564155, 0.03074542619831165, 0.09033345061457007, 0.09181093900268279, -0.018738106528435022,
            },
            afterStep: new[]
            {
                0.05128741603718061, 0.026593117316786263, 0.09014182667168673, 0.09282434755692573, -0.01696518934287876,
                0.05046336369622626, 0.029476191490866638, 0.09104737166414226, 0.08951771133252565, -0.015423072648363359,
                0.0539588754940038, 0.029991427031808945, 0.08776038271464927, 0.08847794414645604, -0.015856611298628892,
            });
    }

    [Fact(Timeout = 300000)]
    public async Task Vgg11WithBatchNorm_MatchesReference()
    {
        await Task.Yield();
        AssertMatchesReference(
            () => new VGGNetwork<double>(new VGGOptions { Variant = VGGVariant.VGG11_BN, NumClasses = 5, InputHeight = 32, InputWidth = 32, DropoutRate = 0 }),
            parameters: 28129029, loss: 1.4883784049859636, gradients: -5.652954512062156,
            eval: new[]
            {
            0.39859539758315476, 0.6293205244725877, 0.3255534292851203, 0.40381828954631843, 0.38728069770773565,
            0.41374462419650343, 0.565186074407596, 0.3611906519658854, 0.3850227574601242, 0.3426749432667112,
            0.4125295355002919, 0.6241702934443712, 0.38881668382403334, 0.3772781322329776, 0.34480938501797254,
            },
            afterStep: new[]
            {
            0.2894885049569066, 0.6611291872890458, 0.20130947293226037, 0.19854205101135403, 0.24235077701226101,
            0.30960564902699017, 0.6046607598241286, 0.20202678398568852, 0.09261994002563892, 0.19535661107929578,
            0.3037707233193886, 0.6613022219514063, 0.26491532491416825, 0.12344702542124669, 0.2711530335471174,
            });
    }

    [Fact(Timeout = 300000)]
    public async Task Vgg11_MatchesReference()
    {
        await Task.Yield();
        AssertMatchesReference(
            () => new VGGNetwork<double>(new VGGOptions { Variant = VGGVariant.VGG11, NumClasses = 5, InputHeight = 32, InputWidth = 32, DropoutRate = 0 }),
            parameters: 28123525, loss: 1.6020071501445916, gradients: 2.0721871522016633,
            eval: new[]
            {
            -0.2091362992887844, 0.2021237952696497, 0.215012244419195, -0.09002286899820605, 0.4539077304330208,
            -0.18372520072965298, 0.20518529637221694, 0.20141629605387806, -0.0504706206816318, 0.4314058932730097,
            -0.18960059228927162, 0.16318037512086994, 0.2069431840388753, -0.09639372951926306, 0.46013813838040596,
            },
            afterStep: new[]
            {
            -0.19190166641707487, 0.21540184580030625, 0.19444363097899797, -0.10397177435137891, 0.45946438534847384,
            -0.16545713803027287, 0.21373905476648997, 0.17909338477467157, -0.06481253479624162, 0.44129892934123033,
            -0.1668339822010921, 0.17215061802716067, 0.18468500262494814, -0.11066617628890443, 0.46611758422419697,
            });
    }

    /// <summary>The reference also has a bias on the key projections (32 per block), which cancels in the softmax.</summary>
    [Fact(Timeout = 120000)]
    public async Task VisionTransformer_MatchesReference()
    {
        await Task.Yield();
        AssertMatchesReference(
            () => new VisionTransformer<double>(new VisionTransformerOptions
            {
                ImageHeight = 32, ImageWidth = 32, PatchSize = 8, HiddenDim = 32, NumLayers = 2, NumHeads = 4, MlpDim = 64,
                NumClasses = 5, DropoutRate = 0
            }),
            parameters: 24069 - 2 * 32, loss: 2.772686071323701, gradients: -7.980631764289661,
            eval: new[]
            {
                -1.7127659374768271, 0.12267077240477234, -0.2900025414767492, -0.8611697042141819, 1.9920980466609688,
                -0.634526257376856, -1.0527849455525737, 2.041056252061388, -1.4307037940505507, -0.0753423879440985,
                -2.8177890103332235, -1.3037160713634786, 0.2639934252017159, -1.679861855306837, -0.14619602490252426,
            },
            afterStep: new[]
            {
                -1.282661303120793, 1.6083711195242048, -1.2863103416875443, -2.6298267030323923, -1.003361926201263,
                -0.9615761540176126, -1.3926395614486955, 1.9829634779594907, -1.143971156768751, 0.8355801481051154,
                -2.3728113798698742, -1.374476390104593, 0.08155130171852587, -1.7374631063380666, -0.47871446694503994,
            });
    }

    /// <summary>The paper's rate belongs to the paper's batch; a network stepped by hand gets it scaled to the batch it sees.</summary>
    [Fact(Timeout = 120000)]
    public async Task HandSteppedTraining_ScalesThePaperRateToTheBatch()
    {
        await Task.Yield();
        var net = new MobileNetV2Network<double>(new MobileNetV2Options { NumClasses = Classes, InputHeight = 32, InputWidth = 32 });
        var optimizer = (GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>>)net.ResolveTrainingOptimizer();
        Assert.Equal(0.045, optimizer.GetCurrentLearningRate(), 12);
        net.Train(Pictures(3, 32), OneHot());
        Assert.Equal(0.045 * Rows / 96, optimizer.GetCurrentLearningRate(), 12);

        // A rate the caller chose stays.
        var own = new MobileNetV2Network<double>(new MobileNetV2Options { NumClasses = Classes, InputHeight = 32, InputWidth = 32 });
        optimizer = (GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>>)own.ResolveTrainingOptimizer();
        optimizer.SetLearningRateScheduler(new AiDotNet.LearningRateSchedulers.ConstantLRScheduler(0.002));
        own.Train(Pictures(3, 32), OneHot());
        Assert.Equal(0.002, optimizer.GetCurrentLearningRate(), 12);
    }

    /// <summary>The published parameter counts; the paper gives 4.0M and 2.0M for MobileNetV3 at 0.75.</summary>
    [Theory(Timeout = 120000)]
    [InlineData(MobileNetV3Variant.Large, MobileNetV3WidthMultiplier.Alpha100, 5483032)]
    [InlineData(MobileNetV3Variant.Small, MobileNetV3WidthMultiplier.Alpha100, 2542856)]
    [InlineData(MobileNetV3Variant.Large, MobileNetV3WidthMultiplier.Alpha075, 3993528)]
    [InlineData(MobileNetV3Variant.Small, MobileNetV3WidthMultiplier.Alpha075, 2041872)]
    public async Task MobileNetV3_ParameterCounts(MobileNetV3Variant variant, MobileNetV3WidthMultiplier width, long expected)
    {
        await Task.Yield();
        AssertParameters(expected, new MobileNetV3Network<float>(new MobileNetV3Options
        {
            Variant = variant, WidthMultiplier = width, InputHeight = 72, InputWidth = 72
        }));
    }

    /// <summary>Alpha125 is this library's own width between the published ones, by the same rule.</summary>
    [Theory(Timeout = 120000)]
    [InlineData(MobileNetV2WidthMultiplier.Alpha035, 1677128)]
    [InlineData(MobileNetV2WidthMultiplier.Alpha050, 1968680)]
    [InlineData(MobileNetV2WidthMultiplier.Alpha075, 2636424)]
    [InlineData(MobileNetV2WidthMultiplier.Alpha100, 3504872)]
    [InlineData(MobileNetV2WidthMultiplier.Alpha130, 5386792)]
    [InlineData(MobileNetV2WidthMultiplier.Alpha140, 6108776)]
    public async Task MobileNetV2_ParameterCounts(MobileNetV2WidthMultiplier width, long expected)
    {
        await Task.Yield();
        AssertParameters(expected, new MobileNetV2Network<float>(new MobileNetV2Options { WidthMultiplier = width, InputHeight = 32, InputWidth = 32 }));
    }

    private static void AssertParameters(long expected, NeuralNetworkBase<float> net)
    {
        // The head takes its input width from the first picture.
        var shape = net.Architecture.GetInputShape();
        net.Predict(new Tensor<float>(new[] { 1, shape[0], shape[1], shape[2] }));
        Assert.Equal(expected, TapeTrainingStep<float>.CollectParameters(net.Layers.ToList()).Sum(p => (long)p.Length));
    }

    /// <summary>
    /// The steps until batch normalization's running statistics have forgotten their start; the builder's early stopping
    /// waits for them. Without that, MobileNetV3 trained through the builder returned its first epoch, at chance.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task RunningStatistics_SettleByTheirOwnDecay()
    {
        await Task.Yield();
        long Steps(NeuralNetworkBase<float> net) => ((AiDotNet.Interfaces.IOwnTrainingSetup<float>)net).StatisticsSettlingSteps;
        Assert.Equal(459, Steps(new MobileNetV3Network<float>(new MobileNetV3Options { Variant = MobileNetV3Variant.Small, InputHeight = 32, InputWidth = 32 })));
        Assert.Equal(459, Steps(new EfficientNetNetwork<float>(new EfficientNetOptions())));
        Assert.Equal(44, Steps(new ResNetNetwork<float>(new ResNetOptions { Variant = ResNetVariant.ResNet18, InputHeight = 32, InputWidth = 32 })));
        Assert.Equal(0, Steps(new VGGNetwork<float>(new VGGOptions { Variant = VGGVariant.VGG11, NumClasses = Classes, InputHeight = 32, InputWidth = 32 })));
    }

    /// <summary>The default recipe, at the rate of its batch, memorizes 32 pictures of noise.</summary>
    [Theory(Timeout = 300000)]
    [InlineData("MobileNetV2")]
    [InlineData("MobileNetV3")]
    public async Task DefaultRecipe_MemorizesABatch(string model)
    {
        await Task.Yield();
        const int Batch = 32, Side = 32;
        NeuralNetworkBase<float> net = model == "MobileNetV2"
            ? new MobileNetV2Network<float>(new MobileNetV2Options
                { WidthMultiplier = MobileNetV2WidthMultiplier.Alpha035, NumClasses = Classes, InputHeight = Side, InputWidth = Side, Seed = 1 })
            : new MobileNetV3Network<float>(new MobileNetV3Options
                { Variant = MobileNetV3Variant.Small, NumClasses = Classes, InputHeight = Side, InputWidth = Side, Seed = 1 });
        var x = new Tensor<float>(new[] { Batch, 3, Side, Side },
            new Vector<float>(Hash("batch", Batch * 3 * Side * Side).Select(v => (float)v).ToArray()));
        var y = new Tensor<float>(new[] { Batch, Classes });
        for (int row = 0; row < Batch; row++) y[row, row % Classes] = 1;

        double last = 0;
        for (int step = 0; step < 100; step++)
        {
            net.Train(x, y);
            if (step >= 90) last += Convert.ToDouble(net.GetLastLoss()) / 10;
        }

        // Guessing among five classes costs ln 5 = 1.61.
        Assert.True(last < 0.4, $"the mean loss of the last ten steps is {last:F3}");
    }

    /// <summary>The rows left over at the end of an epoch step at the rate of their own number, and the rate returns.</summary>
    [Fact(Timeout = 120000)]
    public async Task ASmallerBatch_StepsAtItsOwnRate()
    {
        await Task.Yield();
        var net = new MobileNetV2Network<double>(new MobileNetV2Options
        {
            WidthMultiplier = MobileNetV2WidthMultiplier.Alpha035, NumClasses = Classes, InputHeight = 32, InputWidth = 32
        });
        net.Train(Pictures(3, 32), OneHot());
        var optimizer = (GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>>)net.ResolveTrainingOptimizer();
        double full = 0.045 * Rows / 96;
        Assert.Equal(full, optimizer.GetCurrentLearningRate(), 12);
        Assert.Null(optimizer.UseRateForBatch(Rows));
        var restore = optimizer.UseRateForBatch(1);
        Assert.Equal(full / Rows, optimizer.GetCurrentLearningRate(), 12);
        restore!();
        Assert.Equal(full, optimizer.GetCurrentLearningRate(), 12);

        // A rate the caller sets is the caller's for every batch.
        optimizer.SetLearningRateScheduler(new AiDotNet.LearningRateSchedulers.ConstantLRScheduler(0.002));
        Assert.Null(optimizer.UseRateForBatch(1));
    }

    /// <summary>Training in parts takes the rate of the whole batch, as <c>Train</c> does, also when it is called directly.</summary>
    [Fact(Timeout = 120000)]
    public async Task AccumulatedTraining_FitsTheRateToTheWholeBatch()
    {
        await Task.Yield();
        var net = SmallV2();
        net.TrainWithGradientAccumulation(Pictures(3, 32), OneHot(), 2);
        Assert.Equal(0.045 * Rows / 96, StepOptimizer(net).GetCurrentLearningRate(), 12);
    }

    /// <summary>A restored optimizer still knows the batch its rate was fitted to.</summary>
    [Fact(Timeout = 120000)]
    public async Task RestoredOptimizer_GivesASmallerBatchTheSameRate()
    {
        await Task.Yield();
        var net = SmallV2();
        net.Train(Pictures(3, 32), OneHot());
        var trained = StepOptimizer(net);
        var restored = StepOptimizer(SmallV2());
        restored.Deserialize(trained.Serialize());

        double full = 0.045 * Rows / 96;
        Assert.Equal(full, restored.GetCurrentLearningRate(), 12);
        restored.FitRecipeRateToBatch(1);
        Assert.Equal(full, restored.GetCurrentLearningRate(), 12);
        foreach (var optimizer in new[] { trained, restored })
        {
            optimizer.BeginTrainingRun(400, 100);
            Assert.NotNull(optimizer.UseRateForBatch(1));
            Assert.Equal(full / Rows, optimizer.GetCurrentLearningRate(), 12);
        }
    }

    /// <summary>A copied block keeps the biases, batch norms and gate of its network, and so its answers.</summary>
    [Theory(Timeout = 120000)]
    [InlineData(1)]
    [InlineData(2)]
    public async Task CopiedBlock_AnswersLikeTheOriginal(int network)
    {
        await Task.Yield();
        var block = new InvertedResidualBlock<double>(16, useSE: network == 2) { Reference = (InvertedResidualReference)network };
        block.SetTrainingMode(false);
        var x = new Tensor<double>(new[] { 2, 16, 8, 8 }, new Vector<double>(Hash("block", 2 * 16 * 64)));
        var expected = block.Forward(x).ToArray();
        var copy = (InvertedResidualBlock<double>)LayerCloning.Clone(block);
        copy.SetTrainingMode(false);
        Assert.Equal(block.ParameterCount, copy.ParameterCount);
        Assert.Equal(expected, copy.Forward(x).ToArray());

        var gate = SqueezeAndExcitationLayer<double>.ForMobileNetV3(16, 8);
        var pooled = new Tensor<double>(new[] { 2, 8, 8, 16 }, new Vector<double>(Hash("gate", 2 * 16 * 64).Select(v => 3 * v).ToArray()));
        Assert.Equal(gate.Forward(pooled).ToArray(), LayerCloning.Clone(gate).Forward(pooled).ToArray());
    }

    /// <summary>PyTorch 2.16: <c>_calculate_fan_in_and_fan_out</c> gives 512 · 9 for a depthwise 3x3 convolution of 512.</summary>
    [Fact(Timeout = 120000)]
    public async Task DepthwiseConvolution_StartsWithPyTorchsSpread()
    {
        await Task.Yield();
        var conv = new ConvolutionalLayer<double>(512, 3, 1, 1, new AiDotNet.ActivationFunctions.IdentityActivation<double>(), groups: 512);
        conv.ResolveFromShape(new[] { 512, 8, 8 });
        MobileNetInitialization.Convolution(conv, new Random(1));
        double std = Math.Sqrt(conv.GetFilters().ToArray().Average(w => w * w));
        Assert.InRange(std, 0.95 * Math.Sqrt(2.0 / (512 * 9)), 1.05 * Math.Sqrt(2.0 / (512 * 9)));
    }

    /// <summary>An explicit seed of the architecture outranks the one in the options, and no first weight passes ±2.</summary>
    [Fact(Timeout = 120000)]
    public async Task VisionTransformer_StartsFromTheArchitecturesSeed()
    {
        await Task.Yield();
        VisionTransformer<double> Create(int? architectureSeed, int? optionsSeed) => new(
            new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
                inputHeight: 8, inputWidth: 8, inputDepth: 1, outputSize: Classes) { RandomSeed = architectureSeed },
            options: new VisionTransformerOptions
            {
                ImageHeight = 8, ImageWidth = 8, InputChannels = 1, PatchSize = 1, HiddenDim = 32, NumLayers = 1, NumHeads = 4,
                MlpDim = 64, NumClasses = Classes, Seed = optionsSeed
            });

        var first = Create(5, 1).GetParameters().ToArray();
        Assert.Equal(first, Create(5, 2).GetParameters().ToArray());
        Assert.NotEqual(first, Create(6, 1).GetParameters().ToArray());
        // One pixel, one channel: the spread is 1, so one weight in 22 would pass 2 without drawing again. Cut there, a normal
        // distribution keeps a spread of 0.88. The patch layer shows its weights once it has seen an image.
        var weights = new List<double>();
        for (int seed = 1; seed <= 20; seed++)
        {
            var network = Create(seed, null);
            network.Predict(new Tensor<double>(new[] { 1, 1, 8, 8 }));
            weights.AddRange(network.Layers[0].GetParameters().ToArray().Take(32));
        }
        Assert.All(weights, w => Assert.InRange(w, -2.0, 2.0));
        Assert.InRange(Math.Sqrt(weights.Average(w => w * w)), 0.80, 0.96);
    }

    [PaperOptimizer(OptimizerKind.Adam, LearningRate = 0.001, Variant = "own", Source = "test")]
    private sealed class AdamEfficientNet : EfficientNetNetwork<double>, AiDotNet.Interfaces.IPaperOptimizerVariant
    {
        public AdamEfficientNet() : base(new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional,
            NeuralNetworkTaskType.MultiClassClassification, inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: Classes),
            options: new EfficientNetOptions { NumClasses = Classes, CustomInputHeight = 32 })
        {
        }

        public string PaperOptimizerVariant => "own";
    }

    [Fact(Timeout = 120000)]
    public async Task DerivedNetwork_KeepsItsOwnRecipe()
    {
        await Task.Yield();
        Assert.IsType<AdamOptimizer<double, Tensor<double>, Tensor<double>>>(new AdamEfficientNet().ResolveTrainingOptimizer());
    }

    private static MobileNetV2Network<double> SmallV2() => new(new MobileNetV2Options
    {
        WidthMultiplier = MobileNetV2WidthMultiplier.Alpha035, NumClasses = Classes, InputHeight = 32, InputWidth = 32
    });

    private static GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>> StepOptimizer(NeuralNetworkBase<double> net)
        => (GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>>)net.ResolveTrainingOptimizer();

    [Fact(Timeout = 120000)]
    public async Task VisionTransformer_HeadStartsAtZero()
    {
        await Task.Yield();
        var net = new VisionTransformer<double>(new VisionTransformerOptions
        {
            ImageHeight = 32, ImageWidth = 32, PatchSize = 8, HiddenDim = 32, NumLayers = 1, NumHeads = 4, MlpDim = 64, NumClasses = Classes
        });
        Assert.All(net.Layers[net.Layers.Count - 1].GetParameters().ToArray(), w => Assert.Equal(0.0, w));
    }

    /// <summary>A file from before the layers matched the papers is refused, and the network keeps its weights.</summary>
    [Theory(Timeout = 120000)]
    [InlineData("MobileNetV2")]
    [InlineData("MobileNetV3")]
    [InlineData("VisionTransformer")]
    public async Task FilesOfEarlierLayers_AreRefused(string model)
    {
        await Task.Yield();
        NeuralNetworkBase<double> net = model switch
        {
            "MobileNetV2" => new MobileNetV2Network<double>(new MobileNetV2Options { NumClasses = Classes, InputHeight = 32, InputWidth = 32 }),
            "MobileNetV3" => new MobileNetV3Network<double>(new MobileNetV3Options { Variant = MobileNetV3Variant.Small, NumClasses = Classes, InputHeight = 32, InputWidth = 32 }),
            _ => new VisionTransformer<double>(new VisionTransformerOptions
            {
                ImageHeight = 32, ImageWidth = 32, PatchSize = 8, HiddenDim = 32, NumLayers = 1, NumHeads = 4, MlpDim = 64, NumClasses = Classes
            }),
        };
        net.Predict(Pictures(3, 32));
        var weights = net.GetParameters().ToArray();

        // Earlier releases wrote no layout entry: the declared-state block at the end is absent or empty.
        var current = net.Serialize();
        int block = BitConverter.ToInt32(current, current.Length - 8);
        var inner = current.Take(current.Length - 8 - block).ToArray();
        var empty = inner.Concat(BitConverter.GetBytes(0)).Concat(BitConverter.GetBytes(4)).Concat(current.Skip(current.Length - 4)).ToArray();
        foreach (var earlier in new[] { inner, empty })
        {
            var error = Assert.Throws<System.IO.InvalidDataException>(() => net.Deserialize(earlier));
            Assert.Contains("Train the model again and save it", error.Message);
            Assert.Equal(weights, net.GetParameters().ToArray());
        }
        net.Deserialize(current);
        Assert.Equal(weights, net.GetParameters().ToArray());
    }

    /// <summary>A frozen backbone keeps its batch-norm statistics too, also when the step runs as a compiled plan.</summary>
    [Fact(Timeout = 120000)]
    public async Task FrozenBackbone_TrainsOnlyTheHead()
    {
        await Task.Yield();
        var net = new ResNetNetwork<double>(new ResNetOptions
        {
            Variant = ResNetVariant.ResNet18, NumClasses = Classes, InputHeight = 32, InputWidth = 32, FreezeBackbone = true
        });
        var before = net.GetParameters().ToArray();
        for (int step = 0; step < 2; step++) net.Train(Pictures(3, 32), OneHot());
        var after = net.GetParameters().ToArray();
        int head = 512 * Classes + Classes, body = before.Length - head;
        Assert.Equal(before.Take(body), after.Take(body));
        Assert.NotEqual(before.Skip(body), after.Skip(body));
    }

    [Theory]
    [InlineData(32, 0.35, 16)]
    [InlineData(16, 0.35, 8)]
    [InlineData(24, 0.75, 24)]
    [InlineData(32, 1.4, 48)]
    [InlineData(1280, 1.3, 1664)]
    public void Widths_AreMultiplesOfEight_AndLoseAtMostATenth(int channels, double alpha, int expected)
        => Assert.Equal(expected, AiDotNet.Helpers.LayerHelper<double>.MakeDivisibleChannels(channels, alpha));

    private static void AssertMatchesReference(Func<NeuralNetworkBase<double>> create, long parameters, double loss, double gradients,
        double[] eval, double[] afterStep)
    {
        var net = create();
        int channels = net.Architecture.GetInputShape()[0], side = net.Architecture.GetInputShape()[1];
        var x = Pictures(channels, side);
        Load(net, Weight);
        // The Vision Transformer answers with probabilities, the others with logits.
        Func<double[], double[]> answers = net is VisionTransformer<double> ? Softmax : logits => logits;
        Assert.Equal(parameters, Trainable(net).Sum(p => (long)p.Length));

        net.SetTrainingMode(false);
        AssertClose(answers(eval), net.Predict(x), 1e-11, "eval");

        var trained = Trainable(net);
        net.SetTrainingMode(true);
        using (var tape = new GradientTape<double>())
        {
            var output = net.ForwardForTraining(x);
            var actual = ((LossFunctionBase<double>)net.DefaultLossFunction).ComputeTapeLoss(output, OneHot());
            Assert.Equal(loss, actual[0], 11);
            var computed = tape.ComputeGradients(actual, sources: trained);

            // One number over every parameter: each gradient's direction against a direction made from its name.
            var other = create();
            Load(other, (name, shape) => Hash("d" + name, Count(shape)));
            double total = 0;
            foreach (var (gradient, direction) in trained.Zip(Trainable(other), (p, d) => (computed[p], d)))
            {
                double dot = 0, square = 0;
                for (int i = 0; i < gradient.Length; i++)
                {
                    dot += gradient[i] * direction[i];
                    square += gradient[i] * gradient[i];
                }
                if (square > 1e-12) total += dot / Math.Sqrt(square);
            }
            Assert.True(Math.Abs(gradients - total) < 1e-8, $"gradients: {gradients:R} vs {total:R}");
        }

        var stepped = create();
        Load(stepped, Weight);
        stepped.Train(x, OneHot());
        stepped.SetTrainingMode(false);
        var after = stepped.Predict(x);
        AssertClose(answers(afterStep), after, 1e-9, "after one step");

        // A row alone, a copy and a saved file answer the same.
        var alone = stepped.Predict(new Tensor<double>(new[] { 1, channels, side, side }, new Vector<double>(x.ToArray().Take(channels * side * side).ToArray())));
        for (int k = 0; k < Classes; k++) Assert.Equal(after[0, k], alone[0, k], 12);
        AssertClose(after.ToArray(), stepped.Clone().Predict(x), 1e-14, "clone");
        var loaded = create();
        loaded.Deserialize(stepped.Serialize());
        AssertClose(after.ToArray(), loaded.Predict(x), 1e-14, "loaded");
    }

    private static IReadOnlyList<Tensor<double>> Trainable(NeuralNetworkBase<double> net)
    {
        // The Vision Transformer has a class token and positions besides its layers.
        if (net is not VisionTransformer<double>) return TapeTrainingStep<double>.CollectParameters(net.Layers.ToList());
        net.Predict(Pictures(3, 32));
        return net.CollectModelTrainableTensors();
    }

    private static double[] Softmax(double[] logits)
        => Enumerable.Range(0, Rows).SelectMany(r =>
        {
            var row = logits.Skip(r * Classes).Take(Classes).Select(Math.Exp).ToArray();
            return row.Select(v => v / row.Sum());
        }).ToArray();

    private static void Load(NeuralNetworkBase<double> net, Func<string, int[], double[]> values)
    {
        var source = TorchTensorSource.From(values);
        switch (net)
        {
            case MobileNetV2Network<double> v2: v2.LoadTorchWeights(source, classesMatch: true); break;
            case MobileNetV3Network<double> v3: v3.LoadTorchWeights(source); break;
            case VisionTransformer<double> vit: vit.LoadTorchWeights(source); break;
            case VGGNetwork<double> vgg: vgg.LoadTorchWeights(source); break;
            default: throw new ArgumentException(net.GetType().Name);
        }
    }

    // The reference's rule: batch-norm statistics and scales near 0 and 1, kernels and matrices of a usual size.
    private static double[] Weight(string name, int[] shape)
    {
        bool ends(string suffix) => name.EndsWith(suffix, StringComparison.Ordinal);
        double scale = 0.1, shift = 0;
        if (ends("running_var")) (scale, shift) = (0.2, 1);
        // Depthwise kernels have one input channel each and a fan-out of one channel.
        else if (shape.Length == 4) scale = Math.Sqrt(2.0 / ((shape[1] == 1 && shape[2] > 1 && !name.StartsWith("features.0", StringComparison.Ordinal) ? 1 : shape[0]) * shape[2] * shape[3]));
        else if (shape.Length == 2) scale = Math.Sqrt(2.0 / shape[1]);
        else if (ends("weight")) shift = 1;
        return Hash(name, Count(shape)).Select(u => shift + scale * u).ToArray();
    }

    /// <summary>Numbers of mean 0 and variance 1: SplitMix64 over the index and a checksum of the name.</summary>
    private static double[] Hash(string name, int count)
    {
        uint key = 0;
        foreach (byte c in Encoding.UTF8.GetBytes(name)) key = unchecked(key * 31 + c);
        var values = new double[count];
        for (int i = 0; i < count; i++)
        {
            ulong z = unchecked(((ulong)i + key * 1000003UL) * 0x9E3779B97F4A7C15UL);
            z = unchecked((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL);
            z = unchecked((z ^ (z >> 27)) * 0x94D049BB133111EBUL);
            z ^= z >> 31;
            values[i] = ((z >> 11) * (1.0 / (1UL << 53)) - 0.5) * Math.Sqrt(12.0);
        }
        return values;
    }

    private static int Count(int[] shape) => shape.Aggregate(1, (a, b) => a * b);

    private static Tensor<double> Pictures(int channels, int side)
        => new(new[] { Rows, channels, side, side }, new Vector<double>(Hash("x", Rows * channels * side * side)));

    private static Tensor<double> OneHot()
    {
        var target = new Tensor<double>(new[] { Rows, Classes });
        for (int r = 0; r < Rows; r++) target[r, Labels[r]] = 1;
        return target;
    }

    private static void AssertClose(double[] expected, Tensor<double> actual, double tolerance, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) < tolerance, $"{what}[{i}]: {expected[i]:R} vs {actual[i]:R}");
    }
}
