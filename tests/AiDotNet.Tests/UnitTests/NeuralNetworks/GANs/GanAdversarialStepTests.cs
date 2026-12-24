using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks.GANs;

/// <summary>
/// One adversarial step must train every network it claims to train (#2155).
/// </summary>
/// <remarks>
/// <para>
/// Several GANs computed their losses as detached scalars and then stepped their optimizers on gradients
/// no backward had produced -- the Backward calls had been commented out when manual backprop was
/// removed -- or scored the generator's output with <c>Predict</c>, whose NoGradScope detaches the
/// adversarial gradient. The losses still came back and looked like training, and a model-level
/// "parameters changed" check passes when any one network moves. So these tests hold each sub-network
/// separately to the claim that it learned.
/// </para>
/// <para>
/// Some checks are sharper than "it moved". Pix2Pix trains its generator with the L1 weight set to zero,
/// so only the adversarial gradient -- which has to cross the conditional discriminator's input
/// concatenation -- can move it. StyleGAN's mapping network sits behind the synthesis network, so it
/// moves only if the gradient crosses the style reshape and mixing between them. InfoGAN's Q network is
/// trained only through the generator's loss.
/// </para>
/// </remarks>
public class GanAdversarialStepTests
{
    private static NeuralNetworkArchitecture<double> Dense(
        NeuralNetworkTaskType task, int input, int hidden, int output, IActivationFunction<double> head)
        => new(
            inputType: InputType.OneDimensional,
            taskType: task,
            inputSize: input,
            outputSize: output,
            layers: new List<ILayer<double>>
            {
                new DenseLayer<double>(hidden, (IActivationFunction<double>)new LeakyReLUActivation<double>()),
                new DenseLayer<double>(output, head),
            });

    private static Tensor<double> Random(int rows, int columns, int seed)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var tensor = new Tensor<double>(new[] { rows, columns });
        for (int i = 0; i < tensor.Length; i++) tensor[i] = rng.NextDouble() * 2.0 - 1.0;
        return tensor;
    }

    private static Tensor<double> OneHot(int rows, int classes, int hot)
    {
        var tensor = new Tensor<double>(new[] { rows, classes });
        for (int r = 0; r < rows; r++) tensor[r, hot % classes] = 1.0;
        return tensor;
    }

    private static Vector<double> Snapshot(INeuralNetworkModel<double> network)
    {
        if (network is NeuralNetworkBase<double> concrete) concrete.MaterializeParameters();
        var parameters = network.GetParameters();
        var copy = new Vector<double>(parameters.Length);
        for (int i = 0; i < parameters.Length; i++) copy[i] = parameters[i];
        return copy;
    }

    private static void AssertTrained(string name, Vector<double> before, INeuralNetworkModel<double> network)
    {
        var after = network.GetParameters();
        Assert.Equal(before.Length, after.Length);

        double change = 0;
        for (int i = 0; i < after.Length; i++)
        {
            Assert.False(double.IsNaN(after[i]) || double.IsInfinity(after[i]),
                $"{name} parameter {i} is {after[i]} after one step.");
            change += Math.Abs(after[i] - before[i]);
        }

        Assert.True(change > 0,
            $"{name} did not change in an adversarial step that claims to train it: its optimizer stepped " +
            "on no gradient.");
    }

    [Fact(Timeout = 120000)]
    public async Task ACGAN_TrainStep_TrainsGeneratorAndDiscriminator()
    {
        await Task.Yield();
        var acgan = new ACGAN<double>(
            Dense(NeuralNetworkTaskType.Generative, 16, 32, 4, new TanhActivation<double>()),
            Dense(NeuralNetworkTaskType.Regression, 4, 32, 4, new IdentityActivation<double>()),
            numClasses: 3,
            inputType: InputType.OneDimensional);
        var generatorBefore = Snapshot(acgan.Generator);
        var discriminatorBefore = Snapshot(acgan.Discriminator);

        acgan.TrainStep(Random(4, 4, 11), acgan.CreateOneHotLabels(4, 1), Random(4, 13, 12), acgan.CreateOneHotLabels(4, 2));

        AssertTrained("ACGAN generator", generatorBefore, acgan.Generator);
        AssertTrained("ACGAN discriminator", discriminatorBefore, acgan.Discriminator);
    }

    [Fact(Timeout = 120000)]
    public async Task ACGAN_Train_AcceptsThePredictInput()
    {
        await Task.Yield();
        var acgan = new ACGAN<double>(
            Dense(NeuralNetworkTaskType.Generative, 16, 32, 4, new TanhActivation<double>()),
            Dense(NeuralNetworkTaskType.Regression, 4, 32, 4, new IdentityActivation<double>()),
            numClasses: 3,
            inputType: InputType.OneDimensional);
        var generatorBefore = Snapshot(acgan.Generator);

        // Train takes the same input Predict does: 13 noise values followed by the class conditioning.
        var input = Random(1, 16, 21);
        var sample = acgan.Predict(input);
        acgan.Train(input, Random(1, 4, 22));

        Assert.Equal(4, sample.Length);
        AssertTrained("ACGAN generator", generatorBefore, acgan.Generator);
    }

    [Fact(Timeout = 120000)]
    public async Task StyleGAN_TrainStep_TrainsMappingSynthesisAndDiscriminator()
    {
        await Task.Yield();
        var stylegan = new StyleGAN<double>(
            Dense(NeuralNetworkTaskType.Regression, 16, 16, 8, new IdentityActivation<double>()),
            // StyleGAN builds its own style-modulated synthesis network (Karras et al. 2019); its architecture
            // only sets the output size.
            new NeuralNetworkArchitecture<double>(inputType: InputType.OneDimensional,
                taskType: NeuralNetworkTaskType.Generative, inputSize: 8, outputSize: 4),
            Dense(NeuralNetworkTaskType.Regression, 4, 16, 1, new IdentityActivation<double>()),
            latentSize: 16,
            intermediateLatentSize: 8,
            inputType: InputType.OneDimensional);
        var mappingBefore = Snapshot(stylegan.MappingNetwork);
        var synthesisBefore = Snapshot(stylegan.SynthesisNetwork);
        var discriminatorBefore = Snapshot(stylegan.Discriminator);

        stylegan.TrainStep(Random(4, 4, 31), Random(4, 16, 32));

        AssertTrained("StyleGAN mapping network", mappingBefore, stylegan.MappingNetwork);
        AssertTrained("StyleGAN synthesis network", synthesisBefore, stylegan.SynthesisNetwork);
        AssertTrained("StyleGAN discriminator", discriminatorBefore, stylegan.Discriminator);
    }

    [Fact(Timeout = 120000)]
    public async Task Pix2Pix_TrainStep_TrainsTheGeneratorThroughTheDiscriminatorAlone()
    {
        await Task.Yield();
        var pix2pix = new Pix2Pix<double>(
            Dense(NeuralNetworkTaskType.Generative, 16, 32, 4, new TanhActivation<double>()),
            Dense(NeuralNetworkTaskType.Regression, 20, 32, 1, new IdentityActivation<double>()),
            InputType.OneDimensional,
            options: new AiDotNet.NeuralNetworks.Options.Pix2PixOptions { L1Lambda = 0.0 });
        var generatorBefore = Snapshot(pix2pix.Generator);
        var discriminatorBefore = Snapshot(pix2pix.Discriminator);

        pix2pix.TrainStep(Random(4, 16, 41), Random(4, 4, 42));

        AssertTrained("Pix2Pix generator (adversarial term only)", generatorBefore, pix2pix.Generator);
        AssertTrained("Pix2Pix discriminator", discriminatorBefore, pix2pix.Discriminator);
    }

    [Fact(Timeout = 120000)]
    public async Task WGAN_TrainStep_TrainsGeneratorThroughTheCritic()
    {
        await Task.Yield();
        var wgan = new WGAN<double>(
            generatorArchitecture: new NeuralNetworkArchitecture<double>(
                inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
                inputSize: 16, outputSize: 4),
            criticArchitecture: new NeuralNetworkArchitecture<double>(
                inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
                inputSize: 4, outputSize: 1),
            inputType: InputType.OneDimensional);
        var generatorBefore = Snapshot(wgan.Generator);
        var criticBefore = Snapshot(wgan.Critic);

        wgan.TrainStep(Random(4, 4, 51), Random(4, 16, 52));

        AssertTrained("WGAN generator", generatorBefore, wgan.Generator);
        AssertTrained("WGAN critic", criticBefore, wgan.Critic);
    }

    [Fact(Timeout = 120000)]
    public async Task InfoGAN_TrainStep_TrainsGeneratorDiscriminatorAndQNetwork()
    {
        await Task.Yield();
        var infogan = new InfoGAN<double>(
            new NeuralNetworkArchitecture<double>(
                inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
                inputSize: 6, outputSize: 4),
            new NeuralNetworkArchitecture<double>(
                inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.BinaryClassification,
                inputSize: 4, outputSize: 1),
            new NeuralNetworkArchitecture<double>(
                inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
                inputSize: 4, outputSize: 2),
            latentCodeSize: 2,
            inputType: InputType.OneDimensional);
        var generatorBefore = Snapshot(infogan.Generator);
        var discriminatorBefore = Snapshot(infogan.Discriminator);
        var qBefore = Snapshot(infogan.QNetwork);

        infogan.TrainStep(Random(4, 4, 61), Random(4, 4, 62), Random(4, 2, 63));

        AssertTrained("InfoGAN generator", generatorBefore, infogan.Generator);
        AssertTrained("InfoGAN discriminator", discriminatorBefore, infogan.Discriminator);
        AssertTrained("InfoGAN Q network", qBefore, infogan.QNetwork);
    }

    [Fact(Timeout = 120000)]
    public async Task ConditionalGAN_TrainStep_TrainsGeneratorThroughTheDiscriminator()
    {
        await Task.Yield();
        // Generator: 22 noise values followed by 10 one-hot classes, 32 -> 64. The discriminator is declared
        // on the 64-wide sample; ConditionalGAN widens its input by the 10 condition values itself.
        using var cgan = new ConditionalGAN<double>(
            new NeuralNetworkArchitecture<double>(
                InputType.OneDimensional, NeuralNetworkTaskType.Generative, NetworkComplexity.Simple,
                inputSize: 32, outputSize: 64),
            new NeuralNetworkArchitecture<double>(
                InputType.OneDimensional, NeuralNetworkTaskType.BinaryClassification, NetworkComplexity.Simple,
                inputSize: 64, outputSize: 1),
            numConditionClasses: 10,
            InputType.OneDimensional);
        var generatorBefore = Snapshot(cgan.Generator);
        var discriminatorBefore = Snapshot(cgan.Discriminator);

        cgan.TrainStep(Random(4, 64, 71), OneHot(4, 10, 3), Random(4, 22, 72));

        AssertTrained("ConditionalGAN generator", generatorBefore, cgan.Generator);
        AssertTrained("ConditionalGAN discriminator", discriminatorBefore, cgan.Discriminator);
    }

    [Fact(Timeout = 120000)]
    public async Task ConditionalGAN_DiscriminatorStep_IsTheMinimaxBinaryCrossEntropy()
    {
        await Task.Yield();
        // Mirza and Osindero 2014, eq. 2: the discriminator's loss is -log D(x|y) - log(1 - D(G(z|y)|y)),
        // taken in ONE step. It used to be two Discriminator.Train calls, real then fake, each with the
        // discriminator network's own configured loss, so the reported loss and the update were neither.
        using var cgan = new ConditionalGAN<double>(
            new NeuralNetworkArchitecture<double>(
                InputType.OneDimensional, NeuralNetworkTaskType.Generative, NetworkComplexity.Simple,
                inputSize: 32, outputSize: 64),
            new NeuralNetworkArchitecture<double>(
                InputType.OneDimensional, NeuralNetworkTaskType.BinaryClassification, NetworkComplexity.Simple,
                inputSize: 64, outputSize: 1),
            numConditionClasses: 10,
            InputType.OneDimensional);
        var real = Random(4, 64, 81);
        var conditions = OneHot(4, 10, 5);
        var noise = Random(4, 22, 82);
        Snapshot(cgan.Generator);
        Snapshot(cgan.Discriminator);

        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        var generator = (NeuralNetworkBase<double>)cgan.Generator;
        var discriminator = (NeuralNetworkBase<double>)cgan.Discriminator;
        generator.SetTrainingMode(true);
        discriminator.SetTrainingMode(true);
        // The oracle follows TrainStep's own paths: the generator per sample (ConditionalGAN.PredictBatched slices
        // a [B, N] batch and stacks the rows) and the discriminator through ForwardForTraining, the forward it
        // scores with. Predict would run the inference forward, which differs once a layer behaves differently in
        // training (dropout, batch normalization).
        var generatorInput = engine.TensorConcatenate(new[] { noise, conditions }, axis: 1);
        var fakeRows = new Tensor<double>[generatorInput.Shape[0]];
        for (int b = 0; b < fakeRows.Length; b++) fakeRows[b] = generator.Predict(generatorInput.GetSlice(b));
        var fake = Tensor<double>.Stack(fakeRows);
        var realScores = discriminator.ForwardForTraining(engine.TensorConcatenate(new[] { real, conditions }, axis: 1));
        var fakeScores = discriminator.ForwardForTraining(engine.TensorConcatenate(new[] { fake, conditions }, axis: 1));

        bool probabilities = discriminator.FinalLayerEmitsProbabilities();
        double Bce(Tensor<double> scores, bool targetIsReal)
        {
            double sum = 0;
            for (int i = 0; i < scores.Length; i++)
            {
                double s = scores[i];
                if (probabilities)
                {
                    double p = Math.Min(Math.Max(s, 1e-7), 1 - 1e-7);
                    sum += -Math.Log(targetIsReal ? p : 1 - p);
                }
                else
                {
                    double x = targetIsReal ? -s : s;
                    sum += Math.Max(x, 0) + Math.Log(1 + Math.Exp(-Math.Abs(x)));
                }
            }
            return sum / scores.Length;
        }

        double expected = Bce(realScores, targetIsReal: true) + Bce(fakeScores, targetIsReal: false);
        var (discriminatorLoss, _) = cgan.TrainStep(real, conditions, noise);

        Assert.Equal(expected, discriminatorLoss, 9);
    }

    [Fact(Timeout = 120000)]
    public async Task ConditionalGAN_TrainStep_RestoresBothNetworksModesWhenItThrows()
    {
        await Task.Yield();
        using var cgan = new ConditionalGAN<double>(
            new NeuralNetworkArchitecture<double>(
                InputType.OneDimensional, NeuralNetworkTaskType.Generative, NetworkComplexity.Simple,
                inputSize: 32, outputSize: 64),
            new NeuralNetworkArchitecture<double>(
                InputType.OneDimensional, NeuralNetworkTaskType.BinaryClassification, NetworkComplexity.Simple,
                inputSize: 64, outputSize: 1),
            numConditionClasses: 10,
            InputType.OneDimensional);
        var generator = (NeuralNetworkBase<double>)cgan.Generator;
        var discriminator = (NeuralNetworkBase<double>)cgan.Discriminator;
        // Different starting modes, so each network's saved mode is checked on its own.
        generator.SetTrainingMode(true);
        discriminator.SetTrainingMode(false);

        // The batch sizes agree, so the guard passes; the 7-wide conditions make a 29-wide generator
        // input, which the generator rejects as a shape mismatch inside the step, after both modes were switched on.
        Assert.Throws<AiDotNet.Exceptions.TensorShapeMismatchException>(
            () => cgan.TrainStep(Random(4, 64, 91), OneHot(4, 7, 2), Random(4, 22, 92)));

        Assert.True(generator.IsTrainingMode, "the generator's prior training mode was not restored");
        Assert.False(discriminator.IsTrainingMode, "the discriminator was left in training mode by a step that threw");
    }

    [Fact(Timeout = 120000)]
    public async Task CycleGAN_TrainStep_TrainsBothGeneratorsAndBothDiscriminators()
    {
        await Task.Yield();
        NeuralNetworkArchitecture<double> Generator() => Dense(NeuralNetworkTaskType.Generative, 6, 16, 6, new TanhActivation<double>());
        NeuralNetworkArchitecture<double> Judge() => Dense(NeuralNetworkTaskType.Regression, 6, 16, 1, new IdentityActivation<double>());
        var cyclegan = new CycleGAN<double>(Generator(), Generator(), Judge(), Judge(), InputType.OneDimensional);
        var generatorAtoBBefore = Snapshot(cyclegan.GeneratorAtoB);
        var generatorBtoABefore = Snapshot(cyclegan.GeneratorBtoA);
        var discriminatorABefore = Snapshot(cyclegan.DiscriminatorA);
        var discriminatorBBefore = Snapshot(cyclegan.DiscriminatorB);

        cyclegan.TrainStep(Random(2, 6, 81), Random(2, 6, 82));

        AssertTrained("CycleGAN generator A->B", generatorAtoBBefore, cyclegan.GeneratorAtoB);
        AssertTrained("CycleGAN generator B->A", generatorBtoABefore, cyclegan.GeneratorBtoA);
        AssertTrained("CycleGAN discriminator A", discriminatorABefore, cyclegan.DiscriminatorA);
        AssertTrained("CycleGAN discriminator B", discriminatorBBefore, cyclegan.DiscriminatorB);
    }

    [Fact(Timeout = 120000)]
    public async Task GenerativeAdversarialNetwork_TrainStep_RunsTheAdversarialIteration()
    {
        // TrainStep used to train the generator with Generator.Train(noise, realLabels), regressing its images onto
        // the [batch, 1] "real" labels. It must be the same iteration as Train: the generator learns through the
        // discriminator.
        await Task.Yield();
        GenerativeAdversarialNetwork<double> Build() => new(
            Dense(NeuralNetworkTaskType.Generative, 8, 16, 4, new TanhActivation<double>()),
            Dense(NeuralNetworkTaskType.BinaryClassification, 4, 16, 1, new IdentityActivation<double>()),
            InputType.OneDimensional);
        var viaStep = Build();
        var viaTrain = Build();
        var generatorBefore = Snapshot(viaStep.Generator);
        ((NeuralNetworkBase<double>)viaTrain.Generator).SetParameters(generatorBefore);
        ((NeuralNetworkBase<double>)viaTrain.Discriminator).SetParameters(Snapshot(viaStep.Discriminator));

        var real = Random(4, 4, 41);
        var noise = Random(4, 8, 42);
        viaStep.TrainStep(real, noise);
        viaTrain.Train(noise, real);

        AssertTrained("GAN generator", generatorBefore, viaStep.Generator);
        var stepped = Snapshot(viaStep.Generator);
        var trained = Snapshot(viaTrain.Generator);
        for (int i = 0; i < stepped.Length; i++)
            Assert.True(Math.Abs(stepped[i] - trained[i]) <= 1e-12, $"generator weight {i}: TrainStep {stepped[i]}, Train {trained[i]}");
    }

    [Fact(Timeout = 120000)]
    public async Task GenerativeAdversarialNetwork_DiscriminatorLossDiagnostic_IsTheGanIterationsLoss()
    {
        // The discriminator's loss stays unread after a GAN iteration and is read when the diagnostics ask for it. A
        // discriminator update made outside the GAN in between must not be reported as the iteration's loss.
        await Task.Yield();
        GenerativeAdversarialNetwork<double> Build() => new(
            Dense(NeuralNetworkTaskType.Generative, 8, 16, 4, new TanhActivation<double>()),
            Dense(NeuralNetworkTaskType.BinaryClassification, 4, 16, 1, new IdentityActivation<double>()),
            InputType.OneDimensional);
        var control = Build();
        var interrupted = Build();
        ((NeuralNetworkBase<double>)interrupted.Generator).SetParameters(Snapshot(control.Generator));
        ((NeuralNetworkBase<double>)interrupted.Discriminator).SetParameters(Snapshot(control.Discriminator));

        var real = Random(4, 4, 51);
        var noise = Random(4, 8, 52);
        control.Train(noise, real);
        interrupted.Train(noise, real);
        string expected = control.GetAuxiliaryLossDiagnostics()["DiscriminatorLoss"];

        // A standalone update on other data, with labels that give a very different loss.
        var labels = new Tensor<double>(new[] { 4, 1 });
        for (int i = 0; i < 4; i++) labels[i] = 25.0;
        interrupted.Discriminator.Train(Random(4, 4, 53), labels);
        string standalone = interrupted.Discriminator.GetLastLoss().ToString();

        string reported = interrupted.GetAuxiliaryLossDiagnostics()["DiscriminatorLoss"];
        Assert.NotEqual(expected, standalone);
        Assert.Equal(expected, reported);
        // And it stays that value on a second read.
        Assert.Equal(expected, interrupted.GetAuxiliaryLossDiagnostics()["DiscriminatorLoss"]);
    }
}
