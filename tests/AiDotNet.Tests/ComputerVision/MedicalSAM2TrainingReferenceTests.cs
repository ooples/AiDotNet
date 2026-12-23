using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.ComputerVision.Segmentation.Foundation;
using AiDotNet.ComputerVision.Segmentation.Medical;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelDone;
using Newtonsoft.Json.Linq;
using Xunit;
using static AiDotNet.Tests.ModelDone.TrainingStepComparison;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>Medical SAM 2's two trainings, update by update: <see cref="MedicalSAM2TrainingRecipe.OfficialCode"/> against the
/// authors' own training functions (tools/reference-data/medicalsam2_training_reference.py), and
/// <see cref="MedicalSAM2TrainingRecipe.Paper"/>, which is SAM 2's, against SAM 2's own training code
/// (tools/reference-data/sam2_training_reference.py).</summary>
public class MedicalSAM2TrainingReferenceTests
{
    private const int Size = 64;
    private const string Fixture = "tests/AiDotNet.Tests/ComputerVision/ReferenceData/medicalsam2_training_reference.json";

    private const string Sam2Fixture = "tests/AiDotNet.Tests/ComputerVision/ReferenceData/sam2_training_reference.json";

    private static readonly Lazy<JObject> Reference = new(() => TrainingStepComparison.Fixture(Fixture));

    private static readonly Lazy<JObject> Sam2Reference = new(() => TrainingStepComparison.Fixture(Sam2Fixture));

    private static NeuralNetworkArchitecture<double> Architecture() => new(
        inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.BinaryClassification,
        inputHeight: Size, inputWidth: Size, inputDepth: 3, outputSize: 1);

    private static MedicalSAM2Options Options() => new()
    {
        TrainingRecipe = MedicalSAM2TrainingRecipe.OfficialCode, MemoryBankRule = MemoryBankUpdateRule.ReplaceRedundant,
        MemoryResampling = MemoryBankResampling.Softmax, MemoryBankCapacity = 3, ImageSize = Size, HieraEmbeddingDimension = 8,
        HieraStageDepths = new[] { 1, 1, 2, 1 }, HieraInitialHeadCount = 1, HieraWindowSizes = new[] { 4, 4, 4, 2 },
        HieraGlobalAttentionBlockIndexes = new[] { 3 }, ModelDimension = 64, MemoryDimension = 32, DecoderHeadCount = 8,
        MaskDecoderMlpDimension = 32, MemoryAttentionLayerCount = 2, MemoryAttentionFeedForwardDimension = 32, MemoryFuserDimension = 256,
    };

    /// <summary>A model with the reference's weights and no dropout, and what compares it.</summary>
    private sealed class Subject : IDisposable
    {
        public Subject(ModelDoneEvidence evidence, MedicalSAM2Options? options = null, JObject? reference = null)
        {
            Model = new MedicalSAM2<double>(Architecture(), options: options ?? Options());
            var memory = Model.Network.Configuration.Memory ?? throw new InvalidOperationException("No memory.");
            typeof(Sam2MemoryConfiguration).GetProperty(nameof(Sam2MemoryConfiguration.Dropout))?.SetValue(memory, 0.0);
            var rules = ((JObject)At(reference ?? Reference.Value, "weights")).Properties().ToDictionary(p => p.Name, p => p);
            var loaded = new Dictionary<string, (double[] Values, int[] Shape)>();
            Load(Model, rules.Keys, name =>
            {
                var rule = rules[name];
                var values = Uniform((long)At(rule.Value, "seed"), Ints(At(rule.Value, "shape")).Aggregate(1, (a, b) => a * b));
                double scale = (double)At(rule.Value, "scale"), offset = (double)At(rule.Value, "offset");
                for (int i = 0; i < values.Length; i++) values[i] = offset + scale * values[i];
                // The positional encoding's frequencies are no weight.
                if (!rule.Name.Contains("gaussian_matrix")) loaded[rule.Name] = (values, Ints(At(rule.Value, "shape")));
                return values;
            });
            Comparison = new TrainingStepComparison(evidence,
                AiDotNet.Training.TapeTrainingStep<double>.CollectParameters(Model.LayersIncludingComponents()).ToList(), loaded);
        }

        public MedicalSAM2<double> Model { get; }

        public TrainingStepComparison Comparison { get; }

        public MedicalSam2OfficialRecipe<double> Recipe => (MedicalSam2OfficialRecipe<double>)Field("_official");

        public Sam2Runtime<double> Runtime => (Sam2Runtime<double>)Field("_runtime");

        public void Answer(ScriptedRandom draws) => draws.Install(Field("_runtime"), $"<{nameof(Sam2Runtime<double>.TrainingRandom)}>k__BackingField");

        private object Field(string name) =>
            typeof(MedicalSAM2<double>).GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)?.GetValue(Model)
            ?? throw new InvalidOperationException($"No field {name}.");

        public void Dispose() => Model.Dispose();
    }

    /// <summary>Loads weights by the official code's names. The official code keeps a table per point label, ours one.</summary>
    private static void Load(MedicalSAM2<double> model, IEnumerable<string> names, Func<string, double[]> values)
    {
        var official = names.ToDictionary(Sam2Network<double>.HuggingFaceName, name => name);
        model.LoadTorchWeights((name, shape) => name == "prompt_encoder.point_embed.weight"
            ? Enumerable.Range(0, 4).SelectMany(label => values(official[$"prompt_encoder.point_embed.{label}.weight"])).ToArray()
            : official.TryGetValue(name, out var stored) ? values(stored) : new double[shape.Aggregate(1, (a, b) => a * b)]);
    }

    /// <summary>Every weight starts as in the authors' network, which is SAM 2's (built without a checkpoint).</summary>
    [Fact(Timeout = 600000)]
    [Trait("Category", "ModelDone")]
    public async Task Weights_StartAsTheAuthorsNetwork()
    {
        await Task.Yield();
        var names = ((JObject)At(At(Reference.Value, "start"), "weights")).Properties().Select(p => p.Name).ToList();
        IReadOnlyList<Tensor<double>> Weights(int seed, Func<string, double[]?>? values)
        {
            var options = Options();
            options.Seed = seed;
            using var model = new MedicalSAM2<double>(Architecture(), options: options);
            if (values is not null) Load(model, names, name => values(name) ?? throw new InvalidOperationException($"No values for {name}."));
            return AiDotNet.Training.TapeTrainingStep<double>.CollectParameters(model.LayersIncludingComponents()).ToList();
        }

        ModelDoneEvidence.Start(GetType(), typeof(MedicalSAM2<>), Fixture, seed => Weights(seed, null), tags => Weights(1, tags), 400);
    }

    /// <summary>The generator the script draws its weights with.</summary>
    private static double[] Uniform(long state, int count)
    {
        var values = new double[count];
        for (int i = 0; i < count; i++)
        {
            state = (state * 1103515245 + 12345) % 2147483648;
            values[i] = state / 1073741824.0 - 1;
        }

        return values;
    }

    private static Tensor<double> Picture(int seed, int count)
    {
        var images = new Tensor<double>(new[] { count, 3, Size, Size });
        for (int t = 0; t < count; t++)
            for (int c = 0; c < 3; c++)
                for (int y = 0; y < Size; y++)
                    for (int x = 0; x < Size; x++)
                        images[t, c, y, x] = 0.5 + 0.2 * Math.Sin((0.11 + 0.03 * c + 0.02 * t) * x + 0.17 * y + c + seed)
                            + 0.2 * Math.Cos((0.07 + 0.01 * seed) * x - (0.13 + 0.02 * t) * y + 2 * c);
        return images;
    }

    private static Tensor<double> Squares(JToken boxes)
    {
        var masks = new Tensor<double>(new[] { boxes.Count(), Size, Size });
        int t = 0;
        foreach (var entry in boxes)
        {
            if (entry.Type != JTokenType.Null)
            {
                var box = Ints(entry);
                for (int y = box[1]; y < box[3]; y++)
                    for (int x = box[0]; x < box[2]; x++) masks[t, y, x] = 1;
            }

            t++;
        }

        return masks;
    }

    private static ScriptedRandom ImageDraws(JToken images, Tensor<double> masks)
    {
        var draws = new ScriptedRandom();
        var uniforms = Values(At(images, "uniforms"));
        for (int t = 0; t < masks.Shape[0]; t++)
        {
            if (At(images, "clicks")[$"{t}"] is { } click)
            {
                var pixels = Enumerable.Range(0, Size * Size).Where(i => masks[t, i / Size, i % Size] > 0).ToList();
                draws.Integer(pixels.Count, pixels.IndexOf((int)click * (Size + 1)));
            }

            if (t > 0) draws.Real(uniforms[t - 1]);
        }

        return draws;
    }

    private ModelDoneEvidence Evidence() => new(GetType(), typeof(MedicalSAM2<>), ModelDonePoint.TrainingStep, ModelReferenceKind.Official, Fixture);

    [Fact(Timeout = 600000)]
    [Trait("Category", "ModelDone")]
    [Covers(typeof(MedicalSAM2<>), nameof(MedicalSAM2<double>.Train))]
    public async Task ImageSets_TrainAsTheAuthorsCode()
    {
        await Task.Yield();
        var expected = At(Reference.Value, "images");
        var images = Picture((int)At(expected, "seed"), At(expected, "boxes").Count());
        var masks = Squares(At(expected, "boxes"));
        double rate = (double)At(At(Reference.Value, "rates"), "maskDecoder");
        var evidence = Evidence();

        using (var subject = new Subject(evidence))
        {
            var draws = ImageDraws(expected, masks);
            subject.Answer(draws);
            subject.Model.SetTrainingMode(true);
            int image = 0;
            subject.Recipe.TrainImages(images, masks, gradients =>
                subject.Comparison.Gradients(At(At(expected, "gradients"), image), gradients, $"gradient at image {image++}"));
            Assert.Equal(masks.Shape[0], image);
            Assert.Equal(0, draws.Remaining);
            subject.Comparison.Check();
        }

        using (var subject = new Subject(evidence))
        {
            subject.Answer(ImageDraws(expected, masks));
            double loss = subject.Comparison.Update(At(expected, "weights"), rate, "change over the set", () =>
            {
                subject.Model.Train(images, masks);
                return subject.Model.GetLastLoss();
            });
            evidence.Compare("loss", new[] { Values(At(expected, "losses")).Average() }, new[] { loss });
            subject.Comparison.Check();
        }

        evidence.Complete();
    }

    [Fact(Timeout = 600000)]
    [Trait("Category", "ModelDone")]
    [Covers(typeof(MedicalSAM2<>), nameof(MedicalSAM2<double>.TrainOnVolume))]
    public async Task Volumes_TrainAsTheAuthorsCode()
    {
        await Task.Yield();
        var expected = At(Reference.Value, "volumes");
        double rate = (double)At(At(Reference.Value, "rates"), "maskDecoder");
        var evidence = Evidence();
        using var byRecipe = new Subject(evidence);
        using var byModel = new Subject(evidence);
        byRecipe.Model.SetTrainingMode(true);
        var losses = Values(At(expected, "losses"));
        for (int v = 0; v < losses.Length; v++)
        {
            var slices = Picture(Ints(At(expected, "seeds"))[v], 4);
            var masks = Squares(At(At(expected, "boxes"), v));
            var frames = Enumerable.Range(0, 4).Select(t => new Tensor<double>(new[] { 1, 3, Size, Size },
                new Vector<double>(slices.ToArray().Skip(t * 3 * Size * Size).Take(3 * Size * Size).ToArray()))).ToList();
            Assert.True(byRecipe.Recipe.TrainVolume(frames, masks, gradients =>
                byRecipe.Comparison.Gradients(At(At(expected, "gradients"), v), gradients, $"gradient at volume {v}"), out _));
            var volume = AiDotNet.Tensors.Engines.AiDotNetEngine.Current.TensorPermute(slices, new[] { 1, 0, 2, 3 });
            double loss = byModel.Comparison.Update(At(At(expected, "weights"), v), rate, $"change at volume {v}", () =>
            {
                byModel.Model.TrainOnVolume(volume, masks);
                return byModel.Model.GetLastLoss();
            });
            evidence.Compare("loss", new[] { losses[v] }, new[] { loss });
        }

        byRecipe.Comparison.Check();
        byModel.Comparison.Check();
        evidence.Complete();
    }

    /// <summary>The paper's training against SAM 2's own (<c>SAM2Train</c>, its loss, parameter groups, clipping and schedule):
    /// a box with corrective clicks on two frames, the mask on two frames, and clicks on one frame.</summary>
    [Fact(Timeout = 600000)]
    [Trait("Category", "ModelDone")]
    [Covers(typeof(MedicalSAM2<>), nameof(MedicalSAM2<double>.TrainOnVolume))]
    public async Task PaperRecipe_TrainsAsSam2sCode()
    {
        await Task.Yield();
        var reference = Sam2Reference.Value;
        double rate = (double)At(reference, "rate");
        var options = Options();
        options.TrainingRecipe = MedicalSAM2TrainingRecipe.Paper;
        options.DropPath = 0;
        options.LearningRate = rate;
        options.TrainingSteps = (int)At(reference, "steps");
        options.WarmupSteps = 0;
        options.CorrectionPoints = (int)At(reference, "clicks");
        var evidence = new ModelDoneEvidence(GetType(), typeof(MedicalSAM2<>), ModelDonePoint.TrainingStep, ModelReferenceKind.Independent, Sam2Fixture);
        using var byRuntime = new Subject(evidence, options, reference);
        using var subject = new Subject(evidence, options, reference);
        byRuntime.Model.SetTrainingMode(true);
        int index = 0;
        foreach (var update in At(reference, "updates"))
        {
            ScriptedRandom Draws()
            {
                var answers = new ScriptedRandom();
                foreach (var draw in At(update, "draws"))
                {
                    var (bound, value) = ((int)At(draw, 0), (double)At(draw, 1));
                    if (bound == 0) answers.Real(value);
                    else answers.Integer(bound, (int)value);
                }

                return answers;
            }

            var masks = Squares(At(update, "boxes"));
            var pictures = Picture((int)At(update, "seed"), masks.Shape[0]);
            byRuntime.Answer(Draws());
            double first = byRuntime.Runtime.Train(new[] { (pictures, masks) }, gradients =>
                byRuntime.Comparison.Gradients(At(update, "gradients"), gradients, $"gradient at update {index}"));
            Assert.Equal((double)At(update, "loss"), first, 7);
            byRuntime.Comparison.Check();

            var draws = Draws();
            subject.Answer(draws);
            var volume = AiDotNet.Tensors.Engines.AiDotNetEngine.Current.TensorPermute(pictures, new[] { 1, 0, 2, 3 });
            double loss = subject.Comparison.Update(At(update, "weights"), rate, $"change at update {index}", () =>
            {
                subject.Model.TrainOnVolume(volume, masks);
                return subject.Model.GetLastLoss();
            });
            Assert.Equal(0, draws.Remaining);
            evidence.Compare($"loss at update {index++}", new[] { (double)At(update, "loss") }, new[] { loss });
            // Later clicks follow from the predictions, so the first difference is the one to show.
            subject.Comparison.Check();
        }

        evidence.Complete();
    }

    /// <summary>Each of the four values reaches the update it names, and zero keeps those weights fixed.</summary>
    [Fact(Timeout = 600000)]
    public async Task OfficialValues_ReachTheirUpdate()
    {
        await Task.Yield();
        var masks = Squares(At(At(Reference.Value, "images"), "boxes"));
        var one = new Tensor<double>(new[] { 1, Size, Size }, new Vector<double>(masks.ToArray().Take(Size * Size).ToArray()));

        (double Decoder, double Memory, double Loss) Moved(Action<MedicalSAM2Options> change, bool volume)
        {
            var options = Options();
            change(options);
            using var model = new MedicalSAM2<double>(Architecture(), options: options);
            // Where an untrained network happens to see no object, SAM 2 blanks the mask and nothing reaches the decoder.
            model.Network.ObjectHead[model.Network.ObjectHead.Length - 1].GetBiases()[0] = 10;
            var decoder = model.Network.IouToken.GetParameters();
            var memory = model.Network.MemoryLayers[0].Linear1.GetParameters();
            if (volume)
            {
                var pair = new Tensor<double>(new[] { 2, Size, Size }, new Vector<double>(masks.ToArray().Take(2 * Size * Size).ToArray()));
                model.TrainOnVolume(AiDotNet.Tensors.Engines.AiDotNetEngine.Current.TensorPermute(Picture(0, 2), new[] { 1, 0, 2, 3 }), pair);
            }
            else
            {
                model.Train(Picture(0, 1), one);
            }

            static double Largest(Vector<double> a, Vector<double> b) => Enumerable.Range(0, a.Length).Max(i => Math.Abs(a[i] - b[i]));
            return (Largest(decoder, model.Network.IouToken.GetParameters()), Largest(memory, model.Network.MemoryLayers[0].Linear1.GetParameters()), model.GetLastLoss());
        }

        // Adam's first step moves a weight by its rate.
        var images = Moved(o => o.OfficialImageLearningRate = 1e-3, volume: false);
        Assert.InRange(images.Decoder, 0.9e-3, 1.0001e-3);
        Assert.Equal(0, Moved(o => o.OfficialImageLearningRate = 0, volume: false).Decoder);
        var volumes = Moved(o => { o.OfficialMaskDecoderLearningRate = 2e-3; o.OfficialMemoryLearningRate = 5e-4; }, volume: true);
        Assert.InRange(volumes.Decoder, 1.8e-3, 2.0001e-3);
        Assert.InRange(volumes.Memory, 0.45e-3, 5.001e-4);
        Assert.True(Moved(o => o.OfficialPositiveWeight = 5, volume: false).Loss > images.Loss);
    }

    [Fact]
    public void Validate_RejectsASettingOfTheOtherRecipe()
    {
        new MedicalSAM2Options().Validate();
        new MedicalSAM2Options { TrainingRecipe = MedicalSAM2TrainingRecipe.OfficialCode, OfficialMemoryLearningRate = 0 }.Validate();
        foreach (var name in new[] { "OfficialImageLearningRate", "OfficialMaskDecoderLearningRate", "OfficialMemoryLearningRate", "OfficialPositiveWeight" })
        {
            Assert.Throws<ArgumentException>(() => With(MedicalSAM2TrainingRecipe.Paper, name, 1.0).Validate());
            foreach (double bad in new[] { -1.0, double.NaN, double.PositiveInfinity })
                Assert.Throws<ArgumentOutOfRangeException>(() => With(MedicalSAM2TrainingRecipe.OfficialCode, name, bad).Validate());
        }

        Assert.Throws<ArgumentOutOfRangeException>(() => With(MedicalSAM2TrainingRecipe.OfficialCode, "OfficialPositiveWeight", 0.0).Validate());
        foreach (var (name, value) in new (string, object)[]
        {
            ("LearningRate", 1e-3), ("ImageEncoderLearningRate", 1e-3), ("LayerDecay", 0.5), ("WeightDecay", 0.2), ("MaxGradientNorm", 1.0),
            ("TrainingSteps", 10), ("WarmupSteps", 1), ("MaskFocalWeight", 2.0), ("MaskDiceWeight", 2.0), ("IouLossWeight", 2.0),
            ("OcclusionLossWeight", 2.0), ("FocalGamma", 1.0), ("FocalAlpha", 0.5), ("CorrectionPoints", 1),
        })
        {
            With(MedicalSAM2TrainingRecipe.Paper, name, value).Validate();
            Assert.Throws<ArgumentException>(() => With(MedicalSAM2TrainingRecipe.OfficialCode, name, value).Validate());
        }

        static MedicalSAM2Options With(MedicalSAM2TrainingRecipe recipe, string name, object value)
        {
            var options = new MedicalSAM2Options { TrainingRecipe = recipe };
            (typeof(MedicalSAM2Options).GetProperty(name) ?? throw new InvalidOperationException(name)).SetValue(options, value);
            return options;
        }
    }
}
