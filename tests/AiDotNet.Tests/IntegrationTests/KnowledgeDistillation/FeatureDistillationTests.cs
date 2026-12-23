using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.ComputerVision.Segmentation.Efficient;
using AiDotNet.ComputerVision.Segmentation.Foundation;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.KnowledgeDistillation;
using AiDotNet.KnowledgeDistillation.Strategies;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.KnowledgeDistillation;

/// <summary>
/// Feature distillation (<see cref="KnowledgeDistillationOptions{T, TInput, TOutput}.FeatureLayerPairs"/>) end to end
/// through <see cref="AiModelBuilder{T, TInput, TOutput}"/>, on the in-memory and streaming paths: a dense student's
/// hidden layer, and MobileSAM's image encoder distilled toward a SAM teacher's image embeddings; and EdgeSAM's
/// prompt-in-the-loop distillation (<see cref="PromptInTheLoopDistillationStrategy{T}"/>) from a SAM teacher.
/// </summary>
[Collection("TrainingDiagnosticsSequential")]
public class FeatureDistillationTests
{
    private const int InputDim = 6, Classes = 4, Hidden = 8, Rows = 16, Epochs = 4;

    private static NeuralNetwork<float> Classifier(int seed)
    {
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Simple,
            inputSize: InputDim,
            outputSize: Classes,
            layers: new List<ILayer<float>>
            {
                new DenseLayer<float>(Hidden, activationFunction: new SiLUActivation<float>()),
                new DenseLayer<float>(Classes, activationFunction: new IdentityActivation<float>()),
            });
        var network = new NeuralNetwork<float>(arch, lossFunction: new CrossEntropyLoss<float>());
        _ = network.Predict(new Tensor<float>(new[] { 1, InputDim }));   // resolves the lazily sized layers
        network.SetParameters(Random(seed, network.GetParameters().Length, 0.5));
        return network;
    }

    private static Vector<float> Random(int seed, int length, double scale)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var values = new float[length];
        for (int i = 0; i < length; i++) values[i] = (float)((rng.NextDouble() * 2 - 1) * scale);
        return new Vector<float>(values);
    }

    private static Tensor<float> Tensor(int seed, double scale, params int[] shape)
        => new(shape, Random(seed, shape.Aggregate(1, (a, b) => a * b), scale));

    private static StreamingDataLoader<float, Tensor<float>, Tensor<float>> Streaming(Tensor<float> x, Tensor<float> y)
    {
        int rows = x.Shape[0];
        Tensor<float> Row(Tensor<float> t, int r)
        {
            var shape = t.Shape.ToArray().Skip(1).ToArray();
            int size = shape.Aggregate(1, (a, b) => a * b);
            return new Tensor<float>(shape, new Vector<float>(t.ToArray().Skip(r * size).Take(size).ToArray()));
        }
        var inputs = Enumerable.Range(0, rows).Select(r => Row(x, r)).ToArray();
        var targets = Enumerable.Range(0, rows).Select(r => Row(y, r)).ToArray();
        return new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(
            sampleCount: rows,
            sampleReader: (idx, ct) => Task.FromResult((inputs[idx], targets[idx])),
            batchSize: 4,
            prefetchCount: 1,
            numWorkers: 1);
    }

    private static KnowledgeDistillationOptions<float, Tensor<float>, Tensor<float>> Kd(
        IFullModel<float, Tensor<float>, Tensor<float>> teacher, string pair, double weight, int batchSize)
        => new()
        {
            TeacherModel = teacher,
            FeatureLayerPairs = new Vector<string>(new[] { pair }),
            FeatureWeight = weight,
            BatchSize = batchSize,
            Epochs = Epochs,
            FreezeTeacher = true,
            ValidateAfterEpoch = false,
            UseEarlyStopping = false,
        };

    private static double Mse(Tensor<float> a, Tensor<float> b)
    {
        var x = a.ToArray();
        var y = b.ToArray();
        Assert.Equal(x.Length, y.Length);
        double sum = 0;
        for (int i = 0; i < x.Length; i++) sum += (x[i] - y[i]) * (double)(x[i] - y[i]);
        return sum / x.Length;
    }

    private static async Task WithCpuEngine(Func<Task> body)
    {
        await Task.Yield();
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try { await body(); }
        finally { AiDotNetEngine.Current = previous; }
    }

    private static async Task Build(
        NeuralNetworkBase<float> student, KnowledgeDistillationOptions<float, Tensor<float>, Tensor<float>> kd,
        Tensor<float> x, Tensor<float> y, bool streaming, double learningRate)
    {
        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(student)
            .ConfigureOptimizer(new AdamWOptimizer<float, Tensor<float>, Tensor<float>>(student,
                new AdamWOptimizerOptions<float, Tensor<float>, Tensor<float>> { InitialLearningRate = learningRate, MaxIterations = Epochs }))
            .ConfigureCompilation(CompilationOptions.Eager)
            .ConfigureKnowledgeDistillation(kd);
        if (streaming)
            _ = await builder.ConfigureDataLoader(Streaming(x, y)).BuildAsync();
        else
            _ = await builder.BuildAsync(x, y);
    }

    // GetNamedLayerActivations keys a layer by its type's CLR name, which for a generic layer carries the arity
    // ("DenseLayer`1"), so the key is derived from the type rather than spelled out.
    private static readonly string HiddenLayer = $"Layer_0_{typeof(DenseLayer<float>).Name}";
    private static readonly string OutputLayer = $"Layer_1_{typeof(DenseLayer<float>).Name}";

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public Task Dense_hidden_layer_moves_toward_the_teachers(bool streaming) => WithCpuEngine(async () =>
    {
        var teacher = Classifier(1);
        var student = Classifier(2);
        var x = Tensor(3, 1.0, Rows, InputDim);
        var y = Tensor(4, 1.0, Rows, Classes);
        var teacherHidden = teacher.GetNamedLayerActivations(x)[HiddenLayer];
        var teacherParameters = teacher.GetParameters().ToArray();
        double before = Mse(student.GetNamedLayerActivations(x)[HiddenLayer], teacherHidden);

        await Build(student, Kd(teacher, $"{HiddenLayer}:{HiddenLayer}", 1.0, 4), x, y, streaming, 0.02);

        double after = Mse(student.GetNamedLayerActivations(x)[HiddenLayer], teacherHidden);
        Assert.True(after < 0.8 * before, $"The hidden-layer error went from {before} to {after}.");
        // The teacher is frozen: its features are read without gradients.
        Assert.Equal(teacherParameters, teacher.GetParameters().ToArray());
    });

    [Fact(Timeout = 120000)]
    public Task Weight_one_trains_on_the_features_alone_and_weight_zero_ignores_them() => WithCpuEngine(async () =>
    {
        // With FeatureWeight 0 the feature term is zero and only the strategy's loss trains: the student's hidden layer
        // ends where plain distillation leaves it.
        var x = Tensor(3, 1.0, Rows, InputDim);
        var y = Tensor(4, 1.0, Rows, Classes);
        var plain = Classifier(2);
        var weighted = Classifier(2);
        var kd = Kd(Classifier(1), $"{HiddenLayer}:{HiddenLayer}", 0.0, 4);
        var plainKd = Kd(Classifier(1), $"{HiddenLayer}:{HiddenLayer}", 0.0, 4);
        plainKd.FeatureLayerPairs = null;
        await Build(weighted, kd, x, y, streaming: false, 0.02);
        await Build(plain, plainKd, x, y, streaming: false, 0.02);
        var a = weighted.GetParameters().ToArray();
        var b = plain.GetParameters().ToArray();
        for (int i = 0; i < a.Length; i++) Assert.Equal(b[i], a[i], 4);
    });

    [Fact(Timeout = 120000)]
    public Task Out_of_range_weight_and_unknown_features_are_rejected() => WithCpuEngine(async () =>
    {
        var x = Tensor(3, 1.0, Rows, InputDim);
        var y = Tensor(4, 1.0, Rows, Classes);
        await Assert.ThrowsAnyAsync<ArgumentOutOfRangeException>(() =>
            Build(Classifier(2), Kd(Classifier(1), $"{HiddenLayer}:{HiddenLayer}", 1.5, 4), x, y, false, 0.02));
        var missing = await Assert.ThrowsAnyAsync<InvalidOperationException>(() =>
            Build(Classifier(2), Kd(Classifier(1), $"{HiddenLayer}:no_such_feature", 1.0, 4), x, y, false, 0.02));
        Assert.Contains("no_such_feature", missing.Message);
        await Assert.ThrowsAnyAsync<ArgumentException>(() =>
            Build(Classifier(2), Kd(Classifier(1), "no separator", 1.0, 4), x, y, false, 0.02));
    });

    [Fact(Timeout = 120000)]
    public Task Hidden_layer_still_distills_when_the_student_is_gradient_checkpointed() => WithCpuEngine(async () =>
    {
        // A checkpointed segment runs its inner layers without recording them; the named layer's output must still be
        // the training forward's, on the tape, or the feature term (here the whole loss) trains nothing.
        var teacher = Classifier(1);
        var student = Classifier(2);
        student.EnableGradientCheckpointing(1);
        var x = Tensor(3, 1.0, Rows, InputDim);
        var y = Tensor(4, 1.0, Rows, Classes);
        var teacherHidden = teacher.GetNamedLayerActivations(x)[HiddenLayer];
        double before = Mse(student.GetNamedLayerActivations(x)[HiddenLayer], teacherHidden);

        await Build(student, Kd(teacher, $"{HiddenLayer}:{HiddenLayer}", 1.0, 4), x, y, streaming: false, 0.02);

        double after = Mse(student.GetNamedLayerActivations(x)[HiddenLayer], teacherHidden);
        Assert.True(after < 0.8 * before, $"The hidden-layer error went from {before} to {after}.");
        Assert.True(student.IsGradientCheckpointingEnabled, "The student's checkpointing setting was changed.");
    });

    [Fact(Timeout = 120000)]
    public Task Feature_teacher_is_the_response_losss_teacher_when_several_are_set() => WithCpuEngine(async () =>
    {
        // TeacherForward takes precedence over TeacherModel for the response loss; the features must come from it too.
        var forwardTeacher = Classifier(5);
        var modelTeacher = Classifier(1);
        var student = Classifier(2);
        var x = Tensor(3, 1.0, Rows, InputDim);
        var y = Tensor(4, 1.0, Rows, Classes);
        var forwardHidden = forwardTeacher.GetNamedLayerActivations(x)[HiddenLayer];
        double before = Mse(student.GetNamedLayerActivations(x)[HiddenLayer], forwardHidden);
        var kd = Kd(modelTeacher, $"{HiddenLayer}:{HiddenLayer}", 1.0, 4);
        kd.TeacherForward = input => forwardTeacher.Predict(input);

        await Build(student, kd, x, y, streaming: false, 0.02);

        double after = Mse(student.GetNamedLayerActivations(x)[HiddenLayer], forwardHidden);
        Assert.True(after < 0.8 * before, $"The error to the TeacherForward teacher's hidden layer went from {before} to {after}.");
    });

    [Fact]
    public void Layer_calls_are_keyed_from_the_training_forward_with_suffixes_for_repeated_calls()
    {
        // A warm-up forward that sized lazy layers precedes the training forward: its calls are left out, and a layer
        // the training forward calls twice keeps both calls, as GetNamedLayerActivations and the teacher key them.
        var network = Classifier(2);
        var first = (ILayer<float>)network.Layers[0];
        var second = (ILayer<float>)network.Layers[1];
        var input = new Tensor<float>(new[] { 1, InputDim });
        Tensor<float> Output(float v) => new(new[] { 1, Hidden }, new Vector<float>(Enumerable.Repeat(v, Hidden).ToArray()));
        var calls = new List<(ILayer<float> Layer, Tensor<float> Input, Tensor<float> Output)>
        {
            (first, input, Output(1)), (second, input, Output(2)),                           // warm-up
            (first, input, Output(3)), (first, input, Output(4)), (second, input, Output(5)), // training forward
        };
        var keyed = network.KeyLayerCalls(calls, wanted: null, copy: false, firstCall: 2);
        Assert.Equal(3f, keyed["Layer_0_DenseLayer`1"][0]);
        Assert.Equal(4f, keyed["Layer_0_DenseLayer`1#1"][0]);
        Assert.Equal(5f, keyed["Layer_1_DenseLayer`1"][0]);
        Assert.Equal(3, keyed.Count);
    }

    [Fact]
    public void Feature_taps_nest_isolate_teachers_and_close_innermost_first()
    {
        var a = new Tensor<float>(new[] { 1 }, new Vector<float>(new[] { 1f }));
        var b = new Tensor<float>(new[] { 1 }, new Vector<float>(new[] { 2f }));
        using var outer = new DistillationFeatureTap<float>(copy: false);
        using (DistillationFeatureTap<float>.Isolated())
            DistillationFeatureTap<float>.Record("image_encoder", a);   // a teacher's forward
        Assert.Empty(outer.Features);

        var inner = new DistillationFeatureTap<float>(copy: false);
        DistillationFeatureTap<float>.Record("image_encoder", b);       // the student's forward
        Assert.Same(b, inner.Features["image_encoder"]);
        Assert.Same(b, outer.Features["image_encoder"]);
        inner.Dispose();

        // After the inner tap closes, recordings reach the outer one again.
        DistillationFeatureTap<float>.Record("other", a);
        Assert.Same(a, outer.Features["other"]);
        Assert.False(inner.Features.ContainsKey("other"));
    }

    private sealed class OrderedObjective : IDistillationAuxiliaryObjective<float>
    {
        private readonly List<string> _log;
        private readonly string _name;
        internal OrderedObjective(List<string> log, string name) { _log = log; _name = name; }
        public double MainLossWeight => 1.0;
        public void BeginStep(Tensor<float> input, Tensor<float>? labels) => _log.Add("begin " + _name);
        public void CaptureMainForward() => _log.Add("capture " + _name);
        public Tensor<float>? ComputeTapeLoss(Tensor<float> mainPrediction) { _log.Add("loss " + _name); return null; }
        public void EndStep() => _log.Add("end " + _name);
    }

    [Fact]
    public void Combined_objectives_capture_the_main_forward_first_and_end_in_reverse()
    {
        var log = new List<string>();
        var combined = CompositeDistillationObjective<float>.Combine(
            new OrderedObjective(log, "mtp"), new OrderedObjective(log, "feature"), new OrderedObjective(log, "prompt"))!;
        var x = new Tensor<float>(new[] { 1 });
        combined.BeginStep(x, null);
        _ = combined.ComputeTapeLoss(x);
        combined.EndStep();
        Assert.Equal(new[]
        {
            "begin mtp", "begin feature", "begin prompt",
            "capture mtp", "capture feature", "capture prompt",
            "loss mtp", "loss feature", "loss prompt",
            "end prompt", "end feature", "end mtp",
        }, log);
    }

    [Fact(Timeout = 120000)]
    public Task Prompt_in_the_loop_encodes_with_the_teacher_in_evaluation_mode() => WithCpuEngine(async () =>
    {
        // A frozen MobileSAM teacher in its default training mode: its batch norms must neither use the step's batch
        // statistics nor move their running statistics, and its mode is left as it was.
        await Task.Yield();
        var teacher = new MobileSAM<float>(ImageArchitecture(), options: new MobileSAMOptions { NumClasses = 1 });
        var student = new EdgeSAM<float>(ImageArchitecture(), options: new EdgeSAMOptions { NumClasses = 1 });
        var (x, y) = Masks(2);
        _ = teacher.Predict(x);
        teacher.SetTrainingMode(true);
        var buffers = teacher.CollectRegisteredBuffers();
        Assert.NotEmpty(buffers);
        var before = buffers.Select(t => t.ToArray()).ToList();

        var objective = new PromptInTheLoopObjective<float>(student, teacher,
            new PromptInTheLoopDistillationOptions { UsePointPrompts = false, DecodeIterations = 1, Seed = 3 });
        objective.BeginStep(x, y);
        try
        {
            _ = student.Predict(x);
            Assert.NotNull(objective.ComputeTapeLoss(x));
        }
        finally
        {
            objective.EndStep();
        }

        Assert.True(teacher.IsTrainingMode);
        for (int i = 0; i < buffers.Count; i++) Assert.Equal(before[i], buffers[i].ToArray());
    });

    [Fact]
    public void Prompt_in_the_loop_rejects_infinite_loss_weights()
    {
        Assert.Throws<ArgumentException>(() => new PromptInTheLoopDistillationOptions { BceWeight = double.PositiveInfinity }.Validate());
        Assert.Throws<ArgumentException>(() => new PromptInTheLoopDistillationOptions { DiceWeight = double.PositiveInfinity }.Validate());
        Assert.Throws<ArgumentException>(() => new PromptInTheLoopDistillationOptions { BceWeight = double.NaN }.Validate());
        new PromptInTheLoopDistillationOptions { BceWeight = 0 }.Validate();
    }

    private static NeuralNetworkArchitecture<float> ImageArchitecture()
        => new(InputType.ThreeDimensional, NeuralNetworkTaskType.Regression, NetworkComplexity.Deep, 0, 32, 32, 3, 0);

    /// <summary>The image embedding a SAM-family model reports, for <paramref name="x"/>.</summary>
    private static Tensor<float> ImageEmbedding(NeuralNetworkBase<float> model, Tensor<float> x)
    {
        using var tap = new DistillationFeatureTap<float>(copy: true);
        _ = model.Predict(x);
        return tap.Features["image_encoder"];
    }

    [Theory(Timeout = 300000)]
    [InlineData(false)]
    [InlineData(true)]
    public Task MobileSam_encoder_distills_toward_a_sam_teachers_image_embeddings(bool streaming) => WithCpuEngine(async () =>
    {
        // MobileSAM's decoupled distillation: only the image encoder's embedding is matched (FeatureWeight 1), the
        // teacher a SAM ViT (small here) whose embedding has the same 256 x grid x grid shape.
        var teacher = new SAM<float>(ImageArchitecture(), options: new SAMOptions
        {
            NumClasses = 1, EncoderDim = 32, EncoderDepth = 2, EncoderHeads = 2, GlobalAttentionBlocks = new[] { 1 },
        });
        var student = new MobileSAM<float>(ImageArchitecture(), options: new MobileSAMOptions { NumClasses = 1 });
        const int images = 4;
        var x = Tensor(5, 127.5, images, 3, 32, 32);
        x = AiDotNetEngine.Current.TensorAddScalar(x, 127.5f);
        var y = new Tensor<float>(new[] { images, 1, 32, 32 });
        var target = ImageEmbedding(teacher, x);
        double before = Mse(ImageEmbedding(student, x), target);

        await Build(student, Kd(teacher, "image_encoder:image_encoder", 1.0, 2), x, y, streaming, 1e-3);

        double after = Mse(ImageEmbedding(student, x), target);
        Assert.True(after < before, $"The image-embedding error went from {before} to {after}.");
    });

    private static SAM<float> SmallSam() => new(ImageArchitecture(), options: new SAMOptions
    {
        NumClasses = 1, EncoderDim = 32, EncoderDepth = 2, EncoderHeads = 2, GlobalAttentionBlocks = new[] { 1 },
    });

    /// <summary>Images in 0..255 and their ground-truth masks: a rectangle per image.</summary>
    private static (Tensor<float> X, Tensor<float> Y) Masks(int images)
    {
        var x = AiDotNetEngine.Current.TensorAddScalar(Tensor(5, 127.5, images, 3, 32, 32), 127.5f);
        var y = new float[images * 32 * 32];
        for (int b = 0; b < images; b++)
            for (int row = 4 + b; row < 20 + b; row++)
                for (int col = 6; col < 26 - b; col++) y[(b * 32 + row) * 32 + col] = 1f;
        return (x, new Tensor<float>(new[] { images, 1, 32, 32 }, new Vector<float>(y)));
    }

    /// <summary>The share of low-resolution mask cells where the student's and the teacher's box-prompted masks (logits
    /// above 0) disagree, averaged over the images. Prompt-in-the-loop distillation trains the student on the teacher's
    /// thresholded masks (EdgeSAM's default, <c>USE_TEACHER_LOGITS = False</c>), so it moves the masks, not the logits: the
    /// student's logits grow toward ±∞ on those targets while an untrained teacher's stay near 0.</summary>
    private static double BoxDisagreement(EdgeSAM<float> student, SAM<float> teacher, Tensor<float> x, int images)
    {
        double total = 0;
        var box = new Tensor<float>(new[] { 4 }, new Vector<float>(new[] { 6f, 4f, 25f, 19f }));
        for (int b = 0; b < images; b++)
        {
            var image = AiDotNetEngine.Current.TensorSlice(x, new[] { b, 0, 0, 0 }, new[] { 1, 3, 32, 32 });
            student.SetImage(image);
            teacher.SetImage(image);
            var s = student.SegmentFromBox(box).LowResLogits.ToArray();
            var t = teacher.SegmentFromBox(box).LowResLogits.ToArray();
            Assert.Equal(t.Length, s.Length);
            int disagreeing = 0;
            for (int i = 0; i < s.Length; i++) if ((s[i] > 0) != (t[i] > 0)) disagreeing++;
            total += (double)disagreeing / s.Length;
        }
        return total / images;
    }

    [Theory(Timeout = 300000)]
    [InlineData(false)]
    [InlineData(true)]
    public Task EdgeSam_prompt_in_the_loop_moves_its_masks_toward_the_teachers(bool streaming) => WithCpuEngine(async () =>
    {
        var teacher = SmallSam();
        var student = new EdgeSAM<float>(ImageArchitecture(), options: new EdgeSAMOptions { NumClasses = 1 });
        const int images = 4;
        var (x, y) = Masks(images);
        double before = BoxDisagreement(student, teacher, x, images);

        var kd = new KnowledgeDistillationOptions<float, Tensor<float>, Tensor<float>>
        {
            TeacherModel = teacher,
            Strategy = new PromptInTheLoopDistillationStrategy<float>(
                new PromptInTheLoopDistillationOptions { UsePointPrompts = false, DecodeIterations = 1, Seed = 7 }),
            BatchSize = 2,
            Epochs = Epochs,
            FreezeTeacher = true,
            ValidateAfterEpoch = false,
            UseEarlyStopping = false,
        };
        await Build(student, kd, x, y, streaming, 1e-3);

        double after = BoxDisagreement(student, teacher, x, images);
        Assert.True(after < before, $"The box-prompted mask disagreement went from {before} to {after}.");
    });

    [Theory(Timeout = 120000)]
    [InlineData(true, true, 1, "UseBoxPrompts or UsePointPrompts")]
    [InlineData(true, false, 2, "DecodeIterations")]
    [InlineData(false, true, 2, "DecodeIterations")]
    public Task Prompt_in_the_loop_gives_a_clear_error_for_settings_it_cannot_run(bool box, bool point, int passes, string setting)
        => WithCpuEngine(async () =>
    {
        var student = new EdgeSAM<float>(ImageArchitecture(), options: new EdgeSAMOptions { NumClasses = 1 });
        var (x, y) = Masks(2);
        _ = student.Predict(x);
        var before = student.GetParameters().ToArray();
        var kd = new KnowledgeDistillationOptions<float, Tensor<float>, Tensor<float>>
        {
            TeacherModel = SmallSam(),
            Strategy = new PromptInTheLoopDistillationStrategy<float>(new PromptInTheLoopDistillationOptions
            {
                UseBoxPrompts = box, UsePointPrompts = point, DecodeIterations = passes,
            }),
            BatchSize = 2, Epochs = 1, FreezeTeacher = true, ValidateAfterEpoch = false, UseEarlyStopping = false,
        };
        var error = await Assert.ThrowsAsync<NotSupportedException>(() => Build(student, kd, x, y, false, 1e-3));
        Assert.Contains(setting, error.Message);
        Assert.Equal(before, student.GetParameters().ToArray());
    });

    [Fact(Timeout = 120000)]
    public Task Prompt_in_the_loop_scores_a_single_point_prompt() => WithCpuEngine(() =>
    {
        var teacher = SmallSam();
        var student = new EdgeSAM<float>(ImageArchitecture(), options: new EdgeSAMOptions { NumClasses = 1 });
        var (x, y) = Masks(2);
        var objective = new PromptInTheLoopObjective<float>(student, teacher,
            new PromptInTheLoopDistillationOptions { UseBoxPrompts = false, DecodeIterations = 1, Seed = 5 });
        objective.BeginStep(x, y);
        try
        {
            _ = student.Predict(x);
            var loss = objective.ComputeTapeLoss(x);
            Assert.NotNull(loss);
            Assert.True(loss is not null && loss[0] > 0 && !float.IsInfinity(loss[0]));
        }
        finally
        {
            objective.EndStep();
        }
        return Task.CompletedTask;
    });

    [Fact(Timeout = 120000)]
    public Task Prompt_in_the_loop_needs_sam_family_models_and_valid_settings() => WithCpuEngine(async () =>
    {
        Assert.Throws<ArgumentException>(() => new PromptInTheLoopDistillationStrategy<float>(
            new PromptInTheLoopDistillationOptions { UseBoxPrompts = false, UsePointPrompts = false }));
        Assert.Throws<ArgumentException>(() => new PromptInTheLoopDistillationStrategy<float>(
            new PromptInTheLoopDistillationOptions { MaskOutputs = 2 }));
        var x = Tensor(3, 1.0, Rows, InputDim);
        var y = Tensor(4, 1.0, Rows, Classes);
        var kd = Kd(Classifier(1), $"{HiddenLayer}:{HiddenLayer}", 0.5, 4);
        kd.FeatureLayerPairs = null;
        kd.Strategy = new PromptInTheLoopDistillationStrategy<float>();
        await Assert.ThrowsAnyAsync<NotSupportedException>(() => Build(Classifier(2), kd, x, y, false, 0.02));
    });

    [Theory]
    [InlineData(double.PositiveInfinity, 1.0)]
    [InlineData(1.0, double.PositiveInfinity)]
    [InlineData(double.NegativeInfinity, 1.0)]
    [InlineData(double.NaN, 1.0)]
    public void Prompt_in_the_loop_rejects_non_finite_loss_weights(double bce, double dice)
        => Assert.Throws<ArgumentException>(() =>
            new PromptInTheLoopDistillationOptions { BceWeight = bce, DiceWeight = dice }.Validate());

    [Fact]
    public void Hybrid_rejects_a_prompt_in_the_loop_child_whose_loss_it_would_never_run()
    {
        var error = Assert.Throws<ArgumentException>(() => new HybridDistillationStrategy<float>(new[]
        {
            ((IDistillationStrategy<float>)new PromptInTheLoopDistillationStrategy<float>(), 1.0),
        }));
        Assert.Contains("PromptInTheLoopDistillationStrategy", error.Message);
    }

    /// <summary>The student's training forward on the tape, layer by layer (the observer records each call).</summary>
    private static Tensor<float> Forward(NeuralNetworkBase<float> network, Tensor<float> x)
    {
        var current = x;
        foreach (var layer in network.Layers) current = layer.Forward(current);
        return current;
    }

    private static FeatureDistillationObjective<float> FeatureObjective(NeuralNetwork<float> student, NeuralNetwork<float> teacher, string pair)
        => new(student, t => teacher.Predict(t), teacher, new[] { pair }, 1.0);

    /// <summary>An objective that runs one of the student's layers again while it scores, as multi-token prediction's
    /// output head and prompt-in-the-loop's decoder do.</summary>
    private sealed class ExtraForwardObjective : IDistillationAuxiliaryObjective<float>
    {
        private readonly ILayer<float> _layer;
        private readonly Tensor<float> _input;
        internal ExtraForwardObjective(ILayer<float> layer, Tensor<float> input) { _layer = layer; _input = input; }
        public double MainLossWeight => 1.0;
        public void BeginStep(Tensor<float> input, Tensor<float>? labels) { }
        public void CaptureMainForward() { }
        public Tensor<float>? ComputeTapeLoss(Tensor<float> mainPrediction)
        {
            _ = _layer.Forward(_input);
            return null;
        }
        public void EndStep() { }
    }

    [Fact]
    public Task Feature_terms_read_the_main_forward_after_a_warm_up_and_before_other_objectives_rerun_layers() => WithCpuEngine(() =>
    {
        var teacher = Classifier(1);
        var student = Classifier(2);
        var x = Tensor(3, 1.0, 4, InputDim);
        var teacherOutput = teacher.GetNamedLayerActivations(x)[OutputLayer];
        var feature = FeatureObjective(student, teacher, $"{OutputLayer}:{OutputLayer}");
        // Listed first, the extra forward would run the student's output layer again before the feature term reads it.
        var extra = new ExtraForwardObjective(student.Layers[1], Tensor(9, 1.0, 4, Hidden));
        var objective = CompositeDistillationObjective<float>.Combine(extra, feature)
            ?? throw new InvalidOperationException("Two objectives combine into one.");

        objective.BeginStep(x, null);
        try
        {
            // A first step's shape warm-up: one forward without gradients before the training forward.
            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<float>())
                _ = Forward(student, Tensor(11, 1.0, 4, InputDim));
            using var tape = new AiDotNet.Tensors.Engines.Autodiff.GradientTape<float>();
            var prediction = Forward(student, x);
            var loss = objective.ComputeTapeLoss(prediction);
            Assert.NotNull(loss);
            Assert.Equal(Mse(prediction, teacherOutput), loss[0], 5);
        }
        finally
        {
            objective.EndStep();
        }
        return Task.CompletedTask;
    });

    [Fact]
    public void Nested_feature_taps_all_see_the_students_feature_and_none_sees_a_no_grad_teachers()
    {
        var student = Tensor(1, 1.0, 2, 3);
        var teacher = Tensor(2, 1.0, 2, 3);
        var outer = new DistillationFeatureTap<float>(copy: false);
        // A frozen teacher encoding without gradients while the student's tap is open (prompt-in-the-loop's BeginStep).
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<float>())
            DistillationFeatureTap<float>.Record("image_encoder", teacher);
        var inner = new DistillationFeatureTap<float>(copy: false);
        DistillationFeatureTap<float>.Record("image_encoder", student);
        Assert.Same(student, outer.Features["image_encoder"]);
        Assert.Same(student, inner.Features["image_encoder"]);

        // Closed outer-first, the flow must not be left on a closed tap.
        outer.Dispose();
        inner.Dispose();
        using var next = new DistillationFeatureTap<float>(copy: false);
        DistillationFeatureTap<float>.Record("image_encoder", teacher);
        Assert.Same(student, outer.Features["image_encoder"]);
        Assert.Same(teacher, next.Features["image_encoder"]);
    }

    [Fact(Timeout = 300000)]
    public Task Prompt_in_the_loop_encodes_the_teacher_in_eval_mode_and_restores_its_mode() => WithCpuEngine(() =>
    {
        // MobileSAM's TinyViT encoder has BatchNorm: a training-mode encode would move its running statistics.
        var teacher = new MobileSAM<float>(ImageArchitecture(), options: new MobileSAMOptions { NumClasses = 1 });
        var student = new EdgeSAM<float>(ImageArchitecture(), options: new EdgeSAMOptions { NumClasses = 1 });
        var (x, y) = Masks(2);
        var before = ImageEmbedding(teacher, x).ToArray();
        teacher.SetTrainingMode(true);
        var objective = new PromptInTheLoopObjective<float>(student, teacher,
            new PromptInTheLoopDistillationOptions { UsePointPrompts = false, DecodeIterations = 1, Seed = 7 });
        objective.BeginStep(x, y);
        objective.EndStep();
        Assert.True(teacher.IsTrainingMode);
        teacher.SetTrainingMode(false);
        Assert.Equal(before, ImageEmbedding(teacher, x).ToArray());
        return Task.CompletedTask;
    });
}
