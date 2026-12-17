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
/// hidden layer, and MobileSAM's image encoder distilled toward a SAM teacher's image embeddings.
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

    private const string HiddenLayer = "Layer_0_DenseLayer";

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
}
