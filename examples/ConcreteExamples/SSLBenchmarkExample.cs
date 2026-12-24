using AiDotNet.Interfaces;
using AiDotNet.SelfSupervisedLearning;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Examples.ConcreteExamples;

/// <summary>
/// Pretrains a small vision transformer with several self-supervised methods and compares what each one learned.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Pretraining sees only the images. The labels are used afterwards, to measure how well images
/// of the same class ended up near each other (k-nearest neighbours). The images here are generated, so the numbers say
/// nothing about published results; put your own images into <see cref="Images"/> to compare the methods on real data.</para>
/// </remarks>
public static class SSLBenchmarkExample
{
    private const int ImageSize = 32;
    private const int Channels = 3;
    private const int Classes = 4;
    private const int FeatureSize = 64;

    /// <summary>Pretrains with every method and prints its last loss and its k-NN accuracy.</summary>
    public static void RunBenchmark()
    {
        var (training, trainingLabels) = Images(count: 256, seed: 1);
        var (validation, validationLabels) = Images(count: 64, seed: 2);
        var evaluation = new SelfSupervisedLearningEvaluationData<float>(training, trainingLabels, validation, validationLabels);

        foreach (var create in new Func<SelfSupervisedVisionTransformer<float>, SelfSupervisedLearningConfig<float>, ISelfSupervisedLearningMethod<float>>[]
        {
            (encoder, config) => new SimCLR<float>(encoder, FeatureSize, config),
            (encoder, config) => new MoCoV2<float>(encoder, FeatureSize, config),
            (encoder, config) => new BYOL<float>(encoder, FeatureSize, config),
            (encoder, config) => new DINO<float>(encoder, FeatureSize, config),
            (encoder, config) => new MAE<float>(encoder, config),
        })
        {
            // Everything that is not set here keeps the method's published value.
            var config = new SelfSupervisedLearningConfig<float>
            {
                PretrainingEpochs = 5,
                BatchSize = 32,
                Seed = 42,
                EnableKNNEvaluation = true,
                MoCo = new MoCoConfig { QueueSize = 256 },
            };
            var method = create(Encoder(), config);
            var result = new SelfSupervisedLearningSession<float>(method, config).Train(training, evaluation);
            Console.WriteLine($"{method.Name}: {result.EpochsTrained} epochs in {result.TrainingTimeSeconds:F1} s, k-NN accuracy {result.KNNAccuracy:P1}");
        }
    }

    private static SelfSupervisedVisionTransformer<float> Encoder() => new(new SelfSupervisedVisionTransformerOptions
    {
        ImageHeight = ImageSize,
        ImageWidth = ImageSize,
        Channels = Channels,
        PatchSize = 8,
        EmbeddingDimension = FeatureSize,
        Depth = 2,
        Heads = 4,
        Seed = 42,
    });

    // Each class has a stripe pattern of its own, under noise. Pixel values lie between 0 and 1.
    private static (Tensor<float> Images, int[] Labels) Images(int count, int seed)
    {
        var random = RandomHelper.CreateSeededRandom(seed);
        var images = new Tensor<float>(new[] { count, Channels, ImageSize, ImageSize });
        var labels = new int[count];
        for (int n = 0; n < count; n++)
        {
            labels[n] = n % Classes;
            double angle = Math.PI * labels[n] / Classes, phase = random.NextDouble() * 2 * Math.PI;
            for (int c = 0; c < Channels; c++)
                for (int y = 0; y < ImageSize; y++)
                    for (int x = 0; x < ImageSize; x++)
                    {
                        double stripe = Math.Sin((0.8 * ((x * Math.Cos(angle)) + (y * Math.Sin(angle)))) + phase);
                        images[n, c, y, x] = (float)Math.Min(1, Math.Max(0, 0.5 + (0.3 * stripe) + (0.2 * (random.NextDouble() - 0.5))));
                    }
        }

        return (images, labels);
    }
}
