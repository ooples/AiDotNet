using System.IO;
using System.Threading.Tasks;
using AiDotNet.AnomalyDetection;
using AiDotNet.AnomalyDetection.NeuralNetwork;
using AiDotNet.AnomalyDetection.TimeSeries;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>
/// The neural detectors through the model builder: the built, saved, loaded and copied results give the same scores, threshold and labels.
/// </summary>
public class NeuralDetectorFacadeTests
{
    [Theory(Timeout = 300000)]
    [InlineData("Autoencoder")]
    [InlineData("VAE")]
    [InlineData("DAGMM")]
    [InlineData("DeepSVDD")]
    [InlineData("DeepSVDD, soft boundary")]
    [InlineData("AnoGAN")]
    [InlineData("GANomaly")]
    [InlineData("GANomaly, authors' code")]
    [InlineData("AnomalyTransformer")]
    [InlineData("AnomalyTransformer, authors' code")]
    [InlineData("AnomalyTransformer, PyOD")]
    public async Task BuildSaveLoadCopy_KeepsTheResult(string name)
    {
        await Check<double>(name);
        await Check<float>(name);
    }

    // Settings away from the defaults, so that one the file or the copy forgets shows
    private static AnomalyDetectorBase<T> Create<T>(string name) => name switch
    {
        "Autoencoder" => new AutoencoderDetector<T>(new[] { 8, 3 }, 3, contamination: 0.05, activation: ActivationFunction.Tanh),
        "VAE" => new VAEDetector<T>(3, new[] { 8 }, new[] { 6 }, 3, contamination: 0.05, batchNormalization: true, scoreSamples: 2),
        "DAGMM" => new DAGMMDetector<T>(2, new[] { 8 }, new[] { 5 }, 2, 3, contamination: 0.05),
        "DeepSVDD" => new DeepSVDDDetector<T>(new[] { 8, 4 }, 3, contamination: 0.05, useAutoencoder: true, batchNormalization: true),
        "DeepSVDD, soft boundary" => new DeepSVDDDetector<T>(new[] { 8, 4 }, 4, contamination: 0.05, nu: 0.1, warmUpEpochs: 1),
        "AnoGAN" => new AnoGANDetector<T>(3, new[] { 8 }, new[] { 6 }, 3, inferenceSteps: 5, contamination: 0.05, restarts: 2),
        "GANomaly" => new GANomalyDetector<T>(3, new[] { 8 }, 3, contamination: 0.05),
        "GANomaly, authors' code" => new GANomalyDetector<T>(3, new[] { 8 }, 3, contamination: 0.05, variant: GANomalyVariant.AuthorsCode),
        "AnomalyTransformer" => Transformer<T>(AnomalyTransformerVariant.Paper),
        "AnomalyTransformer, authors' code" => Transformer<T>(AnomalyTransformerVariant.AuthorsCode),
        "AnomalyTransformer, PyOD" => Transformer<T>(AnomalyTransformerVariant.PyOD),
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, "Unknown detector."),
    };

    private static AnomalyTransformerDetector<T> Transformer<T>(AnomalyTransformerVariant variant)
        => new(8, 2, 12, 2, 1e-3, 0.05, variant: variant, numLayers: 1, batchSize: 16, feedForwardDim: 8);

    private static async Task Check<T>(string name)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        Matrix<T> Data(int rows, int seed)
        {
            var random = new Random(seed);
            var x = new Matrix<T>(rows, 3);
            for (int i = 0; i < rows; i++)
            {
                x[i, 0] = ops.FromDouble(Math.Sin(i / 4.0) + 0.1 * random.NextDouble());
                x[i, 1] = ops.FromDouble(2.0 * Math.Cos(i / 7.0) + 0.1 * random.NextDouble());
                x[i, 2] = ops.FromDouble(random.NextDouble());
            }

            return x;
        }

        var train = Data(150, 1);
        var query = Data(40, 2);
        query[9, 0] = ops.FromDouble(8.0);
        var result = await new AiModelBuilder<T, Matrix<T>, Vector<T>>()
            .ConfigureModel(Create<T>(name))
            .ConfigureDataLoader(new InMemoryDataLoader<T, Matrix<T>, Vector<T>>(train, new Vector<T>(train.Rows)))
            .BuildAsync();
        var built = Assert.IsAssignableFrom<AnomalyDetectorBase<T>>(result.Model);
        T[] labels = result.Predict(query).ToArray();
        T[] scores = built.ScoreAnomalies(query).ToArray();
        Assert.All(labels, label => Assert.Equal(1.0, Math.Abs(ops.ToDouble(label))));
        Assert.True(scores.Distinct().Count() > 1, "Every row has the same score.");

        void Same(IFullModel<T, Matrix<T>, Vector<T>> model, IFullModel<T, Matrix<T>, Vector<T>>? inner)
        {
            Assert.Equal(labels, model.Predict(query).ToArray());
            var detector = Assert.IsAssignableFrom<AnomalyDetectorBase<T>>(inner);
            Assert.NotSame(built, detector);
            Assert.Equal(scores, detector.ScoreAnomalies(query).ToArray());
            Assert.Equal(built.Threshold, detector.Threshold);
        }

        string path = Path.Combine(Path.GetTempPath(), "aidotnet-neural-" + Guid.NewGuid().ToString("N") + ".model");
        try
        {
            using (ModelPersistenceGuard.InternalOperation())
            {
                result.SaveModel(path);
                var loaded = AiModelResult<T, Matrix<T>, Vector<T>>.LoadModel(path, _ => Create<T>(name));
                Same(loaded, loaded.Model);
            }

            foreach (var copy in new[] { result.DeepCopy(), result.Clone() })
            {
                Same(copy, Assert.IsType<AiModelResult<T, Matrix<T>, Vector<T>>>(copy).Model);
            }
        }
        finally
        {
            File.Delete(path);
        }
    }
}
