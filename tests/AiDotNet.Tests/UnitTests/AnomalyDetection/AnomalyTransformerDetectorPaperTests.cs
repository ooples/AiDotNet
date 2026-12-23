using System.Threading.Tasks;
using AiDotNet.AnomalyDetection;
using AiDotNet.AnomalyDetection.TimeSeries;
using AiDotNet.Enums;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;
using static AiDotNet.Tests.UnitTests.AnomalyDetection.NeuralDetectorReferenceTests;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>
/// Xu et al. 2022: training steps and whole runs against the paper's formulas, the authors' program and PyOD in PyTorch
/// (scripts/reference-fixtures/anomaly_transformer.py).
/// </summary>
public class AnomalyTransformerDetectorPaperTests
{
    private const int Seeds = 30;

    private static readonly Lazy<JObject> Reference = new(() => ReadFixture("anomaly_transformer_reference.json"));

    /// <summary>The scores before training and the weights and scores after 1 and 6 Adam steps, from PyTorch's starting weights.</summary>
    /// <remarks>The last two cases train with dropout, whose masks both programs draw from the same sequence of numbers.</remarks>
    [Theory(Timeout = 120000)]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    public async Task TrainingAndScores_MatchPyTorch(int index)
    {
        await Task.Yield();
        var expected = Child(Child(Reference.Value, "steps"), index);
        int Number(string name) => Child(expected, name).Value<int>();
        int columns = Number("columns"), window = Number("window"), windows = 4;
        var variant = (AnomalyTransformerVariant)Enum.Parse(typeof(AnomalyTransformerVariant), Child(expected, "variant").ToString());
        double dropoutRate = Child(expected, "dropout").Value<double>();
        var shape = new AnomalyTransformerShape(columns, window, Number("width"), Number("heads"), Number("layers"), Number("forward"),
            dropoutRate, variant == AnomalyTransformerVariant.PyOD);
        double[] start = Values(expected, "start");
        Assert.Equal(AnomalyTransformerNetwork<double>.ParameterCount(shape), start.Length);
        var network = AnomalyTransformerNetwork<double>.Restore(shape, new Vector<double>(start));
        var detector = new AnomalyTransformerDetector<double>(shape.ModelDim, shape.Heads, window, variant: variant,
            numLayers: shape.Layers, associationWeight: Child(expected, "weight").Value<double>(), dropoutRate: dropoutRate,
            feedForwardDim: shape.FeedForwardDim);
        double[] rows = Values(expected, "windows");

        (Tensor<double> Input, Tensor<double> Target) Batch(int first, int count)
        {
            // One window after the other, as one series
            int size = window * columns;
            var series = AnomalyTensorOps.FromDoubles<double>(rows.Skip(first * size).Take(count * size).ToArray(), count * window, columns);
            return detector.Windows(AnomalyTransformerDetector<double>.Neighbours(series),
                Enumerable.Range(0, count).Select(i => i * window).ToArray(), window);
        }

        double[] Scores()
        {
            var (input, target) = Batch(0, windows);
            return detector.ScoreWindows(network, target, network.Forward(input, windows));
        }

        AssertClose(Values(expected, "output"), network.Forward(Batch(0, windows).Input, windows).Reconstruction.ToArray(), 1e-9);
        AssertClose(Values(expected, "score"), Scores(), 1e-9);
        var uniforms = new Uniforms();
        for (int step = 0; step < 6; step++)
        {
            var (input, target) = Batch(step % 2 == 0 ? 0 : 2, 2);
            detector.TrainStep(network, input, target, 2, 0.01, uniforms);
            if (step == 0) AssertClose(Values(expected, "first"), network.Parameters.ToArray(), 1e-7);
        }

        AssertClose(Values(expected, "trained"), network.Parameters.ToArray(), 1e-6);
        AssertClose(Values(expected, "trained_score"), Scores(), 1e-6);
    }

    // The sequence of the generator script
    private sealed class Uniforms : Random
    {
        private long _state = 1;

        public override double NextDouble()
        {
            _state = (_state * 1103515245 + 12345) % (1L << 31);
            return _state / (double)(1L << 31);
        }
    }

    /// <summary>
    /// Whole runs from PyTorch's starting weights, with all windows in one batch so that nothing is random: windows, learning rate
    /// decay, early stopping, the weights kept, temperature and threshold.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(0)]
    [InlineData(1)]
    public async Task WholeRun_MatchesPyTorch(int index)
    {
        await Task.Yield();
        var (train, query) = Data();
        var expected = Child(Child(Reference.Value, "runs"), index);
        var detector = index == 0
            ? new AnomalyTransformerDetector<double>(12, 3, 15, 40, 0.005, 0.05, numLayers: 1, batchSize: 64, associationWeight: 1.0, step: 4,
                feedForwardDim: 20, temperature: 5.0, learningRateDecay: 0.95, validationFraction: 0.3, patience: 2)
            : new AnomalyTransformerDetector<double>(16, 2, 20, 4, 1e-3, variant: AnomalyTransformerVariant.AuthorsCode, numLayers: 2,
                batchSize: 256, feedForwardDim: 32, learningRateDecay: 0.7);
        int epochs = detector.FitFrom(train, new Vector<double>(Values(expected, "start")));
        Assert.Equal(Child(expected, "epochs").Value<int>(), epochs);
        AssertClose(Values(expected, "scores"), detector.ScoreAnomalies(query).ToArray(), 1e-9);
        AssertClose(new[] { Child(expected, "threshold").Value<double>() }, new[] { detector.Threshold }, 1e-9);
    }

    /// <summary>Over random seeds, the scores and thresholds of whole runs are distributed like the reference's.</summary>
    /// <remarks>
    /// Of 6 trials each in Python, the comparison noticed a shift of one standard deviation 3 times for the paper's version and 4 times
    /// for PyOD's, and a tripled spread every time. For the authors' code and the options case it noticed neither: a few seeds there
    /// score far above all others, and most scores are nearly 0. Those two are mainly tested by the two tests above.
    /// </remarks>
    [Theory(Timeout = 600000)]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public async Task Detector_ScoresLikeTheReferenceOverSeeds(int index)
    {
        await Task.Yield();
        var (train, query) = Data();
        var expected = Child(Child(Reference.Value, "detectors"), index);
        string option = Child(expected, "option").ToString();
        var scores = new double[Seeds][];
        var thresholds = new double[Seeds];
        for (int seed = 0; seed < Seeds; seed++)
        {
            var detector = option switch
            {
                "paper" => Small(seed, AnomalyTransformerVariant.Paper, batchSize: 8),
                "code" => Small(seed, AnomalyTransformerVariant.AuthorsCode, batchSize: 32),
                "pyod" => new AnomalyTransformerDetector<double>(16, 2, 20, 2, 1e-3, randomSeed: seed, variant: AnomalyTransformerVariant.PyOD,
                    numLayers: 2),
                _ => new AnomalyTransformerDetector<double>(12, 3, 15, 6, 2e-3, 0.05, seed, numLayers: 1, batchSize: 16, associationWeight: 1.0,
                    step: 4, dropoutRate: 0.1, feedForwardDim: 20, temperature: 5.0, learningRateDecay: 0.8, validationFraction: 0.3, patience: 1),
            };
            detector.Fit(train);
            scores[seed] = detector.ScoreAnomalies(query).ToArray();
            thresholds[seed] = detector.Threshold;
        }

        // The rows, then the threshold
        AssertSameDistributions(
            Enumerable.Range(0, query.Rows).Select(i => scores.Select(s => s[i]).ToArray()).Concat(new[] { thresholds }).ToArray(),
            Enumerable.Range(0, query.Rows).Select(i => Values(Child(expected, "scores"), i)).Concat(new[] { Values(expected, "thresholds") }).ToArray(),
            option);
    }

    [Fact(Timeout = 120000)]
    public async Task Variants_SetTheirDefaults_AndGivenValuesWin()
    {
        await Task.Yield();
        var paper = new AnomalyTransformerDetector<double>();
        var code = new AnomalyTransformerDetector<double>(variant: AnomalyTransformerVariant.AuthorsCode);
        var pyod = new AnomalyTransformerDetector<double>(variant: AnomalyTransformerVariant.PyOD);
        foreach (var detector in new[] { paper, code, pyod })
        {
            Assert.Equal((512, 8, 3, 100, 3.0),
                (detector.ModelDim, detector.NumHeads, detector.NumLayers, detector.SeqLength, detector.AssociationWeight));
        }

        Assert.Equal((100, 32, 0.5, 0.0, 512, 1.0, 0.2, 3, true), Settings(paper));
        Assert.Equal((1, 256, 0.5, 0.0, 512, 50.0, 0.0, null, true), Settings(code));
        Assert.Equal((1, 32, 1.0, 0.1, 2048, 1.0, 0.0, null, false), Settings(pyod));
        var own = new AnomalyTransformerDetector<double>(variant: AnomalyTransformerVariant.PyOD, step: 7, batchSize: 5, learningRateDecay: 0.9,
            dropoutRate: 0.2, feedForwardDim: 9, temperature: 2.0, validationFraction: 0.1, patience: 4, standardize: true);
        Assert.Equal((7, 5, 0.9, 0.2, 9, 2.0, 0.1, 4, true), Settings(own));
        Assert.Equal(AnomalyTransformerVariant.PyOD, own.Variant);
        Assert.Equal(30, new AnomalyTransformerDetector<double>(seqLength: 30).Step);
        Assert.Null(new AnomalyTransformerDetector<double>(validationFraction: 0.0).Patience);
    }

    private static (int, int, double, double, int, double, double, int?, bool) Settings(AnomalyTransformerDetector<double> d)
        => (d.Step, d.BatchSize, d.LearningRateDecay, d.DropoutRate, d.FeedForwardDim, d.Temperature, d.ValidationFraction, d.Patience, d.Standardize);

    [Fact(Timeout = 120000)]
    public async Task WrongOptionsAndInputs_AreRefused()
    {
        await Task.Yield();
        void Refused<TError>(Func<AnomalyTransformerDetector<double>> create) where TError : ArgumentException => Assert.Throws<TError>(create);
        Refused<ArgumentOutOfRangeException>(() => new(modelDim: 0));
        Refused<ArgumentOutOfRangeException>(() => new(numHeads: 0));
        Refused<ArgumentException>(() => new(modelDim: 10, numHeads: 4));
        Refused<ArgumentOutOfRangeException>(() => new(seqLength: 1));
        Refused<ArgumentOutOfRangeException>(() => new(epochs: 0));
        Refused<ArgumentOutOfRangeException>(() => new(learningRate: double.NaN));
        Refused<ArgumentOutOfRangeException>(() => new(variant: (AnomalyTransformerVariant)3));
        Refused<ArgumentOutOfRangeException>(() => new(numLayers: 0));
        Refused<ArgumentOutOfRangeException>(() => new(batchSize: 0));
        Refused<ArgumentOutOfRangeException>(() => new(associationWeight: -1));
        Refused<ArgumentOutOfRangeException>(() => new(step: 0));
        Refused<ArgumentOutOfRangeException>(() => new(dropoutRate: 1));
        Refused<ArgumentOutOfRangeException>(() => new(feedForwardDim: 0));
        Refused<ArgumentOutOfRangeException>(() => new(temperature: double.NaN));
        Refused<ArgumentOutOfRangeException>(() => new(learningRateDecay: 0));
        Refused<ArgumentOutOfRangeException>(() => new(validationFraction: 1));
        Refused<ArgumentOutOfRangeException>(() => new(patience: 0));
        Refused<ArgumentException>(() => new(validationFraction: 0, patience: 2));

        var (train, query) = Data();
        Assert.Throws<InvalidOperationException>(() => Small(1).ScoreAnomalies(query));
        Assert.Throws<ArgumentException>(() => Small(1).Fit(Rows(train, 0, 19)));
        Assert.Throws<ArgumentException>(() => new AnomalyTransformerDetector<double>(16, 2, 20, 1, validationFraction: 0.05).Fit(train));
        var missing = Rows(train, 0, 40);
        missing[3, 1] = double.NaN;
        Assert.ThrowsAny<ArgumentException>(() => Small(1).Fit(missing));
        var fitted = Small(1);
        fitted.Fit(Rows(train, 0, 60));
        Assert.Throws<ArgumentException>(() => fitted.ScoreAnomalies(new Matrix<double>(30, 3)));
        Assert.ThrowsAny<ArgumentException>(() => fitted.ScoreAnomalies(missing));
    }

    /// <summary>Every row gets a score, whatever the length of the series and the step.</summary>
    [Fact(Timeout = 120000)]
    public async Task RowsAfterTheLastWindow_AndShortSeries_AreScored()
    {
        await Task.Yield();
        var (train, query) = Data();
        var detector = Small(2);
        detector.Fit(train);
        double[] all = detector.ScoreAnomalies(query).ToArray();
        // Windows side by side: the first 40 rows do not depend on the 10 after them, which are scored in the window of the last 20
        Assert.Equal(all.Take(40).ToArray(), detector.ScoreAnomalies(Rows(query, 0, 40)).ToArray(), Close);
        Assert.Equal(all.Skip(40).ToArray(), detector.ScoreAnomalies(Rows(query, 30, 20)).ToArray().Skip(10).ToArray(), Close);
        foreach (int length in new[] { 1, 2, 19 })
        {
            double[] scores = detector.ScoreAnomalies(Rows(query, 0, length)).ToArray();
            Assert.Equal(length, scores.Length);
            Assert.All(scores, s => Assert.True(s >= 0.0 && s <= double.MaxValue));
        }

        // A step beyond the window leaves gaps between PyOD's windows
        var gaps = new AnomalyTransformerDetector<double>(8, 2, 10, 1, variant: AnomalyTransformerVariant.PyOD, step: 25, numLayers: 1);
        gaps.Fit(train);
        Assert.All(gaps.ScoreAnomalies(query).ToArray(), s => Assert.True(s > 0.0 && s <= double.MaxValue));

        // Constant columns, one column, and a series that is one window
        var constant = new Matrix<double>(20, 1);
        for (int i = 0; i < 20; i++) constant[i, 0] = 4.0;
        var single = Small(3);
        single.Fit(constant);
        Assert.All(single.ScoreAnomalies(constant).ToArray(), s => Assert.True(s >= 0.0 && s <= double.MaxValue));
    }

    /// <summary>The threshold leaves the contamination of the held-out rows above it, not of all training rows.</summary>
    [Fact(Timeout = 120000)]
    public async Task Threshold_ComesFromTheHeldOutRows()
    {
        await Task.Yield();
        var (train, _) = Data();
        var detector = new AnomalyTransformerDetector<double>(16, 2, 20, 2, 1e-3, 0.1, numLayers: 1, feedForwardDim: 16);
        detector.Fit(train);
        var training = detector.TrainingScores;
        Assert.NotNull(training);
        double[] scores = training is null ? Array.Empty<double>() : training.ToArray();
        Assert.Equal(train.Rows, scores.Length);
        double[] held = scores.Skip(184).OrderBy(s => s).ToArray();
        Assert.Equal(46, held.Length);
        Assert.Equal(held[40] + 0.5 * (held[41] - held[40]), detector.Threshold, 1e-12);
    }

    [Fact(Timeout = 120000)]
    public async Task SavingCopyingAndRefitting_KeepTheResult()
    {
        await Task.Yield();
        var (train, query) = Data();
        foreach (AnomalyTransformerVariant variant in Enum.GetValues(typeof(AnomalyTransformerVariant)))
        {
            CheckCopies<double>(variant, train, query);
            CheckCopies<float>(variant, Single(train), Single(query));
        }
    }

    private static void CheckCopies<T>(AnomalyTransformerVariant variant, Matrix<T> train, Matrix<T> query)
    {
        AnomalyTransformerDetector<T> Create() => new(8, 2, 20, 1, 1e-3, 0.05, 3, variant, 1, 16, dropoutRate: 0.1, feedForwardDim: 8);
        var detector = Create();
        detector.Fit(train);
        var expected = detector.ScoreAnomalies(query).ToArray();
        var loaded = Create();
        loaded.Deserialize(detector.Serialize());
        var again = Create();
        again.Fit(train);
        foreach (var copy in new[] { loaded, (AnomalyTransformerDetector<T>)detector.DeepCopy(), again })
        {
            Assert.Equal(expected, copy.ScoreAnomalies(query).ToArray());
            Assert.Equal(detector.Predict(query).ToArray(), copy.Predict(query).ToArray());
        }
    }

    /// <summary>
    /// The spike of the query has the highest score in PyOD's variant, as in 39 of the reference's 40 seeds, and is labelled, as in all
    /// 40. The paper's and the authors' versions trained this briefly do not rank it first reliably (17 and 0 of 40 seeds), so for
    /// them only the comparison over seeds says something.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task PyOD_FindsTheSpike()
    {
        await Task.Yield();
        var (train, query) = Data();
        var detector = Small(1, AnomalyTransformerVariant.PyOD, batchSize: 32);
        detector.Fit(train);
        double[] scores = detector.ScoreAnomalies(query).ToArray();
        Assert.Equal(17, Array.IndexOf(scores, scores.Max()));
        Assert.Equal(-1.0, detector.Predict(query)[17]);
    }

    private static AnomalyTransformerDetector<double> Small(int seed, AnomalyTransformerVariant variant = AnomalyTransformerVariant.Paper,
        int batchSize = 8) => new(16, 2, 20, learningRate: 1e-3, randomSeed: seed, variant: variant, numLayers: 2, batchSize: batchSize,
        feedForwardDim: 32, epochs: variant == AnomalyTransformerVariant.PyOD ? 2 : null);

    private static bool Close(double a, double b) => Math.Abs(a - b) <= 1e-12 * Math.Max(1.0, Math.Abs(a));

    private static (Matrix<double> Train, Matrix<double> Query) Data()
    {
        int columns = Child(Reference.Value, "columns").Value<int>();
        Matrix<double> Read(string name)
        {
            double[] values = Values(Reference.Value, name);
            return AnomalyTensorOps.FromDoubles<double>(values, values.Length / columns, columns).ToMatrix();
        }

        return (Read("train"), Read("query"));
    }

    private static Matrix<double> Rows(Matrix<double> x, int first, int count)
    {
        var rows = new Matrix<double>(count, x.Columns);
        for (int i = 0; i < count; i++)
        {
            for (int j = 0; j < x.Columns; j++) rows[i, j] = x[first + i, j];
        }

        return rows;
    }
}
