using System.Diagnostics;
using AiDotNet.Models.Options;
using AiDotNet.PyTorchParity;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TransferLearning.DomainAdaptation;

/// <summary>
/// Time the production classifier's entire fit. Calling TrainWithTargetDomain for each update would reset
/// Glorot weights, momentum and the shuffle stream. The callbacks below only delimit groups of updates.
/// </summary>
internal sealed class DeepCoralBench(int seed) : IBenchmarkModel
{
    internal const int Features = 4096;
    internal const int Classes = 31;
    private const int Hidden = 32;
    private Classifier? _model;
    private Matrix<float>? _input;

    public long ParameterCount => (Features + 1L) * Hidden + (Hidden + 1L) * Classes;

    // One full batch from each domain. Values are signed multiples of 1/512 in both implementations.
    internal static Matrix<float> Domain(int rows, bool target)
    {
        var x = new Matrix<float>(rows, Features);
        for (int i = 0; i < rows; i++)
        {
            int sample = target ? (7 * i + 3) % rows : i;
            int shift = target ? 17 : 0;
            for (int j = 0; j < Features; j++)
                x[i, j] = (((73 * j + 79 * sample + 53 * j * sample + shift) & 255) - 128) / 512f;
        }
        return x;
    }

    internal TrainingReport Train(BenchmarkOptions options, string name)
    {
        if (options.Precision != "fp32" || seed < 0)
            throw new ArgumentException("Deep CORAL requires FP32 and a nonnegative 32-bit seed.");
        if (options.BatchSize < Classes || options.Epochs < 1 || options.TrainBatches < 1)
            throw new ArgumentException("Deep CORAL needs all 31 classes in each batch and a non-empty training schedule.");

        var data = Stopwatch.StartNew();
        var source = Domain(options.BatchSize, false);
        var target = Domain(options.BatchSize, true);
        var labels = new Vector<float>(Enumerable.Range(0, options.BatchSize).Select(i => (float)(i % Classes)).ToArray());
        data.Stop();

        var epochs = new List<double>();
        var timer = new Stopwatch();
        void Boundary(int steps)
        {
            if (steps % options.TrainBatches != 0) return;
            int epoch = steps / options.TrainBatches;
            BenchStats.SynchronizeDevice();
            if (epoch > 0)
            {
                timer.Stop();
                epochs.Add(timer.Elapsed.TotalSeconds);
                if (BenchStats.ProfileRangeRequested && epoch == options.Epochs) BenchStats.ProfilerStop();
                BenchmarkPhaseTelemetry.Mark(name, $"training-epoch-{epoch - 1}-complete");
            }
            if (epoch == options.Epochs) return;
            if (BenchStats.ProfileRangeRequested && epoch == options.Epochs - 1) BenchStats.ProfilerStart();
            BenchmarkPhaseTelemetry.Mark(name, $"training-epoch-{epoch}");
            timer.Restart();
        }

        _model = new Classifier(new DeepCoralClassifierOptions<float>
        {
            HiddenUnits = Hidden,
            Seed = seed,
            Epochs = checked(options.Epochs * options.TrainBatches),
            BatchSize = options.BatchSize,
            AdaptationWeight = 1.0,
            LearningRate = 0.01,
            Momentum = 0.9,
            WeightDecay = 0.0005
        }, source, labels, target, Boundary);

        using var monitor = ResourceMonitor.Start();
        var total = Stopwatch.StartNew();
        _model.TrainWithTargetDomain(source, labels, target);
        total.Stop();
        if (epochs.Count != options.Epochs) throw new InvalidOperationException("Incomplete Deep CORAL fit.");
        var steady = epochs.Skip(epochs.Count > 1 ? 1 : 0).OrderBy(x => x).ToList();
        return new TrainingReport(epochs.ToArray(), total.Elapsed.TotalSeconds, steady.Average(),
            BenchStats.Quantile(steady, 0.5), BenchStats.Quantile(steady, 0.25), BenchStats.Quantile(steady, 0.75),
            options.TrainBatches, 0, data.Elapsed.TotalSeconds, monitor.Summary(), _model.InitialLoss, _model.Objective());
    }

    internal Matrix<float> Probabilities(Matrix<float> x)
        => (_model ?? throw new InvalidOperationException("Train before inference.")).PredictProbabilities(x);

    public void LoadSyntheticBatch(int batchSize) => _input = Domain(batchSize, false);
    public void Forward() => GC.KeepAlive(Probabilities(_input ?? throw new InvalidOperationException("Load a batch first.")));

    // Fail closed if the harness ever attempts to drive the classifier through the neural-network step loop.
    void IBenchmarkModel.Backward() => throw new NotSupportedException("Deep CORAL requires a single fit.");
    void IBenchmarkModel.Step() => throw new NotSupportedException("Deep CORAL requires a single fit.");
    (Tensor<float> Input, Tensor<float> Label) IBenchmarkModel.CurrentBatch
    {
        get => throw new NotSupportedException("Deep CORAL trains on both domains.");
        set => throw new NotSupportedException("Deep CORAL trains on both domains.");
    }

    private sealed class Classifier(DeepCoralClassifierOptions<float> options, Matrix<float> source,
        Vector<float> labels, Matrix<float> target, Action<int> boundary) : DeepCoralClassifier<float>(options)
    {
        internal double InitialLoss { get; private set; }

        // Both arms evaluate this full-batch objective before and after all updates, outside steady-state timing.
        internal double Objective()
        {
            var probabilities = PredictProbabilities(source);
            double crossEntropy = 0;
            for (int i = 0; i < source.Rows; i++)
                crossEntropy -= Math.Log(probabilities[i, (int)labels[i]]);
            return crossEntropy / source.Rows + ComputeCoralLoss(source, target);
        }

        protected override void InitializeAlignment(int hiddenUnits, int outputUnits, Random random)
        {
            base.InitializeAlignment(hiddenUnits, outputUnits, random);
            InitialLoss = Objective();
            boundary(0);
        }

        protected override void OnAdaptationEpochCompleted(int epoch)
        {
            base.OnAdaptationEpochCompleted(epoch);
            boundary(epoch + 1);
        }
    }
}
