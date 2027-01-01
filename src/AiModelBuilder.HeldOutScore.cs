using AiDotNet.Enums;
using AiDotNet.Models.Inputs;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;

namespace AiDotNet;

public partial class AiModelBuilder<T, TInput, TOutput>
{
    /// <summary>
    /// The fitness calculator the user chose, on the builder or else on the optimizer's options, or null when neither has
    /// one and the default rule applies.
    /// </summary>
    private IFitnessCalculator<T, TInput, TOutput>? ChosenFitnessCalculator(OptimizationAlgorithmOptions<T, TInput, TOutput>? options)
        => (_trainingCore.FitnessCalculator ?? (options ?? _optimizer?.GetOptions())?.FitnessCalculator) is { } calculator
            && calculator is not FitnessCalculators.DefaultFitnessCalculator<T, TInput, TOutput>
                ? calculator
                : null;

    /// <summary>
    /// The chosen calculator for a loop that scores held-out data itself, or null, with a notice when one was chosen that
    /// has nothing to score.
    /// </summary>
    private IFitnessCalculator<T, TInput, TOutput>? HeldOutCalculator(
        OptimizationAlgorithmOptions<T, TInput, TOutput>? options, bool hasHeldOutData)
    {
        if (ChosenFitnessCalculator(options) is not { } calculator) return null;
        var wanted = (calculator as IPreferredDataSetFitnessCalculator<T, TInput, TOutput>)?.PreferredDataSetType ?? DataSetType.Validation;
        if (hasHeldOutData && HeldOutRows.Supported && wanted == DataSetType.Validation) return calculator;
        ReportUnusedFitnessCalculator(
            wanted != DataSetType.Validation
                ? $"it scores the {wanted.ToString().ToLowerInvariant()} data, and this training compares its epochs on the validation data only"
            : hasHeldOutData
                ? $"it cannot score outputs of type {typeof(TOutput).Name} from several batches together"
                : "there was no validation data to score",
            options);
        return null;
    }

    /// <summary>
    /// Scores the rows together. The error is the score with the sign that makes lower better, as a loss.
    /// False when no process has a row.
    /// </summary>
    private bool TryScoreHeldOut(
        IFullModel<T, TInput, TOutput> model, HeldOutRows rows, DistributedTraining.ICommunicationBackend<T>? backend,
        out T score, out T error)
    {
        score = error = MathHelper.GetNumericOperations<T>().Zero;
        if (!rows.TryJoin(backend, out var inputs, out var targets, out var predictions)) return false;
        var scoring = UnwrapOptimizer(_optimizer) ?? new NormalOptimizer<T, TInput, TOutput>(null);
        try
        {
            score = scoring.ScorePredictions(rows.Calculator, model, inputs, targets, predictions);
        }
        catch (Helpers.UnavailableScoreException ex)
        {
            // Predictions and targets do not match elementwise (e.g. class logits vs class-index targets)
            // for an error-stats calculator; fall back to the training objective validation loss.
            System.Diagnostics.Trace.TraceWarning(
                "Held-out fitness calculator '{0}' could not score predictions; its score will not be used. {1}",
                rows.Calculator.GetType().Name, ex);
            return false;
        }
        error = rows.Calculator.IsHigherScoreBetter ? MathHelper.GetNumericOperations<T>().Negate(score) : score;
        return true;
    }

    /// <summary>Adds the calculator's score to an epoch's metrics, or starts them with it.</summary>
    private static Dictionary<string, T> WithScore(Dictionary<string, T>? metrics, T score)
    {
        metrics ??= new Dictionary<string, T>();
        metrics["score"] = score;
        return metrics;
    }

    /// <summary>
    /// The targets and predictions of held-out batches, copied to host memory and scored together once per epoch. The mean
    /// of batch scores is another number for most calculators (R-squared, for one), so batches are not scored apart.
    /// </summary>
    private sealed class HeldOutRows(IFitnessCalculator<T, TInput, TOutput> calculator)
    {
        private const int MaxRank = 8;

        // The library's own calculators read the inputs of no row, the triplet loss aside. Any other may.
        private readonly bool _keepsInputs = calculator.GetType().Assembly != typeof(HeldOutRows).Assembly
            || calculator is FitnessCalculators.TripletLossFitnessCalculator<T, TInput, TOutput>;

        private readonly List<(T[] Values, int[] Shape)> _inputs = new();
        private readonly List<(T[] Values, int[] Shape)> _targets = new();
        private readonly List<(T[] Values, int[] Shape)> _predictions = new();

        public static bool Supported => IsArray(typeof(TInput)) && IsArray(typeof(TOutput));

        private static bool IsArray(Type type)
            => type == typeof(Tensor<T>) || type == typeof(Matrix<T>) || type == typeof(Vector<T>);

        public IFitnessCalculator<T, TInput, TOutput> Calculator { get; } = calculator;

        /// <summary>Predicts and keeps a batch, or one sample without a batch axis.</summary>
        public void Predict(IFullModel<T, TInput, TOutput> model, TInput inputs, TOutput targets, bool oneSample)
        {
            using var noGrad = new Tensors.Engines.Autodiff.NoGradScope<T>();
            var network = model as NeuralNetworks.NeuralNetworkBase<T>;
            bool wasTraining = network?.IsTrainingMode ?? false;
            network?.SetTrainingMode(false);
            try
            {
                // Only the host copy leaves this method; see SampleLoss.
                using var scope = network is { ReleasesPredictResults: true } ? Tensors.Engines.TensorScope.Begin() : null;
                Add(inputs, targets, model.Predict(inputs), oneSample);
            }
            finally
            {
                if (wasTraining) network?.SetTrainingMode(true);
            }
        }

        /// <summary>Keeps a batch whose predictions exist already.</summary>
        public void Add(TInput inputs, TOutput targets, TOutput predictions, bool oneSample = false)
        {
            // Without all inputs the first ones still tell the number of features.
            if (_keepsInputs || _inputs.Count == 0) _inputs.Add(HostCopy(inputs, oneSample));
            _targets.Add(HostCopy(targets, oneSample));
            _predictions.Add(HostCopy(predictions, oneSample));
        }

        /// <summary>All rows of all processes, or false when there are none. Every process must call it.</summary>
        public bool TryJoin(
            DistributedTraining.ICommunicationBackend<T>? backend, out TInput inputs, out TOutput targets, out TOutput predictions)
        {
            var x = _inputs;
            var y = _targets;
            var p = _predictions;
            if (backend is { WorldSize: > 1 })
            {
                // Every process sends one block per array, whatever number of batches it had.
                if (y.Count > 0) (y, p) = JoinPair(y, p);
                if (x.Count > 0) x = JoinInputs(x);
                y = Gather(backend, y);
                p = Gather(backend, p);
                x = Gather(backend, x);
            }

            if (y.Count == 0)
            {
                (inputs, targets, predictions) = ModelHelper<T, TInput, TOutput>.CreateDefaultModelData();
                return false;
            }

            (y, p) = JoinPair(y, p);
            x = JoinInputs(x);
            inputs = As<TInput>(x[0]);
            targets = As<TOutput>(y[0]);
            predictions = As<TOutput>(p[0]);
            return true;
        }

        private static (T[] Values, int[] Shape) HostCopy<TValue>(TValue value, bool oneSample)
        {
            object boxed = value ?? throw new InvalidOperationException("A held-out batch has no values.");
            var tensor = boxed as Tensor<T> ?? ConversionsHelper.ConvertToTensor<T>(boxed);
            int[] shape = tensor.Shape.ToArray();
            if (oneSample || shape.Length == 0) shape = new[] { 1 }.Concat(shape).ToArray();
            return (tensor.ToArray(), shape);
        }

        private static TValue As<TValue>((T[] Values, int[] Shape) part)
        {
            var tensor = new Tensor<T>(part.Values, part.Shape);
            if (typeof(TValue) == typeof(Tensor<T>)) return (TValue)(object)tensor;
            if (typeof(TValue) == typeof(Vector<T>)) return (TValue)(object)tensor.ToVector();
            int columns = Math.Max(1, part.Shape[part.Shape.Length - 1]);
            return (TValue)(object)tensor.Reshape(new[] { part.Values.Length / columns, columns }).ToMatrix();
        }

        private static T[] Concatenate(List<(T[] Values, int[] Shape)> parts)
        {
            if (parts.Count == 1) return parts[0].Values;
            var all = new T[parts.Sum(part => part.Values.Length)];
            int offset = 0;
            foreach (var (values, _) in parts)
            {
                Array.Copy(values, 0, all, offset, values.Length);
                offset += values.Length;
            }

            return all;
        }

        private static bool SameRows(List<(T[] Values, int[] Shape)> parts)
            => parts.All(part => part.Shape.Skip(1).SequenceEqual(parts[0].Shape.Skip(1)));

        private static List<(T[] Values, int[] Shape)> Stack(List<(T[] Values, int[] Shape)> parts)
        {
            int[] shape = (int[])parts[0].Shape.Clone();
            shape[0] = parts.Sum(part => part.Shape[0]);
            return new() { (Concatenate(parts), shape) };
        }

        private static List<(T[] Values, int[] Shape)> JoinInputs(List<(T[] Values, int[] Shape)> parts)
        {
            if (SameRows(parts)) return Stack(parts);
            var values = Concatenate(parts);
            return new() { (values, new[] { values.Length }) };
        }

        /// <summary>
        /// One array each. Batches of sequences of different lengths are joined position by position: a row per position,
        /// with its class scores and its class index or scores.
        /// </summary>
        private static (List<(T[] Values, int[] Shape)> Targets, List<(T[] Values, int[] Shape)> Predictions) JoinPair(
            List<(T[] Values, int[] Shape)> targets, List<(T[] Values, int[] Shape)> predictions)
        {
            if (SameRows(targets) && SameRows(predictions)) return (Stack(targets), Stack(predictions));

            var y = Concatenate(targets);
            var p = Concatenate(predictions);
            int width = predictions[0].Shape[predictions[0].Shape.Length - 1];
            bool sameWidth = width > 0 && predictions.All(part => part.Shape[part.Shape.Length - 1] == width);
            bool Pairs(int perTarget) => targets.Zip(predictions, (t, o) => (long)t.Values.Length * perTarget == o.Values.Length).All(fits => fits);
            if (sameWidth && Pairs(width))
                return (new() { (y, new[] { y.Length }) }, new() { (p, new[] { y.Length, width }) });
            if (!Pairs(1))
                throw new InvalidOperationException(
                    "The fitness calculator cannot score the validation data: its batches have outputs of different shapes " +
                    "that do not match their targets value by value or class by class.");
            int[] shape = sameWidth ? new[] { p.Length / width, width } : new[] { p.Length };
            return (new() { (y, shape) }, new() { (p, shape) });
        }

        /// <summary>The block of every process that has one, in rank order. A process without rows sends an empty one.</summary>
        private static List<(T[] Values, int[] Shape)> Gather(
            DistributedTraining.ICommunicationBackend<T> backend, List<(T[] Values, int[] Shape)> local)
        {
            T[] values = local.Count > 0 ? local[0].Values : Array.Empty<T>();
            int[] shape = local.Count > 0 ? local[0].Shape : new[] { 0 };
            if (shape.Length > MaxRank) throw new NotSupportedException($"Validation outputs have more than {MaxRank} axes.");

            // The backend carries values of T only. Two numbers per size, so that a large one stays exact in single precision.
            const int headerSize = 1 + 2 * MaxRank;
            var header = new int[headerSize];
            header[0] = shape.Length;
            for (int axis = 0; axis < shape.Length; axis++)
            {
                header[1 + 2 * axis] = shape[axis] / 65536;
                header[2 + 2 * axis] = shape[axis] % 65536;
            }

            T[] sent = ConversionsHelper.FromDoubles<T>(Array.ConvertAll(header, size => (double)size));
            T[] received = backend.AllGather(Vector<T>.FromArray(sent)).ToArray();
            int[] headers = Array.ConvertAll(ConversionsHelper.ToDoubles<T>(received), size => (int)size);
            var shapes = new int[backend.WorldSize][];
            for (int rank = 0; rank < shapes.Length; rank++)
            {
                int start = rank * headerSize;
                shapes[rank] = new int[headers[start]];
                for (int axis = 0; axis < shapes[rank].Length; axis++)
                    shapes[rank][axis] = headers[start + 1 + 2 * axis] * 65536 + headers[start + 2 + 2 * axis];
            }

            int[] lengths = shapes.Select(sizes => sizes.Aggregate(1, (product, size) => checked(product * size))).ToArray();
            int longest = lengths.Max();
            var gathered = new List<(T[] Values, int[] Shape)>();
            if (longest == 0) return gathered;

            // Every process must send the same number of values.
            var padded = new T[longest];
            Array.Copy(values, padded, values.Length);
            T[] everyone = backend.AllGather(Vector<T>.FromArray(padded)).ToArray();
            for (int rank = 0; rank < shapes.Length; rank++)
            {
                if (lengths[rank] == 0) continue;
                var part = new T[lengths[rank]];
                Array.Copy(everyone, rank * longest, part, 0, part.Length);
                gathered.Add((part, shapes[rank]));
            }

            return gathered;
        }
    }
}
