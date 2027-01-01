using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using AiDotNet.AutoML.SearchSpace;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.AutoML.NAS
{
    /// <summary>
    /// The gates of one training step: the per-node mixing weights (on the tape, built from the architecture
    /// views) and, optionally, which (edge, operation) pairs the forward pass has to evaluate.
    /// </summary>
    internal readonly struct NasGateSample<T>
    {
        public NasGateSample(IReadOnlyList<Tensor<T>> gates, IReadOnlyList<bool[,]>? active)
        {
            Gates = gates;
            Active = active;
        }

        public IReadOnlyList<Tensor<T>> Gates { get; }

        public IReadOnlyList<bool[,]>? Active { get; }
    }

    /// <summary>
    /// Hyperparameters of a sampling-based bilevel supernet search. The defaults are DARTS' (Liu et al. 2019,
    /// Sec. 3.1.1): SGD with momentum 0.9, cosine learning rate 0.025 to 0.001, weight decay 3e-4 and gradient
    /// clipping at 5 for the weights; Adam with betas (0.5, 0.999) and weight decay 1e-3 for the architecture.
    /// </summary>
    internal sealed class NasGateSearchSettings
    {
        public int Epochs { get; set; } = 50;
        public int BatchSize { get; set; } = 64;
        public double WeightMaxLearningRate { get; set; } = 0.025;
        public double WeightMinLearningRate { get; set; } = 0.001;
        public double WeightMomentum { get; set; } = 0.9;
        public double WeightDecay { get; set; } = 3e-4;
        public double GradientClipNorm { get; set; } = 5.0;
        public double ArchitectureLearningRate { get; set; } = 3e-4;
        public double ArchitectureBeta1 { get; set; } = 0.5;
        public double ArchitectureBeta2 { get; set; } = 0.999;
        public double ArchitectureWeightDecay { get; set; } = 1e-3;
        public double ArchitectureEpsilon { get; set; } = 1e-8;
    }

    /// <summary>
    /// The first-order bilevel search shared by GDAS, FBNet and ProxylessNAS: every step updates the architecture
    /// parameters with Adam on a validation batch, then the supernet weights with SGD on a training batch (Liu et
    /// al. 2019, Algorithm 1 with xi = 0). Each method supplies how it turns its architecture parameters into
    /// gates (hard Gumbel-softmax, soft Gumbel-softmax or binarized paths) and, optionally, a hardware-aware
    /// architecture loss.
    /// </summary>
    internal sealed class GatedSupernetSearch<T>
    {
        private static readonly INumericOperations<T> Ops = MathHelper.GetNumericOperations<T>();
        private static readonly T GumbelMin = Ops.FromDouble(1e-10);
        private static readonly T GumbelMax = Ops.FromDouble(1.0 - 1e-10);

        private readonly SearchSpaceBase<T> _searchSpace;
        private readonly int _numNodes;
        private readonly IReadOnlyList<Memory<T>> _architecture;
        private readonly IReadOnlyList<Memory<T>> _architectureGradients;
        private readonly IReadOnlyList<int[]> _architectureShapes;
        private readonly Random _random;
        private readonly NasGateSearchSettings _settings;

        /// <param name="searchSpace">The search space of the supernet.</param>
        /// <param name="numNodes">The supernet's node count.</param>
        /// <param name="architecture">The storage of every architecture parameter tensor (updated in place).</param>
        /// <param name="architectureGradients">Where the latest architecture gradient of each tensor is written.</param>
        /// <param name="architectureShapes">The tensor shape of each architecture parameter.</param>
        /// <param name="random">The search's random stream (batch order and noise seeds).</param>
        /// <param name="settings">The optimizer settings.</param>
        public GatedSupernetSearch(SearchSpaceBase<T> searchSpace, int numNodes, IReadOnlyList<Memory<T>> architecture,
            IReadOnlyList<Memory<T>> architectureGradients, IReadOnlyList<int[]> architectureShapes, Random random,
            NasGateSearchSettings settings)
        {
            _searchSpace = searchSpace ?? throw new ArgumentNullException(nameof(searchSpace));
            _numNodes = numNodes;
            _architecture = architecture ?? throw new ArgumentNullException(nameof(architecture));
            _architectureGradients = architectureGradients ?? throw new ArgumentNullException(nameof(architectureGradients));
            _architectureShapes = architectureShapes ?? throw new ArgumentNullException(nameof(architectureShapes));
            _random = random ?? throw new ArgumentNullException(nameof(random));
            _settings = settings ?? throw new ArgumentNullException(nameof(settings));
            if (architecture.Count != architectureGradients.Count || architecture.Count != architectureShapes.Count)
                throw new ArgumentException("Every architecture tensor needs a gradient buffer and a shape.", nameof(architecture));
        }

        /// <summary>
        /// Runs the search. <paramref name="sampleGates"/> builds the gates from the architecture views
        /// (<c>architectureStep</c> tells whether the architecture gradient is taken, <c>progress</c> is the
        /// epoch fraction in [0, 1)); <paramref name="architectureLoss"/> turns the task loss into the
        /// architecture objective (null: the task loss).
        /// </summary>
        /// <returns>The number of architecture steps taken.</returns>
        public int Run(
            Tensor<T> inputs,
            Tensor<T> targets,
            Tensor<T> validationInputs,
            Tensor<T> validationTargets,
            TimeSpan timeLimit,
            CancellationToken cancellationToken,
            Func<IReadOnlyList<Tensor<T>>, bool, double, NasGateSample<T>> sampleGates,
            Func<Tensor<T>, IReadOnlyList<Tensor<T>>, NasGateSample<T>, Tensor<T>>? architectureLoss)
        {
            if (inputs is null) throw new ArgumentNullException(nameof(inputs));
            if (targets is null) throw new ArgumentNullException(nameof(targets));
            if (validationInputs is null) throw new ArgumentNullException(nameof(validationInputs));
            if (validationTargets is null) throw new ArgumentNullException(nameof(validationTargets));
            if (sampleGates is null) throw new ArgumentNullException(nameof(sampleGates));

            // The time limit covers the whole search, setup included.
            var stopwatch = System.Diagnostics.Stopwatch.StartNew();

            // SuperNet reads a rank-one input as one feature vector, so it is one sample here too (with its target),
            // not a column of samples to shuffle and batch. Rank-one targets of a rank-two batch stay per-sample.
            if (inputs.Rank == 1)
            {
                inputs = AsSampleRow(inputs);
                targets = AsSampleRow(targets);
            }

            if (validationInputs.Rank == 1)
            {
                validationInputs = AsSampleRow(validationInputs);
                validationTargets = AsSampleRow(validationTargets);
            }

            int trainCount = SampleCount(inputs, targets, nameof(targets));
            int validationCount = SampleCount(validationInputs, validationTargets, nameof(validationTargets));
            if (_settings.Epochs <= 0 || trainCount == 0 || validationCount == 0)
                return 0;

            var supernet = new SuperNet<T>(_searchSpace, numNodes: _numNodes);
            var weights = supernet.GetWeightParameters();
            var weightKeys = weights.Keys.ToList();
            var weightSources = weightKeys.Select(supernet.GetWeightTensor).ToList();
            var weightVectors = weightKeys.Select(key => weights[key]).ToList();
            var weightBuffers = weightVectors.Select(w => new Vector<T>(w.Length)).ToList();

            // Tape views over the owner's architecture storage: the Adam step writes it in place.
            var views = _architecture.Select((memory, i) => Tensor<T>.FromMemory(memory, _architectureShapes[i])).ToList();
            var momentum = _architecture.Select(memory => new Vector<T>(memory.Length)).ToList();
            var velocity = _architecture.Select(memory => new Vector<T>(memory.Length)).ToList();

            T[] learningRates = NeuralArchitectureSearch<T>.CosineAnnealedLearningRates(_settings.Epochs,
                Ops.FromDouble(_settings.WeightMaxLearningRate), Ops.FromDouble(_settings.WeightMinLearningRate));
            T weightMomentum = Ops.FromDouble(_settings.WeightMomentum);
            T weightDecay = Ops.FromDouble(_settings.WeightDecay);
            T clipNorm = Ops.FromDouble(_settings.GradientClipNorm);
            T archLr = Ops.FromDouble(_settings.ArchitectureLearningRate);
            T archBeta1 = Ops.FromDouble(_settings.ArchitectureBeta1);
            T archBeta2 = Ops.FromDouble(_settings.ArchitectureBeta2);
            T archEps = Ops.FromDouble(_settings.ArchitectureEpsilon);
            T archDecay = Ops.FromDouble(_settings.ArchitectureWeightDecay);

            int batchSize = Math.Max(1, _settings.BatchSize);
            int trainBatches = (trainCount + batchSize - 1) / batchSize;
            int validationBatches = (validationCount + batchSize - 1) / batchSize;
            int architectureSteps = 0;

            for (int epoch = 0; epoch < _settings.Epochs; epoch++)
            {
                int[] trainOrder = Permutation(trainCount);
                int[] validationOrder = Permutation(validationCount);
                T learningRate = learningRates[epoch];

                for (int step = 0; step < trainBatches; step++)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    if (timeLimit > TimeSpan.Zero && stopwatch.Elapsed >= timeLimit)
                        return architectureSteps;

                    double progress = (epoch + (double)step / trainBatches) / _settings.Epochs;

                    var validationRows = BatchIndices(validationOrder, step % validationBatches, batchSize);
                    architectureSteps++;
                    ArchitectureStep(supernet, Rows(validationInputs, validationRows), Rows(validationTargets, validationRows),
                        views, momentum, velocity, sampleGates, architectureLoss, progress,
                        archLr, archBeta1, archBeta2, archEps, archDecay, architectureSteps);

                    // The architecture step may have used the rest of the budget: do not start the weight step then.
                    cancellationToken.ThrowIfCancellationRequested();
                    if (timeLimit > TimeSpan.Zero && stopwatch.Elapsed >= timeLimit)
                        return architectureSteps;

                    var trainRows = BatchIndices(trainOrder, step, batchSize);
                    WeightStep(supernet, Rows(inputs, trainRows), Rows(targets, trainRows), views, sampleGates, progress,
                        weightSources, weightVectors, weightBuffers, learningRate, weightMomentum, weightDecay, clipNorm);
                }
            }

            return architectureSteps;
        }

        /// <summary>A tensor as a single sample: a leading axis of one in front of its shape.</summary>
        private static Tensor<T> AsSampleRow(Tensor<T> tensor)
            => AiDotNetEngine.Current.Reshape(tensor, new[] { 1 }.Concat(tensor.Shape.ToArray()).ToArray());

        private void ArchitectureStep(SuperNet<T> supernet, Tensor<T> input, Tensor<T> target, List<Tensor<T>> views,
            List<Vector<T>> momentum, List<Vector<T>> velocity,
            Func<IReadOnlyList<Tensor<T>>, bool, double, NasGateSample<T>> sampleGates,
            Func<Tensor<T>, IReadOnlyList<Tensor<T>>, NasGateSample<T>, Tensor<T>>? architectureLoss, double progress,
            T learningRate, T beta1, T beta2, T epsilon, T weightDecay, int t)
        {
            var gradients = new List<Vector<T>>(views.Count);
            using (var tape = new GradientTape<T>())
            {
                var sample = sampleGates(views, true, progress);
                var loss = supernet.GatedLoss(input, target, sample.Gates, sample.Active);
                if (architectureLoss is not null)
                    loss = architectureLoss(loss, views, sample);

                var tapeGradients = tape.ComputeGradients(loss, views, false);
                for (int i = 0; i < views.Count; i++)
                {
                    gradients.Add(tapeGradients.TryGetValue(views[i], out var gradient)
                        ? Vector<T>.FromSpan(gradient.Reshape(new[] { _architecture[i].Length }).ToVector().AsSpan())
                        : new Vector<T>(_architecture[i].Length));
                }
            }

            for (int i = 0; i < views.Count; i++)
            {
                gradients[i].AsSpan().CopyTo(_architectureGradients[i].Span);
                var parameters = Vector<T>.FromSpan(_architecture[i].Span);
                NeuralArchitectureSearch<T>.AdamStep(parameters, gradients[i], momentum[i], velocity[i],
                    learningRate, beta1, beta2, epsilon, weightDecay, t);
                parameters.AsSpan().CopyTo(_architecture[i].Span);
            }
        }

        private static void WeightStep(SuperNet<T> supernet, Tensor<T> input, Tensor<T> target, List<Tensor<T>> views,
            Func<IReadOnlyList<Tensor<T>>, bool, double, NasGateSample<T>> sampleGates, double progress,
            List<Tensor<T>> weightSources, List<Vector<T>> weightVectors, List<Vector<T>> weightBuffers, T learningRate,
            T momentum, T weightDecay, T clipNorm)
        {
            // The update runs inside the tape's scope, while the gradients' storage is still live.
            using (var tape = new GradientTape<T>())
            {
                var sample = sampleGates(views, false, progress);
                var loss = supernet.GatedLoss(input, target, sample.Gates, sample.Active);
                var gradients = tape.ComputeGradients(loss, weightSources, false);
                var activeIndices = new List<int>(gradients.Count);
                var activeGradients = new List<Vector<T>>(gradients.Count);
                for (int i = 0; i < weightSources.Count; i++)
                {
                    if (gradients.TryGetValue(weightSources[i], out var gradient))
                    {
                        activeIndices.Add(i);
                        activeGradients.Add(gradient.Reshape(new[] { weightVectors[i].Length }).ToVector());
                    }
                }

                if (activeGradients.Count == 0)
                    return;

                T clipScale = NeuralArchitectureSearch<T>.GradientClipScale(activeGradients, clipNorm);
                for (int k = 0; k < activeIndices.Count; k++)
                {
                    int i = activeIndices[k];
                    NeuralArchitectureSearch<T>.SgdMomentumStep(weightVectors[i], activeGradients[k], weightBuffers[i],
                        learningRate, momentum, weightDecay, clipScale);
                }
            }
        }

        /// <summary>
        /// Gumbel(0, 1) noise of the given shape, -log(-log(u)) with u ~ U(1e-10, 1 - 1e-10) (Jang et al. 2017,
        /// Eq. 1). It is a constant of the step: no gradient flows into it.
        /// </summary>
        internal static Tensor<T> GumbelNoise(int[] shape, Random random)
        {
            var engine = AiDotNetEngine.Current;
            var u = engine.TensorRandomUniformRange(shape, GumbelMin, GumbelMax, random.Next());
            return engine.TensorNegate(engine.TensorLog(engine.TensorNegate(engine.TensorLog(u))));
        }

        /// <summary>A detached copy of a tensor's values: a constant on the tape.</summary>
        internal static Tensor<T> Constant(Tensor<T> values)
            => Tensor<T>.FromVector(Vector<T>.FromSpan(values.AsSpan())).Reshape(values.Shape.ToArray());

        /// <summary>
        /// The straight-through gate hard + soft - detach(soft): its value is the one-hot <paramref name="hard"/>,
        /// its gradient that of <paramref name="soft"/> (Bengio et al. 2013; GDAS Eq. 5; ProxylessNAS Eq. 4).
        /// </summary>
        internal static Tensor<T> StraightThrough(Tensor<T> hard, Tensor<T> soft, Tensor<T> softConstant)
        {
            var engine = AiDotNetEngine.Current;
            return engine.TensorAdd(soft, engine.TensorSubtract(hard, softConstant));
        }

        /// <summary>The one-hot rows of the row-wise argmax of <paramref name="values"/>, and that argmax.</summary>
        internal static Tensor<T> OneHotArgMax(Tensor<T> values, out int[] argMax)
        {
            var engine = AiDotNetEngine.Current;
            int columns = values.Shape[1];
            argMax = NasSamplingHelper.ArgMaxRows(values, out _);
            return engine.TensorOneHot<T>(new Tensor<int>(argMax, new[] { argMax.Length }), columns)
                .Reshape(new[] { argMax.Length, columns });
        }

        /// <summary>
        /// Derives a discrete cell from per-node architecture logits [node + 1, operations]: each edge takes its
        /// strongest operation by softmax weight, excluding the zero operation (it marks an absent edge and is
        /// only chosen when it is the only operation), and each node keeps its <paramref name="edgesPerNode"/>
        /// strongest incoming edges (DARTS Sec. 2.4, followed by GDAS and ProxylessNAS).
        /// </summary>
        internal static Architecture<T> DeriveTopEdges(SearchSpaceBase<T> searchSpace, IReadOnlyList<Matrix<T>> alphas,
            int edgesPerNode, double temperature = 1.0)
        {
            var names = SuperNet<T>.OperationNamesOf(searchSpace);
            int columns = alphas.Count == 0 ? names.Count : alphas[0].Columns;
            var nonZero = Enumerable.Range(0, Math.Min(columns, names.Count))
                .Where(op => !SuperNet<T>.IsZeroOperationName(names[op])).ToArray();
            int[] candidates = nonZero.Length > 0 ? nonZero : Enumerable.Range(0, Math.Min(columns, names.Count)).ToArray();
            var architecture = new Architecture<T>();
            if (candidates.Length == 0)
                return architecture;

            var engine = AiDotNetEngine.Current;
            var candidateIndex = new Tensor<int>(candidates, new[] { candidates.Length });
            for (int nodeIdx = 0; nodeIdx < alphas.Count; nodeIdx++)
            {
                // A temperature (ProxylessNAS) ranks edges by softmax(alpha / temperature): it does not change the best
                // operation within an edge, but it does change the order between edges.
                var logits = Tensor<T>.FromMatrix(alphas[nodeIdx]);
                if (temperature != 1.0)
                    logits = engine.TensorDivideScalar(logits, MathHelper.GetNumericOperations<T>().FromDouble(temperature));
                var probabilities = engine.TensorSoftmax(logits, 1);
                var candidateWeights = engine.TensorIndexSelect(probabilities, candidateIndex, 1);
                int[] best = NasSamplingHelper.ArgMaxRows(candidateWeights, out T[] bestWeights);

                var order = Enumerable.Range(0, best.Length).ToArray();
                Array.Sort(order, (a, b) => CompareEdges(bestWeights, a, b));

                int keep = Math.Min(edgesPerNode, order.Length);
                for (int i = 0; i < keep; i++)
                {
                    int from = order[i];
                    architecture.AddOperation(nodeIdx + 1, from, names[candidates[best[from]]]);
                }
            }

            return architecture;
        }

        /// <summary>Orders edges by descending weight, then by source node.</summary>
        private static int CompareEdges(T[] weights, int a, int b)
        {
            int byWeight = Ops.GreaterThan(weights[a], weights[b]) ? -1 : Ops.LessThan(weights[a], weights[b]) ? 1 : 0;
            return byWeight != 0 ? byWeight : a.CompareTo(b);
        }

        /// <summary>An activity mask with only the chosen operation of every edge switched on.</summary>
        internal static bool[,] ChosenOnly(int[] chosen, int columns)
        {
            var mask = new bool[chosen.Length, columns];
            for (int row = 0; row < chosen.Length; row++)
                mask[row, chosen[row]] = true;
            return mask;
        }

        private static int SampleCount(Tensor<T> data, Tensor<T> labels, string labelsName)
        {
            if (data.Rank < 1 || labels.Rank < 1 || data.Shape[0] != labels.Shape[0])
                throw new ArgumentException("Inputs and targets must have the same number of samples along axis 0.",
                    labelsName);

            return data.Shape[0];
        }

        private int[] Permutation(int count)
        {
            var order = new int[count];
            for (int i = 0; i < count; i++)
                order[i] = i;
            for (int i = count - 1; i > 0; i--)
            {
                int j = _random.Next(i + 1);
                (order[i], order[j]) = (order[j], order[i]);
            }

            return order;
        }

        private static int[] BatchIndices(int[] order, int batch, int batchSize)
        {
            int start = batch * batchSize;
            int length = Math.Min(batchSize, order.Length - start);
            var indices = new int[length];
            Array.Copy(order, start, indices, 0, length);
            return indices;
        }

        private static Tensor<T> Rows(Tensor<T> data, int[] indices)
            => AiDotNetEngine.Current.TensorIndexSelect(data, new Tensor<int>(indices, new[] { indices.Length }), 0);
    }
}
