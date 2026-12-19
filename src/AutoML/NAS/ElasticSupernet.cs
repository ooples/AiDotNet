using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.AutoML.NAS
{
    /// <summary>One sub-network of an <see cref="ElasticSupernet{T}"/>: its depth, hidden width and kernel size.</summary>
    internal readonly struct ElasticSubnet : IEquatable<ElasticSubnet>
    {
        public ElasticSubnet(int depth, int hidden, int kernel)
        {
            Depth = depth;
            Hidden = hidden;
            Kernel = kernel;
            LayerHidden = null;
            LayerKernels = null;
        }

        /// <summary>
        /// A sub-network whose blocks each pick their own hidden width and kernel size (BigNAS's layer-wise channel
        /// and kernel choices, Sec. 3.2). <see cref="Hidden"/> and <see cref="Kernel"/> report the first block's.
        /// </summary>
        public ElasticSubnet(int[] layerHidden, int[] layerKernels)
        {
            if (layerHidden is null) throw new ArgumentNullException(nameof(layerHidden));
            if (layerKernels is null) throw new ArgumentNullException(nameof(layerKernels));
            if (layerHidden.Length == 0 || layerHidden.Length != layerKernels.Length)
                throw new ArgumentException("Every block needs one hidden width and one kernel size.", nameof(layerKernels));
            Depth = layerHidden.Length;
            Hidden = layerHidden[0];
            Kernel = layerKernels[0];
            LayerHidden = (int[])layerHidden.Clone();
            LayerKernels = (int[])layerKernels.Clone();
        }

        public int Depth { get; }

        public int Hidden { get; }

        public int Kernel { get; }

        /// <summary>Per-block hidden widths, or null when every block uses <see cref="Hidden"/>.</summary>
        public int[]? LayerHidden { get; }

        /// <summary>Per-block kernel sizes, or null when every block uses <see cref="Kernel"/>.</summary>
        public int[]? LayerKernels { get; }

        /// <summary>Block <paramref name="layer"/>'s hidden width.</summary>
        public int HiddenAt(int layer) => LayerHidden is null ? Hidden : LayerHidden[layer];

        /// <summary>Block <paramref name="layer"/>'s kernel size.</summary>
        public int KernelAt(int layer) => LayerKernels is null ? Kernel : LayerKernels[layer];

        public bool Equals(ElasticSubnet other)
        {
            if (Depth != other.Depth) return false;
            for (int layer = 0; layer < Depth; layer++)
            {
                if (HiddenAt(layer) != other.HiddenAt(layer) || KernelAt(layer) != other.KernelAt(layer)) return false;
            }

            return true;
        }

        public override bool Equals(object? obj) => obj is ElasticSubnet other && Equals(other);

        public override int GetHashCode()
        {
            int hash = Depth;
            for (int layer = 0; layer < Depth; layer++)
                hash = (hash * 397 ^ HiddenAt(layer)) * 397 ^ KernelAt(layer);
            return hash;
        }
    }

    /// <summary>
    /// How a supernet step treats the sampled sub-networks beyond the shared gradient accumulation. The defaults
    /// reproduce the plain recipe (weight decay on every step, no dropout); BigNAS (Yu et al. 2020, Sec. 3.1)
    /// regularizes only the biggest child.
    /// </summary>
    internal sealed class ElasticTrainingRecipe
    {
        /// <summary>
        /// Applies weight decay and dropout only through the teacher (the biggest child, the only one trained on the
        /// ground truth). The teacher uses every shared weight, so its L2 term decays each of them once; a step with
        /// no teacher takes no decay.
        /// </summary>
        public bool RegularizeTeacherOnly { get; set; }

        /// <summary>Dropout rate on the teacher's features before the head (BigNAS: 0.2 on the full network only).</summary>
        public double TeacherDropout { get; set; }

        /// <summary>
        /// Per-epoch learning rates, or null for cosine annealing from 0.05 to 0.001. Epochs past the end reuse the
        /// last rate.
        /// </summary>
        public double[]? LearningRates { get; set; }

        /// <summary>Weight decay coefficient.</summary>
        public double WeightDecay { get; set; } = 3e-5;
    }

    /// <summary>
    /// A weight-sharing supernet with elastic depth, width and kernel size, the model the one-shot elastic searches
    /// (Once-for-All, BigNAS, AttentiveNAS) train. It acts on [batch, features] rows; block l is a residual block
    /// x + W2_l[:h, :] relu(W1_l[:, :h] conv_k(x)) with a feature-axis convolution of kernel size k, and a linear
    /// head maps the last block to the targets. A sub-network uses the first d blocks (OFA's elastic depth), the
    /// leading h hidden units of every block (elastic width: the leading rows and columns of the shared matrices,
    /// W[:out, :in]) and the centered k taps of every block's largest kernel (elastic kernel), optionally passed
    /// through learned k x k kernel transformation matrices initialized to the identity (OFA, Cai et al. 2020,
    /// Sec. 3.2).
    /// </summary>
    /// <summary>How an <see cref="ElasticSupernet{T}"/> training run ended.</summary>
    internal readonly struct ElasticTrainingRun
    {
        internal ElasticTrainingRun(bool completed, int steps)
        {
            Completed = completed;
            Steps = steps;
        }

        /// <summary>Whether every epoch ran; false when the time limit cut training short.</summary>
        internal bool Completed { get; }

        /// <summary>The number of update steps taken.</summary>
        internal int Steps { get; }

        /// <summary>
        /// Throws when the time limit expired before the first update: the supernet still holds its initialization,
        /// so a search must not rank its sub-networks and return one as a trained result. A run the deadline cut off
        /// after at least one update keeps its partially trained weights.
        /// </summary>
        /// <param name="search">The search's name, for the message.</param>
        internal void EnsureTrainingStarted(string search)
        {
            if (!Completed && Steps == 0)
                throw new TimeoutException(
                    $"{search}: the time limit expired before supernet training took its first step, so there is no " +
                    "trained sub-network to return. Allow more time for the search.");
        }
    }

    internal sealed class ElasticSupernet<T>
    {
        private static readonly INumericOperations<T> Ops = MathHelper.GetNumericOperations<T>();

        private readonly int _features;
        private readonly int _outputs;
        private readonly int _maxDepth;
        private readonly int _maxHidden;
        private readonly int[] _kernelSizes;
        private readonly bool _kernelTransforms;
        private readonly bool _residualScale;
        private readonly Dictionary<string, Vector<T>> _parameters = new(StringComparer.Ordinal);
        private readonly Dictionary<string, int[]> _shapes = new(StringComparer.Ordinal);
        private readonly Dictionary<string, Tensor<T>> _views = new(StringComparer.Ordinal);
        private readonly Dictionary<string, Vector<T>> _momentum = new(StringComparer.Ordinal);
        private readonly ILossFunction<T> _loss = new MeanSquaredErrorLoss<T>();

        public ElasticSupernet(int features, int outputs, int maxDepth, int maxHidden, IEnumerable<int> kernelSizes,
            bool kernelTransforms, Random random, bool zeroInitResidualScale = false)
        {
            if (features <= 0) throw new ArgumentOutOfRangeException(nameof(features));
            if (outputs <= 0) throw new ArgumentOutOfRangeException(nameof(outputs));
            if (maxDepth <= 0) throw new ArgumentOutOfRangeException(nameof(maxDepth));
            if (maxHidden <= 0) throw new ArgumentOutOfRangeException(nameof(maxHidden));
            if (random is null) throw new ArgumentNullException(nameof(random));

            _features = features;
            _outputs = outputs;
            _maxDepth = maxDepth;
            _maxHidden = maxHidden;
            _kernelSizes = kernelSizes.Where(k => k > 0).Distinct().OrderBy(k => k).ToArray();
            if (_kernelSizes.Length == 0)
                _kernelSizes = new[] { 1 };
            _kernelTransforms = kernelTransforms;
            _residualScale = zeroInitResidualScale;

            var engine = AiDotNetEngine.Current;
            int maxKernel = _kernelSizes[_kernelSizes.Length - 1];
            for (int layer = 0; layer < maxDepth; layer++)
            {
                // The largest kernel starts as the identity (a centered unit tap), so every block starts near x + MLP(x).
                Add(KernelKey(layer), new[] { maxKernel }, engine.TensorOneHot<T>(
                    new Tensor<int>(new[] { maxKernel / 2 }, new[] { 1 }), maxKernel).Reshape(new[] { maxKernel }));
                Add(InKey(layer), new[] { features, maxHidden }, Uniform(new[] { features, maxHidden }, Math.Sqrt(6.0 / features), random));
                Add(OutKey(layer), new[] { maxHidden, features }, Uniform(new[] { maxHidden, features }, 1.0 / Math.Sqrt(maxHidden), random));
                if (kernelTransforms)
                {
                    foreach (int k in _kernelSizes.Take(_kernelSizes.Length - 1))
                        Add(TransformKey(layer, k), new[] { k, k }, Identity(k));
                }

                // BigNAS Sec. 3.1: the output of every residual block (before the skip connection) starts at zero, through
                // a learnable per-channel scale initialized to 0 - the gamma of the block's last batch norm - so every
                // child starts as the identity map whatever its fan-in. Added after the other tensors so the seeded
                // draws of the shared weights are the same with or without it.
                if (zeroInitResidualScale)
                    Add(ScaleKey(layer), new[] { features }, new Tensor<T>(new[] { features }));
            }

            Add("head", new[] { features, outputs }, Uniform(new[] { features, outputs }, 1.0 / Math.Sqrt(features), random));
            Add("head_bias", new[] { outputs }, new Tensor<T>(new[] { outputs }));
        }

        public int MaxDepth => _maxDepth;

        public int MaxHidden => _maxHidden;

        public IReadOnlyList<int> KernelSizes => _kernelSizes;

        /// <summary>The shared parameter tensors, in a fixed order (the gradient sources).</summary>
        private List<string> Keys => _parameters.Keys.ToList();

        /// <summary>The leading <paramref name="rows"/> x <paramref name="cols"/> block of a shared matrix, as a copy.</summary>
        public Matrix<T> LeadingSlice(string key, int rows, int cols)
        {
            var shape = _shapes[key];
            if (shape.Length != 2 || rows > shape[0] || cols > shape[1] || rows <= 0 || cols <= 0)
                throw new ArgumentOutOfRangeException(nameof(rows), "The slice must fit inside the shared matrix.");
            return AiDotNetEngine.Current.TensorSlice(_views[key], new[] { 0, 0 }, new[] { rows, cols }).ToMatrix();
        }

        /// <summary>The sub-network's prediction for [batch, features] rows (on the tape when one is active).</summary>
        public Tensor<T> Forward(Tensor<T> rows, ElasticSubnet subnet) => Forward(rows, subnet, null);

        /// <summary>
        /// The sub-network's prediction, with inverted dropout of rate <paramref name="dropout"/> on the features
        /// that enter the head when <paramref name="dropout"/> is given (its rate and random source).
        /// </summary>
        private Tensor<T> Forward(Tensor<T> rows, ElasticSubnet subnet, (double Rate, Random Random)? dropout)
        {
            var engine = AiDotNetEngine.Current;
            int batch = rows.Shape[0];
            int depth = Math.Max(1, Math.Min(subnet.Depth, _maxDepth));

            var x = rows;
            for (int layer = 0; layer < depth; layer++)
            {
                var (taps, w1, w2, scale) = BlockWeights(layer, subnet);
                x = Block(x, taps, w1, w2, scale);
            }

            if (dropout is { } drop && drop.Rate > 0)
            {
                // Inverted dropout: keep each feature with probability 1 - p and scale the kept ones by 1 / (1 - p).
                double keep = 1.0 - drop.Rate;
                var mask = new Tensor<T>(new[] { batch, _features });
                var maskSpan = mask.AsWritableSpan();
                T kept = Ops.FromDouble(1.0 / keep);
                T dropped = Ops.Zero;
                for (int i = 0; i < maskSpan.Length; i++)
                    maskSpan[i] = drop.Random.NextDouble() < keep ? kept : dropped;
                x = engine.TensorMultiply(x, mask);
            }

            return Head(x, _views["head"], _views["head_bias"]);
        }

        /// <summary>
        /// Block <paramref name="layer"/>'s weights as sub-network <paramref name="subnet"/> uses them: its kernel taps
        /// (after the kernel transforms), the leading columns of W1 and rows of W2, and its residual scale (null
        /// without one).
        /// </summary>
        private (Tensor<T> Taps, Tensor<T> W1, Tensor<T> W2, Tensor<T>? Scale) BlockWeights(int layer, ElasticSubnet subnet)
        {
            var engine = AiDotNetEngine.Current;
            int hidden = Math.Max(1, Math.Min(subnet.HiddenAt(layer), _maxHidden));
            int kernel = ResolveKernel(subnet.KernelAt(layer));
            var w1 = engine.TensorSlice(_views[InKey(layer)], new[] { 0, 0 }, new[] { _features, hidden });
            var w2 = engine.TensorSlice(_views[OutKey(layer)], new[] { 0, 0 }, new[] { hidden, _features });
            return (KernelTaps(layer, kernel), w1, w2, _residualScale ? _views[ScaleKey(layer)] : null);
        }

        /// <summary>
        /// One residual block on [batch, features] rows: x + scale * W2 relu(W1 conv_k(x)), with the k taps in
        /// <paramref name="taps"/>, W1 [features, h], W2 [h, features] and an optional per-feature scale.
        /// </summary>
        internal static Tensor<T> Block(Tensor<T> x, Tensor<T> taps, Tensor<T> w1, Tensor<T> w2, Tensor<T>? scale)
        {
            var engine = AiDotNetEngine.Current;
            int batch = x.Shape[0];
            int features = x.Shape[1];
            int kernel = taps.Length;
            var convInput = engine.Reshape(x, new[] { batch, 1, features });
            // Symmetric (k - 1) / 2 padding keeps an odd kernel's width; an even kernel needs one more zero, on
            // the right as PyTorch's padding='same' places it, so the residual still sees every feature position.
            if (kernel % 2 == 0)
                convInput = engine.TensorConcatenate(new[] { convInput, new Tensor<T>(new[] { batch, 1, 1 }) }, axis: 2);
            var convolved = engine.Reshape(engine.Conv1D(convInput,
                engine.Reshape(taps, new[] { 1, 1, kernel }), stride: 1, padding: (kernel - 1) / 2),
                new[] { batch, features });
            var h = engine.ReLU(engine.TensorMatMul(convolved, w1));
            var branch = engine.TensorMatMul(h, w2);
            if (scale is not null)
            {
                branch = engine.TensorMultiply(branch,
                    engine.TensorTile(engine.Reshape(scale, new[] { 1, features }), new[] { batch, 1 }));
            }

            return engine.TensorAdd(x, branch);
        }

        /// <summary>The linear head on [batch, features] rows: x head + bias.</summary>
        internal static Tensor<T> Head(Tensor<T> x, Tensor<T> head, Tensor<T> bias)
        {
            var engine = AiDotNetEngine.Current;
            int batch = x.Shape[0];
            int outputs = head.Shape[1];
            var tiled = engine.TensorTile(engine.Reshape(bias, new[] { 1, outputs }), new[] { batch, 1 });
            return engine.TensorAdd(engine.TensorMatMul(x, head), tiled);
        }

        /// <summary>
        /// The trained sub-network <paramref name="subnet"/> as a model of its own: the shared weights it uses,
        /// copied and sliced to it (the first d blocks, their leading hidden units and their kernel taps), whose
        /// prediction is this supernet's <see cref="Forward(Tensor{T}, ElasticSubnet)"/> for the sub-network.
        /// Predictions take the per-sample shape of <paramref name="targets"/>.
        /// </summary>
        internal ElasticSubnetModel<T> Extract(ElasticSubnet subnet, Tensor<T> targets)
        {
            var engine = AiDotNetEngine.Current;
            int depth = Math.Max(1, Math.Min(subnet.Depth, _maxDepth));
            var sampleShape = targets.Shape.ToArray().Skip(1).ToArray();
            var hidden = new int[depth];
            var kernels = new int[depth];
            var pieces = new List<Tensor<T>>();
            for (int layer = 0; layer < depth; layer++)
            {
                var (taps, w1, w2, scale) = BlockWeights(layer, subnet);
                hidden[layer] = w1.Shape[1];
                kernels[layer] = taps.Length;
                pieces.Add(taps);
                pieces.Add(w1);
                pieces.Add(w2);
                if (scale is not null)
                    pieces.Add(scale);
            }

            pieces.Add(_views["head"]);
            pieces.Add(_views["head_bias"]);
            var flat = engine.TensorConcatenate(pieces.Select(piece => engine.Reshape(piece, new[] { piece.Length })).ToArray(), axis: 0);
            var layout = ElasticSubnetModel<T>.Layout(_features, _outputs, _residualScale, sampleShape, hidden, kernels);
            return new ElasticSubnetModel<T>(layout, Vector<T>.FromSpan(flat.AsSpan()));
        }

        /// <summary>The mean squared error of a sub-network on [batch, features] rows and [batch, outputs] targets.</summary>
        public double Loss(Tensor<T> rows, Tensor<T> targets, ElasticSubnet subnet)
            => ScalarOf(_loss.ComputeTapeLoss(Forward(rows, subnet), targets));

        /// <summary>
        /// One supernet step on a batch: the gradients of every given sub-network are accumulated and applied with
        /// one SGD step (the sandwich rule's accumulation). The first sub-network marked as teacher is trained on
        /// the targets; every later one on (1 - w) * task loss + w * MSE(student, detached teacher output)
        /// (in-place distillation, BigNAS Sec. 3.1; OFA Sec. 3.2 distils from the full network as well). With a
        /// <paramref name="recipe"/> that regularizes the teacher only, dropout (drawn from <paramref name="random"/>)
        /// applies to the teacher's forward alone and weight decay only to a step that has a teacher.
        /// </summary>
        /// <returns>The per-sub-network task losses, in order.</returns>
        public double[] TrainStep(Tensor<T> rows, Tensor<T> targets, IReadOnlyList<ElasticSubnet> subnets, int teacherIndex,
            double distillationWeight, T learningRate, T momentum, T weightDecay, T clipNorm,
            ElasticTrainingRecipe? recipe = null, Random? random = null)
        {
            var engine = AiDotNetEngine.Current;
            var keys = Keys;
            var sources = keys.Select(key => _views[key]).ToList();
            var accumulated = keys.Select(key => new Vector<T>(_parameters[key].Length)).ToList();
            var losses = new double[subnets.Count];
            Tensor<T>? teacherOutput = null;
            T distill = Ops.FromDouble(distillationWeight);
            T task = Ops.FromDouble(1.0 - distillationWeight);

            for (int s = 0; s < subnets.Count; s++)
            {
                using (var tape = new GradientTape<T>())
                {
                    bool isTeacher = s == teacherIndex;
                    var prediction = isTeacher && recipe is { TeacherDropout: > 0 } && random is not null
                        ? Forward(rows, subnets[s], (recipe.TeacherDropout, random))
                        : Forward(rows, subnets[s]);
                    var taskLoss = engine.Reshape(_loss.ComputeTapeLoss(prediction, targets), new[] { 1 });
                    losses[s] = ScalarOf(taskLoss);
                    var loss = taskLoss;
                    if (s == teacherIndex)
                    {
                        teacherOutput = Constant(prediction);
                    }
                    else if (teacherOutput is not null && distillationWeight > 0)
                    {
                        var kd = engine.Reshape(_loss.ComputeTapeLoss(prediction, teacherOutput), new[] { 1 });
                        // A weight of 1 is pure in-place distillation (BigNAS Sec. 3.1: every child but the biggest is
                        // trained only on the biggest child's predictions, with no target-loss mixture).
                        loss = distillationWeight >= 1.0
                            ? kd
                            : engine.TensorAdd(engine.TensorMultiplyScalar(taskLoss, task), engine.TensorMultiplyScalar(kd, distill));
                    }

                    var gradients = tape.ComputeGradients(loss, sources, false);
                    for (int i = 0; i < sources.Count; i++)
                    {
                        if (!gradients.TryGetValue(sources[i], out var gradient))
                            continue;
                        var destination = accumulated[i];
                        engine.TensorAdd(destination.AsTensor(), gradient.Reshape(new[] { destination.Length }))
                            .ToVector().AsSpan().CopyTo(destination.AsWritableSpan());
                    }
                }
            }

            T clipScale = NeuralArchitectureSearch<T>.GradientClipScale(accumulated, clipNorm);
            if (recipe is { RegularizeTeacherOnly: true } && (teacherIndex < 0 || teacherIndex >= subnets.Count))
                weightDecay = Ops.Zero;
            for (int i = 0; i < keys.Count; i++)
            {
                if (!_momentum.TryGetValue(keys[i], out var buffer))
                {
                    buffer = new Vector<T>(_parameters[keys[i]].Length);
                    _momentum[keys[i]] = buffer;
                }

                NeuralArchitectureSearch<T>.SgdMomentumStep(_parameters[keys[i]], accumulated[i], buffer, learningRate,
                    momentum, weightDecay, clipScale);
            }

            return losses;
        }

        /// <summary>
        /// Trains the supernet for up to <paramref name="epochs"/> epochs over shuffled mini-batches; each step
        /// trains the sub-networks <paramref name="sampleSubnets"/> returns (with the index of the teacher, or -1).
        /// Returns whether every epoch ran and how many update steps were taken: the time limit can cut training short,
        /// possibly before the first step (cancellation throws).
        /// </summary>
        public ElasticTrainingRun Train(Tensor<T> inputs, Tensor<T> targets, int epochs, int batchSize, Random random,
            Func<int, Tensor<T>, Tensor<T>, (IReadOnlyList<ElasticSubnet> Subnets, int Teacher)> sampleSubnets,
            double distillationWeight, System.Diagnostics.Stopwatch stopwatch, TimeSpan timeLimit,
            CancellationToken cancellationToken, ElasticTrainingRecipe? recipe = null)
        {
            int count = inputs.Shape[0];
            if (count == 0)
                return new ElasticTrainingRun(true, 0);

            batchSize = Math.Max(1, Math.Min(batchSize, count));
            int batches = (count + batchSize - 1) / batchSize;
            T[] learningRates = recipe?.LearningRates is { Length: > 0 } rates
                ? rates.Select(Ops.FromDouble).ToArray()
                : NeuralArchitectureSearch<T>.CosineAnnealedLearningRates(Math.Max(1, epochs),
                    Ops.FromDouble(0.05), Ops.FromDouble(0.001));
            T momentum = Ops.FromDouble(0.9);
            T weightDecay = Ops.FromDouble(recipe?.WeightDecay ?? 3e-5);
            T clipNorm = Ops.FromDouble(5.0);
            int step = 0;

            for (int epoch = 0; epoch < epochs; epoch++)
            {
                var order = Enumerable.Range(0, count).ToArray();
                for (int i = count - 1; i > 0; i--)
                {
                    int j = random.Next(i + 1);
                    (order[i], order[j]) = (order[j], order[i]);
                }

                for (int b = 0; b < batches; b++)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    if (timeLimit > TimeSpan.Zero && stopwatch.Elapsed >= timeLimit)
                        return new ElasticTrainingRun(false, step);

                    int start = b * batchSize;
                    int length = Math.Min(batchSize, count - start);
                    var indices = new int[length];
                    Array.Copy(order, start, indices, 0, length);
                    var batchRows = Rows(inputs, indices);
                    var batchTargets = Rows(targets, indices);
                    var (subnets, teacher) = sampleSubnets(step, batchRows, batchTargets);
                    TrainStep(batchRows, batchTargets, subnets, teacher, distillationWeight,
                        learningRates[Math.Min(epoch, learningRates.Length - 1)], momentum, weightDecay, clipNorm,
                        recipe, random);
                    step++;
                }
            }

            return new ElasticTrainingRun(true, step);
        }

        /// <summary>Flattens samples to [count, features] rows (the last axis holds the features).</summary>
        internal static Tensor<T> ToRows(Tensor<T> data)
        {
            if (data.Rank == 1)
                return data.Reshape(new[] { data.Shape[0], 1 });
            if (data.Rank == 2)
                return data;
            int count = data.Shape[0];
            return data.Reshape(new[] { count, data.Length / Math.Max(1, count) });
        }

        private static Tensor<T> Rows(Tensor<T> data, int[] indices)
            => AiDotNetEngine.Current.TensorIndexSelect(data, new Tensor<int>(indices, new[] { indices.Length }), 0);

        private int ResolveKernel(int requested)
        {
            // The largest available kernel not above the request (the smallest when every kernel is larger).
            var fitting = _kernelSizes.Where(k => k <= requested).ToArray();
            return fitting.Length > 0 ? fitting[fitting.Length - 1] : _kernelSizes[0];
        }

        /// <summary>
        /// The taps of block <paramref name="layer"/>'s kernel of size <paramref name="kernel"/>: the largest kernel
        /// itself, or the center of the next larger kernel, times that size's transformation matrix when kernel
        /// transforms are enabled (OFA Fig. 3).
        /// </summary>
        private Tensor<T> KernelTaps(int layer, int kernel)
        {
            var engine = AiDotNetEngine.Current;
            int index = Array.IndexOf(_kernelSizes, kernel);
            var taps = _views[KernelKey(layer)];
            for (int i = _kernelSizes.Length - 2; i >= index; i--)
            {
                int larger = _kernelSizes[i + 1];
                int size = _kernelSizes[i];
                taps = engine.TensorSlice(taps, new[] { (larger - size) / 2 }, new[] { size });
                if (_kernelTransforms)
                {
                    taps = engine.Reshape(engine.TensorMatMul(engine.Reshape(taps, new[] { 1, size }),
                        _views[TransformKey(layer, size)]), new[] { size });
                }
            }

            return taps;
        }

        private void Add(string key, int[] shape, Tensor<T> initial)
        {
            var storage = Vector<T>.FromSpan(initial.AsSpan());
            _parameters[key] = storage;
            _shapes[key] = shape;
            _views[key] = Tensor<T>.FromMemory(storage.AsWritableMemory(), shape);
        }

        private static Tensor<T> Uniform(int[] shape, double bound, Random random)
            => AiDotNetEngine.Current.TensorRandomUniformRange(shape, Ops.FromDouble(-bound), Ops.FromDouble(bound), random.Next());

        private static Tensor<T> Identity(int size)
            => AiDotNetEngine.Current.TensorOneHot<T>(new Tensor<int>(Enumerable.Range(0, size).ToArray(), new[] { size }), size)
                .Reshape(new[] { size, size });

        private static Tensor<T> Constant(Tensor<T> values)
            => Tensor<T>.FromVector(Vector<T>.FromSpan(values.AsSpan())).Reshape(values.Shape.ToArray());

        private static double ScalarOf(Tensor<T> value) => value.Length > 0 ? Ops.ToDouble(value.GetFlat(0)) : 0.0;

        private static string KernelKey(int layer) => "kernel_" + layer;

        private static string InKey(int layer) => "in_" + layer;

        private static string OutKey(int layer) => "out_" + layer;

        private static string TransformKey(int layer, int size) => "transform_" + layer + "_" + size;

        private static string ScaleKey(int layer) => "scale_" + layer;
    }
}
