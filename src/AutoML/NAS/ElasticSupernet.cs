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
        }

        public int Depth { get; }

        public int Hidden { get; }

        public int Kernel { get; }

        public bool Equals(ElasticSubnet other) => Depth == other.Depth && Hidden == other.Hidden && Kernel == other.Kernel;

        public override bool Equals(object? obj) => obj is ElasticSubnet other && Equals(other);

        public override int GetHashCode() => (Depth * 397 ^ Hidden) * 397 ^ Kernel;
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
    internal sealed class ElasticSupernet<T>
    {
        private static readonly INumericOperations<T> Ops = MathHelper.GetNumericOperations<T>();

        private readonly int _features;
        private readonly int _outputs;
        private readonly int _maxDepth;
        private readonly int _maxHidden;
        private readonly int[] _kernelSizes;
        private readonly bool _kernelTransforms;
        private readonly Dictionary<string, Vector<T>> _parameters = new(StringComparer.Ordinal);
        private readonly Dictionary<string, int[]> _shapes = new(StringComparer.Ordinal);
        private readonly Dictionary<string, Tensor<T>> _views = new(StringComparer.Ordinal);
        private readonly Dictionary<string, Vector<T>> _momentum = new(StringComparer.Ordinal);
        private readonly ILossFunction<T> _loss = new MeanSquaredErrorLoss<T>();

        public ElasticSupernet(int features, int outputs, int maxDepth, int maxHidden, IEnumerable<int> kernelSizes,
            bool kernelTransforms, Random random)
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
        public Tensor<T> Forward(Tensor<T> rows, ElasticSubnet subnet)
        {
            var engine = AiDotNetEngine.Current;
            int batch = rows.Shape[0];
            int depth = Math.Max(1, Math.Min(subnet.Depth, _maxDepth));
            int hidden = Math.Max(1, Math.Min(subnet.Hidden, _maxHidden));
            int kernel = ResolveKernel(subnet.Kernel);

            var x = rows;
            for (int layer = 0; layer < depth; layer++)
            {
                var taps = KernelTaps(layer, kernel);
                var convolved = engine.Reshape(engine.Conv1D(engine.Reshape(x, new[] { batch, 1, _features }),
                    engine.Reshape(taps, new[] { 1, 1, kernel }), stride: 1, padding: (kernel - 1) / 2),
                    new[] { batch, _features });
                var w1 = engine.TensorSlice(_views[InKey(layer)], new[] { 0, 0 }, new[] { _features, hidden });
                var w2 = engine.TensorSlice(_views[OutKey(layer)], new[] { 0, 0 }, new[] { hidden, _features });
                var h = engine.ReLU(engine.TensorMatMul(convolved, w1));
                x = engine.TensorAdd(x, engine.TensorMatMul(h, w2));
            }

            var bias = engine.TensorTile(engine.Reshape(_views["head_bias"], new[] { 1, _outputs }), new[] { batch, 1 });
            return engine.TensorAdd(engine.TensorMatMul(x, _views["head"]), bias);
        }

        /// <summary>The mean squared error of a sub-network on [batch, features] rows and [batch, outputs] targets.</summary>
        public double Loss(Tensor<T> rows, Tensor<T> targets, ElasticSubnet subnet)
            => ScalarOf(_loss.ComputeTapeLoss(Forward(rows, subnet), targets));

        /// <summary>
        /// One supernet step on a batch: the gradients of every given sub-network are accumulated and applied with
        /// one SGD step (the sandwich rule's accumulation). The first sub-network marked as teacher is trained on
        /// the targets; every later one on (1 - w) * task loss + w * MSE(student, detached teacher output)
        /// (in-place distillation, BigNAS Sec. 3.1; OFA Sec. 3.2 distils from the full network as well).
        /// </summary>
        /// <returns>The per-sub-network task losses, in order.</returns>
        public double[] TrainStep(Tensor<T> rows, Tensor<T> targets, IReadOnlyList<ElasticSubnet> subnets, int teacherIndex,
            double distillationWeight, T learningRate, T momentum, T weightDecay, T clipNorm)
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
                    var prediction = Forward(rows, subnets[s]);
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
                        loss = engine.TensorAdd(engine.TensorMultiplyScalar(taskLoss, task), engine.TensorMultiplyScalar(kd, distill));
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
        /// Returns false when the time limit or cancellation cut training short.
        /// </summary>
        public bool Train(Tensor<T> inputs, Tensor<T> targets, int epochs, int batchSize, Random random,
            Func<int, Tensor<T>, Tensor<T>, (IReadOnlyList<ElasticSubnet> Subnets, int Teacher)> sampleSubnets,
            double distillationWeight, System.Diagnostics.Stopwatch stopwatch, TimeSpan timeLimit,
            CancellationToken cancellationToken)
        {
            int count = inputs.Shape[0];
            if (count == 0)
                return true;

            batchSize = Math.Max(1, Math.Min(batchSize, count));
            int batches = (count + batchSize - 1) / batchSize;
            T[] learningRates = NeuralArchitectureSearch<T>.CosineAnnealedLearningRates(Math.Max(1, epochs),
                Ops.FromDouble(0.05), Ops.FromDouble(0.001));
            T momentum = Ops.FromDouble(0.9);
            T weightDecay = Ops.FromDouble(3e-5);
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
                        return false;

                    int start = b * batchSize;
                    int length = Math.Min(batchSize, count - start);
                    var indices = new int[length];
                    Array.Copy(order, start, indices, 0, length);
                    var batchRows = Rows(inputs, indices);
                    var batchTargets = Rows(targets, indices);
                    var (subnets, teacher) = sampleSubnets(step++, batchRows, batchTargets);
                    TrainStep(batchRows, batchTargets, subnets, teacher, distillationWeight, learningRates[epoch],
                        momentum, weightDecay, clipNorm);
                }
            }

            return true;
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
    }
}
