using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Parameters;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;

namespace AiDotNet.AutoML.NAS
{
    /// <summary>
    /// The sub-network an elastic one-shot search (Once-for-All, BigNAS, AttentiveNAS) selected, with the weights the
    /// supernet trained: <see cref="ElasticSupernet{T}"/>'s residual blocks and linear head, sliced to the chosen depth,
    /// per-block hidden widths and kernel sizes.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The search ranks sub-networks by their validation loss with the shared weights, so the model it returns is that
    /// sub-network with those weights: its predictions are the supernet's for the winning configuration. The searches
    /// used to return only the operation names of the winner, from which a freshly initialized cell was built.
    /// </para>
    /// <para><b>For Beginners:</b> The search trains one big network whose smaller versions share its weights. This is
    /// the best smaller version, cut out of the big one with the weights it learned, ready to predict.</para>
    /// </remarks>
    [ModelMetadataExempt]
    internal sealed partial class ElasticSubnetModel<T> : ModelBase<T, Tensor<T>, Tensor<T>>
    {
        // The learning rate a Train call steps at: the last rate of the supernet's cosine schedule (0.05 to 0.001).
        private const double FineTuneLearningRate = 0.001;

        /// <summary>
        /// [features, outputs, residual scale (0 or 1), per-sample target rank r, r target dimensions, depth d,
        /// d hidden widths, d kernel sizes].
        /// </summary>
        [FittedParameter]
        private int[]? _layout;

        // A restore's layout for the weights that follow it: the restore declares it before the parameter vector (the
        // generated _layout entry is restored after it), so the weights are sized and checked against the layout they
        // were saved with, and _layout and _weights change together only once they fit.
        [Scratch]
        private int[]? _restoringLayout;

        // What the weight source reports while a restore is sizing the weights: none, so they take the restored length.
        private static readonly Vector<T> NoWeights = new Vector<T>(0);

        /// <summary>Per block: kernel taps, W1 [features, h], W2 [h, features], scale [features] if any; then head, bias.</summary>
        [TrainableParameter]
        private Vector<T> _weights = new Vector<T>(0);

        // A tensor view over _weights' storage, so a tape records the forward against one source tensor.
        private Vector<T>? _viewOwner;
        private Tensor<T>? _view;

        /// <summary>An empty model, for a restore to fill.</summary>
        internal ElasticSubnetModel()
        {
        }

        /// <summary>A model with <paramref name="layout"/> (see <see cref="Layout"/>) and its flat weights.</summary>
        internal ElasticSubnetModel(int[] layout, Vector<T> weights)
        {
            _layout = (int[])(layout ?? throw new ArgumentNullException(nameof(layout))).Clone();
            // The model owns a copy: a DeepCopy (and so WithParameters) rebuilds through this constructor, and the
            // copy's parameter writes and training steps must not reach the source model's weights.
            _weights = Vector<T>.FromSpan((weights ?? throw new ArgumentNullException(nameof(weights))).AsSpan());
            if (_weights.Length != WeightCount(_layout))
                throw new ArgumentException("The weights do not fit the layout.", nameof(weights));
        }

        /// <inheritdoc />
        /// <remarks>The flat weights, which must fit the layout. A restore declares the saved layout ahead of them, so
        /// the weights take the length it needs, also in a model that already holds a sub-network of another size;
        /// weights that do not fit (a malformed checkpoint, or an ordinary <c>SetParameters</c> of another length) are
        /// refused, and the model keeps the sub-network it had.</remarks>
        protected override void RegisterComponents()
        {
            RegisterParameterComponent(new VectorFieldParameterSource<T>(
                () => _restoringLayout is null ? _weights : NoWeights,
                value =>
                {
                    var restoring = _restoringLayout;
                    _restoringLayout = null;
                    var layout = restoring ?? _layout;
                    if (layout is not null && value.Length != WeightCount(layout))
                        throw new ArgumentException(
                            $"The sub-network's layout needs {WeightCount(layout)} weights, not {value.Length}.", nameof(value));
                    if (value.Length != _weights.Length) _weights = new Vector<T>(value.Length);
                    value.AsSpan().CopyTo(_weights.AsWritableSpan());
                    _layout = layout;
                }));
        }

        /// <inheritdoc />
        /// <remarks>The layout the weights fit, restored before the parameter vector (see <see cref="_restoringLayout"/>).</remarks>
        protected override void RegisterLayoutState(ModelStateRegistry<T> state)
        {
            base.RegisterLayoutState(state);
            state.Declare(
                "ElasticSubnetModel.WeightLayout",
                () => _layout is null ? null : (int[])_layout.Clone(),
                value => _restoringLayout = value is { Length: > 0 } ? (int[])value.Clone() : null);
        }

        /// <summary>The layout array of a sub-network: see <see cref="_layout"/>.</summary>
        internal static int[] Layout(int features, int outputs, bool residualScale, int[] sampleShape, int[] hidden, int[] kernels)
            => new[] { features, outputs, residualScale ? 1 : 0, sampleShape.Length }
                .Concat(sampleShape).Concat(new[] { hidden.Length }).Concat(hidden).Concat(kernels).ToArray();

        private static (int Features, int Outputs, bool Scale, int[] SampleShape, int[] Hidden, int[] Kernels) Parse(int[] layout)
        {
            int rank = layout[3];
            int depth = layout[4 + rank];
            return (layout[0], layout[1], layout[2] != 0, layout.Skip(4).Take(rank).ToArray(),
                layout.Skip(5 + rank).Take(depth).ToArray(), layout.Skip(5 + rank + depth).Take(depth).ToArray());
        }

        private static int WeightCount(int[] layout)
        {
            var (features, outputs, scale, _, hidden, kernels) = Parse(layout);
            int count = features * outputs + outputs;
            for (int layer = 0; layer < hidden.Length; layer++)
                count += kernels[layer] + 2 * features * hidden[layer] + (scale ? features : 0);
            return count;
        }

        private Tensor<T> View()
        {
            if (_view is null || !ReferenceEquals(_viewOwner, _weights))
            {
                _viewOwner = _weights;
                _view = Tensor<T>.FromMemory(_weights.AsWritableMemory(), new[] { _weights.Length });
            }

            return _view;
        }

        /// <summary>The sub-network's prediction (on the tape when one is active).</summary>
        private Tensor<T> Forward(Tensor<T> input)
        {
            if (_layout is null)
                throw new InvalidOperationException("This sub-network has no weights yet.");

            var (features, outputs, scale, sampleShape, hidden, kernels) = Parse(_layout);
            var engine = AiDotNetEngine.Current;
            var view = View();
            int offset = 0;
            Tensor<T> Take(params int[] shape)
            {
                int length = shape.Aggregate(1, (a, b) => a * b);
                var piece = engine.Reshape(engine.TensorSlice(view, new[] { offset }, new[] { length }), shape);
                offset += length;
                return piece;
            }

            var x = ElasticSupernet<T>.ToRows(input);
            if (x.Shape[1] != features)
                throw new ArgumentException($"The sub-network reads {features} features per sample, not {x.Shape[1]}.", nameof(input));
            int batch = x.Shape[0];
            for (int layer = 0; layer < hidden.Length; layer++)
            {
                var taps = Take(kernels[layer]);
                var w1 = Take(features, hidden[layer]);
                var w2 = Take(hidden[layer], features);
                var layerScale = scale ? Take(features) : null;
                x = ElasticSupernet<T>.Block(x, taps, w1, w2, layerScale);
            }

            var head = Take(features, outputs);
            var bias = Take(outputs);
            var prediction = ElasticSupernet<T>.Head(x, head, bias);
            return engine.Reshape(prediction, new[] { batch }.Concat(sampleShape).ToArray());
        }

        /// <inheritdoc />
        public override Tensor<T> Predict(Tensor<T> input)
        {
            using var noGrad = new NoGradScope<T>();
            return Forward(input);
        }

        /// <inheritdoc />
        public override ILossFunction<T> DefaultLossFunction => new MeanSquaredErrorLoss<T>();

        /// <inheritdoc />
        /// <remarks>Reverse-mode gradient of the loss with respect to the flat weights.</remarks>
        public override Vector<T> ComputeGradients(Tensor<T> input, Tensor<T> target, ILossFunction<T>? lossFunction = null)
        {
            var loss = lossFunction ?? DefaultLossFunction;
            using var tape = new GradientTape<T>();
            var source = View();
            var prediction = Forward(input);
            var objective = loss.ComputeTapeLoss(prediction, target.Reshape(prediction.Shape.ToArray()));
            var gradients = tape.ComputeGradients(objective, new List<Tensor<T>> { source }, false);
            return gradients.TryGetValue(source, out var gradient)
                ? Vector<T>.FromSpan(gradient.Reshape(new[] { _weights.Length }).AsSpan())
                : new Vector<T>(_weights.Length);
        }

        /// <inheritdoc />
        /// <remarks>One SGD step on the batch, at the last learning rate of the supernet's schedule, through the shared
        /// tape step: the update writes the weight view in place, so <see cref="_weights"/> moves with it.</remarks>
        public override void Train(Tensor<T> input, Tensor<T> expectedOutput)
        {
            var loss = DefaultLossFunction;
            var source = View();
            TapeTrainingStepper<T>.EagerSgdObjectiveStep(
                () => new[] { source },
                () =>
                {
                    var prediction = Forward(input);
                    return loss.ComputeTapeLoss(prediction, expectedOutput.Reshape(prediction.Shape.ToArray()));
                },
                NumOps.FromDouble(FineTuneLearningRate));
        }

        /// <inheritdoc />
        public override IFullModel<T, Tensor<T>, Tensor<T>> WithParameters(Vector<T> parameters)
        {
            var copy = DeepCopy();
            ((IParameterizable<T, Tensor<T>, Tensor<T>>)copy).SetParameters(parameters);
            return copy;
        }
    }
}
