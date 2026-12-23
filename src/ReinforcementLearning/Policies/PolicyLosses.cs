using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.ReinforcementLearning.Policies
{
    /// <summary>
    /// The losses that fit a policy's distribution to one action, written with engine operations so that they can be
    /// differentiated. Every method takes the network's output [1, outputs] and the action [1, size]; without a loss
    /// function it returns the negative log-likelihood, with one the loss of the distribution's expected action.
    /// </summary>
    internal static class PolicyLosses
    {
        /// <summary>The softmax distribution over the logits.</summary>
        internal static Tensor<T> Categorical<T>(Tensor<T> logits, Tensor<T> action, ILossFunction<T>? loss)
        {
            var engine = AiDotNetEngine.Current;
            if (loss is not null) return loss.ComputeTapeLoss(engine.TensorSoftmax(logits, 1), action);
            var logs = engine.TensorLogSoftmax(logits, axis: 1);
            return NegativeSum(engine.TensorMultiply(logs, action));
        }

        /// <summary>
        /// A diagonal Gaussian from [means | log standard deviations], or its tanh when <paramref name="squashed"/>
        /// (see <see cref="RLTensorOps.SquashedGaussianLogProb{T}"/>).
        /// </summary>
        internal static Tensor<T> Gaussian<T>(Tensor<T> output, Tensor<T> action, int size, bool squashed, ILossFunction<T>? loss)
        {
            var engine = AiDotNetEngine.Current;
            var ops = MathHelper.GetNumericOperations<T>();
            var mean = engine.TensorSlice(output, [0, 0], [1, size]);
            if (loss is not null) return loss.ComputeTapeLoss(squashed ? engine.TensorTanh(mean) : mean, action);

            var logStd = engine.TensorSlice(output, [0, size], [1, size]);
            if (!squashed) return NegativeSum(LogNormal(mean, logStd, action));

            // The correction does not depend on the network, but belongs to the density.
            T upper = RLTensorOps.BelowOne<T>(1e-6);
            var clipped = engine.TensorClamp(action, ops.Negate(upper), upper);
            var ones = engine.TensorOnesLike(clipped);
            // atanh(a) = 0.5 log((1 + a) / (1 - a))
            var preSquash = engine.TensorMultiplyScalar(
                engine.TensorSubtract(
                    engine.TensorLog(engine.TensorAdd(ones, clipped)), engine.TensorLog(engine.TensorSubtract(ones, clipped))),
                ops.FromDouble(0.5));
            var correction = engine.TensorLog(engine.TensorAddScalar(
                engine.TensorSubtract(ones, engine.TensorMultiply(clipped, clipped)), ops.FromDouble(1e-6)));
            return NegativeSum(engine.TensorSubtract(LogNormal(mean, logStd, preSquash), correction));
        }

        /// <summary>
        /// Beta distributions from [raw alpha | raw beta] on [<paramref name="min"/>, <paramref name="max"/>] (see
        /// <see cref="BetaPolicy{T}.BetaLogDensity"/>).
        /// </summary>
        internal static Tensor<T> Beta<T>(Tensor<T> output, Tensor<T> action, int size, double min, double max, ILossFunction<T>? loss)
        {
            var engine = AiDotNetEngine.Current;
            var ops = MathHelper.GetNumericOperations<T>();
            var alpha = engine.TensorAddScalar(engine.Softplus(engine.TensorSlice(output, [0, 0], [1, size])), ops.One);
            var beta = engine.TensorAddScalar(engine.Softplus(engine.TensorSlice(output, [0, size], [1, size])), ops.One);
            T range = ops.FromDouble(max - min);
            if (loss is not null)
            {
                var mean = engine.TensorDivide(alpha, engine.TensorAdd(alpha, beta));
                return loss.ComputeTapeLoss(
                    engine.TensorAddScalar(engine.TensorMultiplyScalar(mean, range), ops.FromDouble(min)), action);
            }

            var x = engine.TensorClamp(
                engine.TensorDivideScalar(engine.TensorSubtractScalar(action, ops.FromDouble(min)), range),
                ops.FromDouble(1e-7), RLTensorOps.BelowOne<T>(1e-7));
            var oneMinusX = engine.TensorSubtract(engine.TensorOnesLike(x), x);
            var logBeta = engine.TensorSubtract(
                engine.TensorAdd(engine.TensorLgamma(alpha), engine.TensorLgamma(beta)),
                engine.TensorLgamma(engine.TensorAdd(alpha, beta)));
            var logDensity = engine.TensorSubtract(
                engine.TensorAdd(
                    engine.TensorMultiply(engine.TensorSubtractScalar(alpha, ops.One), engine.TensorLog(x)),
                    engine.TensorMultiply(engine.TensorSubtractScalar(beta, ops.One), engine.TensorLog(oneMinusX))),
                logBeta);
            return NegativeSum(engine.TensorSubtractScalar(logDensity, ops.Log(range)));
        }

        /// <summary>
        /// A mixture of diagonal Gaussians from [mixing logits (K) | means (K x A) | log standard deviations (K x A)].
        /// </summary>
        internal static Tensor<T> Mixture<T>(Tensor<T> output, Tensor<T> action, int components, int size, ILossFunction<T>? loss)
        {
            if (loss is null) return NegativeSum(MixtureLogDensity(output, action, components, size));

            var engine = AiDotNetEngine.Current;
            var weights = engine.TensorSoftmax(engine.TensorSlice(output, [0, 0], [1, components]), 1);
            var means = engine.Reshape(engine.TensorSlice(output, [0, components], [1, components * size]), [components, size]);
            return loss.ComputeTapeLoss(engine.TensorMatMul(weights, means), action);
        }

        /// <summary>log sum_k w_k N(a; mu_k, sigma_k), as one value [1].</summary>
        internal static Tensor<T> MixtureLogDensity<T>(Tensor<T> output, Tensor<T> action, int components, int size)
        {
            var engine = AiDotNetEngine.Current;
            int width = components * size;
            var logWeights = engine.TensorLogSoftmax(engine.TensorSlice(output, [0, 0], [1, components]), axis: 1);
            var means = engine.Reshape(engine.TensorSlice(output, [0, components], [1, width]), [components, size]);
            var logStds = engine.Reshape(engine.TensorSlice(output, [0, components + width], [1, width]), [components, size]);
            var perComponent = engine.ReduceSum(
                LogNormal(means, logStds, engine.TensorTile(action, [components, 1])), [1], keepDims: false);
            return engine.TensorLogSumExp(
                engine.TensorAdd(logWeights, engine.Reshape(perComponent, [1, components])), 1, keepDims: false);
        }

        // -0.5 ((x - mu) / sigma)^2 - log sigma - 0.5 log(2 pi), element by element.
        private static Tensor<T> LogNormal<T>(Tensor<T> mean, Tensor<T> logStd, Tensor<T> value)
        {
            var engine = AiDotNetEngine.Current;
            var ops = MathHelper.GetNumericOperations<T>();
            var scaled = engine.TensorMultiply(
                engine.TensorSubtract(value, mean), engine.TensorExp(engine.TensorNegate(logStd)));
            return engine.TensorSubtractScalar(
                engine.TensorSubtract(
                    engine.TensorMultiplyScalar(engine.TensorMultiply(scaled, scaled), ops.FromDouble(-0.5)), logStd),
                ops.FromDouble(0.5 * System.Math.Log(2.0 * System.Math.PI)));
        }

        private static Tensor<T> NegativeSum<T>(Tensor<T> values)
        {
            var engine = AiDotNetEngine.Current;
            return engine.TensorNegate(engine.ReduceSum(values, [0, 1], keepDims: false));
        }
    }
}
