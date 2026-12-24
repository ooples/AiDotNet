using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Regression;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Classification.MultiLabel;

/// <summary>
/// Logistic regression in which every label combination seen in training is a class: the default model of
/// <see cref="LabelPowerset{T}"/> and <see cref="RAkELClassifier{T}"/>.
/// </summary>
internal static class LabelCombinationRegression
{
    /// <summary>Stands for this regression where a factory is expected; it is fitted for all combinations at once and is no classifier.</summary>
    internal static IClassifier<T> Marker<T>()
        => throw new InvalidOperationException("The built-in regression is fitted without a classifier.");

    internal static bool IsMarker<T>(Func<IClassifier<T>> factory) => factory.Equals((Func<IClassifier<T>>)Marker<T>);

    /// <summary>
    /// Fits the regression with an L2 penalty of 1 (scikit-learn's default) and up to 1000 iterations. The result is
    /// [features + 1, combinations] with the intercepts in the last row.
    /// </summary>
    /// <param name="rows">The training rows, one after another.</param>
    /// <param name="combinationOfRow">The combination of every row.</param>
    internal static Matrix<T> Fit<T>(double[] rows, int features, int[] combinationOfRow, int combinations)
    {
        var weights = new double[(features + 1) * combinations];
        if (combinationOfRow.Length > 0 && combinations > 1)
        {
            var fit = LogisticFit.Fit(rows, combinationOfRow.Length, features, combinationOfRow, combinations, weights: null,
                new LogisticFitSettings { MaxIterations = 1000 });
            int outputs = fit.Intercepts.Length;
            for (int o = 0; o < outputs; o++)
            {
                // With two combinations there is one output, for the second; the first keeps weights of zero.
                int column = combinations - outputs + o;
                for (int f = 0; f < features; f++) weights[f * combinations + column] = fit.Coefficients[o * features + f];
                weights[features * combinations + column] = fit.Intercepts[o];
            }
        }

        return DoubleArrays.ToMatrix<T>(weights, features + 1, combinations);
    }

    /// <summary>The probability of every combination: the softmax of [x | 1] W.</summary>
    internal static Tensor<T> Probabilities<T>(Matrix<T> x, Matrix<T> weights)
    {
        var engine = AiDotNetEngine.Current;
        return engine.Softmax(engine.TensorMatMul(WithIntercept(x, weights.Rows - 1), Tensor<T>.FromMatrix(weights)), 1);
    }

    /// <summary>The gradient of the mean cross-entropy, without the penalty, in the order of the weights.</summary>
    internal static Vector<T> Gradient<T>(Matrix<T> x, int[] combinationOfRow, Matrix<T> weights)
    {
        var engine = AiDotNetEngine.Current;
        var targets = engine.TensorOneHot<T>(new Tensor<int>(combinationOfRow, new[] { combinationOfRow.Length }), weights.Columns);
        var residual = engine.TensorSubtract(Probabilities(x, weights), targets);
        var sum = engine.TensorMatMul(engine.TensorTranspose(WithIntercept(x, weights.Rows - 1)), residual);
        T rows = MathHelper.GetNumericOperations<T>().FromDouble(Math.Max(1, x.Rows));
        return engine.TensorDivideScalar(sum, rows).Reshape(weights.Rows * weights.Columns).ToVector();
    }

    private static Tensor<T> WithIntercept<T>(Matrix<T> x, int columns)
    {
        var engine = AiDotNetEngine.Current;
        var features = Tensor<T>.FromMatrix(x);
        if (x.Columns != columns) features = features.Slice(1, 0, columns);
        var ones = new Tensor<T>(new[] { x.Rows, 1 });
        engine.TensorFill(ones, MathHelper.GetNumericOperations<T>().One);
        return engine.TensorConcatenate(new[] { features, ones }, 1);
    }
}
