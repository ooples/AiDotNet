using AiDotNet.Helpers;

namespace AiDotNet.NeuralNetworks;

/// <summary>Fits a linear readout by ridge regression from the sums X'X and X'Y.</summary>
internal static class RidgeReadout
{
    /// <summary>Solves (X'X + strength * I) W = X'Y.</summary>
    /// <param name="inputProducts">X'X, [features, features].</param>
    /// <param name="targetProducts">X'Y, [features, outputs].</param>
    /// <param name="strength">The ridge strength.</param>
    /// <param name="settingName">The option that sets the strength, for the error message.</param>
    /// <exception cref="InvalidOperationException">The sums do not determine every weight.</exception>
    internal static Tensor<double> Solve(
        IEngine engine, Tensor<double> inputProducts, Tensor<double> targetProducts, double strength, string settingName)
    {
        int size = inputProducts.Shape[0];
        var diagonal = new double[size * size];
        for (int i = 0; i < size; i++) diagonal[i * (size + 1)] = strength;
        var ridge = new Tensor<double>(new[] { size, size }, new Vector<double>(diagonal));

        var (factor, info) = LinalgDispatch<double>.CholeskyEx(engine.TensorAdd(inputProducts, ridge));
        if (info.ToArray()[0] != 0)
        {
            throw new InvalidOperationException(
                "The output weights have no unique solution: the training data does not determine every one of them. " +
                $"Train on more data or raise {settingName} (now {strength}).");
        }

        return LinalgDispatch<double>.CholeskySolve(targetProducts, factor);
    }

    /// <summary>Returns the Moore-Penrose least-squares weights X⁺Y, the smallest of all best fits.</summary>
    /// <param name="precision">The machine epsilon of the type the data was computed in.</param>
    internal static Tensor<double> SolveWithPseudoInverse(
        IEngine engine, Tensor<double> inputProducts, Tensor<double> targetProducts, double precision)
    {
        // X'X = V diag(s^2) V', so X⁺Y = V diag(1/s^2) V' X'Y over the directions the data determines.
        var (values, vectors) = LinalgDispatch<double>.Eigh(inputProducts);
        var squares = values.ToArray();
        int size = squares.Length;
        double relative = size * precision;
        // The usual cutoff on s, squared, but not below the rounding error of X'X itself.
        double cutoff = squares.Max() * Math.Max(relative * relative, size * 2.220446049250313e-16);
        var inverse = squares.Select(square => square > cutoff ? 1.0 / square : 0.0).ToArray();
        var scale = new Tensor<double>(new[] { size, 1 }, new Vector<double>(inverse));
        var projected = engine.TensorMatMul(engine.TensorTranspose(vectors), targetProducts);
        return engine.TensorMatMul(vectors, engine.TensorMultiply(projected, scale));
    }

    /// <summary>
    /// Refuses a value that is not finite: it would stay in the running sums, and no later batch could repair the readout.
    /// </summary>
    internal static void RequireFinite<T>(Tensor<T> values, string parameterName)
    {
        foreach (double value in ConversionsHelper.ToDoubles<T>((values.IsContiguous ? values : values.Contiguous()).AsSpan()))
        {
            if (double.IsNaN(value) || double.IsInfinity(value))
                throw new ArgumentException("Every value must be finite.", parameterName);
        }
    }

    /// <summary>The running sum: a copy of <paramref name="addition"/>, plus <paramref name="total"/> if there is one.</summary>
    internal static Tensor<double> Add(IEngine engine, Tensor<double>? total, Tensor<double> addition)
    {
        var sum = total is null ? addition : engine.TensorAdd(total, addition);
        // A copy: the engine's results may live in the training step's arena.
        return new Tensor<double>(sum.Shape.ToArray(), new Vector<double>(sum.ToArray()));
    }
}
