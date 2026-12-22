using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Optimizers;

/// <summary>Lets the optimizer math tests drive the tape step with plain vectors.</summary>
internal static class JoinedStepExtensions
{
    /// <summary>Returns <paramref name="parameters"/> after one tape step on them as a single tensor, unclipped.</summary>
    public static Vector<T> StepJoined<T, TInput, TOutput>(
        this IGradientBasedOptimizer<T, TInput, TOutput> optimizer, Vector<T> parameters, Vector<T> gradient) =>
        JoinedParameterStep<T>.Run(optimizer, parameters, gradient);

    /// <summary>The same step on a matrix, whose entries are joined row by row.</summary>
    public static Matrix<T> StepJoined<T, TInput, TOutput>(
        this IGradientBasedOptimizer<T, TInput, TOutput> optimizer, Matrix<T> parameters, Matrix<T> gradient)
    {
        var updated = optimizer.StepJoined(Join(parameters), Join(gradient));
        var result = new Matrix<T>(parameters.Rows, parameters.Columns);
        for (int i = 0; i < updated.Length; i++) result[i / parameters.Columns, i % parameters.Columns] = updated[i];
        return result;
    }

    private static Vector<T> Join<T>(Matrix<T> matrix)
    {
        var joined = new Vector<T>(matrix.Rows * matrix.Columns);
        for (int i = 0; i < joined.Length; i++) joined[i] = matrix[i / matrix.Columns, i % matrix.Columns];
        return joined;
    }
}
