using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.Helpers;

/// <summary>
/// Helper class that provides common operations for regression analysis.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <b>For Beginners:</b> Regression is a technique used in AI to find relationships between variables.
/// For example, predicting house prices based on features like size, location, and age.
/// This helper class provides tools to make regression work better with your data.
/// </remarks>
public static class RegressionHelper<T>
{
    /// <summary>
    /// Operations for performing numeric calculations with the specified type T.
    /// </summary>
    private static readonly INumericOperations<T> _numOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// Standardizes the input features and target values by centering them around zero
    /// and scaling them to have unit variance.
    /// </summary>
    /// <param name="x">The input feature matrix where rows are samples and columns are features.</param>
    /// <param name="y">The target values vector.</param>
    /// <returns>
    /// A tuple containing:
    /// - xScaled: The standardized feature matrix
    /// - yScaled: The standardized target values
    /// - xMean: The mean of each feature column
    /// - xStd: The standard deviation of each feature column
    /// - yMean: The mean of the target values
    /// - yStd: The standard deviation of the target values
    /// </returns>
    /// <remarks>
    /// <b>For Beginners:</b> This method prepares your data for machine learning by making all features
    /// comparable to each other. Think of it like converting different measurements (inches, pounds, etc.)
    /// to a common scale.
    /// 
    /// For example, if one feature ranges from 0-1000 and another from 0-1, the larger one might
    /// dominate the model. Standardization solves this by:
    /// 1. Subtracting the average (centering around zero)
    /// 2. Dividing by the standard deviation (scaling to similar ranges)
    /// 
    /// The method returns both the transformed data and the values used for transformation,
    /// which you'll need later to transform new data or interpret results.
    /// </remarks>
    public static (Matrix<T> xScaled, Vector<T> yScaled, Vector<T> xMean, Vector<T> xStd, T yMean, T yStd) CenterAndScale(Matrix<T> x, Vector<T> y)
    {
        var engine = AiDotNetEngine.Current;
        int rows = x.Rows;
        int columns = x.Columns;
        int yLen = y.Length;

        if (rows > 0 && yLen > 0 && engine.GetType() == typeof(CpuEngine) && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            if (typeof(T) == typeof(double))
            {
                return CenterAndScaleDouble(x, y, rows, columns, yLen);
            }

            return CenterAndScaleFloat(x, y, rows, columns, yLen);
        }

        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var xTensor = Tensor<T>.FromMatrix(x);
        var columnAxis = new[] { 0 };

        // Calculate mean for each feature column
        Vector<T> xMean = engine.ReduceMean(xTensor, columnAxis, false).ToVector();

        // Calculate mean for target values
        T yMean = y.Mean();

        // Calculate the sample (n - 1) standard deviation of each feature column. Fewer than two rows
        // give zero spread, matching CalculateStandardDeviation.
        Tensor<T> columnStd = x.Rows < 2
            ? new Tensor<T>(new[] { columns })
            : engine.TensorStdMean(xTensor, columnAxis, 1, false).Item1;

        if (columns > 0)
        {
            // Report the first non-finite column: score non-finite columns columns - j (unique, so
            // argmax is the lowest such j) and finite columns zero.
            var descending = engine.TensorArange<T>(columns, 0, -1);
            var badScore = engine.TensorWhere(engine.TensorIsFinite(columnStd),
                new Tensor<T>(new[] { columns }), descending);
            int first = engine.TensorArgMax(badScore, 0).GetFlat(0);
            double firstScale = _numOps.ToDouble(columnStd.GetFlat(first));
            if (double.IsNaN(firstScale) || double.IsInfinity(firstScale))
            {
                throw new ArgumentException($"Feature {first} has a non-finite standard deviation.", nameof(x));
            }
        }

        // A constant feature is already centered to zero. Using unit scale keeps it zero and
        // lets callers retain harmless constant columns instead of manufacturing NaN values.
        var unitScale = engine.TensorAddScalar(new Tensor<T>(new[] { columns }), _numOps.One);
        Vector<T> xStd = engine.TensorWhere(engine.TensorEquals(columnStd, _numOps.Zero), unitScale, columnStd)
            .ToVector();

        // Calculate standard deviation for target values
        T yStd = StatisticsHelper<T>.CalculateStandardDeviation(y);
        double targetScale = _numOps.ToDouble(yStd);
        if (double.IsNaN(targetScale) || double.IsInfinity(targetScale))
        {
            throw new ArgumentException("The target has a non-finite standard deviation.", nameof(y));
        }

        // A constant target is a valid regression problem: its standardized response is all zero
        // and the original mean becomes the fitted intercept.
        if (targetScale == 0.0) yStd = _numOps.One;

        // Standardize feature matrix: (x - mean) / std
        var fullShape = new[] { x.Rows, columns };
        var rowShape = new[] { 1, columns };
        var centered = engine.TensorSubtract(xTensor,
            engine.TensorBroadcastTo(Tensor<T>.FromVector(xMean, rowShape), fullShape));
        Matrix<T> xScaled = engine.TensorDivide(centered,
            engine.TensorBroadcastTo(Tensor<T>.FromVector(xStd, rowShape), fullShape)).ToMatrix();

        // Standardize target values: (y - mean) / std
        Vector<T> yScaled = y.Transform(yi => _numOps.Divide(_numOps.Subtract(yi, yMean), yStd));

        return (xScaled, yScaled, xMean, xStd, yMean, yStd);
    }

    private static (Matrix<T> xScaled, Vector<T> yScaled, Vector<T> xMean, Vector<T> xStd, T yMean, T yStd) CenterAndScaleDouble(
        Matrix<T> x, Vector<T> y, int rows, int columns, int yLen)
    {
        var xMean = new Vector<T>(columns);
        var xStd = new Vector<T>(columns);
        var xScaled = new Matrix<T>(rows, columns);
        var yScaled = new Vector<T>(yLen);

        if (columns > 0)
        {
            ref double xSrc = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(x.AsSpan()));
            ref double meanRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(xMean.AsWritableSpan()));
            ref double stdRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(xStd.AsWritableSpan()));
            ref double xDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(xScaled.AsWritableSpan()));

            for (int i = 0; i < rows; i++)
            {
                int rowOff = i * columns;
                for (int j = 0; j < columns; j++)
                {
                    Unsafe.Add(ref meanRef, j) += Unsafe.Add(ref xSrc, rowOff + j);
                }
            }

            double invRows = 1.0 / rows;
            for (int j = 0; j < columns; j++)
            {
                Unsafe.Add(ref meanRef, j) *= invRows;
            }

            // A constant column must standardize to exactly zero: its rounded mean (seven 3f rows average to
            // 3.0000002f) would otherwise leave a spurious spread, a non-unit scale and a nonzero column.
            // A finite column whose rows all equal the first takes that value as its exact mean.
            for (int j = 0; j < columns; j++)
            {
                double first = Unsafe.Add(ref xSrc, j);
                if (double.IsNaN(first) || double.IsInfinity(first))
                {
                    continue;
                }

                bool constant = true;
                for (int i = 1; i < rows && constant; i++)
                {
                    constant = Unsafe.Add(ref xSrc, i * columns + j) == first;
                }

                if (constant)
                {
                    Unsafe.Add(ref meanRef, j) = first;
                }
            }

            if (rows >= 2)
            {
                for (int i = 0; i < rows; i++)
                {
                    int rowOff = i * columns;
                    for (int j = 0; j < columns; j++)
                    {
                        double diff = Unsafe.Add(ref xSrc, rowOff + j) - Unsafe.Add(ref meanRef, j);
                        Unsafe.Add(ref stdRef, j) += diff * diff;
                    }
                }

                double denom = rows - 1;
                for (int j = 0; j < columns; j++)
                {
                    double s = Math.Sqrt(Unsafe.Add(ref stdRef, j) / denom);
                    if (double.IsNaN(s) || double.IsInfinity(s))
                    {
                        throw new ArgumentException($"Feature {j} has a non-finite standard deviation.", nameof(x));
                    }

                    Unsafe.Add(ref stdRef, j) = s == 0.0 ? 1.0 : s;
                }
            }
            else
            {
                for (int j = 0; j < columns; j++)
                {
                    Unsafe.Add(ref stdRef, j) = 1.0;
                }
            }

            for (int i = 0; i < rows; i++)
            {
                int rowOff = i * columns;
                for (int j = 0; j < columns; j++)
                {
                    Unsafe.Add(ref xDst, rowOff + j) = (Unsafe.Add(ref xSrc, rowOff + j) - Unsafe.Add(ref meanRef, j)) / Unsafe.Add(ref stdRef, j);
                }
            }
        }

        ref double ySrc = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(y.AsSpan()));
        ref double yDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(yScaled.AsWritableSpan()));
        double ySum = 0.0;
        for (int i = 0; i < yLen; i++)
        {
            ySum += Unsafe.Add(ref ySrc, i);
        }

        double yMeanVal = ySum / yLen;

        // A constant finite target keeps its exact value as the mean, so it standardizes to zero (see above).
        double yFirst = Unsafe.Add(ref ySrc, 0);
        if (!double.IsNaN(yFirst) && !double.IsInfinity(yFirst))
        {
            bool yConstant = true;
            for (int i = 1; i < yLen && yConstant; i++)
            {
                yConstant = Unsafe.Add(ref ySrc, i) == yFirst;
            }

            if (yConstant)
            {
                yMeanVal = yFirst;
            }
        }
        double yStdVal = 0.0;
        if (yLen >= 2)
        {
            double ySumSq = 0.0;
            for (int i = 0; i < yLen; i++)
            {
                double diff = Unsafe.Add(ref ySrc, i) - yMeanVal;
                ySumSq += diff * diff;
            }

            yStdVal = Math.Sqrt(ySumSq / (yLen - 1));
        }

        if (double.IsNaN(yStdVal) || double.IsInfinity(yStdVal))
        {
            throw new ArgumentException("The target has a non-finite standard deviation.", nameof(y));
        }

        if (yStdVal == 0.0)
        {
            yStdVal = 1.0;
        }

        for (int i = 0; i < yLen; i++)
        {
            Unsafe.Add(ref yDst, i) = (Unsafe.Add(ref ySrc, i) - yMeanVal) / yStdVal;
        }

        return (xScaled, yScaled, xMean, xStd, Unsafe.As<double, T>(ref yMeanVal), Unsafe.As<double, T>(ref yStdVal));
    }

    private static (Matrix<T> xScaled, Vector<T> yScaled, Vector<T> xMean, Vector<T> xStd, T yMean, T yStd) CenterAndScaleFloat(
        Matrix<T> x, Vector<T> y, int rows, int columns, int yLen)
    {
        var xMean = new Vector<T>(columns);
        var xStd = new Vector<T>(columns);
        var xScaled = new Matrix<T>(rows, columns);
        var yScaled = new Vector<T>(yLen);

        if (columns > 0)
        {
            ref float xSrc = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(x.AsSpan()));
            ref float meanRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(xMean.AsWritableSpan()));
            ref float stdRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(xStd.AsWritableSpan()));
            ref float xDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(xScaled.AsWritableSpan()));

            for (int i = 0; i < rows; i++)
            {
                int rowOff = i * columns;
                for (int j = 0; j < columns; j++)
                {
                    Unsafe.Add(ref meanRef, j) += Unsafe.Add(ref xSrc, rowOff + j);
                }
            }

            float invRows = 1.0f / rows;
            for (int j = 0; j < columns; j++)
            {
                Unsafe.Add(ref meanRef, j) *= invRows;
            }

            // A constant column must standardize to exactly zero: its rounded mean (seven 3f rows average to
            // 3.0000002f) would otherwise leave a spurious spread, a non-unit scale and a nonzero column.
            // A finite column whose rows all equal the first takes that value as its exact mean.
            for (int j = 0; j < columns; j++)
            {
                float first = Unsafe.Add(ref xSrc, j);
                if (float.IsNaN(first) || float.IsInfinity(first))
                {
                    continue;
                }

                bool constant = true;
                for (int i = 1; i < rows && constant; i++)
                {
                    constant = Unsafe.Add(ref xSrc, i * columns + j) == first;
                }

                if (constant)
                {
                    Unsafe.Add(ref meanRef, j) = first;
                }
            }

            if (rows >= 2)
            {
                for (int i = 0; i < rows; i++)
                {
                    int rowOff = i * columns;
                    for (int j = 0; j < columns; j++)
                    {
                        float diff = Unsafe.Add(ref xSrc, rowOff + j) - Unsafe.Add(ref meanRef, j);
                        Unsafe.Add(ref stdRef, j) += diff * diff;
                    }
                }

                float denom = rows - 1;
                for (int j = 0; j < columns; j++)
                {
                    float s = (float)Math.Sqrt(Unsafe.Add(ref stdRef, j) / denom);
                    if (float.IsNaN(s) || float.IsInfinity(s))
                    {
                        throw new ArgumentException($"Feature {j} has a non-finite standard deviation.", nameof(x));
                    }

                    Unsafe.Add(ref stdRef, j) = s == 0.0f ? 1.0f : s;
                }
            }
            else
            {
                for (int j = 0; j < columns; j++)
                {
                    Unsafe.Add(ref stdRef, j) = 1.0f;
                }
            }

            for (int i = 0; i < rows; i++)
            {
                int rowOff = i * columns;
                for (int j = 0; j < columns; j++)
                {
                    Unsafe.Add(ref xDst, rowOff + j) = (Unsafe.Add(ref xSrc, rowOff + j) - Unsafe.Add(ref meanRef, j)) / Unsafe.Add(ref stdRef, j);
                }
            }
        }

        ref float ySrc = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(y.AsSpan()));
        ref float yDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(yScaled.AsWritableSpan()));
        float ySum = 0.0f;
        for (int i = 0; i < yLen; i++)
        {
            ySum += Unsafe.Add(ref ySrc, i);
        }

        float yMeanVal = ySum / yLen;

        // A constant finite target keeps its exact value as the mean, so it standardizes to zero (see above).
        float yFirst = Unsafe.Add(ref ySrc, 0);
        if (!float.IsNaN(yFirst) && !float.IsInfinity(yFirst))
        {
            bool yConstant = true;
            for (int i = 1; i < yLen && yConstant; i++)
            {
                yConstant = Unsafe.Add(ref ySrc, i) == yFirst;
            }

            if (yConstant)
            {
                yMeanVal = yFirst;
            }
        }
        float yStdVal = 0.0f;
        if (yLen >= 2)
        {
            float ySumSq = 0.0f;
            for (int i = 0; i < yLen; i++)
            {
                float diff = Unsafe.Add(ref ySrc, i) - yMeanVal;
                ySumSq += diff * diff;
            }

            yStdVal = (float)Math.Sqrt(ySumSq / (yLen - 1));
        }

        if (float.IsNaN(yStdVal) || float.IsInfinity(yStdVal))
        {
            throw new ArgumentException("The target has a non-finite standard deviation.", nameof(y));
        }

        if (yStdVal == 0.0f)
        {
            yStdVal = 1.0f;
        }

        for (int i = 0; i < yLen; i++)
        {
            Unsafe.Add(ref yDst, i) = (Unsafe.Add(ref ySrc, i) - yMeanVal) / yStdVal;
        }

        return (xScaled, yScaled, xMean, xStd, Unsafe.As<float, T>(ref yMeanVal), Unsafe.As<float, T>(ref yStdVal));
    }
}
