using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.FeatureSelection.DomainSpecific;

/// <summary>
/// Feature selection for image data.
/// </summary>
/// <remarks>
/// <para>
/// ImageFeatureSelector is designed for selecting features from image data,
/// considering spatial locality and the correlation patterns typical of image features.
/// It can handle flattened image data and respects the original image structure.
/// </para>
/// <para><b>For Beginners:</b> Images have special structure - nearby pixels are usually
/// similar. This selector understands that and picks features while considering their
/// spatial relationships. It's like choosing representative spots on a photo rather
/// than random pixels.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class ImageFeatureSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _imageWidth;
    private readonly int _imageHeight;
    private readonly int _numChannels;
    private readonly bool _useSpatialCorrelation;

    private Vector<T>? _featureScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int ImageWidth => _imageWidth;
    public int ImageHeight => _imageHeight;
    public int NumChannels => _numChannels;
    public bool UseSpatialCorrelation => _useSpatialCorrelation;
    public Vector<T>? FeatureScores => _featureScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public ImageFeatureSelector(
        int nFeaturesToSelect = 10,
        int imageWidth = 28,
        int imageHeight = 28,
        int numChannels = 1,
        bool useSpatialCorrelation = true,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (imageWidth < 1 || imageHeight < 1)
            throw new ArgumentException("Image dimensions must be positive.");
        if (numChannels < 1)
            throw new ArgumentException("Number of channels must be at least 1.", nameof(numChannels));

        _nFeaturesToSelect = nFeaturesToSelect;
        _imageWidth = imageWidth;
        _imageHeight = imageHeight;
        _numChannels = numChannels;
        _useSpatialCorrelation = useSpatialCorrelation;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "ImageFeatureSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");
        if (data.Rows == 0 || data.Columns == 0)
            throw new ArgumentException("Data must contain at least one row and one column.", nameof(data));

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, target, n, p);
            return;
        }

        // Compute base scores (correlation with target)
        var scores = ComputeBaseScores(data, target);

        if (_useSpatialCorrelation)
        {
            // Adjust scores based on spatial diversity
            scores = AdjustForSpatialDiversity(scores, p);
        }

        _featureScores = scores.ToVector();

        // Select top features
        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(scores, numToSelect);

        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        const double eps = 1e-10;
        double invN = 1.0 / n;

        var yCentered = ArrayPool<double>.Shared.Rent(n);
        var xCentered = ArrayPool<double>.Shared.Rent(n);
        var scores = ArrayPool<double>.Shared.Rent(p);
        var idxBuf = ArrayPool<int>.Shared.Rent(p);
        try
        {
            var dataSpan = data.AsSpan();
            var targetSpan = target.AsSpan();
            double yMaxAbs = 0.0;
            double yScaledNorm = 0.0;
            bool yHasVar = false;

            if (isDouble)
            {
                ref double ySpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                double yMean = 0.0;
                for (int i = 0; i < n; i++) yMean += Unsafe.Add(ref ySpan, i);
                yMean *= invN;
                for (int i = 0; i < n; i++)
                {
                    double dy = Unsafe.Add(ref ySpan, i) - yMean;
                    yCentered[i] = dy;
                    double ay = Math.Abs(dy);
                    if (ay > yMaxAbs) yMaxAbs = ay;
                }
                if (yMaxAbs > 0.0)
                {
                    double invYMax = 1.0 / yMaxAbs;
                    double yScaledSq = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double ys = yCentered[i] * invYMax;
                        yCentered[i] = ys;
                        yScaledSq += ys * ys;
                    }
                    yScaledNorm = Math.Sqrt(yScaledSq);
                    double yRawNorm = yMaxAbs * yScaledNorm;
                    yHasVar = yRawNorm * yRawNorm > eps;
                }

                ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int j = 0; j < p; j++)
                {
                    double xMean = 0.0;
                    for (int i = 0; i < n; i++) xMean += Unsafe.Add(ref dSpan, i * p + j);
                    xMean *= invN;
                    double xMaxAbs = 0.0;
                    double sxx = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double dx = Unsafe.Add(ref dSpan, i * p + j) - xMean;
                        xCentered[i] = dx;
                        double ax = Math.Abs(dx);
                        if (ax > xMaxAbs) xMaxAbs = ax;
                        sxx += dx * dx;
                    }
                    double corr = 0.0;
                    if (xMaxAbs > 0.0 && yHasVar)
                    {
                        double invXMax = 1.0 / xMaxAbs;
                        double xScaledSq = 0.0;
                        double sxyScaled = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double xs = xCentered[i] * invXMax;
                            xScaledSq += xs * xs;
                            sxyScaled += xs * yCentered[i];
                        }
                        double xScaledNorm = Math.Sqrt(xScaledSq);
                        double xRawNorm = xMaxAbs * xScaledNorm;
                        if (xRawNorm * xRawNorm > eps)
                        {
                            corr = Math.Abs(sxyScaled / (xScaledNorm * yScaledNorm));
                        }
                    }
                    double std = Math.Sqrt(sxx * invN);
                    scores[j] = corr * 0.7 + std * 0.3;
                }
            }
            else
            {
                ref float ySpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                double yMean = 0.0;
                for (int i = 0; i < n; i++) yMean += Unsafe.Add(ref ySpan, i);
                yMean *= invN;
                for (int i = 0; i < n; i++)
                {
                    double dy = Unsafe.Add(ref ySpan, i) - yMean;
                    yCentered[i] = dy;
                    double ay = Math.Abs(dy);
                    if (ay > yMaxAbs) yMaxAbs = ay;
                }
                if (yMaxAbs > 0.0)
                {
                    double invYMax = 1.0 / yMaxAbs;
                    double yScaledSq = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double ys = yCentered[i] * invYMax;
                        yCentered[i] = ys;
                        yScaledSq += ys * ys;
                    }
                    yScaledNorm = Math.Sqrt(yScaledSq);
                    double yRawNorm = yMaxAbs * yScaledNorm;
                    yHasVar = yRawNorm * yRawNorm > eps;
                }

                ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int j = 0; j < p; j++)
                {
                    double xMean = 0.0;
                    for (int i = 0; i < n; i++) xMean += Unsafe.Add(ref dSpan, i * p + j);
                    xMean *= invN;
                    double xMaxAbs = 0.0;
                    double sxx = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double dx = Unsafe.Add(ref dSpan, i * p + j) - xMean;
                        xCentered[i] = dx;
                        double ax = Math.Abs(dx);
                        if (ax > xMaxAbs) xMaxAbs = ax;
                        sxx += dx * dx;
                    }
                    double corr = 0.0;
                    if (xMaxAbs > 0.0 && yHasVar)
                    {
                        double invXMax = 1.0 / xMaxAbs;
                        double xScaledSq = 0.0;
                        double sxyScaled = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double xs = xCentered[i] * invXMax;
                            xScaledSq += xs * xs;
                            sxyScaled += xs * yCentered[i];
                        }
                        double xScaledNorm = Math.Sqrt(xScaledSq);
                        double xRawNorm = xMaxAbs * xScaledNorm;
                        if (xRawNorm * xRawNorm > eps)
                        {
                            corr = Math.Abs(sxyScaled / (xScaledNorm * yScaledNorm));
                        }
                    }
                    double std = Math.Sqrt(sxx * invN);
                    scores[j] = corr * 0.7 + std * 0.3;
                }
            }

            if (_useSpatialCorrelation)
            {
                var xs = ArrayPool<int>.Shared.Rent(p);
                var ys = ArrayPool<int>.Shared.Rent(p);
                var selected = ArrayPool<bool>.Shared.Rent(p);
                try
                {
                    Array.Clear(selected, 0, p);
                    for (int j = 0; j < p; j++)
                    {
                        int pixelIdx = j / _numChannels;
                        xs[j] = pixelIdx % _imageWidth;
                        ys[j] = pixelIdx / _imageWidth;
                    }

                    int maxSteps = Math.Min(_nFeaturesToSelect * 2, p);
                    double minVal = isDouble ? double.MinValue : float.MinValue;
                    for (int step = 0; step < maxSteps; step++)
                    {
                        int bestIdx = -1;
                        double bestVal = minVal;
                        for (int j = 0; j < p; j++)
                        {
                            if (!selected[j] && scores[j] > bestVal)
                            {
                                bestVal = scores[j];
                                bestIdx = j;
                            }
                        }
                        if (bestIdx < 0) break;

                        selected[bestIdx] = true;
                        int x1 = xs[bestIdx];
                        int y1 = ys[bestIdx];
                        for (int j = 0; j < p; j++)
                        {
                            if (selected[j]) continue;
                            int dx = xs[j] - x1;
                            int dy = ys[j] - y1;
                            double distSq = (double)dx * dx + (double)dy * dy;
                            if (distSq < 9)
                            {
                                double dist = Math.Sqrt(distSq);
                                double factor = 1.0 - Math.Exp(-0.5 * dist) * 0.5;
                                scores[j] *= factor;
                            }
                        }
                    }
                }
                finally
                {
                    ArrayPool<int>.Shared.Return(xs);
                    ArrayPool<int>.Shared.Return(ys);
                    ArrayPool<bool>.Shared.Return(selected);
                }
            }

            var scoreVec = new Vector<T>(p);
            var svSpan = scoreVec.AsWritableSpan();
            if (isDouble)
            {
                ref double svD = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(svSpan));
                for (int j = 0; j < p; j++) Unsafe.Add(ref svD, j) = scores[j];
            }
            else
            {
                ref float svF = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(svSpan));
                for (int j = 0; j < p; j++) Unsafe.Add(ref svF, j) = (float)scores[j];
            }
            _featureScores = scoreVec;

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            for (int j = 0; j < p; j++) idxBuf[j] = j;
            Array.Sort(idxBuf, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = scores[b].CompareTo(scores[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));
            var finalSel = new int[numToSelect];
            Array.Copy(idxBuf, 0, finalSel, 0, numToSelect);
            Array.Sort(finalSel);
            _selectedIndices = finalSel;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(yCentered);
            ArrayPool<double>.Shared.Return(xCentered);
            ArrayPool<double>.Shared.Return(scores);
            ArrayPool<int>.Shared.Return(idxBuf);
        }
    }

    private Tensor<T> ComputeBaseScores(Matrix<T> data, Vector<T> target)
    {
        var engine = Engine;
        int n = data.Rows;
        var X = Tensor<T>.FromMatrix(data);

        // |correlation| with target, plus the standard deviation (pixels with high variance are more informative)
        var corr = engine.TensorAbs(PreprocessingTensorOps.TargetCorrelations(X, Tensor<T>.FromVector(target)));
        var variance = engine.TensorDivideScalar(FeatureScoringTensorOps.ColumnSumSquaredDeviations(X), NumOps.FromDouble(n));

        return engine.TensorAdd(
            engine.TensorMultiplyScalar(corr, NumOps.FromDouble(0.7)),
            engine.TensorMultiplyScalar(engine.TensorSqrt(variance), NumOps.FromDouble(0.3)));
    }

    private Tensor<T> AdjustForSpatialDiversity(Tensor<T> scores, int p)
    {
        // Greedy selection ensuring spatial diversity
        var engine = Engine;
        var adjustedScores = scores;
        var columns = new int[p];
        var rows = new int[p];
        for (int j = 0; j < p; j++)
        {
            var (x, y, _) = GetSpatialPosition(j);
            columns[j] = x;
            rows[j] = y;
        }

        // Positions and pixel coordinates stay in int: Half cannot hold every index above 2048
        var xs = new Tensor<int>(columns, new[] { p });
        var ys = new Tensor<int>(rows, new[] { p });
        var selected = new Tensor<T>(new[] { p });
        var lowest = PreprocessingTensorOps.Filled(new[] { p }, NumOps.MinValue);
        var unpenalized = PreprocessingTensorOps.Filled(new[] { p }, NumOps.One);
        T minValue = NumOps.MinValue;
        T radius = NumOps.FromDouble(3);
        T negativeHalf = NumOps.FromDouble(-0.5);
        T half = NumOps.FromDouble(0.5);

        for (int k = 0; k < Math.Min(_nFeaturesToSelect * 2, p); k++)
        {
            // Find best unselected feature (first among ties)
            var candidates = engine.TensorWhere(selected, lowest, adjustedScores);
            if (!PreprocessingTensorOps.IsAbove(engine.TensorMaxValue(candidates), minValue))
                break;

            int bestIdx = PreprocessingTensorOps.FirstArgMax(candidates);
            var isBest = PreprocessingTensorOps.PositionOneHot<T>(bestIdx, p);
            selected = engine.TensorMax(selected, isBest);

            // Reduce scores of spatially nearby features (within 3 pixels) by 1 - exp(-distance / 2) * 0.5
            var (x1, y1, _) = GetSpatialPosition(bestIdx);
            var distance = engine.TensorSqrt(engine.TensorAdd(
                engine.TensorSquare(engine.TensorSubtractScalar(xs, x1).Cast<T>()),
                engine.TensorSquare(engine.TensorSubtractScalar(ys, y1).Cast<T>())));
            var penalty = engine.TensorExp(engine.TensorMultiplyScalar(distance, negativeHalf));
            var factor = PreprocessingTensorOps.OneMinus(engine.TensorMultiplyScalar(penalty, half));
            var nearby = engine.TensorMultiply(PreprocessingTensorOps.Not(selected), engine.TensorLessThan(distance, radius));
            adjustedScores = engine.TensorMultiply(adjustedScores, engine.TensorWhere(nearby, factor, unpenalized));
        }

        return adjustedScores;
    }
    private (int X, int Y, int Channel) GetSpatialPosition(int featureIdx)
    {
        int pixelIdx = featureIdx / _numChannels;
        int channel = featureIdx % _numChannels;
        int x = pixelIdx % _imageWidth;
        int y = pixelIdx / _imageWidth;
        return (x, y, channel);
    }

    /// <inheritdoc />
    public Matrix<T> FitTransform(Matrix<T> data, Vector<T> target)
    {
        Fit(data, target);
        return Transform(data);
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("ImageFeatureSelector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = data.Rows;
            int p = data.Columns;
            int k = _selectedIndices.Length;
            foreach (int index in _selectedIndices)
            {
                if ((uint)index >= (uint)p)
                    throw new ArgumentOutOfRangeException(
                        nameof(data), "A selected column is outside the input matrix.");
            }
            var result = new Matrix<T>(n, k);
            var src = data.AsSpan();
            var dst = result.AsWritableSpan();
            for (int i = 0; i < n; i++)
            {
                int sRow = i * p;
                int dRow = i * k;
                for (int j = 0; j < k; j++)
                    dst[dRow + j] = src[sRow + _selectedIndices[j]];
            }
            return result;
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("ImageFeatureSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("ImageFeatureSelector has not been fitted.");

        var mask = new bool[_nInputFeatures];
        foreach (int idx in _selectedIndices)
            mask[idx] = true;

        return mask;
    }

    /// <inheritdoc />
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        if (_selectedIndices is null) return [];

        if (inputFeatureNames is null)
        {
            return _selectedIndices.Select(i =>
            {
                var (x, y, c) = GetSpatialPosition(i);
                return $"Pixel_{x}_{y}_Ch{c}";
            }).ToArray();
        }

        return _selectedIndices
            .Where(i => i < inputFeatureNames.Length)
            .Select(i => inputFeatureNames[i])
            .ToArray();
    }
}
