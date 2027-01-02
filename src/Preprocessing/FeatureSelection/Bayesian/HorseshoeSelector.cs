using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.FeatureSelection.Bayesian;

/// <summary>
/// Horseshoe Prior Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Uses the horseshoe prior which has heavy tails (allowing large coefficients
/// for important features) and infinite mass at zero (shrinking irrelevant
/// features to exactly zero).
/// </para>
/// <para><b>For Beginners:</b> The horseshoe prior is shaped like a horseshoe -
/// most feature weights get pushed to zero (irrelevant), but truly important
/// features are allowed to have large weights. It's very good at finding
/// sparse solutions where only a few features matter.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class HorseshoeSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nIterations;
    private readonly double _tau;

    private double[]? _posteriorMeans;
    private double[]? _shrinkageFactors;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double[]? PosteriorMeans => _posteriorMeans;
    public double[]? ShrinkageFactors => _shrinkageFactors;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public HorseshoeSelector(
        int nFeaturesToSelect = 10,
        int nIterations = 100,
        double tau = 1.0,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nIterations = nIterations;
        _tau = tau;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "HorseshoeSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (p == 0)
        {
            _posteriorMeans = Array.Empty<double>();
            _shrinkageFactors = Array.Empty<double>();
            _selectedIndices = Array.Empty<int>();
            IsFitted = true;
            return;
        }

        if (n == 0)
        {
            _posteriorMeans = new double[p];
            _shrinkageFactors = new double[p];
            int emptySelect = Math.Min(_nFeaturesToSelect, p);
            _selectedIndices = Enumerable.Range(0, emptySelect).ToArray();
            IsFitted = true;
            return;
        }

        double[] xFlat = ConversionsHelper.ToDoubles<T>(data.AsSpan());
        double[] y = ConversionsHelper.ToDoubles<T>(target.AsSpan());

        // Standardize columns using vectorized engine ops in double precision
        Tensor<double> xStd;
        double[] xCols;
        double[] xColSq;
        using (new NoGradScope<double>())
        {
            var xTensor = new Tensor<double>(xFlat, new[] { n, p });
            var means = Engine.ReduceMean(xTensor, new[] { 0 }, keepDims: true);
            var centered = Engine.TensorSubtract(xTensor, Engine.TensorBroadcastTo(means, new[] { n, p }));
            double denomN = n > 1 ? n - 1 : 1.0;
            var vars = Engine.TensorDivideScalar(
                Engine.ReduceSum(Engine.TensorMultiply(centered, centered), new[] { 0 }, keepDims: true),
                denomN);
            var stds = Engine.TensorAddScalar(Engine.TensorSqrt(vars), 1e-10);
            xStd = Engine.TensorDivide(centered, Engine.TensorBroadcastTo(stds, new[] { n, p }));
            var xStdSpan = xStd.AsSpan();
            xCols = new double[p * n];
            for (int i = 0; i < n; i++)
            {
                int rowOff = i * p;
                for (int j = 0; j < p; j++)
                    xCols[j * n + i] = xStdSpan[rowOff + j];
            }
            xColSq = Engine.ReduceSum(Engine.TensorMultiply(xStd, xStd), new[] { 0 }, keepDims: false).AsSpan().ToArray();
        }

        // Initialize
        _posteriorMeans = new double[p];
        _shrinkageFactors = new double[p];
        var lambda = new double[p];
        for (int j = 0; j < p; j++) lambda[j] = 1.0;

        double sigma2 = 1.0;
        var rand = RandomHelper.CreateSecureRandom();
        var resid = new double[n];
        Array.Copy(y, resid, n);

        // Gibbs sampling
        using (new NoGradScope<double>())
        {
            var yTensor = new Tensor<double>(y, new[] { n, 1 });
            for (int iter = 0; iter < _nIterations; iter++)
            {
                // Update beta using running residuals
                for (int j = 0; j < p; j++)
                {
                    int colOff = j * n;
                    double oldBeta = _posteriorMeans[j];
                    double xjy = 0.0;
                    for (int i = 0; i < n; i++)
                        xjy += xCols[colOff + i] * resid[i];
                    if (oldBeta != 0.0)
                        xjy += oldBeta * xColSq[j];

                    double xjxj = xColSq[j];
                    double priorVar = lambda[j] * lambda[j] * _tau * _tau;
                    double postVar = 1.0 / (xjxj / sigma2 + 1.0 / priorVar);
                    double postMean = postVar * xjy / sigma2;
                    _posteriorMeans[j] = postMean;

                    double delta = postMean - oldBeta;
                    if (delta != 0.0)
                    {
                        for (int i = 0; i < n; i++)
                            resid[i] -= delta * xCols[colOff + i];
                    }
                }

                // Update lambda (local shrinkage)
                for (int j = 0; j < p; j++)
                {
                    double beta2 = _posteriorMeans[j] * _posteriorMeans[j];
                    double rate = 1.0 + beta2 / (2 * _tau * _tau * sigma2);
                    lambda[j] = Math.Sqrt(1.0 / SampleInverseGamma(0.5, rate, rand));
                }

                // Update sigma2 and refresh residuals to avoid accumulated drift
                var betaCol = new Tensor<double>(_posteriorMeans, new[] { p, 1 });
                var pred = Engine.TensorMatMul(xStd, betaCol);
                var err = Engine.TensorSubtract(yTensor, pred);
                err.AsSpan().CopyTo(resid);
                double sse = Engine.ReduceSum(Engine.TensorMultiply(err, err), new[] { 0 }, keepDims: false).AsSpan()[0];
                sigma2 = SampleInverseGamma((n + p) / 2.0, sse / 2.0, rand);
            }
        }

        // Compute shrinkage factors
        for (int j = 0; j < p; j++)
        {
            double kappa = 1.0 / (1.0 + lambda[j] * lambda[j] * _tau * _tau);
            _shrinkageFactors[j] = 1.0 - kappa;
        }

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = Enumerable.Range(0, p)
            .OrderByDescending(j => Math.Abs(_posteriorMeans[j]) * _shrinkageFactors[j])
            .Take(numToSelect)
            .OrderBy(x => x)
            .ToArray();

        IsFitted = true;
    }

    private double SampleInverseGamma(double shape, double rate, Random rand)
    {
        double x = SampleGamma(shape, 1.0 / rate, rand);
        return 1.0 / (x + 1e-10);
    }

    private double SampleGamma(double shape, double scale, Random rand)
    {
        if (shape < 1)
        {
            double u = rand.NextDouble();
            return SampleGamma(shape + 1, scale, rand) * Math.Pow(u, 1.0 / shape);
        }

        double d = shape - 1.0 / 3.0;
        double c = 1.0 / Math.Sqrt(9.0 * d);
        while (true)
        {
            double x, v;
            do
            {
                x = SampleNormal(rand);
                v = 1.0 + c * x;
            } while (v <= 0);

            v = v * v * v;
            double u = rand.NextDouble();
            if (u < 1.0 - 0.0331 * (x * x) * (x * x)) return d * v * scale;
            if (Math.Log(u) < 0.5 * x * x + d * (1.0 - v + Math.Log(v))) return d * v * scale;
        }
    }

    private double SampleNormal(Random rand)
    {
        double u1 = 1.0 - rand.NextDouble();
        double u2 = 1.0 - rand.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Sin(2.0 * Math.PI * u2);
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
            throw new InvalidOperationException("HorseshoeSelector has not been fitted.");

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("HorseshoeSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("HorseshoeSelector has not been fitted.");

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
            return _selectedIndices.Select(i => $"Feature{i}").ToArray();

        return _selectedIndices
            .Where(i => i < inputFeatureNames.Length)
            .Select(i => inputFeatureNames[i])
            .ToArray();
    }
}
