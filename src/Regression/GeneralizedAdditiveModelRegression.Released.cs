using AiDotNet.Attributes;

namespace AiDotNet.Regression;

/// <content>
/// Predictions of models saved by the releases up to 0.237.1. Those had one truncated power, (x - knot)^Degree above the
/// knot and 0 below, per knot, so their coefficients mean nothing on the current basis.
/// </content>
public partial class GeneralizedAdditiveModel<T>
{
    // The members keep the names the releases saved them under. A model fitted by this version leaves them empty.
    [Buffer]
    private Vector<T> _coefficients = new(0);

    [Buffer]
    private Vector<T> _basisScales = new(0);

    [Buffer]
    private List<Vector<T>>? _trainingKnots;

    private bool IsReleasedModel => _coefficients.Length > 0 && (_trainingKnots is { Count: > 0 } || HasEarlierSplines);

    // A later file has the B-splines of this version, but Degree + 1 more of them, and their coefficients behind the intercept.
    private bool HasEarlierSplines => _trainingKnots is not { Count: > 0 } && _coefficients.Length > 0 && _lowest.Length > 0;

    private int EarlierSplines => _options.NumSplines + _options.Degree + 1;

    /// <inheritdoc />
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        // A file can lack these; an earlier fit or file of this instance must not supply them.
        state.ResetWhenAbsent("GeneralizedAdditiveModel._lowest", () => _lowest = new Vector<T>(0));
        state.ResetWhenAbsent("GeneralizedAdditiveModel._highest", () => _highest = new Vector<T>(0));
        state.ResetWhenAbsent("GeneralizedAdditiveModel._effectSpreads", () => _effectSpreads = new Vector<T>(0));
        state.ResetWhenAbsent("GeneralizedAdditiveModel._activeFeatures", () => _activeFeatures = null);
        state.ResetWhenAbsent("GeneralizedAdditiveModel._inputFeatures", () => _inputFeatures = 0);
        state.ResetWhenAbsent("GeneralizedAdditiveModel._trainingKnots", () => _trainingKnots = null);
        state.ResetWhenAbsent("GeneralizedAdditiveModel._basisScales", () => _basisScales = new Vector<T>(0));
    }

    private void ClearReleasedModel()
    {
        _coefficients = new Vector<T>(0);
        _basisScales = new Vector<T>(0);
        _trainingKnots = null;
    }

    // The sum of a feature's absolute coefficients, as those releases reported it.
    private Vector<T> ReleasedImportances()
    {
        if (HasEarlierSplines)
        {
            var sizes = Engine.Abs(_coefficients.GetSubVector(1, _lowest.Length * EarlierSplines));
            return Engine.ReduceSum(new Tensor<T>(new[] { _lowest.Length, EarlierSplines }, sizes), new[] { 1 }, keepDims: false).ToVector();
        }

        var knots = _trainingKnots ?? new List<Vector<T>>();
        var sums = new T[knots.Count];
        int first = 1;
        for (int feature = 0; feature < sums.Length; feature++)
        {
            sums[feature] = Engine.Sum(Engine.Abs(_coefficients.GetSubVector(first, knots[feature].Length)));
            first += knots[feature].Length;
        }

        return new Vector<T>(sums);
    }

    private Vector<T> PredictReleased(Matrix<T> input)
    {
        if (HasEarlierSplines) return PredictEarlierSplines(input);
        if (_trainingKnots is not { } knots) throw new InvalidOperationException("The model has no saved knots.");
        if (input.Columns != knots.Count)
        {
            throw new ArgumentException(
                $"The model was trained on {knots.Count} features, but the input has {input.Columns}.", nameof(input));
        }

        if (_coefficients.Length != 1 + knots.Sum(feature => feature.Length))
            throw new InvalidDataException("The saved GAM coefficient count does not match its knots.");
        if (_basisScales.Length != 0 && _basisScales.Length != _coefficients.Length)
            throw new InvalidDataException("The saved GAM scale count does not match its basis columns.");

        var degree = NumOps.FromDouble(_options.Degree);
        var basis = new Matrix<T>(input.Rows, _coefficients.Length);
        basis.SetColumn(0, Engine.Fill(input.Rows, NumOps.One));
        var zero = Tensor<T>.FromVector(Engine.FillZero<T>(input.Rows));
        int column = 1;
        for (int feature = 0; feature < knots.Count; feature++)
        {
            var values = input.GetColumn(feature);
            foreach (T knot in knots[feature])
            {
                var above = Tensor<T>.FromVector(Engine.Subtract(values, Engine.Fill(values.Length, knot)));
                basis.SetColumn(column++, Engine.TensorWhere(
                    Engine.TensorGreaterThan(above, NumOps.Zero),
                    Engine.TensorPower(above, degree), zero).ToVector());
            }
        }

        if (_basisScales.Length == basis.Columns)
        {
            var scales = Engine.TensorBroadcastTo(
                new Tensor<T>(new[] { 1, _basisScales.Length }, _basisScales), new[] { basis.Rows, basis.Columns });
            basis = Engine.TensorDivide(Tensor<T>.FromMatrix(basis), scales).ToMatrix();
        }

        return basis.Multiply(_coefficients);
    }

    private Vector<T> PredictEarlierSplines(Matrix<T> input)
    {
        RequireColumns(input, FeatureCount);
        int columns = input.Columns * EarlierSplines;
        if (_coefficients.Length != 1 + columns)
            throw new InvalidDataException("The saved GAM coefficient count does not match its splines.");

        double[] design = Design(input, _lowest.AsTensor().Cast<double>().ToArray(), _highest.AsTensor().Cast<double>().ToArray(),
            EarlierSplines);
        var effects = ToMatrix(design, input.Rows, columns).Multiply(_coefficients.GetSubVector(1, columns));
        return Engine.Add(effects, Engine.Fill(input.Rows, _coefficients[0]));
    }
}
