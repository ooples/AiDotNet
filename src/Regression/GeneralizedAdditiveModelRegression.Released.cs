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

    private bool IsReleasedModel => _trainingKnots is { Count: > 0 } && _coefficients.Length > 0;

    /// <inheritdoc />
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        // A released file has none of these; an earlier fit of this instance must not supply them.
        state.ResetWhenAbsent("GeneralizedAdditiveModel._lowest", () => _lowest = new Vector<T>(0));
        state.ResetWhenAbsent("GeneralizedAdditiveModel._highest", () => _highest = new Vector<T>(0));
        state.ResetWhenAbsent("GeneralizedAdditiveModel._effectSpreads", () => _effectSpreads = new Vector<T>(0));
        state.ResetWhenAbsent("GeneralizedAdditiveModel._activeFeatures", () => _activeFeatures = null);
        state.ResetWhenAbsent("GeneralizedAdditiveModel._inputFeatures", () => _inputFeatures = 0);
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
}
