using System.IO;
using AiDotNet.Finance.Risk;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Finance.Base;

/// <summary>
/// Base class of the risk models that predict a value at risk with a network for tables. A derived class only chooses the
/// network.
/// </summary>
/// <remarks>
/// <para>
/// The network has a linear output and is trained with the quantile loss of the confidence level (Koenker and Bassett 1978),
/// whose minimum is the conditional quantile of the loss: the value at risk.
/// </para>
/// <para>
/// <b>Signs.</b> Train with losses, not with returns: a target of 3 is a loss of 3 and a target of -2 is a gain of 2. The
/// prediction has the same sign, so a value at risk of 5 means "a loss above 5 is rare", and a negative one means that even
/// a bad case is a gain. If you have returns, negate them.
/// </para>
/// <para>
/// <b>For Beginners:</b> The model learns, from the features of a row, a limit that its loss should stay below in most cases
/// (95 of 100 by default). Check it on data it hasn't seen with <see cref="BacktestCoverage"/>.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public abstract partial class QuantileRiskModelBase<T> : RiskModelBase<T>
{
    /// <summary>Initializes a model that is trained here.</summary>
    /// <param name="architecture">The number of features and outputs.</param>
    /// <param name="options">The settings.</param>
    private protected QuantileRiskModelBase(NeuralNetworkArchitecture<T> architecture, QuantileRiskOptions<T> options)
        : base(architecture, Checked(options).NumFeatures, options.ConfidenceLevel, options.TimeHorizon,
            new QuantileLoss<T>(options.ConfidenceLevel))
    {
        Options = options;
        MaxGradNorm = NumOps.FromDouble(options.MaxGradNorm);
    }

    /// <summary>Initializes a model from an ONNX file, whose network must predict the same quantile.</summary>
    /// <param name="architecture">The number of features and outputs.</param>
    /// <param name="onnxModelPath">The path of the file.</param>
    /// <param name="options">The settings.</param>
    private protected QuantileRiskModelBase(NeuralNetworkArchitecture<T> architecture, string onnxModelPath, QuantileRiskOptions<T> options)
        : base(architecture, onnxModelPath, Checked(options).NumFeatures, options.ConfidenceLevel, options.TimeHorizon)
    {
        Options = options;
        MaxGradNorm = NumOps.FromDouble(options.MaxGradNorm);
    }

    private static QuantileRiskOptions<T> Checked(QuantileRiskOptions<T> options)
    {
        options.Validate();
        return options;
    }

    /// <summary>What the network has to look like: the features of a row in, a plain number per output out.</summary>
    private protected NeuralNetworkArchitecture<T> NetworkArchitecture()
        => new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: NumFeatures,
            outputSize: Math.Max(1, Architecture.OutputSize));

    /// <inheritdoc/>
    protected override void DeserializeNetworkSpecificData(BinaryReader reader)
    {
        base.DeserializeNetworkSpecificData(reader);
        if (Architecture.Layers is not { Count: > 0 } && Layers.Count > 0 && Layers[0] is FeatureTokenizerLayer<T> or TabNetEncoderLayer<T>)
            throw new InvalidDataException(
                $"This {GetType().Name.Split('`')[0]} was saved by an earlier version of AiDotNet, which predicted an expected "
                + "value instead of a value at risk. Its weights can't be used; train the model again.");
    }

    /// <summary>Predicts the value at risk of one row.</summary>
    /// <param name="input">The features, <c>[features]</c> or <c>[1, features]</c>.</param>
    /// <returns>
    /// The loss that is exceeded with probability 1 minus the confidence level, over the horizon of the losses the model was
    /// trained with. Positive for a loss.
    /// </returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> For many rows at once call <c>Predict</c>, which returns one value per row.</para>
    /// </remarks>
    /// <exception cref="ArgumentException">There is more than one row, or the model has several outputs.</exception>
    public override T CalculateRisk(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        var risk = Predict(input);
        if (risk.Length != 1)
            throw new ArgumentException($"CalculateRisk measures one row with one output, but this gave {risk.Length} values. Use Predict.",
                nameof(input));
        return risk[0];
    }

    /// <summary>Not available without the features of the positions.</summary>
    /// <param name="action">The positions.</param>
    /// <param name="riskBudget">The largest accepted value at risk.</param>
    /// <returns>Never returns.</returns>
    /// <exception cref="NotSupportedException">Always.</exception>
    public override Tensor<T> AdjustForRisk(Tensor<T> action, T riskBudget)
        => throw new NotSupportedException(
            "This model predicts the risk of a position from its features. Call AdjustForRisk(positions, features, riskBudget).");

    /// <summary>Reduces every position whose value at risk is above the budget to the size that just meets it.</summary>
    /// <param name="positions">The size of each position in units, not negative.</param>
    /// <param name="features">The features of each position, <c>[positions, features]</c>.</param>
    /// <param name="riskBudget">The largest accepted value at risk of one position, not negative.</param>
    /// <returns>The new sizes: <c>min(size, budget / value at risk of one unit)</c>.</returns>
    /// <remarks>
    /// <para>
    /// The model must be trained with the loss of one unit. Value at risk is positively homogeneous (Artzner et al. 1999,
    /// "Coherent Measures of Risk"): twice the position has twice the value at risk, which gives the formula. The budget holds
    /// for each position by itself; the value at risk of all positions together also depends on how they move together, which
    /// this model doesn't know.
    /// </para>
    /// <para><b>For Beginners:</b> If a unit can lose 2 and you accept 100, you may hold at most 50 units.</para>
    /// </remarks>
    /// <exception cref="ArgumentException">The sizes don't fit the rows, or a size or the budget is negative.</exception>
    public Tensor<T> AdjustForRisk(Tensor<T> positions, Tensor<T> features, T riskBudget)
    {
        if (positions is null) throw new ArgumentNullException(nameof(positions));
        if (features is null) throw new ArgumentNullException(nameof(features));
        double budget = NumOps.ToDouble(riskBudget);
        if (!(budget >= 0)) throw new ArgumentException($"The risk budget is {budget}, but it can't be negative.", nameof(riskBudget));
        var sizes = positions.Contiguous().Cast<double>().ToArray();
        var risks = Predict(features).Contiguous().Cast<double>().ToArray();
        if (risks.Length != sizes.Length)
            throw new ArgumentException($"There are {sizes.Length} positions but {risks.Length} predicted risks.", nameof(positions));
        for (int i = 0; i < sizes.Length; i++)
        {
            if (!(sizes[i] >= 0)) throw new ArgumentException($"Position {i} is {sizes[i]}, but a size can't be negative.", nameof(positions));
            if (sizes[i] * risks[i] > budget) sizes[i] = budget / risks[i];
        }
        return new Tensor<double>(sizes, positions.Shape.ToArray()).Cast<T>();
    }

    /// <summary>Tests on rows the model hasn't seen whether losses exceed its predictions as often as they should.</summary>
    /// <param name="features">The rows, <c>[rows, features]</c>. Don't use rows the model was trained on.</param>
    /// <param name="losses">The loss of each row, positive for a loss.</param>
    /// <param name="significanceLevel">How improbable the result must be to reject the model, 0.05 by default.</param>
    /// <returns>The outcome of Kupiec's test.</returns>
    /// <exception cref="ArgumentException">The losses don't fit the rows, or one is not a number.</exception>
    public KupiecTestResult BacktestCoverage(Tensor<T> features, Tensor<T> losses, double significanceLevel = 0.05)
    {
        if (features is null) throw new ArgumentNullException(nameof(features));
        if (losses is null) throw new ArgumentNullException(nameof(losses));
        var risks = Predict(features).Contiguous().Cast<double>().ToArray();
        var realized = losses.Contiguous().Cast<double>().ToArray();
        if (risks.Length != realized.Length)
            throw new ArgumentException($"There are {realized.Length} losses but {risks.Length} predictions.", nameof(losses));
        if (realized.Any(double.IsNaN)) throw new ArgumentException("A loss is not a number.", nameof(losses));
        int exceptions = realized.Where((loss, i) => loss > risks[i]).Count();
        return new KupiecTestResult(realized.Length, exceptions, 1 - ConfidenceLevel, significanceLevel);
    }
}
