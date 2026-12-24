using System.Collections.Generic;

namespace AiDotNet.NeuralNetworks.SyntheticData;

/// <summary>
/// TabDDPM's diffusion: Gaussian noise for the numbers and random redraws for the categories, in the same steps.
/// </summary>
/// <remarks>
/// Kotelnikov et al. 2023, <c>GaussianMultinomialDiffusion</c> of the authors' code with its defaults. The network names the
/// noise in the numbers and the categories of the clean row. The loss is the mean squared error of the noise plus the
/// variational bound of the categories, divided by the number of categorical columns.
/// </remarks>
internal sealed class TabularDiffusion<T> : TabularNoiseProcess<T>
{
    // The logarithm the authors give a category that isn't there: log(1e-30).
    private static readonly double LogZero = Math.Log(1e-30);

    private readonly int _steps;
    private readonly double[] _alphas;
    private readonly double[] _kept;          // The share of the clean row left after each step
    private readonly double[] _keptBefore;
    private readonly Tensor<T> _evenOdds;     // [1, width]: 1 / K for each category
    private readonly Tensor<T> _membership;   // [width, columns]: 1 where a category belongs to a column
    private readonly Tensor<T> _owners;       // The same, turned

    public TabularDiffusion(int numberCount, IReadOnlyList<int> cardinalities, int steps, BetaSchedule schedule,
        double betaStart = 1e-4, double betaEnd = 0.02)
        : base(numberCount, cardinalities)
    {
        if (steps < 2) throw new ArgumentOutOfRangeException(nameof(steps));
        _steps = steps;
        _alphas = Betas(steps, schedule, betaStart, betaEnd).Select(beta => 1.0 - beta).ToArray();
        _kept = new double[steps];
        _keptBefore = new double[steps];
        double product = 1.0;
        for (int t = 0; t < steps; t++)
        {
            _keptBefore[t] = product;
            product *= _alphas[t];
            _kept[t] = product;
        }

        int columns = Cardinalities.Length;
        var owner = Enumerable.Range(0, columns).SelectMany(column => Enumerable.Repeat(column, Cardinalities[column])).ToArray();
        _evenOdds = new Tensor<double>(owner.Select(column => 1.0 / Cardinalities[column]).ToArray(), new[] { 1, CategoryWidth }).Cast<T>();
        _membership = CategoryWidth == 0
            ? new Tensor<T>(new[] { 0, 0 })
            : Engine.TensorOneHot<T>(new Tensor<int>(owner, new[] { CategoryWidth }), columns);
        _owners = CategoryWidth == 0 ? _membership : Engine.TensorTranspose(_membership).Contiguous();
    }

    /// <summary>The share of the clean row left after each step.</summary>
    internal IReadOnlyList<double> Kept => _kept;

    /// <summary>The noise each step adds.</summary>
    private static double[] Betas(int steps, BetaSchedule schedule, double start, double end)
    {
        if (schedule == BetaSchedule.SquaredCosine)
        {
            // Nichol and Dhariwal 2021.
            double Left(double time) => Math.Pow(Math.Cos((time + 0.008) / 1.008 * Math.PI / 2), 2);
            return Enumerable.Range(0, steps)
                .Select(t => Math.Min(1 - Left((t + 1.0) / steps) / Left((double)t / steps), 0.999)).ToArray();
        }

        if (schedule != BetaSchedule.Linear)
            throw new ArgumentOutOfRangeException(nameof(schedule), schedule, "The schedule is SquaredCosine or Linear.");
        double scale = 1000.0 / steps;
        return Enumerable.Range(0, steps).Select(t => scale * (start + t * (end - start) / (steps - 1))).ToArray();
    }

    /// <inheritdoc/>
    public override TrainingBatch Draw(Tensor<T> numbers, Tensor<T> categories, double[] weights, double progress, Random random)
    {
        var times = weights.Select(_ => random.Next(_steps)).ToArray();
        var noise = Normal(times.Length, NumberCount, random);
        var logRedrawn = CategoryWidth == 0
            ? categories
            : LogCodes(Choose(Engine.TensorLog(Mixed(categories, Pick(_kept, times))), random));
        return Batch(numbers, categories, weights, times, noise, logRedrawn);
    }

    /// <summary>A training step with given draws.</summary>
    internal TrainingBatch Batch(Tensor<T> numbers, Tensor<T> categories, double[] weights, int[] times, Tensor<T> noise,
        Tensor<T> logRedrawn)
    {
        var noisy = NumberCount == 0
            ? numbers
            : Engine.TensorAdd(
                Scaled(numbers, Column(Pick(_kept, times).Select(Math.Sqrt).ToArray())),
                Scaled(noise, Column(Pick(_kept, times).Select(kept => Math.Sqrt(1 - kept)).ToArray())));
        var timeColumn = Column(times.Select(t => (double)t).ToArray());
        var numberWeights = Column(weights.Select(weight => NumberCount == 0 ? 0.0 : weight / NumberCount).ToArray());
        if (CategoryWidth == 0)
            return new TrainingBatch(noisy, timeColumn, new[] { noise, numberWeights });

        // The true share of each category one step earlier; at the first step the loss is the likelihood of the row itself.
        var first = times.Select(t => t == 0 ? 1.0 : 0.0).ToArray();
        var later = Column(first.Select(value => 1 - value).ToArray());
        var logStep = LogStep(logRedrawn, times);
        var logTrue = Earlier(LogCodes(categories), categories, Pick(_keptBefore, times), Column(first), later, logStep);
        var trueShares = Engine.TensorExp(logTrue);
        double perColumn = (double)_steps / Cardinalities.Length;
        var rowWeights = Column(weights.Select(weight => weight * perColumn).ToArray());
        var shares = Engine.TensorAdd(Scaled(trueShares, later), Scaled(categories, Column(first)));

        var entropy = Sum(Scaled(Engine.TensorMultiply(trueShares, logTrue), Engine.TensorMultiply(rowWeights, later)));
        // What is left of the row after the last step, compared with even odds.
        var last = Mixed(categories, Enumerable.Repeat(_kept[_steps - 1], times.Length).ToArray());
        var logRatio = Engine.TensorSubtract(Engine.TensorLog(last),
            Engine.TensorBroadcastTo(Engine.TensorLog(_evenOdds), last._shape));
        var prior = Sum(Scaled(Engine.TensorMultiply(last, logRatio),
            Column(weights.Select(weight => weight / Cardinalities.Length).ToArray())));

        return new TrainingBatch(Join(noisy, logRedrawn), timeColumn, new[]
        {
            noise, numberWeights,
            Scaled(shares, rowWeights),
            Column(Pick(_keptBefore, times)),
            Column(Lost(Pick(_keptBefore, times))),
            Column(first),
            logStep,
            Engine.TensorAdd(entropy, prior),
        });
    }

    /// <inheritdoc/>
    public override Tensor<T> Loss(Tensor<T> output, IReadOnlyList<Tensor<T>> targets)
    {
        Tensor<T>? loss = null;
        if (NumberCount > 0)
        {
            var error = Engine.TensorSubtract(Numbers(output), targets[0]);
            loss = Sum(Scaled(Engine.TensorMultiply(error, error), targets[1]));
        }

        if (CategoryWidth == 0) return loss ?? throw new InvalidOperationException("The table has no columns to learn.");
        var logClean = PerColumn(Categories(output), column => Engine.TensorLogSoftmax(column, axis: 1));
        var later = Engine.TensorAddScalar(Engine.TensorNegate(targets[5]), NumOps.One);
        var logModel = Earlier(logClean, Engine.TensorExp(logClean), targets[3], targets[4], targets[5], later, targets[6]);
        var categorical = Engine.TensorSubtract(targets[7], Sum(Engine.TensorMultiply(targets[2], logModel)));
        return loss is null ? categorical : Engine.TensorAdd(loss, categorical);
    }

    /// <inheritdoc/>
    public override (Tensor<T> Numbers, Tensor<int>[] Categories) Sample(
        int count, Func<Tensor<T>, Tensor<T>, Tensor<T>> network, Random random)
    {
        var numbers = Normal(count, NumberCount, random);
        var chosen = CategoryWidth == 0
            ? Array.Empty<Tensor<int>>()
            : Choose(new Tensor<T>(new[] { count, CategoryWidth }), random);
        for (int t = _steps - 1; t >= 0; t--)
        {
            var logCategories = CategoryWidth == 0 ? new Tensor<T>(new[] { count, 0 }) : LogCodes(chosen);
            var output = Finite(network(Join(numbers, logCategories), Column(Enumerable.Repeat((double)t, count).ToArray())));
            if (NumberCount > 0)
                numbers = PreviousNumbers(numbers, Numbers(output), t, t == 0 ? null : Normal(count, NumberCount, random));
            if (CategoryWidth > 0) chosen = Choose(PreviousCategories(logCategories, Categories(output), t), random);
        }

        return (numbers, chosen);
    }

    /// <summary>The numbers one step earlier.</summary>
    /// <param name="numbers">The numbers now.</param>
    /// <param name="noiseInThem">The noise the network sees in them.</param>
    /// <param name="t">The step to undo.</param>
    /// <param name="fresh">Standard normal values to add, or null for none.</param>
    internal Tensor<T> PreviousNumbers(Tensor<T> numbers, Tensor<T> noiseInThem, int t, Tensor<T>? fresh)
    {
        double kept = _kept[t], before = _keptBefore[t], beta = 1 - _alphas[t];
        var clean = Engine.TensorSubtract(
            Engine.TensorMultiplyScalar(numbers, NumOps.FromDouble(Math.Sqrt(1 / kept))),
            Engine.TensorMultiplyScalar(noiseInThem, NumOps.FromDouble(Math.Sqrt(1 / kept - 1))));
        var mean = Engine.TensorAdd(
            Engine.TensorMultiplyScalar(clean, NumOps.FromDouble(beta * Math.Sqrt(before) / (1 - kept))),
            Engine.TensorMultiplyScalar(numbers, NumOps.FromDouble((1 - before) * Math.Sqrt(_alphas[t]) / (1 - kept))));
        return fresh is null ? mean : Engine.TensorAdd(mean, Engine.TensorMultiplyScalar(fresh, NumOps.FromDouble(Math.Sqrt(beta))));
    }

    /// <summary>The logarithms of each category's share one step earlier.</summary>
    /// <param name="logCategories">The categories now, as <see cref="LogCodes(Tensor{T})"/> writes them.</param>
    /// <param name="output">The network's values for the clean row's categories.</param>
    /// <param name="t">The step to undo.</param>
    internal Tensor<T> PreviousCategories(Tensor<T> logCategories, Tensor<T> output, int t)
    {
        int rows = output.Shape[0];
        var times = Enumerable.Repeat(t, rows).ToArray();
        var logClean = PerColumn(output, column => Engine.TensorLogSoftmax(column, axis: 1));
        var first = Column(times.Select(step => step == 0 ? 1.0 : 0.0).ToArray());
        var later = Column(times.Select(step => step == 0 ? 0.0 : 1.0).ToArray());
        return Earlier(logClean, Engine.TensorExp(logClean), Pick(_keptBefore, times), first, later, LogStep(logCategories, times));
    }

    private Tensor<T> Earlier(Tensor<T> logClean, Tensor<T> clean, double[] keptBefore, Tensor<T> first, Tensor<T> later, Tensor<T> logStep)
        => Earlier(logClean, clean, Column(keptBefore), Column(Lost(keptBefore)), first, later, logStep);

    // q(x_{t-1} | x_t, x_0), as logarithms: the row before the step times the odds of the step, made to sum to 1 per column.
    // At the first step the row before is the clean one; the added 1 there only keeps its unused logarithm finite.
    private Tensor<T> Earlier(Tensor<T> logClean, Tensor<T> clean, Tensor<T> keptBefore, Tensor<T> lostBefore, Tensor<T> first,
        Tensor<T> later, Tensor<T> logStep)
    {
        var mixed = Engine.TensorAdd(Mixed(clean, keptBefore, lostBefore), Wide(first, CategoryWidth));
        var joint = Engine.TensorAdd(logStep, Engine.TensorAdd(
            Scaled(logClean, first), Scaled(Engine.TensorLog(mixed), later)));
        var totals = Engine.TensorMatMul(Engine.TensorMatMul(Engine.TensorExp(joint), _membership), _owners);
        return Engine.TensorSubtract(joint, Engine.TensorLog(totals));
    }

    // The odds of what is there now, for each category one step earlier.
    private Tensor<T> LogStep(Tensor<T> logCategories, int[] times)
        => Engine.TensorLog(Mixed(Engine.TensorExp(logCategories), Pick(_alphas, times)));

    private Tensor<T> Mixed(Tensor<T> shares, double[] kept) => Mixed(shares, Column(kept), Column(Lost(kept)));

    // kept * shares + lost / K. The lost share can be tiny, so it comes from double and not from T's 1 - kept.
    private Tensor<T> Mixed(Tensor<T> shares, Tensor<T> kept, Tensor<T> lost)
        => Engine.TensorAdd(Scaled(shares, kept), Scaled(Engine.TensorBroadcastTo(_evenOdds, shares._shape), lost));

    private static double[] Lost(double[] kept) => kept.Select(share => 1 - share).ToArray();

    private static double[] Pick(double[] schedule, int[] times) => times.Select(t => schedule[t]).ToArray();

    /// <summary>Logarithms of one-hot codes, with log(1e-30) for a 0.</summary>
    internal Tensor<T> LogCodes(Tensor<T> codes)
        => Engine.TensorAddScalar(Engine.TensorMultiplyScalar(codes, NumOps.FromDouble(-LogZero)), NumOps.FromDouble(LogZero));

    private Tensor<T> LogCodes(Tensor<int>[] chosen)
    {
        var codes = chosen.Select((column, i) => Engine.TensorOneHot<T>(column, Cardinalities[i])).ToArray();
        return LogCodes(codes.Length == 1 ? codes[0] : Engine.TensorConcatenate(codes, axis: 1));
    }

    /// <summary>Draws one category per column with the given logarithms of the odds (the Gumbel trick).</summary>
    internal Tensor<int>[] Choose(Tensor<T> logOdds, Random random)
    {
        var draws = new Tensor<float>(logOdds._shape);
        Engine.TensorUniformInPlace(draws, 0.0, 1.0, random.Next());
        var inner = Engine.TensorNegate(Engine.TensorLog(Engine.TensorAddScalar(draws, 1e-30f)));
        var gumbel = Engine.TensorNegate(Engine.TensorLog(Engine.TensorAddScalar(inner, 1e-30f)));
        return Largest(Engine.TensorAdd(gumbel.Cast<T>(), logOdds));
    }
}
