using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.TimeSeries;

/// <summary>
/// What a Prophet fit takes from its data before it estimates anything, in the steps of prophet 1.6.0's
/// <c>preprocess</c>: the scales, the changepoints and the feature columns. It also builds those columns for new rows.
/// </summary>
internal sealed class ProphetDesign
{
    // A time this close below midnight (0.1 s) is midnight: days counted in fractions rarely add up exactly.
    private const double MidnightSlack = 1e-6;

    private sealed class Season
    {
        internal string Name = "";
        internal double Period;
        internal int Order;
        internal int Condition = -1;
        internal double Prior;
        internal bool Multiplicative;
    }

    private sealed class HolidayColumn
    {
        internal string Name = "";
        internal int Offset;
        internal double Prior;
        internal bool Multiplicative;
    }

    private sealed class HolidayDay
    {
        internal string Name = "";
        internal double Day;
        internal int Lower;
        internal int Upper;
    }

    private sealed class Regressor
    {
        internal double Mean;
        internal double Deviation = 1.0;
        internal double Prior;
        internal bool Multiplicative;
    }

    private readonly List<Season> _seasons = new();
    private readonly List<HolidayColumn> _holidayColumns = new();
    private readonly List<HolidayDay> _holidayDays = new();
    private readonly List<Regressor> _regressors = new();
    private string _country = "";
    private double _capacity = double.NaN;
    private double _floor;
    private int _capacityColumn = -1;
    private int _floorColumn = -1;

    private ProphetDesign()
    {
    }

    internal ProphetGrowth Growth { get; private set; }

    /// <summary>The first training time.</summary>
    internal double Start { get; private set; }

    /// <summary>The time from the first to the last training row; scaled times run from 0 to 1 over it.</summary>
    internal double Span { get; private set; }

    internal double Scale { get; private set; } = 1.0;

    /// <summary>The scaled times at which the growth rate may change.</summary>
    internal double[] Changepoints { get; private set; } = Array.Empty<double>();

    /// <summary>Whether <see cref="Changepoints"/> holds only prophet's placeholder at the first time.</summary>
    internal bool NoChangepoints { get; private set; }

    internal double ChangepointPrior { get; private set; }

    /// <summary>The time of the first training row, whether or not it had a value.</summary>
    internal double Origin { get; private set; }

    /// <summary>How far apart most training rows are.</summary>
    internal double Spacing { get; private set; }

    /// <summary>The number of training rows that had a value.</summary>
    internal int TrainingRows { get; private set; }

    internal int RegressorCount => _regressors.Count;

    /// <summary>The number of feature columns: at least one, as in prophet.</summary>
    internal int FeatureCount => Math.Max(1, RealFeatureCount);

    private int RealFeatureCount => _seasons.Sum(season => 2 * season.Order) + _holidayColumns.Count + _regressors.Count;

    /// <summary>The features' names, for reports.</summary>
    internal IReadOnlyList<(string Name, int Order)> Seasonalities => _seasons.Select(season => (season.Name, season.Order)).ToArray();

    internal int HolidayColumnCount => _holidayColumns.Count;

    /// <summary>The inputs a time alone does not give, or null when the time is all the model needs.</summary>
    internal string? NeededInputs()
    {
        var needed = new List<string>();
        if (_regressors.Count > 0) needed.Add("regressors");
        if (_capacityColumn >= 0) needed.Add("a capacity column");
        if (_floorColumn >= 0) needed.Add("a floor column");
        if (_seasons.Exists(season => season.Condition >= 0)) needed.Add("a seasonality condition");
        return needed.Count == 0 ? null : string.Join(", ", needed);
    }

    /// <summary>The number of input columns the model reads.</summary>
    internal int InputColumns => 1 + Math.Max(
        Math.Max(_regressors.Count, Math.Max(_capacityColumn, _floorColumn)),
        _seasons.Count == 0 ? 0 : _seasons.Max(season => season.Condition));

    /// <summary>The rows of an input in the form the model computes with.</summary>
    internal sealed class Rows
    {
        internal double[] Time = Array.Empty<double>();      // scaled: 0 at the first training row, 1 at the last
        internal double[] Capacity = Array.Empty<double>();  // scaled, above the floor; empty unless growth is logistic
        internal double[] Floor = Array.Empty<double>();     // in the units of the series
        internal double[][] Features = Array.Empty<double[]>();
    }

    /// <summary>Learns the design from the training rows and returns them with the scaled series, in the order of time.</summary>
    /// <param name="settings">The settings.</param>
    /// <param name="input">The columns of the input: the time in days, the regressors, then any columns the settings name.</param>
    /// <param name="series">The series; NaN where a value is missing. Those rows are left out, as prophet does.</param>
    /// <exception cref="ArgumentException">The data cannot be fitted with these settings.</exception>
    internal static (ProphetDesign Design, Rows Rows, double[] Scaled) Learn(ProphetSettings settings, double[][] input, double[] series)
    {
        settings.Validate();
        if (Array.Exists(series, double.IsInfinity)) throw new ArgumentException("The series holds an infinite value.");
        int[] kept = Enumerable.Range(0, series.Length).Where(i => !double.IsNaN(series[i])).ToArray();
        if (kept.Length < 2) throw new ArgumentException($"Prophet needs at least 2 observed values; the series has {kept.Length}.");

        var design = new ProphetDesign { Growth = settings.Growth, ChangepointPrior = settings.ChangepointPriorScale, TrainingRows = kept.Length };
        bool logistic = settings.Growth == ProphetGrowth.Logistic;
        design._capacity = settings.Capacity ?? double.NaN;
        design._capacityColumn = settings.CapacityColumn ?? -1;
        design._floor = settings.Floor;
        design._floorColumn = settings.FloorColumn ?? -1;
        design.AddRegressorsAndCheckWidth(settings, input);

        double[] time = Array.ConvertAll(kept, i => input[0][i]);
        if (Array.Exists(input[0], value => double.IsNaN(value) || double.IsInfinity(value)))
        {
            throw new ArgumentException("The time column holds a value that is not a finite number.");
        }

        int[] order = Enumerable.Range(0, kept.Length).OrderBy(i => time[i]).ToArray(); // a stable sort
        kept = Array.ConvertAll(order, i => kept[i]);
        time = Array.ConvertAll(order, i => time[i]);
        double[] y = Array.ConvertAll(kept, i => series[i]);
        double[][] columns = Array.ConvertAll(input, column => Array.ConvertAll(kept, i => column[i]));
        int n = y.Length;

        design.Start = time[0];
        design.Origin = input[0].Min();
        design.Span = time[n - 1] - time[0];
        if (!(design.Span > 0.0)) throw new ArgumentException("Prophet needs observations at two different times at least.");
        design.LearnScale(settings, columns, y, logistic);
        design.LearnRegressors(settings, columns, kept);
        design.LearnSeasons(settings, time);
        design.LearnHolidays(settings, time);
        design.LearnChangepoints(settings, time);

        Rows rows = design.Prepare(columns, kept);
        double[] scaled = new double[n];
        for (int i = 0; i < n; i++) scaled[i] = (y[i] - rows.Floor[i]) / design.Scale;
        return (design, rows, scaled);
    }

    private void AddRegressorsAndCheckWidth(ProphetSettings settings, double[][] input)
    {
        foreach (ProphetRegressor regressor in settings.Regressors)
        {
            _regressors.Add(new Regressor
            {
                Prior = regressor.PriorScale ?? settings.HolidayPriorScale,
                Multiplicative = (regressor.Mode ?? settings.SeasonalityMode) == ProphetComponentMode.Multiplicative,
            });
        }

        int needed = Math.Max(
            1 + Math.Max(_regressors.Count, Math.Max(_capacityColumn, _floorColumn)),
            settings.Seasonalities.Count == 0 ? 1 : 1 + settings.Seasonalities.Max(season => season.ConditionColumn ?? 0));
        CheckWidth(input, needed);
    }

    private static void CheckWidth(double[][] input, int needed)
    {
        if (input.Length < needed)
        {
            throw new ArgumentException(
                $"The input has {input.Length} column(s), but the settings need {needed}: the time first, then the regressors, then the other columns they name.");
        }
    }

    private void LearnScale(ProphetSettings settings, double[][] columns, double[] y, bool logistic)
    {
        // prophet looks at the floor only when one was given.
        bool floorGiven = logistic && (_floorColumn >= 0 || _floor != 0.0);
        double[] floor = _floorColumn >= 0 ? columns[_floorColumn] : new[] { _floor };
        if (settings.Scaling == ProphetScaling.AbsMax)
        {
            for (int i = 0; i < y.Length; i++) Scale = i == 0 ? Math.Abs(y[i] - floor[0]) : Math.Max(Scale, Math.Abs(y[i] - floor[i % floor.Length]));
        }
        else if (floorGiven)
        {
            Scale = (_capacityColumn >= 0 ? columns[_capacityColumn].Max() : _capacity) - floor.Min();
        }
        else
        {
            _floor = y.Min();
            Scale = y.Max() - _floor;
        }

        if (!(Scale > 0.0)) Scale = 1.0;
    }

    private void LearnRegressors(ProphetSettings settings, double[][] columns, int[] originalRows)
    {
        for (int k = 0; k < _regressors.Count; k++)
        {
            double[] values = columns[k + 1];
            CheckFinite(values, $"Regressor column {k + 1}", originalRows);
            double first = values[0];
            bool constant = Array.TrueForAll(values, value => value == first);
            bool binary = Array.TrueForAll(values, value => value == 0.0 || value == 1.0);
            if (constant || !(settings.Regressors[k].Standardize ?? !binary)) continue;
            double mean = values.Average();
            _regressors[k].Mean = mean;
            _regressors[k].Deviation = Math.Sqrt(values.Sum(value => (value - mean) * (value - mean)) / (values.Length - 1));
        }
    }

    private void LearnSeasons(ProphetSettings settings, double[] time)
    {
        foreach (ProphetSeasonality season in settings.Seasonalities)
        {
            _seasons.Add(new Season
            {
                Name = season.Name,
                Period = season.Period,
                Order = season.FourierOrder,
                Condition = season.ConditionColumn ?? -1,
                Prior = season.PriorScale ?? settings.SeasonalityPriorScale,
                Multiplicative = (season.Mode ?? settings.SeasonalityMode) == ProphetComponentMode.Multiplicative,
            });
        }

        double[] steps = time.Skip(1).Zip(time, (next, previous) => next - previous).Where(step => step > MidnightSlack).ToArray();
        double shortest = steps.Length == 0 ? Span : steps.Min();
        Array.Sort(steps);
        Spacing = steps.Length == 0 ? Span : steps[steps.Length / 2];
        // Whole spans and steps that were counted in fractions of a day compare as the whole numbers they stand for.
        double span = Span + MidnightSlack;
        double step = shortest + MidnightSlack;

        // prophet keeps its default yearly order below half the sampling rate; an order somebody chose is used as it is.
        int yearly = settings.YearlyOrder ?? (int)Math.Min(10, 365.25 / (2.0 * shortest) + 1e-9);
        if (settings.Yearly == true && yearly == 0)
            throw new ArgumentException("The observations are too far apart to infer a yearly pattern. Specify YearlyFourierOrder or disable yearly seasonality.");
        Automatic("yearly", 365.25, yearly, settings.Yearly, span >= 730.0);
        Automatic("weekly", 7.0, settings.WeeklyOrder, settings.Weekly, span >= 14.0 && step < 7.0);
        Automatic("daily", 1.0, settings.DailyOrder, settings.Daily, span >= 2.0 && step < 1.0);

        void Automatic(string name, double period, int order, bool? wanted, bool suits)
        {
            int own = _seasons.FindIndex(season => season.Name == name);
            if (order <= 0 || !(wanted ?? (suits && own < 0))) return;
            var season = new Season
            {
                Name = name,
                Period = period,
                Order = order,
                Prior = settings.SeasonalityPriorScale,
                Multiplicative = settings.SeasonalityMode == ProphetComponentMode.Multiplicative,
            };
            if (own >= 0)
            {
                throw new ArgumentException(
                    $"There is a seasonality named '{name}' in Seasonalities, and the built-in {name} one is switched on too. Leave the built-in one at null.");
            }

            _seasons.Add(season);
        }
    }

    private void LearnHolidays(ProphetSettings settings, double[] time)
    {
        bool multiplicative = (settings.HolidaysMode ?? settings.SeasonalityMode) == ProphetComponentMode.Multiplicative;
        var priors = new Dictionary<string, double>(StringComparer.Ordinal);
        var columns = new SortedDictionary<(string Name, int Offset), HolidayColumn>(Comparer<(string Name, int Offset)>.Create(
            (a, b) => string.CompareOrdinal(a.Name, b.Name) is var names && names != 0 ? names : a.Offset.CompareTo(b.Offset)));

        void Occurrence(string name, int lower, int upper, double prior)
        {
            if (priors.TryGetValue(name, out double other) && other != prior)
            {
                throw new ArgumentException($"The holiday '{name}' has the prior scales {other} and {prior}; every occurrence needs the same one.");
            }

            priors[name] = prior;
            for (int offset = lower; offset <= upper; offset++)
            {
                columns[(name, offset)] = new HolidayColumn { Name = name, Offset = offset, Prior = prior, Multiplicative = multiplicative };
            }
        }

        foreach (ProphetHoliday holiday in settings.Holidays)
        {
            _holidayDays.Add(new HolidayDay
            {
                Name = holiday.Name,
                Day = holiday.Date.Date.ToOADate(),
                Lower = holiday.LowerWindow,
                Upper = holiday.UpperWindow,
            });
            Occurrence(holiday.Name, holiday.LowerWindow, holiday.UpperWindow, holiday.PriorScale ?? settings.HolidayPriorScale);
        }

        if (settings.CountryHolidays is { } country)
        {
            _country = country;
            CheckCovered(time);
            // prophet takes the holidays of every calendar year the data has a day in.
            var years = new HashSet<int>(time.Select(YearOf));
            foreach (KeyValuePair<string, double[]> holiday in CountryHolidayCalendar.For(country))
            {
                if (Array.Exists(holiday.Value, day => years.Contains(YearOf(day)))) Occurrence(holiday.Key, 0, 0, settings.HolidayPriorScale);
            }
        }

        _holidayColumns.AddRange(columns.Values);
    }

    private static int YearOf(double day) => DateTime.FromOADate(DayOf(day)).Year;

    private static double DayOf(double time) => Math.Floor(time + MidnightSlack);

    private void CheckCovered(double[] time)
    {
        (double from, double before) = CountryHolidayCalendar.Coverage;
        int outside = Array.FindIndex(time, value => !(DayOf(value) >= from && DayOf(value) < before));
        if (outside >= 0)
        {
            throw new ArgumentException(
                $"The time {time[outside]} is outside the years the built-in holidays cover ({DateTime.FromOADate(from):yyyy} to " +
                $"{DateTime.FromOADate(before - 1):yyyy}). Times are days as DateTime.ToOADate counts them; other years need Holidays of your own.");
        }
    }

    private void LearnChangepoints(ProphetSettings settings, double[] time)
    {
        double[] times;
        if (settings.Changepoints.Length > 0)
        {
            times = settings.Changepoints;
            int outside = Array.FindIndex(times, value => value < time[0] || value > time[time.Length - 1]);
            if (outside >= 0)
            {
                throw new ArgumentException(
                    $"The changepoint {times[outside]} is outside the training times {time[0]} to {time[time.Length - 1]}.");
            }
        }
        else
        {
            int used = (int)Math.Floor(time.Length * settings.ChangepointRange);
            int count = Math.Min(settings.ChangepointCount, used - 1);
            times = new double[Math.Max(0, count)];
            for (int j = 1; j <= count; j++) times[j - 1] = time[(int)Math.Round(j * ((used - 1) / (double)count))];
        }

        NoChangepoints = times.Length == 0;
        Changepoints = NoChangepoints ? new double[1] : times.Select(value => (value - Start) / Span).OrderBy(value => value).ToArray();
    }

    /// <summary>Brings input rows into the form the model computes with.</summary>
    /// <exception cref="ArgumentException">The input lacks a column or holds a value the model cannot use.</exception>
    internal Rows Prepare(double[][] input, int[]? originalRows = null)
    {
        CheckWidth(input, InputColumns);
        double[] time = input[0];
        CheckFinite(time, "The time column", originalRows);
        int n = time.Length;
        double[] floor = new double[n], capacity = new double[Growth == ProphetGrowth.Logistic ? n : 0];
        for (int i = 0; i < n; i++) floor[i] = _floorColumn >= 0 ? input[_floorColumn][i] : _floor;
        CheckFinite(floor, "The floor column", originalRows);
        for (int i = 0; i < capacity.Length; i++)
        {
            double limit = _capacityColumn >= 0 ? input[_capacityColumn][i] : _capacity;
            if (!(limit > floor[i]) || double.IsInfinity(limit))
            {
                throw new ArgumentException($"The capacity must be a number above the floor in every row; row {originalRows?[i] ?? i} has the capacity {limit} and the floor {floor[i]}.");
            }

            capacity[i] = (limit - floor[i]) / Scale;
        }

        return new Rows
        {
            Time = Array.ConvertAll(time, value => (value - Start) / Span),
            Capacity = capacity,
            Floor = floor,
            Features = Features(input, originalRows),
        };
    }

    private double[][] Features(double[][] input, int[]? originalRows)
    {
        double[] time = input[0];
        int n = time.Length;
        var features = new List<double[]>(FeatureCount);
        foreach (Season season in _seasons)
        {
            double[]? condition = null;
            if (season.Condition >= 0)
            {
                condition = input[season.Condition];
                int bad = Array.FindIndex(condition, value => value != 0.0 && value != 1.0);
                if (bad >= 0)
                {
                    throw new ArgumentException($"The condition column {season.Condition} of seasonality '{season.Name}' needs 0 or 1 in row {originalRows?[bad] ?? bad}.");
                }
            }

            for (int harmonic = 1; harmonic <= season.Order; harmonic++)
            {
                double[] sine = new double[n], cosine = new double[n];
                for (int i = 0; i < n; i++)
                {
                    if (condition is not null && condition[i] == 0.0) continue;
                    double angle = harmonic / season.Period * (2.0 * Math.PI * (time[i] - CountryHolidayCalendar.EpochDay));
                    sine[i] = Math.Sin(angle);
                    cosine[i] = Math.Cos(angle);
                }

                features.Add(sine);
                features.Add(cosine);
            }
        }

        if (_holidayColumns.Count > 0) features.AddRange(HolidayFeatures(time));
        for (int k = 0; k < _regressors.Count; k++)
        {
            CheckFinite(input[k + 1], $"Regressor column {k + 1}", originalRows);
            Regressor regressor = _regressors[k];
            features.Add(Array.ConvertAll(input[k + 1], value => (value - regressor.Mean) / regressor.Deviation));
        }

        if (features.Count == 0) features.Add(new double[n]);
        return features.ToArray();
    }

    private double[][] HolidayFeatures(double[] time)
    {
        var rowsOf = new Dictionary<double, List<int>>();
        for (int i = 0; i < time.Length; i++)
        {
            double day = DayOf(time[i]);
            if (!rowsOf.TryGetValue(day, out List<int>? rows)) rowsOf[day] = rows = new List<int>();
            rows.Add(i);
        }

        var columns = _holidayColumns.ToDictionary(column => (column.Name, column.Offset), _ => new double[time.Length]);
        void Mark(string name, int offset, double day)
        {
            // A holiday the training data did not have has no effect, as in prophet.
            if (!columns.TryGetValue((name, offset), out double[]? column) || !rowsOf.TryGetValue(day, out List<int>? rows)) return;
            foreach (int row in rows) column[row] = 1.0;
        }

        foreach (HolidayDay holiday in _holidayDays)
        {
            for (int offset = holiday.Lower; offset <= holiday.Upper; offset++) Mark(holiday.Name, offset, holiday.Day + offset);
        }

        if (_country.Length > 0)
        {
            CheckCovered(time);
            foreach (KeyValuePair<string, double[]> holiday in CountryHolidayCalendar.For(_country))
            {
                foreach (double day in holiday.Value) Mark(holiday.Key, 0, day);
            }
        }

        return _holidayColumns.Select(column => columns[(column.Name, column.Offset)]).ToArray();
    }

    private static void CheckFinite(double[] values, string name, int[]? originalRows = null)
    {
        int bad = Array.FindIndex(values, value => double.IsNaN(value) || double.IsInfinity(value));
        if (bad >= 0) throw new ArgumentException($"{name} holds {values[bad]} in row {originalRows?[bad] ?? bad}; Prophet needs a finite number there.");
    }

    /// <summary>For every feature, whether its effect is a share of the trend.</summary>
    internal bool[] Multiplicative() => PerFeature(season => season.Multiplicative, column => column.Multiplicative, regressor => regressor.Multiplicative, false);

    /// <summary>For every feature, the standard deviation of the prior on its coefficient.</summary>
    internal double[] Priors() => PerFeature(season => season.Prior, column => column.Prior, regressor => regressor.Prior, 1.0);

    private TValue[] PerFeature<TValue>(Func<Season, TValue> season, Func<HolidayColumn, TValue> column, Func<Regressor, TValue> regressor, TValue none)
    {
        var values = new List<TValue>();
        foreach (Season item in _seasons) values.AddRange(Enumerable.Repeat(season(item), 2 * item.Order));
        values.AddRange(_holidayColumns.Select(column));
        values.AddRange(_regressors.Select(regressor));
        if (values.Count == 0) values.Add(none);
        return values.ToArray();
    }

    internal void Write(BinaryWriter writer)
    {
        writer.Write((int)Growth);
        writer.Write(_capacity);
        writer.Write(_floor);
        writer.Write(_capacityColumn);
        writer.Write(_floorColumn);
        writer.Write(Start);
        writer.Write(Span);
        writer.Write(Scale);
        writer.Write(Origin);
        writer.Write(Spacing);
        writer.Write(TrainingRows);
        writer.Write(ChangepointPrior);
        writer.Write(NoChangepoints);
        writer.Write(_country);
        writer.Write(Changepoints.Length);
        foreach (double value in Changepoints) writer.Write(value);
        writer.Write(_seasons.Count);
        foreach (Season season in _seasons)
        {
            writer.Write(season.Name);
            writer.Write(season.Period);
            writer.Write(season.Order);
            writer.Write(season.Condition);
            writer.Write(season.Prior);
            writer.Write(season.Multiplicative);
        }

        writer.Write(_holidayColumns.Count);
        foreach (HolidayColumn column in _holidayColumns)
        {
            writer.Write(column.Name);
            writer.Write(column.Offset);
            writer.Write(column.Prior);
            writer.Write(column.Multiplicative);
        }

        writer.Write(_holidayDays.Count);
        foreach (HolidayDay holiday in _holidayDays)
        {
            writer.Write(holiday.Name);
            writer.Write(holiday.Day);
            writer.Write(holiday.Lower);
            writer.Write(holiday.Upper);
        }

        writer.Write(_regressors.Count);
        foreach (Regressor regressor in _regressors)
        {
            writer.Write(regressor.Mean);
            writer.Write(regressor.Deviation);
            writer.Write(regressor.Prior);
            writer.Write(regressor.Multiplicative);
        }
    }

    /// <summary>Reads the final section of the Prophet state, after removal of the model state trailer.</summary>
    internal static ProphetDesign Read(BinaryReader reader, bool includesOrigin = true)
    {
        if (includesOrigin) return ReadComplete(reader, includesOrigin: true);

        // A development build inserted Origin without changing the format number. Only accept a format-2
        // payload if the released layout consumes it exactly and the other layout cannot also describe it.
        long start = reader.BaseStream.Position;
        var legacy = TryReadComplete(reader, includesOrigin: false);
        if (legacy is not null)
        {
            reader.BaseStream.Position = start;
            if (TryReadComplete(reader, includesOrigin: true) is null)
            {
                reader.BaseStream.Position = reader.BaseStream.Length;
                return legacy;
            }
        }

        string reason = legacy is null ? "does not match the released layout" : "is ambiguous";
        throw new InvalidDataException($"The Prophet state format 2 design {reason}. " +
            "The design layout changed to store the first input time. Train the model and save it again.");
    }

    private static ProphetDesign? TryReadComplete(BinaryReader reader, bool includesOrigin)
    {
        try
        {
            return ReadComplete(reader, includesOrigin);
        }
        catch (Exception ex) when (ex is InvalidDataException or IOException or FormatException or ArgumentException)
        {
            return null;
        }
    }

    private static ProphetDesign ReadComplete(BinaryReader reader, bool includesOrigin)
    {
        var design = new ProphetDesign
        {
            Growth = (ProphetGrowth)reader.ReadInt32(),
            _capacity = reader.ReadDouble(),
            _floor = reader.ReadDouble(),
            _capacityColumn = reader.ReadInt32(),
            _floorColumn = reader.ReadInt32(),
            Start = reader.ReadDouble(),
            Span = reader.ReadDouble(),
            Scale = reader.ReadDouble(),
        };
        // The old forecaster advanced from Start, even when the first target was missing.
        design.Origin = includesOrigin ? reader.ReadDouble() : design.Start;
        design.Spacing = reader.ReadDouble();
        design.TrainingRows = reader.ReadInt32();
        design.ChangepointPrior = reader.ReadDouble();
        static bool Finite(double value) => !double.IsNaN(value) && !double.IsInfinity(value);
        static bool Positive(double value) => Finite(value) && value > 0;
        if (!Finite(design.Origin) || !Finite(design.Start) || design.Origin > design.Start
            || !Positive(design.Spacing) || !Positive(design.Span) || design.Spacing > design.Span
            || !Positive(design.Scale) || !Positive(design.ChangepointPrior) || design.TrainingRows < 2)
        {
            throw new InvalidDataException("The saved Prophet design has inconsistent time or scale values.");
        }

        design.NoChangepoints = reader.ReadBoolean();
        design._country = reader.ReadString();
        int count = ReadCount(reader);
        if (count == 0 || count > (reader.BaseStream.Length - reader.BaseStream.Position) / sizeof(double))
        {
            throw new InvalidDataException("The saved Prophet design has an invalid changepoint count.");
        }

        design.Changepoints = new double[count];
        for (int i = 0; i < design.Changepoints.Length; i++) design.Changepoints[i] = reader.ReadDouble();
        for (int i = ReadCount(reader); i > 0; i--)
        {
            design._seasons.Add(new Season
            {
                Name = reader.ReadString(),
                Period = reader.ReadDouble(),
                Order = reader.ReadInt32(),
                Condition = reader.ReadInt32(),
                Prior = reader.ReadDouble(),
                Multiplicative = reader.ReadBoolean(),
            });
        }

        for (int i = ReadCount(reader); i > 0; i--)
        {
            design._holidayColumns.Add(new HolidayColumn
            {
                Name = reader.ReadString(),
                Offset = reader.ReadInt32(),
                Prior = reader.ReadDouble(),
                Multiplicative = reader.ReadBoolean(),
            });
        }

        for (int i = ReadCount(reader); i > 0; i--)
        {
            design._holidayDays.Add(new HolidayDay
            {
                Name = reader.ReadString(),
                Day = reader.ReadDouble(),
                Lower = reader.ReadInt32(),
                Upper = reader.ReadInt32(),
            });
        }

        for (int i = ReadCount(reader); i > 0; i--)
        {
            design._regressors.Add(new Regressor
            {
                Mean = reader.ReadDouble(),
                Deviation = reader.ReadDouble(),
                Prior = reader.ReadDouble(),
                Multiplicative = reader.ReadBoolean(),
            });
        }

        if (reader.BaseStream.Position != reader.BaseStream.Length)
        {
            throw new InvalidDataException("The saved Prophet design contains unexpected trailing data.");
        }

        return design;
    }

    // Every item takes at least one byte, so a larger count can only come from a damaged file.
    internal static int ReadCount(BinaryReader reader)
    {
        int count = reader.ReadInt32();
        if (count < 0 || count > reader.BaseStream.Length - reader.BaseStream.Position)
        {
            throw new InvalidDataException($"The saved Prophet model is damaged: it announces {count} items.");
        }

        return count;
    }
}
