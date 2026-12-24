using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.TimeSeries;

/// <summary>The settings of a Prophet fit, apart from the numeric type of the model.</summary>
internal sealed class ProphetSettings
{
    internal ProphetGrowth Growth { get; set; }
    internal double? Capacity { get; set; }
    internal double Floor { get; set; }
    internal int? CapacityColumn { get; set; }
    internal int? FloorColumn { get; set; }
    internal ProphetScaling Scaling { get; set; }
    internal double[] Changepoints { get; set; } = Array.Empty<double>();
    internal int ChangepointCount { get; set; } = 25;
    internal double ChangepointRange { get; set; } = 0.8;
    internal double ChangepointPriorScale { get; set; } = 0.05;
    internal double SeasonalityPriorScale { get; set; } = 10.0;
    internal double HolidayPriorScale { get; set; } = 10.0;
    internal bool? Yearly { get; set; }
    internal bool? Weekly { get; set; }
    internal bool? Daily { get; set; }
    /// <summary>The order somebody chose; null for prophet's 10, or fewer where the rows are too far apart for that many.</summary>
    internal int? YearlyOrder { get; set; }
    internal int WeeklyOrder { get; set; } = 3;
    internal int DailyOrder { get; set; } = 4;
    internal ProphetComponentMode SeasonalityMode { get; set; }
    internal ProphetComponentMode? HolidaysMode { get; set; }
    internal IReadOnlyList<ProphetSeasonality> Seasonalities { get; set; } = Array.Empty<ProphetSeasonality>();
    internal IReadOnlyList<ProphetHoliday> Holidays { get; set; } = Array.Empty<ProphetHoliday>();
    internal IReadOnlyList<ProphetRegressor> Regressors { get; set; } = Array.Empty<ProphetRegressor>();
    internal string? CountryHolidays { get; set; }
    internal bool CurveUncertainty { get; set; }

    /// <summary>Checks everything that can be checked without the data.</summary>
    /// <exception cref="ArgumentException">A setting has a value the model cannot use.</exception>
    internal void Validate()
    {
        if (Growth == ProphetGrowth.Logistic)
        {
            Require(Capacity.HasValue != CapacityColumn.HasValue, "Logistic growth needs either Capacity or CapacityColumn: the level the series cannot pass.");
            Require(FloorColumn is null || Floor == 0.0, "Set either Floor or FloorColumn, not both.");
        }
        else
        {
            Require(Capacity is null && CapacityColumn is null && FloorColumn is null && Floor == 0.0,
                "Capacity, CapacityColumn, Floor and FloorColumn belong to logistic growth; set Growth to Logistic or leave them out.");
        }

        Require(Capacity is not { } capacity || IsFinite(capacity), "Capacity must be a finite number.");
        Require(IsFinite(Floor), "Floor must be a finite number.");
        Require(ChangepointCount >= 0, "ChangepointCount must be 0 or more.");
        Require(ChangepointRange >= 0.0 && ChangepointRange <= 1.0, "ChangepointRange must be between 0 and 1.");
        Require(IsPositive(ChangepointPriorScale), "ChangePointPriorScale must be above 0.");
        Require(IsPositive(SeasonalityPriorScale), "SeasonalityPriorScale must be above 0.");
        Require(IsPositive(HolidayPriorScale), "HolidayPriorScale must be above 0.");
        Require((YearlyOrder ?? 1) > 0 && WeeklyOrder > 0 && DailyOrder > 0,
            "YearlyFourierOrder, WeeklyFourierOrder and DailyFourierOrder must be above 0; switch a seasonality off with YearlySeasonality, WeeklySeasonality or DailySeasonality.");
        Require(Array.TrueForAll(Changepoints, IsFinite), "Changepoints must be finite times.");

        var names = new HashSet<string>(StringComparer.Ordinal);
        foreach (ProphetSeasonality seasonality in Seasonalities)
        {
            Require(!string.IsNullOrEmpty(seasonality.Name), "Every seasonality needs a Name.");
            Require(names.Add(seasonality.Name), $"Two seasonalities are named '{seasonality.Name}'.");
            Require(IsPositive(seasonality.Period), $"The seasonality '{seasonality.Name}' needs a Period above 0 days.");
            Require(seasonality.FourierOrder > 0, $"The seasonality '{seasonality.Name}' needs a FourierOrder above 0.");
            Require(seasonality.PriorScale is not { } scale || IsPositive(scale), $"The PriorScale of the seasonality '{seasonality.Name}' must be above 0.");
        }

        foreach (ProphetHoliday holiday in Holidays)
        {
            Require(!string.IsNullOrEmpty(holiday.Name), "Every holiday needs a Name.");
            Require(holiday.LowerWindow <= 0 && holiday.UpperWindow >= 0, $"The holiday '{holiday.Name}' needs a LowerWindow of 0 or less and an UpperWindow of 0 or more.");
            Require(holiday.PriorScale is not { } scale || IsPositive(scale), $"The PriorScale of the holiday '{holiday.Name}' must be above 0.");
        }

        foreach (ProphetRegressor regressor in Regressors)
        {
            Require(regressor.PriorScale is not { } scale || IsPositive(scale), "The PriorScale of a regressor must be above 0.");
        }

        if (CountryHolidays is { } country) CountryHolidayCalendar.For(country);

        void Special(int? column, string name) => Require(
            column is not { } index || index > Regressors.Count,
            $"{name} is {column}, but column 0 holds the time and the next {Regressors.Count} the regressors; it has to come after them.");
        Special(CapacityColumn, nameof(CapacityColumn));
        Special(FloorColumn, nameof(FloorColumn));
        foreach (ProphetSeasonality seasonality in Seasonalities) Special(seasonality.ConditionColumn, $"The ConditionColumn of '{seasonality.Name}'");
    }

    private static bool IsFinite(double value) => !double.IsNaN(value) && !double.IsInfinity(value);

    private static bool IsPositive(double value) => value > 0.0 && !double.IsInfinity(value);

    private static void Require(bool condition, string message)
    {
        if (!condition) throw new ArgumentException(message);
    }
}
