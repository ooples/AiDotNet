namespace AiDotNet.Models.Options;

/// <summary>
/// One occurrence of a holiday or event for a Prophet model.
/// </summary>
/// <remarks>
/// <para>
/// Occurrences with the same <see cref="Name"/> share one effect per day of the window, so list the past ones to learn from
/// and the future ones to forecast.
/// </para>
/// <para><b>For Beginners:</b> For a yearly sale, add one entry per year with the same name. With
/// <c>LowerWindow = -1</c> and <c>UpperWindow = 2</c> the day before and the two days after get an effect too.</para>
/// </remarks>
public class ProphetHoliday
{
    /// <summary>Gets or sets the name of the holiday.</summary>
    public string Name { get; set; } = "";

    /// <summary>Gets or sets the day it falls on; the time of day is ignored.</summary>
    public DateTime Date { get; set; }

    /// <summary>Gets or sets the first day with an effect, counted from the holiday: 0 or a negative number.</summary>
    public int LowerWindow { get; set; } = 0;

    /// <summary>Gets or sets the last day with an effect, counted from the holiday: 0 or a positive number.</summary>
    public int UpperWindow { get; set; } = 0;

    /// <summary>
    /// Gets or sets how large the effect may become; <c>null</c> takes the model's <c>HolidayPriorScale</c>. Every
    /// occurrence of a holiday needs the same value.
    /// </summary>
    public double? PriorScale { get; set; }
}
