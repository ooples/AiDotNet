using System;

namespace OtherCompany.Models;

/// <summary>A user's model: outside AiDotNet, and it can't be created without an argument.</summary>
internal sealed class LabelledRidge : AiDotNet.Regression.RidgeRegression<double>
{
    private readonly string _label;

    public LabelledRidge(string label) => _label = label ?? throw new ArgumentNullException(nameof(label));

    public string Describe() => _label;
}
