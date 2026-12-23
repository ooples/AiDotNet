using System;
using System.Collections.Generic;
using Xunit;

namespace AiDotNet.Tests.ModelDone;

/// <summary>Answers a model's random draws with the ones its reference used, and fails when the model draws anything else.</summary>
internal sealed class ScriptedRandom : Random
{
    private readonly Queue<(int Bound, double Value)> _draws = new();

    /// <summary>How many answers are left.</summary>
    public int Remaining => _draws.Count;

    /// <summary>Answers the next draw, which must be <c>Next(bound)</c>.</summary>
    public void Integer(int bound, int value) => _draws.Enqueue((bound, value));

    /// <summary>Answers the next draw, which must be <c>NextDouble()</c>.</summary>
    public void Real(double value) => _draws.Enqueue((0, value));

    /// <inheritdoc />
    public override int Next(int maxValue)
    {
        var (bound, value) = _draws.Dequeue();
        Assert.Equal(bound, maxValue);
        return (int)value;
    }

    /// <inheritdoc />
    public override double NextDouble()
    {
        var (bound, value) = _draws.Dequeue();
        Assert.Equal(0, bound);
        return value;
    }

    /// <summary>The seed of a dropout mask. The references train at rate 0, where every mask keeps everything.</summary>
    public override int Next() => 0;

    /// <inheritdoc />
    public override int Next(int minValue, int maxValue) => throw new InvalidOperationException("The reference has no draw between two bounds.");

    /// <summary>Puts this in place of the private field a model keeps its training draws in.</summary>
    public void Install(object model, string field)
    {
        for (var type = model.GetType(); type is not null; type = type.BaseType)
            if (type.GetField(field, System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic) is { } found)
            {
                found.SetValue(model, this);
                return;
            }

        throw new InvalidOperationException($"{model.GetType().Name} has no field {field}.");
    }
}
